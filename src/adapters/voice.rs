//! Voice extraction and cleanup.
use crate::adapters::ffmpeg::{filter_wav, normalize_loudness};
use crate::cli::DenoiseMode;
use crate::core::filtergraph::{Denoiser, build_voice_filter};
use crate::core::pcm::{PcmAudio, measure_audio_profile, read_wav, to_voice_track, write_wav};
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;

const DEEP_FILTER: (&str, &str, &str) = (
    "deep-filter-0.5.6",
    "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-aarch64-apple-darwin",
    "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081",
);
const RNNOISE: (&str, &str) = (
    "sh.rnnn",
    "https://raw.githubusercontent.com/GregorR/rnnoise-models/master/somnolent-hogwash-2018-09-01/sh.rnnn",
);

/// Decode the audio of `media` to a single voice channel, or `None` when nobody speaks.
pub fn extract_voice(media: &Path) -> Result<Option<PcmAudio>> {
    let out = Command::new("ffmpeg")
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(media)
        // Keep audio aligned with the container clock even if its first packet starts late.
        .args(["-vn", "-af", "aresample=async=1:first_pts=0"])
        .args(["-ac", "2", "-ar", "48000", "-f", "f32le", "pipe:1"])
        .output()
        .context("Failed to launch ffmpeg")?;
    if !out.status.success() {
        bail!(
            "ffmpeg audio extraction failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let samples: Vec<f32> = out
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok(to_voice_track(&samples, 2, 48_000))
}

fn cache_dir() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").context("HOME is not set")?;
    let dir = PathBuf::from(home).join(".cache/vidpolish/models");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn download(url: &str) -> Result<Vec<u8>> {
    let resp = reqwest::blocking::Client::new()
        .get(url)
        .timeout(std::time::Duration::from_secs(120))
        .send()?
        .error_for_status()?;
    Ok(resp.bytes()?.to_vec())
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Cached DeepFilterNet3 executable. The hash is checked on every run because the file is executed.
fn deep_filter() -> Result<PathBuf> {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        bail!("DeepFilterNet3 is only bundled for Apple Silicon");
    }
    let (name, url, sha) = DEEP_FILTER;
    let path = cache_dir()?.join(name);
    if std::fs::read(&path).is_ok_and(|b| sha256_hex(&b) == sha) {
        return Ok(path);
    }
    eprintln!("      Downloading DeepFilterNet3 (28 MB, once)...");
    let bytes = download(url)?;
    if sha256_hex(&bytes) != sha {
        bail!("DeepFilterNet3 download does not match its pinned SHA-256");
    }
    let tmp = path.with_extension("part");
    std::fs::write(&tmp, &bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755))?;
    }
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

fn rnnoise_model() -> Result<PathBuf> {
    let (name, url) = RNNOISE;
    let path = cache_dir()?.join(name);
    if !std::fs::metadata(&path).is_ok_and(|m| m.len() > 10_000) {
        let bytes = download(url)?;
        if bytes.len() < 10_000 {
            bail!("RNNoise model download is truncated");
        }
        std::fs::write(&path, bytes)?;
    }
    Ok(path)
}

fn run_deep_filter(input: &Path, work_dir: &Path) -> Result<PathBuf> {
    let bin = deep_filter()?;
    let out_dir = work_dir.join("deepfilter");
    let out = Command::new(bin)
        .args(["--pf", "--compensate-delay", "--output-dir"])
        .arg(&out_dir)
        .arg(input)
        .output()
        .context("Failed to launch deep-filter")?;
    let result = out_dir.join(input.file_name().context("input has no file name")?);
    if !out.status.success() || !result.exists() {
        bail!(
            "deep-filter failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(result)
}

/// Denoise, level and normalize `voice`. Returns the audio and the denoiser that actually ran.
pub fn clean_voice(
    voice: &PcmAudio,
    work_dir: &Path,
    mode: DenoiseMode,
    lufs: f64,
    true_peak: f64,
) -> Result<(PcmAudio, &'static str)> {
    if mode == DenoiseMode::Off {
        return Ok((voice.clone(), "off"));
    }
    let raw = work_dir.join("voice.wav");
    write_wav(&raw, voice)?;

    let mut cleaned = None;
    if matches!(mode, DenoiseMode::Auto | DenoiseMode::Deepfilter) {
        match run_deep_filter(&raw, work_dir) {
            Ok(p) => cleaned = Some(p),
            Err(e) if mode == DenoiseMode::Deepfilter => return Err(e),
            Err(e) => eprintln!("      WARN: {e:#}; trying RNNoise"),
        }
    }
    let mut model = None;
    if cleaned.is_none() && matches!(mode, DenoiseMode::Auto | DenoiseMode::Rnnoise) {
        match rnnoise_model() {
            Ok(m) => model = Some(m),
            Err(e) if mode == DenoiseMode::Rnnoise => return Err(e),
            Err(e) => eprintln!("      WARN: {e:#}; using FFT denoise"),
        }
    }

    let (source, denoiser, name) = match (&cleaned, &model) {
        (Some(p), _) => (p, Denoiser::AlreadyClean, "DeepFilterNet3"),
        (None, Some(m)) => (&raw, Denoiser::Rnnoise(m), "RNNoise"),
        (None, None) => (&raw, Denoiser::Afftdn, "afftdn"),
    };
    let profile = measure_audio_profile(&read_wav(source)?);
    let shaped = work_dir.join("voice_shaped.wav");
    filter_wav(
        "voice cleanup",
        source,
        &build_voice_filter(denoiser, profile),
        &shaped,
    )?;
    let out = work_dir.join("voice_clean.wav");
    normalize_loudness(&shaped, &out, work_dir, lufs, true_peak)?;
    Ok((read_wav(&out)?, name))
}
