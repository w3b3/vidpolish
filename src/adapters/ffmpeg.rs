use crate::cli::{DenoiseMode, EncoderChoice};
use crate::core::filtergraph::{
    build_atempo_chain, build_balanced_select, build_denoise_filter, build_downscale_filter,
    build_linear_loudness_filter, ffmpeg_escape_filter_path,
};
use crate::core::pcm::{
    AudioProfile, fix_dead_stereo_channel, measure_audio_profile, read_wav, write_wav,
};
use anyhow::{Context, Result, bail};
use num_rational::Ratio;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaInfo {
    pub width: u32,
    pub height: u32,
    pub fps_num: i64,
    pub fps_den: i64,
    pub avg_fps_num: i64,
    pub avg_fps_den: i64,
    pub total_frames: u64,
    pub video_duration: f64,
    pub audio_duration: f64,
    pub sample_rate: u32,
    pub channels: u16,
    pub bit_rate: Option<u64>,
    pub color_primaries: Option<String>,
    pub color_trc: Option<String>,
    pub color_space: Option<String>,
}

impl MediaInfo {
    pub fn fps(&self) -> Ratio<i64> {
        Ratio::new(self.fps_num, self.fps_den.max(1))
    }

    pub fn fps_f64(&self) -> f64 {
        self.fps_num as f64 / self.fps_den.max(1) as f64
    }

    pub fn avg_fps_f64(&self) -> f64 {
        self.avg_fps_num as f64 / self.avg_fps_den.max(1) as f64
    }

    pub fn is_vfr(&self) -> bool {
        let r = self.fps_f64();
        let a = self.avg_fps_f64();
        (r - a).abs() / r.max(1.0) > 0.01
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LoudnessReport {
    pub integrated_lufs: f64,
    pub lra_lu: f64,
    pub true_peak_dbfs: f64,
}

pub fn parse_fraction(val: &str) -> Ratio<i64> {
    if let Some((n, d)) = val.split_once('/') {
        let num = n.trim().parse::<i64>().unwrap_or(30);
        let den = d.trim().parse::<i64>().unwrap_or(1).max(1);
        Ratio::new(num, den)
    } else {
        let num = val.trim().parse::<f64>().unwrap_or(30.0).round() as i64;
        Ratio::new(num.max(1), 1)
    }
}

pub fn probe_media(video_path: &Path) -> Result<MediaInfo> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(video_path)
        .output()
        .context("Failed to execute ffprobe (is ffmpeg installed?)")?;
    if !out.status.success() {
        bail!(
            "ffprobe failed on {}: {}",
            video_path.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let data: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let streams = data["streams"]
        .as_array()
        .context("ffprobe JSON missing streams")?;

    let v = streams
        .iter()
        .find(|s| s["codec_type"] == "video")
        .context("Input file has no video stream")?;
    let a = streams
        .iter()
        .find(|s| s["codec_type"] == "audio")
        .context("Input file has no audio stream")?;

    let r_str = v["r_frame_rate"].as_str().unwrap_or("30/1");
    let a_str = v["avg_frame_rate"].as_str().unwrap_or(r_str);
    let fps = parse_fraction(r_str);
    let avg_fps = parse_fraction(a_str);

    let fmt_dur = data["format"]["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let video_duration = v["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(fmt_dur);
    let audio_duration = a["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(fmt_dur);

    let fps_f = *fps.numer() as f64 / *fps.denom() as f64;
    let total_frames = v["nb_frames"]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| (video_duration * fps_f).round().max(1.0) as u64);

    let bit_rate = data["format"]["bit_rate"]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok());

    let clean_opt = |k: &str| -> Option<String> {
        v[k].as_str()
            .filter(|s| !s.is_empty() && *s != "unknown")
            .map(ToString::to_string)
    };

    Ok(MediaInfo {
        width: v["width"].as_u64().unwrap_or(1080) as u32,
        height: v["height"].as_u64().unwrap_or(1920) as u32,
        fps_num: *fps.numer(),
        fps_den: *fps.denom(),
        avg_fps_num: *avg_fps.numer(),
        avg_fps_den: *avg_fps.denom(),
        total_frames,
        video_duration,
        audio_duration,
        sample_rate: a["sample_rate"]
            .as_str()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(48_000),
        channels: a["channels"].as_u64().unwrap_or(2) as u16,
        bit_rate,
        color_primaries: clean_opt("color_primaries"),
        color_trc: clean_opt("color_transfer"),
        color_space: clean_opt("color_space"),
    })
}

pub fn has_videotoolbox() -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains("h264_videotoolbox"))
        .unwrap_or(false)
}

pub fn resolve_encoder(choice: EncoderChoice) -> &'static str {
    match choice {
        EncoderChoice::Videotoolbox => "videotoolbox",
        EncoderChoice::Libx264 => "libx264",
        EncoderChoice::Auto => {
            if has_videotoolbox() {
                "videotoolbox"
            } else {
                "libx264"
            }
        }
    }
}

fn color_args(info: &MediaInfo) -> Vec<String> {
    let mut args = Vec::new();
    if let Some(p) = &info.color_primaries {
        args.extend(["-color_primaries".into(), p.clone()]);
    }
    if let Some(t) = &info.color_trc {
        args.extend(["-color_trc".into(), t.clone()]);
    }
    if let Some(s) = &info.color_space {
        args.extend(["-colorspace".into(), s.clone()]);
    }
    args
}

fn video_encoder_args(encoder: &str, bitrate: Option<&str>, src_bps: Option<u64>) -> Vec<String> {
    if encoder == "videotoolbox" {
        let br = bitrate.map(ToString::to_string).unwrap_or_else(|| {
            let kbps = src_bps
                .map(|b| (b / 1000).clamp(2500, 12_000))
                .unwrap_or(8000);
            format!("{kbps}k")
        });
        vec!["-c:v".into(), "h264_videotoolbox".into(), "-b:v".into(), br]
    } else {
        vec![
            "-c:v".into(),
            "libx264".into(),
            "-crf".into(),
            "20".into(),
            "-preset".into(),
            "fast".into(),
        ]
    }
}

/// Normalize a VFR source video to CFR (and downscale if above `max_res`) so frame indices map
/// cleanly to PCM samples and downstream encodes run at target resolution.
pub fn normalize_cfr(
    input: &Path,
    output: &Path,
    target_fps: u32,
    info: &MediaInfo,
    encoder: &str,
    bitrate: Option<&str>,
    max_res: u32,
) -> Result<()> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-hide_banner", "-loglevel", "warning", "-i"])
        .arg(input)
        .args(["-fps_mode", "cfr", "-r", &target_fps.to_string()]);
    if let Some(scale) = build_downscale_filter(info.width, info.height, max_res) {
        cmd.args(["-vf", &scale]);
    }
    cmd.args(video_encoder_args(encoder, bitrate, info.bit_rate))
        .args(["-pix_fmt", "yuv420p"])
        .args(color_args(info))
        .args(["-c:a", "copy"])
        .arg(output);

    let status = cmd
        .status()
        .context("Failed to execute ffmpeg CFR normalize")?;
    if !status.success() {
        bail!("ffmpeg VFR->CFR normalization failed with {status}");
    }
    Ok(())
}

/// Extract raw 16-bit PCM WAV from any media file.
pub fn extract_raw_wav(
    input: &Path,
    out_wav: &Path,
    sample_rate: u32,
    channels: u16,
) -> Result<()> {
    let status = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(input)
        .args([
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            &sample_rate.to_string(),
            "-ac",
            &channels.to_string(),
        ])
        .arg(out_wav)
        .status()
        .context("Failed to extract raw WAV")?;
    if !status.success() {
        bail!("ffmpeg WAV extraction failed with {status}");
    }
    Ok(())
}

/// Ensure the open-source RNNoise `sh.rnnn` model is cached locally when `--denoise rnnoise` is requested.
pub fn ensure_rnnoise_model() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home).join(".cache/vidpolish/models");
    let model_path = dir.join("sh.rnnn");
    if model_path.exists()
        && std::fs::metadata(&model_path)
            .map(|m| m.len() > 10_000)
            .unwrap_or(false)
    {
        return Some(model_path);
    }
    if std::fs::create_dir_all(&dir).is_err() {
        return None;
    }
    let url = "https://raw.githubusercontent.com/GregorR/rnnoise-models/master/somnolent-hogwash-2018-09-01/sh.rnnn";
    let resp = reqwest::blocking::Client::new()
        .get(url)
        .timeout(std::time::Duration::from_secs(20))
        .send()
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let bytes = resp.bytes().ok()?;
    if bytes.len() < 10_000 {
        return None;
    }
    std::fs::write(&model_path, &bytes).ok()?;
    Some(model_path)
}

/// Normalize a WAV to `target_lufs` / `true_peak` using strictly fixed linear gain + lookahead
/// true-peak limiter (`alimiter`, `level=false`), with one optional trim pass if transient limiting
/// shaved > 0.4 LU. Never uses FFmpeg `loudnorm`'s dynamic AGC mode, so quiet pauses never pump up.
#[allow(clippy::too_many_arguments)]
fn normalize_wav_linear(
    src_wav: &Path,
    work_dir: &Path,
    out_wav: &Path,
    target_lufs: f64,
    true_peak: f64,
    sample_rate: u32,
    channels: u16,
    tag: &str,
) -> Result<()> {
    let m1 = measure_ebur128(src_wav)?;
    let flt1 = build_linear_loudness_filter(m1.integrated_lufs, target_lufs, true_peak);
    let pass1_wav = work_dir.join(format!("norm_{tag}_p1.wav"));

    let status1 = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(src_wav)
        .args([
            "-af",
            &flt1,
            "-acodec",
            "pcm_s16le",
            "-ar",
            &sample_rate.to_string(),
            "-ac",
            &channels.to_string(),
        ])
        .arg(&pass1_wav)
        .status()
        .context("ffmpeg linear loudness pass 1 failed")?;
    if !status1.success() {
        bail!("ffmpeg linear loudness pass 1 exited with {status1}");
    }

    let m2 = measure_ebur128(&pass1_wav)?;
    if (m2.integrated_lufs - target_lufs).abs() <= 0.4 && m2.true_peak_dbfs <= true_peak + 0.15 {
        std::fs::rename(&pass1_wav, out_wav).or_else(|_| {
            std::fs::copy(&pass1_wav, out_wav)?;
            Ok::<(), std::io::Error>(())
        })?;
        return Ok(());
    }

    // Converge once more if the lookahead limiter trimmed peaks enough to pull LUFS slightly low.
    let flt2 = build_linear_loudness_filter(m2.integrated_lufs, target_lufs, true_peak);
    let status2 = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&pass1_wav)
        .args([
            "-af",
            &flt2,
            "-acodec",
            "pcm_s16le",
            "-ar",
            &sample_rate.to_string(),
            "-ac",
            &channels.to_string(),
        ])
        .arg(out_wav)
        .status()
        .context("ffmpeg linear loudness pass 2 failed")?;
    if !status2.success() {
        bail!("ffmpeg linear loudness pass 2 exited with {status2}");
    }
    Ok(())
}

/// Run neural RNNoise (default for Auto/Rnnoise, falling back to adaptive afftdn if offline) + EQ
/// + light leveling + strictly linear (zero-pumping) EBU R128 loudness normalization.
#[allow(clippy::too_many_arguments)]
pub fn clean_audio_two_pass(
    raw_wav: &Path,
    work_dir: &Path,
    out_clean_wav: &Path,
    mode: DenoiseMode,
    target_lufs: f64,
    true_peak: f64,
    sample_rate: u32,
    channels: u16,
) -> Result<(AudioProfile, AudioProfile)> {
    let mut raw_pcm = read_wav(raw_wav)?;
    let centered_wav = work_dir.join("raw_centered.wav");
    let effective_raw: &Path = if let Some(dir) = fix_dead_stereo_channel(&mut raw_pcm) {
        eprintln!("      Dead stereo channel detected -> auto-centered mono mic ({dir})");
        write_wav(&centered_wav, &raw_pcm)?;
        &centered_wav
    } else {
        raw_wav
    };
    let before_profile = measure_audio_profile(&raw_pcm);

    if mode == DenoiseMode::Off {
        std::fs::copy(effective_raw, out_clean_wav)?;
        return Ok((before_profile, before_profile));
    }

    let rnnoise_model = if matches!(mode, DenoiseMode::Auto | DenoiseMode::Rnnoise) {
        let m = ensure_rnnoise_model();
        if m.is_none() {
            eprintln!("    WARN: could not fetch sh.rnnn; falling back to adaptive afftdn");
        }
        m
    } else {
        None
    };

    let denoise_filter = build_denoise_filter(mode, before_profile, rnnoise_model.as_deref());
    let denoised_wav = work_dir.join("denoised_pre_norm.wav");

    let status = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(effective_raw)
        .args([
            "-af",
            &denoise_filter,
            "-acodec",
            "pcm_s16le",
            "-ar",
            &sample_rate.to_string(),
            "-ac",
            &channels.to_string(),
        ])
        .arg(&denoised_wav)
        .status()
        .context("ffmpeg denoise pass failed")?;
    if !status.success() {
        bail!("ffmpeg denoise filter exited with {status}");
    }

    normalize_wav_linear(
        &denoised_wav,
        work_dir,
        out_clean_wav,
        target_lufs,
        true_peak,
        sample_rate,
        channels,
        "pre",
    )?;

    let after_pcm = read_wav(out_clean_wav)?;
    let after_profile = measure_audio_profile(&after_pcm);
    Ok((before_profile, after_profile))
}

/// Apply `atempo` speedup to a cut PCM WAV and finalize with strictly linear loudness normalization
/// + lookahead true-peak limiting so integrated loudness and peak stay exact without noise pumping.
#[allow(clippy::too_many_arguments)]
pub fn finalize_cut_audio(
    cut_wav: &Path,
    work_dir: &Path,
    out_final_wav: &Path,
    speed: f64,
    denoise_mode: DenoiseMode,
    target_lufs: f64,
    true_peak: f64,
    sample_rate: u32,
    channels: u16,
) -> Result<()> {
    let atempo = build_atempo_chain(speed)?;
    let sped_wav = work_dir.join("cut_sped.wav");

    let status = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(cut_wav)
        .args([
            "-af",
            &atempo,
            "-acodec",
            "pcm_s16le",
            "-ar",
            &sample_rate.to_string(),
            "-ac",
            &channels.to_string(),
        ])
        .arg(&sped_wav)
        .status()
        .context("ffmpeg atempo pass on cut WAV failed")?;
    if !status.success() {
        bail!("ffmpeg atempo pass failed with {status}");
    }

    if denoise_mode == DenoiseMode::Off {
        std::fs::rename(&sped_wav, out_final_wav).or_else(|_| {
            std::fs::copy(&sped_wav, out_final_wav)?;
            Ok::<(), std::io::Error>(())
        })?;
        return Ok(());
    }

    normalize_wav_linear(
        &sped_wav,
        work_dir,
        out_final_wav,
        target_lufs,
        true_peak,
        sample_rate,
        channels,
        "post",
    )
}

/// Render frame-locked cut + sped-up video using balanced binary-tree `select` + finalized PCM WAV.
#[allow(clippy::too_many_arguments)]
pub fn render_trimmed_video(
    cfr_video: &Path,
    final_audio_wav: &Path,
    out_mp4: &Path,
    work_dir: &Path,
    keeps: &[(u64, u64)],
    info: &MediaInfo,
    speed: f64,
    encoder: &str,
    bitrate: Option<&str>,
    max_res: u32,
) -> Result<()> {
    let terms: Vec<String> = keeps
        .iter()
        .map(|(fs, fe)| format!("between(n,{fs},{})", fe.saturating_sub(1)))
        .collect();
    let select_expr = build_balanced_select(&terms)?;
    let fps_f = info.fps_f64();
    let fps_str = format!("{}/{}", info.fps_num, info.fps_den);
    let scale_suffix = build_downscale_filter(info.width, info.height, max_res)
        .map(|s| format!(",{s}"))
        .unwrap_or_default();
    let vfilter = format!(
        "select='{select_expr}',setpts=(N/({fps_f:.6}*{speed:.6}))/TB,fps={fps_str}{scale_suffix}"
    );
    let vfilter_path = work_dir.join("vfilter.txt");
    std::fs::write(&vfilter_path, &vfilter)?;

    let eff_bps = if !scale_suffix.is_empty() {
        info.bit_rate.map(|b| b.min(6_500_000))
    } else {
        info.bit_rate
    };

    let status = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "warning", "-stats", "-i"])
        .arg(cfr_video)
        .arg("-i")
        .arg(final_audio_wav)
        .args(["-map", "0:v:0", "-map", "1:a:0", "-filter_script:v"])
        .arg(&vfilter_path)
        .args(video_encoder_args(encoder, bitrate, eff_bps))
        .args(["-pix_fmt", "yuv420p"])
        .args(color_args(info))
        .args([
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            &info.sample_rate.to_string(),
            "-movflags",
            "+faststart",
        ])
        .arg(out_mp4)
        .status()
        .context("ffmpeg trimmed video render failed")?;
    if !status.success() {
        bail!("ffmpeg trimmed video encode failed with {status}");
    }
    Ok(())
}

/// Extract 3 resized PNG keyframes (at 15%, 50%, 80% of duration) for Ollama Cloud Vision layout analysis.
pub fn extract_keyframes_png(video: &Path, duration: f64, work_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for (idx, frac) in [0.15_f64, 0.50, 0.80].iter().enumerate() {
        let ts = (duration * frac).clamp(0.5, (duration - 0.2).max(0.5));
        let out = work_dir.join(format!("vision_kf_{idx}.png"));
        let status = Command::new("ffmpeg")
            .args([
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                &format!("{ts:.3}"),
                "-i",
            ])
            .arg(video)
            .args(["-vf", "scale=-2:640", "-vframes", "1"])
            .arg(&out)
            .status()
            .context("Failed to extract keyframe for Vision")?;
        if status.success() && out.exists() {
            paths.push(out);
        }
    }
    if paths.is_empty() {
        bail!("Could not extract any keyframes from {}", video.display());
    }
    Ok(paths)
}

/// Render a single captioned preview PNG at timestamp `ts_sec` with exact PTS offset.
pub fn render_preview_frame(
    video: &Path,
    ass_path: &Path,
    ts_sec: f64,
    out_png: &Path,
) -> Result<()> {
    let esc_ass = ffmpeg_escape_filter_path(ass_path);
    let vf = format!("setpts=PTS+{ts_sec:.3}/TB,ass='{esc_ass}',setpts=PTS-STARTPTS");
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            &format!("{ts_sec:.3}"),
            "-i",
        ])
        .arg(video)
        .args(["-vf", &vf, "-vframes", "1"])
        .arg(out_png)
        .status()
        .context("Failed to render preview PNG")?;
    if !status.success() {
        bail!("ffmpeg preview PNG failed at {ts_sec:.2}s");
    }
    Ok(())
}

/// Burn an ASS subtitle file into video while stream-copying audio untouched (`-c:a copy`).
pub fn burn_ass(
    input_mp4: &Path,
    ass_path: &Path,
    out_mp4: &Path,
    info: &MediaInfo,
    encoder: &str,
    bitrate: Option<&str>,
) -> Result<()> {
    let esc_ass = ffmpeg_escape_filter_path(ass_path);
    let vf = format!("ass='{esc_ass}'");
    let status = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "warning", "-stats", "-i"])
        .arg(input_mp4)
        .args(["-vf", &vf])
        .args(video_encoder_args(encoder, bitrate, info.bit_rate))
        .args(["-pix_fmt", "yuv420p"])
        .args(color_args(info))
        .args(["-c:a", "copy", "-movflags", "+faststart"])
        .arg(out_mp4)
        .status()
        .context("ffmpeg ASS caption burn failed")?;
    if !status.success() {
        bail!("ffmpeg caption burn failed with {status}");
    }
    Ok(())
}

/// Measure EBU R128 loudness and true peak of a rendered video/audio file.
pub fn measure_ebur128(media_path: &Path) -> Result<LoudnessReport> {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-nostats", "-i"])
        .arg(media_path)
        .args(["-vn", "-af", "ebur128=peak=true", "-f", "null", "-"])
        .output()
        .context("Failed to run ebur128 measurement")?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    parse_ebur128_summary(&stderr)
}

pub fn parse_ebur128_summary(stderr: &str) -> Result<LoudnessReport> {
    let mut integrated = None;
    let mut lra = None;
    let mut peak = None;

    // Parse lines in the final "Summary:" block
    let summary = stderr.rsplit("Summary:").next().unwrap_or(stderr);
    for line in summary.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("I:") {
            integrated = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<f64>().ok());
        } else if let Some(rest) = trimmed.strip_prefix("LRA:") {
            lra = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<f64>().ok());
        } else if let Some(rest) = trimmed.strip_prefix("Peak:") {
            peak = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<f64>().ok());
        }
    }

    Ok(LoudnessReport {
        integrated_lufs: integrated.context("Missing Integrated LUFS in ebur128 output")?,
        lra_lu: lra.unwrap_or(0.0),
        true_peak_dbfs: peak.context("Missing True Peak in ebur128 output")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ebur128_extracts_summary_numbers() {
        let sample = r#"
[Parsed_ebur128_0 @ 0x1] Summary:

  Integrated loudness:
    I:         -15.1 LUFS
    Threshold: -25.4 LUFS

  Loudness range:
    LRA:         4.0 LU
    Threshold: -35.4 LUFS
    LRA low:   -17.2 LUFS
    LRA high:  -13.2 LUFS

  True peak:
    Peak:       -1.5 dBFS
"#;
        let rep = parse_ebur128_summary(sample).unwrap();
        assert!((rep.integrated_lufs - -15.1).abs() < 1e-6);
        assert!((rep.lra_lu - 4.0).abs() < 1e-6);
        assert!((rep.true_peak_dbfs - -1.5).abs() < 1e-6);
    }
}
