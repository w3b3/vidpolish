use crate::adapters::ffmpeg::{LoudnessReport, MediaInfo, measure_ebur128, probe_media};
use crate::cli::DenoiseMode;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaResult {
    pub path: PathBuf,
    pub video_duration: f64,
    pub audio_duration: f64,
    pub av_drift_ms: f64,
    pub is_cfr: bool,
    pub loudness: LoudnessReport,
    pub srt_cues: Option<usize>,
    pub warnings: Vec<String>,
    pub passed: bool,
}

pub fn verify_output(
    video_path: &Path,
    srt_path: Option<&Path>,
    denoise_mode: DenoiseMode,
    target_lufs: f64,
) -> Result<QaResult> {
    let info: MediaInfo = probe_media(video_path)?;
    let loudness = measure_ebur128(video_path)?;
    let av_drift_ms = (info.video_duration - info.audio_duration).abs() * 1000.0;
    let is_cfr = !info.is_vfr();

    let mut warnings = Vec::new();
    if av_drift_ms >= 50.0 {
        warnings.push(format!(
            "A/V sync drift {:.1} ms exceeds 50 ms budget",
            av_drift_ms
        ));
    }
    if !is_cfr {
        warnings.push(format!(
            "Output video is VFR (r={:.2} fps, avg={:.2} fps)",
            info.fps_f64(),
            info.avg_fps_f64()
        ));
    }
    if denoise_mode != DenoiseMode::Off {
        if (loudness.integrated_lufs - target_lufs).abs() > 1.8 {
            warnings.push(format!(
                "Integrated loudness {:.1} LUFS deviates > 1.8 LU from target {:.1} LUFS",
                loudness.integrated_lufs, target_lufs
            ));
        }
        if loudness.true_peak_dbfs > -0.8 {
            warnings.push(format!(
                "True peak {:.1} dBFS exceeds -0.8 dBFS ceiling",
                loudness.true_peak_dbfs
            ));
        }
    }

    let srt_cues = if let Some(sp) = srt_path {
        let content = std::fs::read_to_string(sp).unwrap_or_default();
        let count = content.lines().filter(|l| l.contains("-->")).count();
        if count == 0 {
            warnings.push(format!("SRT file {} contains 0 cues", sp.display()));
        }
        Some(count)
    } else {
        None
    };

    let passed = warnings.is_empty();
    Ok(QaResult {
        path: video_path.to_path_buf(),
        video_duration: info.video_duration,
        audio_duration: info.audio_duration,
        av_drift_ms,
        is_cfr,
        loudness,
        srt_cues,
        warnings,
        passed,
    })
}
