use crate::adapters::ffmpeg::{LoudnessReport, measure_ebur128, probe_media};
use crate::core::layout::Layout;
use anyhow::Result;
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct QaResult {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub duration: f64,
    pub av_drift_ms: Option<f64>,
    pub loudness: Option<LoudnessReport>,
    pub warnings: Vec<String>,
}

pub struct Expected<'a> {
    pub layout: &'a Layout,
    pub duration: f64,
    pub has_audio: bool,
    /// `None` when loudness was deliberately left alone.
    pub lufs: Option<f64>,
}

pub fn verify_output(path: &Path, want: &Expected) -> Result<QaResult> {
    let info = probe_media(path)?;
    let mut warnings = Vec::new();
    let mut check = |ok: bool, msg: String| {
        if !ok {
            warnings.push(msg);
        }
    };

    check(
        (info.width, info.height) == (want.layout.canvas_w, want.layout.canvas_h),
        format!("unexpected size {}x{}", info.width, info.height),
    );
    check(!info.is_vfr(), "variable frame rate".into());
    check(
        (info.video_duration - want.duration).abs() < 0.1,
        format!(
            "video lasts {:.2}s, expected {:.2}s",
            info.video_duration, want.duration
        ),
    );
    check(
        info.audio_duration.is_some() == want.has_audio,
        "audio track missing or unexpected".into(),
    );
    let av_drift_ms = info
        .audio_duration
        .map(|a| (info.video_duration - a).abs() * 1000.0);
    if let Some(d) = av_drift_ms {
        check(d < 50.0, format!("audio and video differ by {d:.0} ms"));
    }

    let loudness = info
        .audio_duration
        .map(|_| measure_ebur128(path))
        .transpose()?;
    if let (Some(l), Some(lufs)) = (loudness, want.lufs) {
        check(
            (l.integrated_lufs - lufs).abs() <= 1.0,
            format!("loudness {:.1} LUFS, target {lufs:.1}", l.integrated_lufs),
        );
        check(
            l.true_peak_dbfs <= -0.8,
            format!("true peak {:.1} dBFS is above -0.8", l.true_peak_dbfs),
        );
    }

    Ok(QaResult {
        path: path.to_path_buf(),
        width: info.width,
        height: info.height,
        duration: info.video_duration,
        av_drift_ms,
        loudness,
        warnings,
    })
}
