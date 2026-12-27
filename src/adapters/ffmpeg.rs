use crate::core::filtergraph::{build_atempo_chain, build_linear_loudness_filter};
use anyhow::{Context, Result, bail};
use num_rational::Ratio;
use serde::{Deserialize, Serialize};
use std::path::Path;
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
    /// `None` when the recording has no audio stream.
    pub audio_duration: Option<f64>,
    pub color_trc: Option<String>,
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

    pub fn is_hdr_pq(&self) -> bool {
        self.color_trc.as_deref() == Some("smpte2084")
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
    let a = streams.iter().find(|s| s["codec_type"] == "audio");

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
    let audio_duration = a.map(|a| {
        a["duration"]
            .as_str()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(fmt_dur)
    });

    let fps_f = *fps.numer() as f64 / *fps.denom() as f64;
    let total_frames = v["nb_frames"]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| (video_duration * fps_f).round().max(1.0) as u64);

    let clean_opt = |k: &str| -> Option<String> {
        v[k].as_str()
            .filter(|s| !s.is_empty() && *s != "unknown")
            .map(ToString::to_string)
    };

    let mut width = v["width"].as_u64().context("video has no width")? as u32;
    let mut height = v["height"].as_u64().context("video has no height")? as u32;
    // ffmpeg rotates phone footage while decoding, so report the displayed size.
    let quarter_turn = v["side_data_list"].as_array().is_some_and(|l| {
        l.iter()
            .filter_map(|d| d["rotation"].as_f64())
            .any(|r| (r.abs() % 180.0 - 90.0).abs() < 1.0)
    });
    if quarter_turn {
        std::mem::swap(&mut width, &mut height);
    }

    Ok(MediaInfo {
        width,
        height,
        fps_num: *fps.numer(),
        fps_den: *fps.denom(),
        avg_fps_num: *avg_fps.numer(),
        avg_fps_den: *avg_fps.denom(),
        total_frames,
        video_duration,
        audio_duration,
        color_trc: clean_opt("color_transfer"),
    })
}

/// Run ffmpeg, surfacing its stderr on failure.
pub fn run_ffmpeg(what: &str, build: impl FnOnce(&mut Command)) -> Result<()> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-nostdin", "-hide_banner", "-loglevel", "error"]);
    build(&mut cmd);
    let out = cmd
        .output()
        .context("Failed to launch ffmpeg (is it installed?)")?;
    if !out.status.success() {
        bail!(
            "ffmpeg {what} failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

pub fn filter_wav(what: &str, input: &Path, filter: &str, output: &Path) -> Result<()> {
    run_ffmpeg(what, |c| {
        c.arg("-i")
            .arg(input)
            .args(["-af", filter, "-c:a", "pcm_s16le", "-ar", "48000"])
            .arg(output);
    })
}

/// Normalize to `target_lufs` / `true_peak` with fixed gain and a true-peak limiter, with a second
/// pass if limiting pulled the level down. Never uses `loudnorm`'s dynamic mode, so pauses do not
/// pump up.
pub fn normalize_loudness(
    src: &Path,
    out: &Path,
    work_dir: &Path,
    target_lufs: f64,
    true_peak: f64,
) -> Result<()> {
    let gain = |m: &LoudnessReport| {
        build_linear_loudness_filter(m.integrated_lufs, target_lufs, true_peak)
    };
    filter_wav("loudness", src, &gain(&measure_ebur128(src)?), out)?;
    let m = measure_ebur128(out)?;
    if (m.integrated_lufs - target_lufs).abs() > 0.4 || m.true_peak_dbfs > true_peak + 0.15 {
        let first = work_dir.join("loudness_pass1.wav");
        std::fs::rename(out, &first)?;
        filter_wav("loudness pass 2", &first, &gain(&m), out)?;
    }
    Ok(())
}

/// Pitch-preserving speedup.
pub fn change_tempo(src: &Path, out: &Path, speed: f64) -> Result<()> {
    filter_wav("tempo", src, &build_atempo_chain(speed)?, out)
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
