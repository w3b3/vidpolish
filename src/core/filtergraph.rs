use crate::cli::DenoiseMode;
use crate::core::pcm::AudioProfile;
use anyhow::{Result, bail};
use serde::Deserialize;
use std::path::Path;

/// Build a balanced binary tree `select` expression so ffmpeg's `av_expr_parse`
/// stays logarithmic in nesting depth even with 300+ keep segments.
pub fn build_balanced_select(terms: &[String]) -> Result<String> {
    if terms.is_empty() {
        bail!("Keep segments cannot be empty.");
    }
    if terms.len() == 1 {
        return Ok(terms[0].clone());
    }
    let mid = terms.len() / 2;
    let left = build_balanced_select(&terms[..mid])?;
    let right = build_balanced_select(&terms[mid..])?;
    Ok(format!("({left}+{right})"))
}

/// Build an ffmpeg `atempo` chain staying strictly within `[0.5, 2.0]` per filter.
pub fn build_atempo_chain(speed: f64) -> Result<String> {
    if !speed.is_finite() || speed <= 0.0 {
        bail!("Speed must be positive, got {speed}");
    }
    let mut filters = Vec::new();
    let mut rem = speed;
    while rem > 2.0 {
        filters.push("atempo=2.000000".to_string());
        rem /= 2.0;
    }
    while rem < 0.5 {
        filters.push("atempo=0.500000".to_string());
        rem /= 0.5;
    }
    filters.push(format!("atempo={rem:.6}"));
    Ok(filters.join(","))
}

/// Build adaptive pre-loudnorm audio cleanup chain tuned to the measured noise floor.
pub fn build_denoise_filter(
    mode: DenoiseMode,
    profile: AudioProfile,
    rnnoise_model: Option<&Path>,
) -> String {
    let comp_thresh = (profile.speech_level_db - 8.0).clamp(-36.0, -14.0);
    // Gate sits slightly above measured room floor, reducing pauses by at most -12 dB (range=0.25)
    // so breath transitions stay natural without harsh pumping.
    let gate_db = (profile.noise_floor_db + 4.0).clamp(-56.0, -32.0);
    let gate_linear = 10.0_f64.powf(gate_db / 20.0);

    let denoise_stage = match mode {
        DenoiseMode::Rnnoise => {
            if let Some(m) = rnnoise_model {
                let esc = ffmpeg_escape_filter_path(m);
                format!("arnndn=m='{esc}'")
            } else {
                let nf = profile.noise_floor_db.clamp(-70.0, -25.0);
                format!("afftdn=nr=14:nf={nf:.1}:tn=1")
            }
        }
        DenoiseMode::Auto | DenoiseMode::Afftdn => {
            // Moderate NR (12-18 dB) avoids metallic/watery speech artifacts while lifting SNR cleanly.
            let nf = (profile.noise_floor_db + 3.0).clamp(-70.0, -25.0);
            let nr = if profile.snr_db < 18.0 { 16 } else { 13 };
            format!("afftdn=nr={nr}:nf={nf:.1}:tn=1")
        }
        DenoiseMode::Off => return "anull".to_string(),
    };

    format!(
        "highpass=f=85:poles=2,lowpass=f=11500:poles=2,{denoise_stage},\
         acompressor=threshold={comp_thresh:.1}dB:ratio=2.2:attack=12:release=160:makeup=2dB,\
         agate=threshold={gate_linear:.5}:range=0.25:attack=10:release=220:knee=4"
    )
}

#[derive(Debug, Clone, Deserialize)]
pub struct LoudnormStats {
    pub input_i: String,
    pub input_tp: String,
    pub input_lra: String,
    pub input_thresh: String,
    pub target_offset: String,
}

/// Build pass-2 linear EBU R128 `loudnorm` filter string from pass-1 JSON measurements.
pub fn build_loudnorm_pass2(target_lufs: f64, true_peak: f64, stats: &LoudnormStats) -> String {
    format!(
        "loudnorm=I={target_lufs:.1}:TP={true_peak:.1}:LRA=9:\
         measured_I={}:measured_TP={}:measured_LRA={}:measured_thresh={}:offset={}:linear=true",
        stats.input_i, stats.input_tp, stats.input_lra, stats.input_thresh, stats.target_offset
    )
}

pub fn ffmpeg_escape_filter_path(p: &Path) -> String {
    p.to_string_lossy()
        .replace('\\', "\\\\")
        .replace(':', "\\:")
        .replace('\'', "\\'")
}

/// Compute an aspect-preserved, downscale-only FFmpeg `scale` filter capping the **short edge**
/// at `max_short_side` (standard 1080p semantics: `4096x2304 -> 1920x1080`, `2160x3840 -> 1080x1920`,
/// while keeping `990x1906` portrait and `1080x1350` 4:5 completely untouched).
/// Returns `None` if `max_short_side == 0` or the video's short edge is already `<= max_short_side`.
pub fn build_downscale_filter(width: u32, height: u32, max_short_side: u32) -> Option<String> {
    if max_short_side == 0 {
        return None;
    }
    let short_side = width.min(height);
    if short_side <= max_short_side {
        return None;
    }
    let even_cap = (max_short_side / 2) * 2;
    if height <= width {
        Some(format!("scale=-2:{even_cap}"))
    } else {
        Some(format!("scale={even_cap}:-2"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_select_keeps_depth_logarithmic() {
        let terms: Vec<String> = (0..16)
            .map(|i| format!("between(n,{},{})", i * 10, i * 10 + 5))
            .collect();
        let expr = build_balanced_select(&terms).unwrap();
        for t in &terms {
            assert!(expr.contains(t));
        }
        let mut depth = 0usize;
        let mut max_depth = 0usize;
        for ch in expr.chars() {
            match ch {
                '(' => {
                    depth += 1;
                    max_depth = max_depth.max(depth);
                }
                ')' => depth -= 1,
                _ => {}
            }
        }
        assert!(max_depth <= 5, "max_depth={max_depth}");
    }

    #[test]
    fn atempo_chain_normal_and_extreme() {
        assert_eq!(build_atempo_chain(1.2).unwrap(), "atempo=1.200000");
        assert_eq!(
            build_atempo_chain(2.5).unwrap(),
            "atempo=2.000000,atempo=1.250000"
        );
        assert_eq!(
            build_atempo_chain(0.25).unwrap(),
            "atempo=0.500000,atempo=0.500000"
        );
        assert!(build_atempo_chain(0.0).is_err());
    }

    #[test]
    fn denoise_filter_adapts_to_profile() {
        let prof = AudioProfile {
            noise_floor_db: -55.0,
            speech_level_db: -30.0,
            snr_db: 25.0,
        };
        let flt = build_denoise_filter(DenoiseMode::Auto, prof, None);
        assert!(flt.contains("highpass=f=85"));
        assert!(flt.contains("afftdn=nr=13:nf=-52.0:tn=1"));
        assert!(flt.contains("acompressor="));
        assert!(flt.contains("agate="));
    }

    #[test]
    fn downscale_filter_caps_short_edge_for_landscape_and_portrait() {
        assert_eq!(
            build_downscale_filter(4096, 2304, 1080).as_deref(),
            Some("scale=-2:1080")
        );
        assert_eq!(
            build_downscale_filter(2160, 3840, 1080).as_deref(),
            Some("scale=1080:-2")
        );
        assert_eq!(build_downscale_filter(990, 1906, 1080), None);
        assert_eq!(build_downscale_filter(1080, 1350, 1080), None);
        assert_eq!(build_downscale_filter(4096, 2304, 0), None);
    }
}
