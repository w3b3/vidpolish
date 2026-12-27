use crate::cli::DenoiseMode;
use crate::core::pcm::AudioProfile;
use anyhow::{Result, bail};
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

/// Build adaptive pre-normalization audio cleanup chain tuned to the measured mic profile.
///
/// For `Auto` / `Rnnoise` (when `rnnoise_model` is available): applies fixed pre-gain for quiet
/// mics so RNNoise operates in its sweet spot (`~-20 dBFS` speech), runs `arnndn` at 48 kHz
/// (suppressing hiss, breathing, and keyboard clicks without pumping), and gently levels voice.
/// Falls back to adaptive `afftdn` + soft gate if RNNoise weights are unavailable or `Afftdn` is chosen.
pub fn build_denoise_filter(
    mode: DenoiseMode,
    profile: AudioProfile,
    rnnoise_model: Option<&Path>,
) -> String {
    if mode == DenoiseMode::Off {
        return "anull".to_string();
    }

    let use_rnnoise =
        matches!(mode, DenoiseMode::Auto | DenoiseMode::Rnnoise) && rnnoise_model.is_some();
    if use_rnnoise && let Some(m) = rnnoise_model {
        let esc = ffmpeg_escape_filter_path(m);
        // Lift very quiet mics into RNNoise's trained speech range (~-20 dBFS) using fixed gain
        let pre_gain = (-20.0 - profile.speech_level_db).clamp(0.0, 18.0);
        let post_speech = profile.speech_level_db + pre_gain;
        let comp_thresh = (post_speech - 6.0).clamp(-30.0, -14.0);
        let pre_gain_part = if pre_gain >= 1.0 {
            format!("volume={pre_gain:.1}dB,")
        } else {
            String::new()
        };
        return format!(
            "highpass=f=85:poles=2,lowpass=f=11500:poles=2,aresample=48000,\
             {pre_gain_part}arnndn=m='{esc}',\
             acompressor=threshold={comp_thresh:.1}dB:ratio=2.2:attack=12:release=160:makeup=2dB"
        );
    }

    // Adaptive FFT denoise fallback (offline or explicit --denoise afftdn)
    let comp_thresh = (profile.speech_level_db - 8.0).clamp(-36.0, -14.0);
    let gate_db = (profile.noise_floor_db + 4.0).clamp(-56.0, -32.0);
    let gate_linear = 10.0_f64.powf(gate_db / 20.0);
    let nf = (profile.noise_floor_db + 3.0).clamp(-70.0, -25.0);
    let nr = if profile.snr_db < 18.0 { 16 } else { 13 };
    format!(
        "highpass=f=85:poles=2,lowpass=f=11500:poles=2,afftdn=nr={nr}:nf={nf:.1}:tn=1,\
         acompressor=threshold={comp_thresh:.1}dB:ratio=2.2:attack=12:release=160:makeup=2dB,\
         agate=threshold={gate_linear:.5}:range=0.25:attack=10:release=220:knee=4"
    )
}

/// Build a strictly linear (constant-gain) loudness + dual-stage 4x oversampled true-peak limiter.
///
/// Unlike FFmpeg's `loudnorm` (which silently falls back to aggressive dynamic AGC when
/// linear gain would clip transients, pumping quiet pauses by +35 dB), this:
/// 1. Forces 32-bit float (`aformat=sample_fmts=fltp`) before `volume` so fixed-point `s16`
///    inputs never hard-clip prior to limiting.
/// 2. Applies 4x oversampled `alimiter` (`aresample=192000 -> alimiter -> aresample=48000`)
///    followed by a second 48 kHz `alimiter` to catch any downsampling sinc ringing.
/// 3. Keeps `0.5 dB` AAC encoding headroom so final rendered AAC true peak stays below `true_peak_db`.
pub fn build_linear_loudness_filter(
    measured_lufs: f64,
    target_lufs: f64,
    true_peak_db: f64,
) -> String {
    let gain_db = (target_lufs - measured_lufs).clamp(-24.0, 32.0);
    let tp_lin = 10.0_f64
        .powf((true_peak_db - 0.5) / 20.0)
        .clamp(0.0625, 0.99);
    format!(
        "aformat=sample_fmts=fltp,volume={gain_db:.2}dB,\
         aresample=192000,alimiter=limit={tp_lin:.5}:attack=5:release=50:level=false,\
         aresample=48000,alimiter=limit={tp_lin:.5}:attack=5:release=50:level=false"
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
    fn denoise_filter_prefers_rnnoise_with_quiet_mic_pregain_and_falls_back_to_afftdn() {
        let quiet_prof = AudioProfile {
            noise_floor_db: -63.0,
            speech_level_db: -34.0,
            snr_db: 29.0,
        };
        let flt_nn = build_denoise_filter(
            DenoiseMode::Auto,
            quiet_prof,
            Some(Path::new("/tmp/sh.rnnn")),
        );
        assert!(flt_nn.contains("volume=14.0dB,arnndn=m='/tmp/sh.rnnn'"));
        assert!(!flt_nn.contains("agate="));

        let flt_fft = build_denoise_filter(DenoiseMode::Auto, quiet_prof, None);
        assert!(flt_fft.contains("afftdn=nr=13:nf=-60.0:tn=1"));
        assert!(flt_fft.contains("agate="));
    }

    #[test]
    fn linear_loudness_filter_uses_fixed_volume_and_oversampled_limiter() {
        let flt = build_linear_loudness_filter(-40.99, -15.0, -1.5);
        assert!(flt.starts_with(
            "aformat=sample_fmts=fltp,volume=25.99dB,aresample=192000,alimiter=limit=0.79433:"
        ));
        assert!(flt.contains("aresample=48000,alimiter=limit=0.79433:"));
        assert!(!flt.contains("loudnorm"));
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
