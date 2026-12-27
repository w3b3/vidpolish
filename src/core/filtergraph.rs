use crate::core::pcm::AudioProfile;
use anyhow::{Result, bail};
use std::path::Path;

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

/// Voice cleanup applied before loudness normalization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Denoiser<'a> {
    /// Input was already cleaned by DeepFilterNet3; only shape and level the voice.
    AlreadyClean,
    Rnnoise(&'a Path),
    Afftdn,
}

/// Expects speech near -20 dBFS (see `pcm::to_voice_track`).
pub fn build_voice_filter(denoiser: Denoiser, profile: AudioProfile) -> String {
    let leveler = |offset: f64| {
        let threshold = (profile.speech_level_db - offset).clamp(-36.0, -14.0);
        format!("acompressor=threshold={threshold:.1}dB:ratio=2.2:attack=12:release=160:makeup=2dB")
    };
    match denoiser {
        Denoiser::AlreadyClean => format!("highpass=f=75:poles=2,{}", leveler(6.0)),
        Denoiser::Rnnoise(model) => format!(
            "highpass=f=85:poles=2,arnndn=m='{}',{}",
            ffmpeg_escape_filter_path(model),
            leveler(6.0)
        ),
        Denoiser::Afftdn => {
            let gate = 10.0_f64.powf((profile.noise_floor_db + 4.0).clamp(-56.0, -32.0) / 20.0);
            let nf = (profile.noise_floor_db + 3.0).clamp(-70.0, -25.0);
            let nr = if profile.snr_db < 18.0 { 16 } else { 13 };
            format!(
                "highpass=f=85:poles=2,afftdn=nr={nr}:nf={nf:.1}:tn=1,{},\
                 agate=threshold={gate:.5}:range=0.25:attack=10:release=220:knee=4",
                leveler(8.0)
            )
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn linear_loudness_filter_uses_fixed_volume_and_oversampled_limiter() {
        let flt = build_linear_loudness_filter(-40.99, -15.0, -1.5);
        assert!(flt.starts_with(
            "aformat=sample_fmts=fltp,volume=25.99dB,aresample=192000,alimiter=limit=0.79433:"
        ));
        assert!(flt.contains("aresample=48000,alimiter=limit=0.79433:"));
        assert!(!flt.contains("loudnorm"));
    }
}
