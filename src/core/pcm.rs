use crate::core::timeline::Span;
use anyhow::{Context, Result, bail};
use num_rational::Ratio;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct PcmAudio {
    pub sample_rate: u32,
    pub channels: u16,
    /// Interleaved 16-bit signed PCM samples.
    pub samples: Vec<i16>,
}

impl PcmAudio {
    pub fn num_frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }

    pub fn duration_sec(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.num_frames() as f64 / self.sample_rate as f64
        }
    }

    /// Compute RMS level in dBFS over `[start_sec, end_sec)`.
    pub fn window_rms_db(&self, start_sec: f64, end_sec: f64) -> f64 {
        let ch = self.channels as usize;
        if ch == 0 || self.sample_rate == 0 {
            return -96.0;
        }
        let total = self.num_frames();
        let f0 = ((start_sec.max(0.0) * self.sample_rate as f64).floor() as usize).min(total);
        let f1 = ((end_sec.max(0.0) * self.sample_rate as f64).ceil() as usize).min(total);
        if f1 <= f0 {
            return -96.0;
        }
        let slice = &self.samples[f0 * ch..f1 * ch];
        let sum_sq: f64 = slice.iter().map(|&s| (s as f64) * (s as f64)).sum();
        let rms = (sum_sq / slice.len() as f64).sqrt() / 32768.0;
        if rms <= 1e-6 {
            -120.0
        } else {
            20.0 * rms.log10()
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AudioProfile {
    /// 10th-percentile 50 ms frame RMS (dBFS) — represents steady room/mic floor.
    pub noise_floor_db: f64,
    /// Level of active speech (dBFS), see `speech_level`.
    pub speech_level_db: f64,
    /// Estimated speech-to-noise ratio in dB.
    pub snr_db: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct VoicedIsland {
    pub start: f64,
    pub end: f64,
    pub peak_rms_db: f64,
    pub gap_index: usize,
}

/// Read a standard 16-bit PCM WAV file (handles arbitrary metadata chunks like LIST/JUNK/bext).
pub fn read_wav(path: &Path) -> Result<PcmAudio> {
    let mut reader = BufReader::new(
        File::open(path).with_context(|| format!("Failed to open WAV: {}", path.display()))?,
    );
    let mut riff = [0u8; 12];
    reader.read_exact(&mut riff)?;
    if &riff[0..4] != b"RIFF" || &riff[8..12] != b"WAVE" {
        bail!("Not a valid RIFF/WAVE file: {}", path.display());
    }

    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut audio_format = 0u16;
    let mut data_bytes: Option<Vec<u8>> = None;

    let mut hdr = [0u8; 8];
    while reader.read_exact(&mut hdr).is_ok() {
        let chunk_id = &hdr[0..4];
        let chunk_size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if chunk_id == b"fmt " {
            let mut buf = vec![0u8; chunk_size];
            reader.read_exact(&mut buf)?;
            if buf.len() < 16 {
                bail!("Truncated fmt chunk in WAV");
            }
            audio_format = u16::from_le_bytes([buf[0], buf[1]]);
            channels = u16::from_le_bytes([buf[2], buf[3]]);
            sample_rate = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
            bits_per_sample = u16::from_le_bytes([buf[14], buf[15]]);
        } else if chunk_id == b"data" {
            let mut buf = vec![0u8; chunk_size];
            reader.read_exact(&mut buf)?;
            data_bytes = Some(buf);
            break;
        } else {
            let skip = chunk_size + (chunk_size % 2);
            let mut discard = vec![0u8; skip];
            reader.read_exact(&mut discard)?;
            continue;
        }
        if chunk_size % 2 == 1 {
            let mut pad = [0u8; 1];
            let _ = reader.read_exact(&mut pad);
        }
    }

    if audio_format != 1 || bits_per_sample != 16 {
        bail!(
            "Unsupported WAV format (format={audio_format}, bits={bits_per_sample}); expected 16-bit PCM"
        );
    }
    let raw = data_bytes.context("WAV file missing data chunk")?;
    let mut samples = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        samples.push(i16::from_le_bytes([pair[0], pair[1]]));
    }

    Ok(PcmAudio {
        sample_rate,
        channels,
        samples,
    })
}

/// Write a standard 16-bit PCM WAV file.
pub fn write_wav(path: &Path, audio: &PcmAudio) -> Result<()> {
    let mut w = BufWriter::new(
        File::create(path).with_context(|| format!("Failed to create WAV: {}", path.display()))?,
    );
    let data_bytes = (audio.samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = audio.sample_rate * audio.channels as u32 * 2;
    let block_align = audio.channels * 2;

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&audio.channels.to_le_bytes())?;
    w.write_all(&audio.sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&16u16.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;

    let mut raw = Vec::with_capacity(audio.samples.len() * 2);
    for &s in &audio.samples {
        raw.extend_from_slice(&s.to_le_bytes());
    }
    w.write_all(&raw)?;
    w.flush()?;
    Ok(())
}

/// Speech level from per-window levels sorted ascending: the 90th percentile of the windows within
/// 25 dB of the loudest ones. Counting quieter windows too would report the noise floor whenever
/// someone speaks only now and then.
fn speech_level(sorted_db: &[f64]) -> f64 {
    let Some(last) = sorted_db.len().checked_sub(1) else {
        return -120.0;
    };
    let loud = sorted_db[(last as f64 * 0.995).round() as usize];
    let active = &sorted_db[sorted_db.partition_point(|l| *l < loud - 25.0)..];
    active[(active.len() * 9 / 10).min(active.len() - 1)]
}

/// Reduce a recording to one clean voice channel with speech near -20 dBFS, the level speech
/// denoisers are trained on. Returns `None` when nothing in it is loud enough to be speech.
///
/// A mic on one input of a stereo interface leaves the other channel dead or noisy, so clearly
/// quieter channels are dropped rather than averaged in. Input is float because macOS captures
/// can peak above 0 dBFS.
pub fn to_voice_track(interleaved: &[f32], channels: usize, sample_rate: u32) -> Option<PcmAudio> {
    let ch = channels.max(1);
    let window = (sample_rate as usize / 20).max(1);
    let level = |samples: &mut dyn Iterator<Item = f32>| -> f64 {
        let v: Vec<f32> = samples.collect();
        let mut db: Vec<f64> = v
            .chunks(window)
            .map(|w| {
                let power = w.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / w.len() as f64;
                20.0 * power.sqrt().max(1e-6).log10()
            })
            .collect();
        db.sort_by(f64::total_cmp);
        speech_level(&db)
    };
    let levels: Vec<f64> = (0..ch)
        .map(|c| level(&mut interleaved.iter().skip(c).step_by(ch).copied()))
        .collect();
    let best = levels.iter().copied().fold(-120.0, f64::max);
    let used: Vec<usize> = (0..ch).filter(|&c| levels[c] > best - 6.0).collect();
    let mut mono: Vec<f32> = interleaved
        .chunks_exact(ch)
        .map(|f| used.iter().map(|&c| f[c]).sum::<f32>() / used.len() as f32)
        .collect();
    let mut speech = level(&mut mono.iter().copied());
    if speech < best - 6.0 {
        // Channels cancel each other (inverted polarity): keep the loudest alone.
        let c = (0..ch).max_by(|a, b| levels[*a].total_cmp(&levels[*b]))?;
        mono = interleaved.iter().skip(c).step_by(ch).copied().collect();
        speech = levels[c];
    }
    if speech < -65.0 {
        return None;
    }
    let gain = 10f64.powf((-20.0 - speech) / 20.0) as f32;
    Some(PcmAudio {
        sample_rate,
        channels: 1,
        samples: mono
            .iter()
            .map(|x| ((x * gain).clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect(),
    })
}

/// Measure noise floor (10th percentile) and speech level in 50 ms frames.
pub fn measure_audio_profile(audio: &PcmAudio) -> AudioProfile {
    let dur = audio.duration_sec();
    if dur <= 0.0 {
        return AudioProfile {
            noise_floor_db: -60.0,
            speech_level_db: -20.0,
            snr_db: 40.0,
        };
    }
    let step = 0.05;
    let mut levels = Vec::new();
    let mut t = 0.0;
    while t + step <= dur + 1e-6 {
        levels.push(audio.window_rms_db(t, t + step));
        t += step;
    }
    if levels.is_empty() {
        levels.push(audio.window_rms_db(0.0, dur));
    }
    levels.sort_by(|a, b| a.total_cmp(b));
    let p10 = levels[(levels.len() * 10 / 100).min(levels.len() - 1)];
    let p90 = speech_level(&levels);
    AudioProfile {
        noise_floor_db: p10,
        speech_level_db: p90,
        snr_db: (p90 - p10).max(0.0),
    }
}

/// Pure-Rust silence detector operating directly on PCM samples (20 ms resolution).
pub fn detect_silences_pcm(
    audio: &PcmAudio,
    threshold_db: f64,
    min_silence_sec: f64,
) -> Vec<(f64, f64)> {
    let dur = audio.duration_sec();
    if dur <= 0.0 {
        return Vec::new();
    }
    let step = 0.02;
    let mut silences = Vec::new();
    let mut cur_start: Option<f64> = None;
    let mut t = 0.0;

    while t < dur {
        let t_end = (t + step).min(dur);
        let db = audio.window_rms_db(t, t_end);
        if db <= threshold_db {
            if cur_start.is_none() {
                cur_start = Some(t);
            }
        } else if let Some(s) = cur_start.take()
            && t - s >= min_silence_sec
        {
            silences.push((s, t));
        }
        t += step;
    }
    if let Some(s) = cur_start
        && dur - s >= min_silence_sec
    {
        silences.push((s, dur));
    }
    silences
}

/// Detect untranscribed voiced islands inside inter-word gaps (catches Whisper-suppressed "um"/"uh").
///
/// `word_spans` must be sorted `(start, end)` intervals of transcribed words.
pub fn detect_voiced_islands(
    audio: &PcmAudio,
    word_spans: &[(f64, f64)],
    profile: AudioProfile,
) -> Vec<VoicedIsland> {
    let mut islands = Vec::new();
    if word_spans.len() < 2 {
        return islands;
    }
    // An acoustic island must sit near real speech energy (rejects quiet keyboard/mouse clicks
    // at -22..-31 dB while still catching loud -8..-18 dB "um"/"uh" hesitations).
    let active_thresh_db = (profile.speech_level_db - 10.0)
        .max(profile.noise_floor_db + 14.0)
        .min(profile.speech_level_db - 4.0);
    let step = 0.02;
    let guard_margin = 0.06; // stay clear of adjacent word tails/onsets

    for idx in 0..(word_spans.len() - 1) {
        let gap_start = word_spans[idx].1 + guard_margin;
        let gap_end = word_spans[idx + 1].0 - guard_margin;
        if gap_end - gap_start < 0.16 {
            continue;
        }

        let mut island_start: Option<f64> = None;
        let mut peak_db = -120.0f64;
        let mut t = gap_start;

        let mut maybe_push = |s: f64, e: f64, pk: f64| {
            let len = e - s;
            if (0.14..=1.60).contains(&len) {
                let mean_db = audio.window_rms_db(s, e);
                if mean_db >= active_thresh_db - 2.0 {
                    islands.push(VoicedIsland {
                        start: s,
                        end: e,
                        peak_rms_db: pk,
                        gap_index: idx,
                    });
                }
            }
        };

        while t < gap_end {
            let t_next = (t + step).min(gap_end);
            let db = audio.window_rms_db(t, t_next);
            if db >= active_thresh_db {
                if island_start.is_none() {
                    island_start = Some(t);
                    peak_db = db;
                } else {
                    peak_db = peak_db.max(db);
                }
            } else if let Some(s) = island_start.take() {
                maybe_push(s, t, peak_db);
                peak_db = -120.0;
            }
            t += step;
        }
        if let Some(s) = island_start {
            maybe_push(s, gap_end, peak_db);
        }
    }

    islands
}

/// Snap a cut interval `[start, end]` outward/inward within `±search_sec` to the lowest-RMS
/// 20 ms valley so cuts land cleanly between phonemes without clipping consonants.
pub fn snap_cut_to_valleys(audio: &PcmAudio, start: f64, end: f64, search_sec: f64) -> (f64, f64) {
    let dur = audio.duration_sec();
    let best_valley = |center: f64, lo: f64, hi: f64| -> f64 {
        let win = 0.02;
        let step = 0.01;
        let mut best_t = center.clamp(lo, hi);
        let mut best_db = audio.window_rms_db(best_t - win / 2.0, best_t + win / 2.0);
        let mut t = lo;
        while t <= hi + 1e-9 {
            let db = audio.window_rms_db(t - win / 2.0, t + win / 2.0);
            if db < best_db {
                best_db = db;
                best_t = t;
            }
            t += step;
        }
        best_t
    };

    let mid = (start + end) / 2.0;
    let s_lo = (start - search_sec).max(0.0);
    let s_hi = (start + search_sec).min(mid);
    let e_lo = (end - search_sec).max(mid);
    let e_hi = (end + search_sec).min(dur);

    let snapped_s = best_valley(start, s_lo, s_hi);
    let snapped_e = best_valley(end, e_lo, e_hi);
    if snapped_e > snapped_s + 0.04 {
        (snapped_s, snapped_e)
    } else {
        (start, end)
    }
}

/// Exact rational mapping from video frame index to PCM audio frame index.
pub fn frame_to_sample_index(frame: u64, sample_rate: u32, fps: Ratio<i64>) -> usize {
    let numer = Ratio::from_integer(frame as i64 * sample_rate as i64);
    let exact = numer / fps;
    exact.round().to_integer().max(0) as usize
}

/// Slice PCM audio according to frame-locked `spans` with half-cosine micro-fades at cut seams.
/// Fast-forwarded spans become silence of the matching length.
pub fn cut_audio_with_fades(
    audio: &PcmAudio,
    spans: &[Span],
    fps: Ratio<i64>,
    fade_ms: f64,
) -> PcmAudio {
    let sr = audio.sample_rate;
    let ch = audio.channels as usize;
    let total_audio_frames = audio.num_frames();
    let fade_samples = ((fade_ms / 1000.0) * sr as f64).round().max(0.0) as usize;

    let fade_in: Vec<f64> = (0..fade_samples)
        .map(|i| 0.5 * (1.0 - (PI * i as f64 / fade_samples as f64).cos()))
        .collect();
    let fade_out: Vec<f64> = (0..fade_samples)
        .map(|i| 0.5 * (1.0 + (PI * i as f64 / fade_samples as f64).cos()))
        .collect();

    let mut out_samples: Vec<i16> = Vec::with_capacity(audio.samples.len());

    let mut played = 0.0f64;
    let samples_per_frame = sr as f64 * *fps.denom() as f64 / *fps.numer() as f64;

    for (idx, span) in spans.iter().enumerate() {
        played += span.played_frames();
        if span.rate > 1 {
            // Round the running total, not each span, so A/V drift cannot accumulate.
            let target = (played * samples_per_frame).round() as usize * ch;
            out_samples.resize(target.max(out_samples.len()), 0);
            continue;
        }
        let (fs, fe) = (span.start, span.end);
        let s0 = frame_to_sample_index(fs, sr, fps);
        let s1 = frame_to_sample_index(fe, sr, fps);
        if s1 <= s0 {
            continue;
        }
        let n_frames = s1 - s0;
        let avail_s1 = s1.min(total_audio_frames);

        let mut seg = if s0 < avail_s1 {
            audio.samples[s0 * ch..avail_s1 * ch].to_vec()
        } else {
            Vec::new()
        };
        if avail_s1 < s1 {
            let pad_frames = s1 - avail_s1.max(s0);
            seg.resize(seg.len() + pad_frames * ch, 0);
        }

        let n_fade = fade_samples.min(n_frames / 2);
        if idx > 0 && n_fade > 0 {
            for (i, &pre) in fade_in.iter().enumerate().take(n_fade) {
                let g = if n_fade == fade_samples {
                    pre
                } else {
                    0.5 * (1.0 - (PI * i as f64 / n_fade as f64).cos())
                };
                for c in 0..ch {
                    let pos = i * ch + c;
                    seg[pos] = (seg[pos] as f64 * g).round() as i16;
                }
            }
        }
        if idx + 1 < spans.len() && n_fade > 0 {
            let start_i = n_frames - n_fade;
            for (i, &pre) in fade_out.iter().enumerate().take(n_fade) {
                let g = if n_fade == fade_samples {
                    pre
                } else {
                    0.5 * (1.0 + (PI * i as f64 / n_fade as f64).cos())
                };
                for c in 0..ch {
                    let pos = (start_i + i) * ch + c;
                    seg[pos] = (seg[pos] as f64 * g).round() as i16;
                }
            }
        }

        out_samples.extend_from_slice(&seg);
    }

    PcmAudio {
        sample_rate: sr,
        channels: audio.channels,
        samples: out_samples,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    fn make_tone_audio(sr: u32, segs: &[(f64, f64)]) -> PcmAudio {
        // Each tuple: (duration_sec, amplitude 0.0..1.0)
        let mut samples = Vec::new();
        let mut phase = 0.0f64;
        for &(dur, amp) in segs {
            let n = (dur * sr as f64).round() as usize;
            for _ in 0..n {
                let v = ((phase * 2.0 * PI * 300.0).sin() * amp * 32767.0).round() as i16;
                samples.push(v);
                samples.push(v);
                phase += 1.0 / sr as f64;
            }
        }
        PcmAudio {
            sample_rate: sr,
            channels: 2,
            samples,
        }
    }

    #[test]
    fn wav_roundtrip_preserves_exact_samples() {
        let orig = make_tone_audio(48_000, &[(0.1, 0.25), (0.05, 0.0)]);
        let tmp = NamedTempFile::new().unwrap();
        write_wav(tmp.path(), &orig).unwrap();
        let read = read_wav(tmp.path()).unwrap();
        assert_eq!(read.sample_rate, 48_000);
        assert_eq!(read.channels, 2);
        assert_eq!(read.samples, orig.samples);
    }

    #[test]
    fn frame_to_sample_index_exact_for_30fps_and_2997fps() {
        assert_eq!(frame_to_sample_index(1, 48_000, Ratio::new(30, 1)), 1600);
        assert_eq!(frame_to_sample_index(30, 48_000, Ratio::new(30, 1)), 48_000);
        assert_eq!(
            frame_to_sample_index(1000, 48_000, Ratio::new(30_000, 1001)),
            1_601_600
        );
    }

    #[test]
    fn profile_and_voiced_island_detector_catch_gap_hesitation() {
        // 0.0-1.0 speech (0.2), 1.0-1.4 quiet (0.002), 1.4-1.85 "um" (0.12), 1.85-2.3 quiet (0.002), 2.3-3.3 speech (0.2)
        let audio = make_tone_audio(
            16_000,
            &[
                (1.0, 0.20),
                (0.40, 0.002),
                (0.45, 0.12),
                (0.45, 0.002),
                (1.0, 0.20),
            ],
        );
        let profile = measure_audio_profile(&audio);
        assert!(
            profile.noise_floor_db < -45.0,
            "floor={}",
            profile.noise_floor_db
        );
        assert!(
            profile.speech_level_db > -20.0,
            "speech={}",
            profile.speech_level_db
        );

        let word_spans = vec![(0.0, 1.0), (2.3, 3.3)];
        let islands = detect_voiced_islands(&audio, &word_spans, profile);
        assert_eq!(
            islands.len(),
            1,
            "expected 1 voiced island, got {islands:?}"
        );
        assert!((islands[0].start - 1.40).abs() < 0.06);
        assert!((islands[0].end - 1.85).abs() < 0.06);
    }

    #[test]
    fn cut_audio_with_fades_eliminates_boundary_clicks() {
        // Constant DC-like loud signal split across two segments; seam must fade smoothly to 0.
        let sr = 48_000;
        let samples = vec![20_000i16; sr as usize * 2 * 2]; // 2 seconds stereo
        let audio = PcmAudio {
            sample_rate: sr,
            channels: 2,
            samples,
        };
        let keeps = [(0, 15), (30, 45)].map(|(start, end)| Span {
            start,
            end,
            rate: 1,
        }); // 0.5s + 0.5s at 30fps
        let cut = cut_audio_with_fades(&audio, &keeps, Ratio::new(30, 1), 15.0);
        assert_eq!(cut.num_frames(), 48_000);
        // Right at the seam (frame 24000), last sample of seg 0 and first sample of seg 1 must be near 0
        let seam_before = cut.samples[(24_000 - 1) * 2].abs();
        let seam_after = cut.samples[24_000 * 2].abs();
        assert!(seam_before < 500, "seam_before={seam_before}");
        assert!(seam_after < 500, "seam_after={seam_after}");
    }

    #[test]
    fn voiced_island_detector_ignores_quiet_typing_clicks() {
        // Speech at 0.20 (~-17dB), quiet keyboard click at 0.03 (~-33dB), floor at 0.002 (~-57dB)
        let audio = make_tone_audio(
            16_000,
            &[
                (1.0, 0.20),
                (0.40, 0.002),
                (0.25, 0.03),
                (0.40, 0.002),
                (1.0, 0.20),
            ],
        );
        let profile = measure_audio_profile(&audio);
        let islands = detect_voiced_islands(&audio, &[(0.0, 1.0), (2.05, 3.05)], profile);
        assert!(
            islands.is_empty(),
            "quiet typing click should be ignored, got {islands:?}"
        );
    }

    #[test]
    fn voice_track_drops_dead_channel_survives_inverted_polarity_and_rejects_silence() {
        let tone =
            |amp: f32| -> Vec<f32> { (0..48_000).map(|i| (i as f32 * 0.04).sin() * amp).collect() };
        let pair = |l: &[f32], r: &[f32]| -> Vec<f32> {
            l.iter().zip(r).flat_map(|(a, b)| [*a, *b]).collect()
        };
        let quiet = tone(0.01);
        let inverted: Vec<f32> = quiet.iter().map(|x| -x).collect();
        for (l, r) in [
            (&quiet, &tone(0.0)),
            (&tone(0.0), &quiet),
            (&quiet, &quiet),
            (&quiet, &inverted),
        ] {
            let v = to_voice_track(&pair(l, r), 2, 48_000).expect("has voice");
            assert_eq!((v.channels, v.num_frames()), (1, 48_000));
            let db = v.window_rms_db(0.0, 1.0);
            assert!((db + 20.0).abs() < 0.5, "level {db}");
        }
        assert!(to_voice_track(&pair(&tone(0.0), &tone(0.0)), 2, 48_000).is_none());
        assert!(to_voice_track(&tone(0.0003), 1, 48_000).is_none());
        // Someone who speaks 5% of the time over room noise is still levelled as speech.
        let sparse: Vec<f32> = [tone(0.002).repeat(10), tone(0.1)[..24_000].to_vec()].concat();
        let v = to_voice_track(&sparse, 1, 48_000).unwrap();
        let db = v.window_rms_db(10.05, 10.45);
        assert!((db + 20.0).abs() < 0.5, "sparse speech at {db}");
        // Float captures above full scale are turned down, not clipped.
        let hot = to_voice_track(&tone(1.6), 1, 48_000).unwrap();
        assert!(hot.samples.iter().all(|s| s.abs() < 6000));
    }

    #[test]
    fn fast_forward_becomes_silence_of_matching_length() {
        let audio = make_tone_audio(48_000, &[(4.0, 0.5)]);
        let span = |start, end, rate| Span { start, end, rate };
        let cut = cut_audio_with_fades(
            &audio,
            &[span(0, 30, 1), span(30, 90, 7), span(90, 120, 1)],
            Ratio::new(30, 1),
            15.0,
        );
        let expected = (30.0 + 60.0 / 7.0 + 30.0) / 30.0;
        assert!((cut.duration_sec() - expected).abs() < 1e-4);
        assert!(cut.window_rms_db(1.02, 1.25) < -90.0);
        assert!(cut.window_rms_db(1.35, 2.2) > -15.0);
    }

    #[test]
    fn snap_cut_to_valleys_prefers_quiet_gap() {
        // loud 0.0-1.0, quiet 1.0-1.06, loud filler 1.06-1.44, quiet 1.44-1.50, loud 1.50-2.5
        let audio = make_tone_audio(
            16_000,
            &[
                (1.00, 0.25),
                (0.06, 0.001),
                (0.38, 0.15),
                (0.06, 0.001),
                (1.00, 0.25),
            ],
        );
        let (s, e) = snap_cut_to_valleys(&audio, 1.08, 1.42, 0.08);
        assert!((s - 1.03).abs() < 0.04, "snapped start={s}");
        assert!((e - 1.47).abs() < 0.04, "snapped end={e}");
    }
}
