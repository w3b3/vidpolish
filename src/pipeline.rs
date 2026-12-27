use crate::adapters::ffmpeg::{MediaInfo, change_tempo, normalize_loudness, probe_media};
use crate::adapters::ollama::OllamaCloudClient;
use crate::adapters::render::{RenderJob, Target, analyze_activity, render};
use crate::adapters::voice::{clean_voice, extract_voice};
use crate::adapters::whisper::{MlxWhisperTranscriber, TranscribeMode, Transcriber};
use crate::cli::{BurnCaptions, Cli, DenoiseMode};
use crate::core::activity::ActivityTrack;
use crate::core::camera::Camera;
use crate::core::captions::{
    TranscriptDoc, build_ass, build_srt, chunk_for_srt, chunk_words, extract_words, filter_words,
    hex_to_ass_bgr,
};
use crate::core::cuts::{
    CutCandidate, CutKind, EditPlan, Pacing, build_filler_candidates, is_filler_sound, lost_words,
    silence_candidates,
};
use crate::core::layout::{Format, layout_for};
use crate::core::pcm::{
    PcmAudio, cut_audio_with_fades, detect_silences_pcm, detect_voiced_islands,
    measure_audio_profile, write_wav,
};
use crate::verify::{Expected, QaResult, verify_output};
use anyhow::{Context, Result, bail};
use num_rational::Ratio;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

const FADE_MS: f64 = 15.0;
const MIN_GAP_FRAMES: u64 = 4;

#[derive(Debug, Serialize)]
pub struct Report {
    pub input: PathBuf,
    pub edit_plan: EditPlan,
    pub videos: Vec<QaResult>,
    pub subtitles: Vec<PathBuf>,
}

fn sanitize_stem(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().replace('\u{202f}', " "))
        .unwrap_or_else(|| "video".to_string())
}

/// `true` when captions in `target` need no translation from `source`. An explicit region
/// ("en-CA" from "en") still counts as a different language so its spelling is applied.
fn same_language(source: &str, target: &str) -> bool {
    let norm = |s: &str| s.trim().to_ascii_lowercase().replace('_', "-");
    let (s, t) = (norm(source), norm(target));
    s == t || (!t.contains('-') && s.split('-').next() == Some(t.as_str()))
}

pub fn run(cli: Cli) -> Result<()> {
    let transcriber = MlxWhisperTranscriber::new(cli.whisper_model.clone());
    run_with_transcriber(cli, &transcriber)
}

pub fn run_with_transcriber(cli: Cli, transcriber: &dyn Transcriber) -> Result<()> {
    let input = cli
        .input
        .canonicalize()
        .with_context(|| format!("Input file not found: {}", cli.input.display()))?;
    let out_dir = match &cli.out_dir {
        Some(d) => {
            std::fs::create_dir_all(d)?;
            d.canonicalize()?
        }
        None => input.parent().context("Input has no folder")?.to_path_buf(),
    };
    let stem = sanitize_stem(&input);
    let highlight = hex_to_ass_bgr(&cli.highlight_hex, "00")?;

    let temp;
    let work_dir: PathBuf = match &cli.work_dir {
        Some(d) => {
            std::fs::create_dir_all(d)?;
            d.canonicalize()?
        }
        None => {
            temp = TempDir::with_prefix("vidpolish_")?;
            temp.path().to_path_buf()
        }
    };
    let llm = if cli.no_llm {
        None
    } else {
        Some(OllamaCloudClient::new(
            cli.ollama_url.clone(),
            cli.ollama_api_key.clone(),
            cli.ollama_model.clone(),
            cli.ollama_fallback.clone(),
        )?)
    };
    let stage = Stage {
        cli: &cli,
        work_dir: &work_dir,
        llm: llm.as_ref(),
        transcriber,
    };

    eprintln!("[1/5] Reading {}", input.display());
    let info = probe_media(&input)?;
    // Decoding picture and sound are independent, so overlap them.
    let (track, voice) = std::thread::scope(|s| {
        let track = s.spawn(|| analyze_activity(&input, &info));
        let voice = match info.audio_duration {
            Some(_) => extract_voice(&input),
            None => Ok(None),
        };
        (track.join().expect("analysis thread panicked"), voice)
    });
    let (track, voice) = (track?, voice?);

    let mut speech = Vec::new();
    if let Some(v) = &voice {
        let wav = work_dir.join("voice_raw.wav");
        write_wav(&wav, v)?;
        speech = stage.speech_ranges(&wav, v.duration_sec());
    }
    let has_speech = speech.iter().map(|(a, b)| b - a).sum::<f64>() >= 1.0;
    // Boosting pure noise to speech level helps nobody, so it is dropped unless asked to stay.
    let voice = voice.filter(|_| has_speech || cli.denoise == DenoiseMode::Off);

    let voice = match voice {
        Some(v) => {
            let before = measure_audio_profile(&v);
            let (clean, denoiser) =
                clean_voice(&v, &work_dir, cli.denoise, cli.lufs, cli.true_peak)?;
            let after = measure_audio_profile(&clean);
            eprintln!(
                "[2/5] Voice cleaned with {denoiser}: background {:.0} -> {:.0} dB, speech {:.0} -> {:.0} dB",
                before.noise_floor_db,
                after.noise_floor_db,
                before.speech_level_db,
                after.speech_level_db
            );
            Some(clean)
        }
        None => {
            eprintln!(
                "[2/5] Nobody speaks in this recording: trimming still-screen time instead, no audio"
            );
            None
        }
    };

    let mut plan = match &cli.apply_edit_plan {
        Some(p) => {
            let raw = std::fs::read_to_string(p)
                .with_context(|| format!("Failed to read edit plan {}", p.display()))?;
            let mut plan: EditPlan = serde_json::from_str(&raw)?;
            plan.rebuild();
            plan
        }
        None => stage.plan_cuts(
            voice.as_ref().filter(|_| has_speech),
            &speech,
            &track,
            &info,
        )?,
    };
    if let Some(p) = &cli.edit_plan {
        std::fs::write(p, serde_json::to_string_pretty(&plan)?)?;
        eprintln!("      Saved cut plan to {}", p.display());
    }
    print_plan(&plan);
    if cli.dry_run {
        if cli.json_report {
            println!("{}", serde_json::to_string_pretty(&plan)?);
        }
        return Ok(());
    }
    if let Some(limit) = cli.preview {
        truncate_plan(&mut plan, limit);
    }

    let timeline = plan.timeline();
    let audio = match &voice {
        Some(v) => Some(stage.final_audio(v, &plan)?),
        None => None,
    };

    let mut captions: Vec<(String, TranscriptDoc)> = Vec::new();
    if let Some(a) = &audio
        && has_speech
        && !cli.no_captions
    {
        eprintln!("[4/5] Transcribing the final cut");
        captions = stage.captions(a)?;
    }
    let mut subtitles = Vec::new();
    for (lang, doc) in &captions {
        let srt = out_dir.join(format!("{stem}_{lang}.srt"));
        std::fs::write(&srt, build_srt(&chunk_for_srt(&extract_words(doc))))?;
        subtitles.push(srt);
    }

    let mut targets = Vec::new();
    for format in &cli.formats {
        let mut layout = layout_for(*format, info.width, info.height);
        layout.caption_size = cli.font_size.unwrap_or(layout.caption_size);
        layout.caption_margin_v = cli.margin_v.unwrap_or(layout.caption_margin_v);
        let view = (layout.view.w, layout.view.h);
        let camera = if layout.follow && !cli.no_follow {
            Camera::follow(&track, &timeline, (info.width, info.height), view)
        } else {
            Camera::overview(info.width, info.height, view.0, view.1)
        };
        let burn = match cli.burn {
            BurnCaptions::All => true,
            BurnCaptions::Vertical => *format != Format::Youtube,
            BurnCaptions::None => false,
        };
        // One video per language when captions are part of the picture.
        let variants: Vec<Option<&(String, TranscriptDoc)>> = if burn && !captions.is_empty() {
            captions.iter().map(Some).collect()
        } else {
            vec![None]
        };
        for v in &variants {
            let name = match v {
                Some((lang, _)) if variants.len() > 1 => {
                    format!("{stem}_{}_{lang}.mp4", format.name())
                }
                _ => format!("{stem}_{}.mp4", format.name()),
            };
            let subtitles = match v {
                Some((lang, doc)) => {
                    let words = extract_words(doc);
                    let ass = build_ass(
                        &chunk_words(&words, 5, 34, 0.40),
                        layout.canvas_w,
                        layout.canvas_h,
                        &cli.font,
                        layout.caption_size,
                        layout.caption_margin_h,
                        layout.caption_margin_v,
                        &highlight,
                    );
                    let path = work_dir.join(format!("{}_{lang}.ass", format.name()));
                    std::fs::write(&path, ass)?;
                    Some(path)
                }
                None => None,
            };
            let output = out_dir.join(name);
            if output == input {
                bail!("{} would overwrite the recording", output.display());
            }
            targets.push(Target {
                layout: layout.clone(),
                camera: camera.clone(),
                subtitles,
                output,
            });
        }
    }

    eprintln!("[5/5] Rendering {} video(s)", targets.len());
    let job = RenderJob {
        input: &input,
        info: &info,
        timeline: &timeline,
        audio: audio.as_deref(),
        work_dir: &work_dir,
        fps: cli.fps,
        crf: cli.crf,
    };
    render(&job, &targets)?;

    let mut videos = Vec::new();
    for t in &targets {
        let qa = verify_output(
            &t.output,
            &Expected {
                layout: &t.layout,
                duration: timeline.duration(),
                has_audio: audio.is_some(),
                lufs: (cli.denoise != DenoiseMode::Off).then_some(cli.lufs),
            },
        )?;
        print_qa(&qa);
        videos.push(qa);
    }
    for s in &subtitles {
        eprintln!("      subtitles {}", s.display());
    }

    let problems: Vec<String> = videos
        .iter()
        .flat_map(|q| {
            q.warnings
                .iter()
                .map(|w| format!("{}: {w}", q.path.display()))
        })
        .collect();
    if cli.json_report {
        let report = Report {
            input,
            edit_plan: plan,
            videos,
            subtitles,
        };
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    if !problems.is_empty() && !cli.allow_qa_warn {
        bail!("Quality checks failed: {}", problems.join("; "));
    }
    Ok(())
}

struct Stage<'a> {
    cli: &'a Cli,
    work_dir: &'a Path,
    llm: Option<&'a OllamaCloudClient>,
    transcriber: &'a dyn Transcriber,
}

impl Stage<'_> {
    /// Transcripts are cached by content, so a changed cut never reuses an old one.
    fn transcribe(&self, wav: &Path, mode: TranscribeMode) -> Result<TranscriptDoc> {
        let mut key = Sha256::new();
        key.update(std::fs::read(wav)?);
        key.update(format!(
            "{mode:?}|{}|{}",
            self.cli.lang, self.cli.whisper_model
        ));
        let id: String = key.finalize()[..8]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let json = self.work_dir.join(format!("transcript_{id}.json"));
        self.transcriber
            .transcribe(wav, &json, Some(&self.cli.lang), mode)
    }

    fn speech_ranges(&self, wav: &Path, duration: f64) -> Vec<(f64, f64)> {
        self.transcriber
            .speech_ranges(wav, self.work_dir)
            .unwrap_or_else(|e| {
                eprintln!("      WARN: voice detection failed ({e:#}); assuming speech throughout");
                vec![(0.0, duration)]
            })
    }

    fn plan_cuts(
        &self,
        voice: Option<&PcmAudio>,
        speech: &[(f64, f64)],
        track: &ActivityTrack,
        info: &MediaInfo,
    ) -> Result<EditPlan> {
        eprintln!("[3/5] Planning cuts");
        let cli = self.cli;
        let mut candidates = Vec::new();
        match voice {
            Some(v) => {
                let profile = measure_audio_profile(v);
                if !cli.no_silence_trim {
                    let threshold = (profile.noise_floor_db + 8.0).clamp(-42.0, -32.0);
                    candidates = silence_candidates(
                        &detect_silences_pcm(v, threshold, cli.min_silence),
                        info.video_duration,
                        cli.pad_before,
                        cli.pad_after,
                        // A face in fast motion looks wrong, so those pauses are cut instead.
                        |a, b| match track.includes_camera() {
                            true => 0.0,
                            false => track.changed_share(a, b),
                        },
                    );
                }
                if !cli.no_fillers {
                    let wav = self.work_dir.join("voice_for_probe.wav");
                    write_wav(&wav, v)?;
                    let doc = self.transcribe(&wav, TranscribeMode::VerbatimProbe)?;
                    let doc = filter_words(&doc, speech, |_| true);
                    let words = extract_words(&doc);
                    let spans: Vec<(f64, f64)> = words.iter().map(|w| (w.start, w.end)).collect();
                    let islands = detect_voiced_islands(v, &spans, profile);
                    let mut fillers =
                        build_filler_candidates(&words, &islands, Some(v), &doc.language);
                    self.listen_again(&wav, &doc.language, &mut fillers);
                    self.review(&doc.text, &mut fillers);
                    candidates.extend(fillers);
                }
            }
            None if !cli.no_silence_trim => {
                candidates = silence_candidates(
                    &track.idle_ranges(1.5),
                    info.video_duration,
                    0.5,
                    0.3,
                    |_, _| 0.0,
                );
            }
            None => {}
        }
        Ok(EditPlan::new(
            candidates,
            cli.fps,
            info.video_duration,
            Pacing {
                speed: cli.speed,
                target_seconds: cli.target_seconds,
                max_auto_speed: cli.max_auto_speed,
                min_gap_frames: MIN_GAP_FRAMES,
            },
        ))
    }

    /// A sound the transcript does not explain is either a hesitation or a missed word. Transcribe
    /// the moment with and without it and approve the cut only when no word disappears.
    fn listen_again(&self, wav: &Path, lang: &str, fillers: &mut [CutCandidate]) {
        const CONTEXT: f64 = 1.5;
        let mut sounds: Vec<&mut CutCandidate> = fillers
            .iter_mut()
            .filter(|c| c.kind == CutKind::VoicedIsland)
            .collect();
        if sounds.is_empty() {
            return;
        }
        let clips: Vec<Vec<(f64, f64)>> = sounds
            .iter()
            .flat_map(|c| {
                let (a, b) = ((c.start - CONTEXT).max(0.0), c.end + CONTEXT);
                [vec![(a, b)], vec![(a, c.start), (c.end, b)]]
            })
            .collect();
        let json = self.work_dir.join("second_listen.json");
        match self.transcriber.transcribe_clips(wav, &json, lang, &clips) {
            Ok(texts) => {
                for (c, pair) in sounds.iter_mut().zip(texts.chunks_exact(2)) {
                    let lost = lost_words(&pair[0], &pair[1], lang);
                    c.approved = lost.is_empty();
                    c.reason = if lost.is_empty() {
                        "hesitation, no word lost".into()
                    } else {
                        format!("would lose \"{}\"", lost.join(" "))
                    };
                }
            }
            Err(e) => eprintln!("      WARN: second listen failed ({e:#}); keeping unclear sounds"),
        }
    }

    fn review(&self, transcript: &str, fillers: &mut [CutCandidate]) {
        // The model only reads, so it has no say over sounds missing from the transcript.
        let spoken: Vec<CutCandidate> = fillers
            .iter()
            .filter(|c| c.kind != CutKind::VoicedIsland)
            .cloned()
            .collect();
        let Some(llm) = self.llm.filter(|_| !spoken.is_empty()) else {
            return;
        };
        match llm.judge_cuts(transcript, &spoken) {
            Ok(decisions) => {
                for d in decisions {
                    if let Some(c) = fillers
                        .iter_mut()
                        .find(|c| c.id == d.id && c.kind != CutKind::VoicedIsland)
                    {
                        c.approved = d.action.eq_ignore_ascii_case("cut");
                        if !d.reason.is_empty() {
                            c.reason = d.reason;
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("      WARN: cut review failed ({e:#}); cutting only certain fillers")
            }
        }
    }

    fn final_audio(&self, voice: &PcmAudio, plan: &EditPlan) -> Result<PathBuf> {
        let cut = self.work_dir.join("voice_cut.wav");
        let fps = Ratio::from_integer(plan.fps as i64);
        write_wav(
            &cut,
            &cut_audio_with_fades(voice, &plan.spans, fps, FADE_MS),
        )?;
        let sped = self.work_dir.join("voice_sped.wav");
        change_tempo(&cut, &sped, plan.speed)?;
        if self.cli.denoise == DenoiseMode::Off {
            return Ok(sped);
        }
        let out = self.work_dir.join("voice_final.wav");
        normalize_loudness(
            &sped,
            &out,
            self.work_dir,
            self.cli.lufs,
            self.cli.true_peak,
        )?;
        Ok(out)
    }

    fn captions(&self, audio: &Path) -> Result<Vec<(String, TranscriptDoc)>> {
        let cli = self.cli;
        let speech = self.speech_ranges(audio, f64::MAX);
        let doc = self.transcribe(audio, TranscribeMode::CleanCaption)?;
        let mut doc = filter_words(&doc, &speech, |w| !is_filler_sound(w, &doc.language));
        if extract_words(&doc).is_empty() {
            eprintln!("      No words recognised; rendering without captions");
            return Ok(Vec::new());
        }
        let source = if cli.lang.is_empty() || cli.lang.eq_ignore_ascii_case("auto") {
            doc.language.clone()
        } else {
            cli.lang.clone()
        };
        if let Some(llm) = self.llm {
            match llm.proofread_transcript(&doc) {
                Ok(d) => doc = d,
                Err(e) => {
                    eprintln!("      WARN: proofreading failed ({e:#}); using the raw transcript")
                }
            }
        }
        if cli.langs.is_empty() {
            return Ok(vec![(source, doc)]);
        }
        let mut out = Vec::new();
        for target in cli.langs.iter().map(|l| l.trim()).filter(|l| !l.is_empty()) {
            let d = if same_language(&source, target) {
                doc.clone()
            } else {
                let llm = self
                    .llm
                    .context("Translating captions needs a language model (remove --no-llm)")?;
                eprintln!("      Translating captions {source} -> {target}");
                llm.translate_transcript(&doc, &source, target, 15)?
            };
            out.push((target.to_string(), d));
        }
        Ok(out)
    }
}

/// Keep only what plays in the first `seconds` of output.
fn truncate_plan(plan: &mut EditPlan, seconds: f64) {
    let end = plan
        .timeline()
        .source_at(seconds.max(1.0).min(plan.projected_duration - 1e-6));
    let limit = (end * plan.fps as f64).round() as u64;
    plan.spans.retain(|s| s.start < limit);
    if let Some(s) = plan.spans.last_mut() {
        s.end = s.end.min(limit).max(s.start + 1);
    }
    plan.projected_duration = plan.timeline().duration();
}

fn print_plan(plan: &EditPlan) {
    let count = |k: fn(&CutKind) -> bool| {
        plan.candidates
            .iter()
            .filter(|c| c.approved && k(&c.kind))
            .count()
    };
    eprintln!(
        "      {:.1}s -> {:.1}s at {:.2}x: {} silences cut, {} waits fast-forwarded, {} fillers cut",
        plan.source_duration,
        plan.projected_duration,
        plan.speed,
        count(|k| *k == CutKind::Silence),
        count(|k| *k == CutKind::FastForward),
        count(|k| !matches!(k, CutKind::Silence | CutKind::FastForward)),
    );
    for c in &plan.candidates {
        if c.kind == CutKind::Silence {
            continue;
        }
        eprintln!(
            "        [{}] {:7.2}s-{:7.2}s {} ({})",
            if c.approved { "x" } else { " " },
            c.start,
            c.end,
            c.token,
            c.reason
        );
    }
}

fn print_qa(q: &QaResult) {
    let audio = match (&q.loudness, q.av_drift_ms) {
        (Some(l), Some(d)) => format!(
            "{:.1} LUFS, peak {:.1} dBFS, A/V {d:.0} ms",
            l.integrated_lufs, l.true_peak_dbfs
        ),
        _ => "no audio".into(),
    };
    eprintln!(
        "      [{}] {} ({}x{}, {:.1}s, {audio})",
        if q.warnings.is_empty() { "ok" } else { "!!" },
        q.path.display(),
        q.width,
        q.height,
        q.duration
    );
    for w in &q.warnings {
        eprintln!("           {w}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regional_targets_are_translated_but_plain_ones_are_not() {
        assert!(same_language("pt", "pt"));
        assert!(same_language("pt-BR", "pt"));
        assert!(!same_language("en", "en-CA"));
        assert!(!same_language("pt", "en"));
    }

    #[test]
    fn preview_keeps_only_the_start() {
        let pacing = Pacing {
            speed: 1.25,
            target_seconds: 0.0,
            max_auto_speed: 1.25,
            min_gap_frames: 4,
        };
        let mut plan = EditPlan::new(Vec::new(), 30, 100.0, pacing);
        truncate_plan(&mut plan, 10.0);
        assert!((plan.projected_duration - 10.0).abs() < 0.05);
    }
}
