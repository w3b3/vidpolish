use crate::adapters::ffmpeg::{
    self, burn_ass, clean_audio_two_pass, extract_keyframes_png, extract_raw_wav,
    finalize_cut_audio, normalize_cfr, probe_media, render_preview_frame, render_trimmed_video,
    resolve_encoder,
};
use crate::adapters::ollama::OllamaCloudClient;
use crate::adapters::whisper::{MlxWhisperTranscriber, TranscribeMode, Transcriber};
use crate::cli::{CaptionPreset, Cli};
use crate::core::captions::{
    CaptionLayout, TranscriptDoc, build_ass, build_srt, extract_words, hex_to_ass_bgr,
    preset_layout,
};
use crate::core::cuts::{CutCandidate, EditPlan, build_filler_candidates, finalize_edit_plan};
use crate::core::pcm::{
    AudioProfile, cut_audio_with_fades, detect_silences_pcm, detect_voiced_islands, read_wav,
    write_wav,
};
use crate::verify::{QaResult, verify_output};
use anyhow::{Context, Result, bail};
use num_rational::Ratio;
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

#[derive(Debug, Serialize)]
pub struct PipelineReport {
    pub input: PathBuf,
    pub source_duration: f64,
    pub vfr_normalized: bool,
    pub audio_before: AudioProfile,
    pub audio_after: AudioProfile,
    pub edit_plan: EditPlan,
    pub layout: Option<CaptionLayout>,
    pub trimmed_output: Option<PathBuf>,
    pub captioned_outputs: Vec<CaptionedArtifact>,
    pub qa_results: Vec<QaResult>,
}

#[derive(Debug, Serialize)]
pub struct CaptionedArtifact {
    pub language: String,
    pub video: Option<PathBuf>,
    pub srt: PathBuf,
}

fn sanitize_stem(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().replace('\u{202f}', " "))
        .unwrap_or_else(|| "video".to_string())
}

fn same_language(a: &str, b: &str) -> bool {
    let na = a.trim().to_ascii_lowercase().replace('_', "-");
    let nb = b.trim().to_ascii_lowercase().replace('_', "-");
    if na == nb {
        return true;
    }
    // If target specifies an explicit regional variant like en-ca and source is just "en",
    // treat base match as same language unless caller explicitly differs (e.g. pt -> en-ca).
    let ba = na.split('-').next().unwrap_or("");
    let bb = nb.split('-').next().unwrap_or("");
    !ba.is_empty() && ba == bb && !nb.contains('-')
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
        None => input
            .parent()
            .context("Input file has no parent directory")?
            .to_path_buf(),
    };
    let stem = sanitize_stem(&input);
    let encoder = resolve_encoder(cli.encoder);

    // Stage directory: persistent --work-dir or auto-cleaned TempDir
    let _temp_guard: Option<TempDir>;
    let work_dir: PathBuf = if let Some(wd) = &cli.work_dir {
        std::fs::create_dir_all(wd)?;
        _temp_guard = None;
        wd.canonicalize()?
    } else {
        let td = TempDir::with_prefix("vidpolish_")?;
        let p = td.path().to_path_buf();
        _temp_guard = Some(td);
        p
    };

    let ollama = if !cli.no_llm {
        Some(OllamaCloudClient::new(
            cli.ollama_url.clone(),
            cli.ollama_api_key.clone(),
            cli.ollama_model.clone(),
            cli.ollama_fallback.clone(),
            cli.vision_model.clone(),
        )?)
    } else {
        None
    };

    // =========================================================================
    // Stage 0: Probe & VFR -> CFR normalization
    // =========================================================================
    eprintln!("[1/7] Probing {}...", input.display());
    let src_info = probe_media(&input)?;
    let (cfr_video, work_info, vfr_normalized) = if src_info.is_vfr() {
        let cfr_path = work_dir.join("src_cfr.mp4");
        if !cfr_path.exists() {
            eprintln!(
                "      VFR detected (r={:.2} fps, avg={:.2} fps) -> normalizing to CFR {} fps...",
                src_info.fps_f64(),
                src_info.avg_fps_f64(),
                cli.fps
            );
            normalize_cfr(
                &input,
                &cfr_path,
                cli.fps,
                &src_info,
                encoder,
                cli.bitrate.as_deref(),
                cli.max_res,
            )?;
        }
        let info = probe_media(&cfr_path)?;
        (cfr_path, info, true)
    } else {
        (input.clone(), src_info.clone(), false)
    };

    // =========================================================================
    // Stage 1: Adaptive Audio Cleanup & 2-Pass Loudnorm
    // =========================================================================
    eprintln!(
        "[2/7] Audio profiling, denoise ({:?}) & 2-pass loudnorm ({:.1} LUFS)...",
        cli.denoise, cli.lufs
    );
    let raw_wav = work_dir.join("raw_audio.wav");
    if !raw_wav.exists() {
        extract_raw_wav(
            &cfr_video,
            &raw_wav,
            work_info.sample_rate,
            work_info.channels,
        )?;
    }
    let clean_wav = work_dir.join("clean_audio.wav");
    let (audio_before, audio_after) = if clean_wav.exists() {
        let b = crate::core::pcm::measure_audio_profile(&read_wav(&raw_wav)?);
        let a = crate::core::pcm::measure_audio_profile(&read_wav(&clean_wav)?);
        (b, a)
    } else {
        clean_audio_two_pass(
            &raw_wav,
            &work_dir,
            &clean_wav,
            cli.denoise,
            cli.lufs,
            cli.true_peak,
            work_info.sample_rate,
            work_info.channels,
        )?
    };
    eprintln!(
        "      Floor: {:.1} -> {:.1} dB | Speech: {:.1} -> {:.1} dB | SNR: {:.1} -> {:.1} dB",
        audio_before.noise_floor_db,
        audio_after.noise_floor_db,
        audio_before.speech_level_db,
        audio_after.speech_level_db,
        audio_before.snr_db,
        audio_after.snr_db
    );

    let clean_pcm = read_wav(&clean_wav)?;

    // =========================================================================
    // Stage 2: Hybrid Silence + Filler/Stutter Detection + Ollama Cloud Judge
    // =========================================================================
    eprintln!("[3/7] Building cut plan (silences + fillers + voiced inter-word islands)...");
    let edit_plan: EditPlan = if let Some(plan_path) = &cli.apply_edit_plan {
        let raw = std::fs::read_to_string(plan_path)
            .with_context(|| format!("Failed to read edit plan {}", plan_path.display()))?;
        serde_json::from_str(&raw)?
    } else {
        let silences = if cli.no_silence_trim {
            Vec::new()
        } else {
            let sil_thresh = (audio_after.noise_floor_db + 8.0).clamp(-42.0, -32.0);
            detect_silences_pcm(&clean_pcm, sil_thresh, cli.min_silence)
        };

        let mut filler_candidates: Vec<CutCandidate> = Vec::new();

        if !cli.no_fillers {
            let probe_json = work_dir.join("probe_verbatim.json");
            let probe_doc = transcriber.transcribe(
                &clean_wav,
                &probe_json,
                Some(&cli.lang),
                TranscribeMode::VerbatimProbe,
            )?;
            let probe_transcript_text = probe_doc.text.clone();
            let words = extract_words(&probe_doc);
            let word_spans: Vec<(f64, f64)> = words.iter().map(|w| (w.start, w.end)).collect();
            let islands = detect_voiced_islands(&clean_pcm, &word_spans, audio_after);
            filler_candidates = build_filler_candidates(&words, &islands, Some(&clean_pcm));
            eprintln!(
                "      Detected {} silence(s), {} filler/stutter/island candidate(s)",
                silences.len(),
                filler_candidates.len()
            );

            if !filler_candidates.is_empty()
                && let Some(client) = &ollama
            {
                match client.judge_cuts(&probe_transcript_text, &filler_candidates) {
                    Ok(decisions) => {
                        let by_id: HashMap<usize, (&str, &str)> = decisions
                            .iter()
                            .map(|d| (d.id, (d.action.as_str(), d.reason.as_str())))
                            .collect();
                        for c in &mut filler_candidates {
                            if let Some((action, reason)) = by_id.get(&c.id) {
                                c.approved = action.eq_ignore_ascii_case("cut");
                                if !reason.is_empty() {
                                    c.reason = (*reason).to_string();
                                }
                            }
                        }
                        let kept = filler_candidates.iter().filter(|c| !c.approved).count();
                        let cut = filler_candidates.iter().filter(|c| c.approved).count();
                        eprintln!("      Ollama Cloud editorial judge: {cut} CUT, {kept} KEEP");
                    }
                    Err(e) => {
                        eprintln!(
                            "      WARN: Ollama Cloud cut judge failed ({e}); keeping deterministic cut decisions"
                        );
                    }
                }
            }
        }

        finalize_edit_plan(
            &silences,
            filler_candidates,
            work_info.total_frames,
            work_info.fps(),
            work_info.video_duration,
            cli.pad_before,
            cli.pad_after,
            cli.min_gap_frames,
            cli.speed,
            cli.target_seconds,
            cli.max_auto_speed,
        )
    };

    if let Some(save_path) = &cli.edit_plan {
        std::fs::write(save_path, serde_json::to_string_pretty(&edit_plan)?)?;
        eprintln!("      Saved EditPlan -> {}", save_path.display());
    }

    eprintln!(
        "      Plan: {:.2}s -> cut {:.2}s across {} edit(s) -> {:.2}x -> projected {:.2}s",
        edit_plan.source_duration,
        edit_plan.removed_seconds,
        edit_plan.merged_cut_frames.len(),
        edit_plan.speed,
        edit_plan.projected_duration
    );
    for c in &edit_plan.candidates {
        let tag = if c.approved { "CUT " } else { "KEEP" };
        eprintln!(
            "        [{tag}] {:6.2}s -> {:6.2}s ({:?}) {} — {}",
            c.start, c.end, c.kind, c.token, c.reason
        );
    }

    if cli.dry_run {
        if cli.json_report {
            println!("{}", serde_json::to_string_pretty(&edit_plan)?);
        }
        return Ok(());
    }

    // =========================================================================
    // Stage 3: Frame-Locked PCM Cut + Post-Cut Loudnorm + Balanced Select Encode
    // =========================================================================
    eprintln!(
        "[4/7] Cutting audio (15ms cosine fades), finalizing {:.1} LUFS loudnorm & encoding via {encoder}...",
        cli.lufs
    );
    let fps = Ratio::new(edit_plan.fps_num, edit_plan.fps_den.max(1));
    let cut_pcm = cut_audio_with_fades(&clean_pcm, &edit_plan.keep_frames, fps, cli.fade_ms);
    let cut_wav = work_dir.join("cut_audio.wav");
    write_wav(&cut_wav, &cut_pcm)?;

    let final_audio_wav = work_dir.join("final_audio.wav");
    finalize_cut_audio(
        &cut_wav,
        &work_dir,
        &final_audio_wav,
        edit_plan.speed,
        cli.denoise,
        cli.lufs,
        cli.true_peak,
        work_info.sample_rate,
        work_info.channels,
    )?;

    let trimmed_path = if cli.keep_trimmed || cli.no_captions {
        out_dir.join(format!("{stem}_trimmed.mp4"))
    } else {
        work_dir.join(format!("{stem}_trimmed.mp4"))
    };

    render_trimmed_video(
        &cfr_video,
        &final_audio_wav,
        &trimmed_path,
        &work_dir,
        &edit_plan.keep_frames,
        &work_info,
        edit_plan.speed,
        encoder,
        cli.bitrate.as_deref(),
        cli.max_res,
    )?;
    let trimmed_info = probe_media(&trimmed_path)?;

    if cli.no_captions {
        eprintln!("[7/7] Running QA verification gate...");
        let qa = verify_output(&trimmed_path, None, cli.denoise, cli.lufs)?;
        print_qa_summary(std::slice::from_ref(&qa));
        if cli.json_report {
            let report = PipelineReport {
                input,
                source_duration: src_info.video_duration,
                vfr_normalized,
                audio_before,
                audio_after,
                edit_plan,
                layout: None,
                trimmed_output: Some(trimmed_path),
                captioned_outputs: vec![],
                qa_results: vec![qa.clone()],
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        if !qa.passed && !cli.allow_qa_warn {
            bail!("QA gate failed: {}", qa.warnings.join("; "));
        }
        return Ok(());
    }

    // =========================================================================
    // Stage 4: Final Clean ASR + Ollama Cloud Proofread & Optional Translation
    // =========================================================================
    eprintln!("[5/7] Transcribing final cut & running Ollama Cloud proofread/translation...");
    let final_asr_json = work_dir.join("final_asr.json");
    let raw_doc = transcriber.transcribe(
        &trimmed_path,
        &final_asr_json,
        Some(&cli.lang),
        TranscribeMode::CleanCaption,
    )?;

    let source_lang = if !cli.lang.is_empty() && !cli.lang.eq_ignore_ascii_case("auto") {
        cli.lang.clone()
    } else {
        raw_doc.language.clone()
    };

    let base_doc: TranscriptDoc = if !cli.no_proofread
        && let Some(client) = &ollama
    {
        match client.proofread_transcript(&raw_doc) {
            Ok(clean) => {
                eprintln!(
                    "      Ollama Cloud proofread complete ({} -> {} segments)",
                    raw_doc.segments.len(),
                    clean.segments.len()
                );
                clean
            }
            Err(e) => {
                eprintln!("      WARN: Ollama Cloud proofread failed ({e}); using raw ASR");
                raw_doc
            }
        }
    } else {
        raw_doc
    };

    let target_langs: Vec<String> = if cli.langs.is_empty() {
        vec![source_lang.clone()]
    } else {
        cli.langs
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    };

    let mut lang_docs: Vec<(String, TranscriptDoc)> = Vec::new();
    for target in &target_langs {
        if same_language(&source_lang, target) {
            let mut d = base_doc.clone();
            d.language = target.clone();
            lang_docs.push((target.clone(), d));
        } else {
            let client = ollama.as_ref().context(
                "Translation to a different language requires Ollama Cloud (remove --no-llm)",
            )?;
            eprintln!("      Translating captions ({source_lang} -> {target}) via Ollama Cloud...");
            let tr = client.translate_transcript(&base_doc, &source_lang, target, 15)?;
            lang_docs.push((target.clone(), tr));
        }
    }

    // =========================================================================
    // Stage 5: Caption Layout (Ollama Cloud Vision or Preset + CLI Overrides)
    // =========================================================================
    let mut layout = preset_layout(cli.preset, trimmed_info.width, trimmed_info.height);
    if cli.preset == CaptionPreset::Auto
        && !cli.no_vision
        && let Some(client) = &ollama
    {
        eprintln!(
            "[6/7] Analyzing 3 keyframes with Ollama Cloud Vision for safe zone & brand accent..."
        );
        match extract_keyframes_png(&trimmed_path, trimmed_info.video_duration, &work_dir)
            .and_then(|kfs| client.analyze_layout(&kfs, trimmed_info.width, trimmed_info.height))
        {
            Ok(v_layout) => {
                eprintln!(
                    "      Vision picked layout='{}', margin_v={}, font_size={}, accent={} ({})",
                    v_layout.layout_name,
                    v_layout.margin_v,
                    v_layout.font_size,
                    v_layout.highlight_hex,
                    v_layout.reason
                );
                layout = v_layout;
            }
            Err(e) => {
                eprintln!(
                    "      WARN: Ollama Cloud Vision failed ({e}); using fallback preset '{}'",
                    layout.layout_name
                );
            }
        }
    } else {
        eprintln!(
            "[6/7] Using caption layout '{}' (margin_v={}, font_size={}, accent={})",
            layout.layout_name, layout.margin_v, layout.font_size, layout.highlight_hex
        );
    }

    // Explicit CLI overrides always win
    if let Some(mv) = cli.margin_v {
        layout.margin_v = mv;
    }
    if let Some(mh) = cli.margin_h {
        layout.margin_h = mh;
    }
    if let Some(fs) = cli.font_size {
        layout.font_size = fs;
    }
    if let Some(hx) = &cli.highlight_hex {
        layout.highlight_hex = hx.clone();
    }

    let highlight_bgr = hex_to_ass_bgr(&layout.highlight_hex, "00")?;

    // =========================================================================
    // Stage 6: Generate ASS/SRT, Previews & Burn Final Video(s)
    // =========================================================================
    let multi_lang = lang_docs.len() > 1;
    let mut captioned_outputs = Vec::new();
    let mut qa_results = Vec::new();

    for (lang_tag, doc) in &lang_docs {
        let words = extract_words(doc);
        let chunks = crate::core::captions::chunk_words(&words, cli.max_words, cli.max_chars, 0.40);
        let ass_text = build_ass(
            &chunks,
            trimmed_info.width,
            trimmed_info.height,
            &cli.font,
            layout.font_size,
            layout.margin_h,
            layout.margin_v,
            &highlight_bgr,
        );
        let srt_text = build_srt(&chunks);

        let ass_path = work_dir.join(format!("captions_{lang_tag}.ass"));
        std::fs::write(&ass_path, &ass_text)?;

        let srt_path = out_dir.join(format!("{stem}_{lang_tag}.srt"));
        std::fs::write(&srt_path, &srt_text)?;

        if cli.preview_only || cli.preview_dir.is_some() {
            let p_dir = cli
                .preview_dir
                .clone()
                .unwrap_or_else(|| out_dir.join("previews"));
            std::fs::create_dir_all(&p_dir)?;
            for frac in [0.18_f64, 0.50, 0.82] {
                let ts = (trimmed_info.video_duration * frac)
                    .clamp(1.0, (trimmed_info.video_duration - 0.5).max(1.0));
                let png = p_dir.join(format!(
                    "{stem}_{lang_tag}_preview_{}s.png",
                    ts.round() as u64
                ));
                render_preview_frame(&trimmed_path, &ass_path, ts, &png)?;
                eprintln!("      Preview PNG -> {}", png.display());
            }
        }

        if cli.preview_only || cli.srt_only {
            captioned_outputs.push(CaptionedArtifact {
                language: lang_tag.clone(),
                video: None,
                srt: srt_path,
            });
            continue;
        }

        let out_mp4 = if !multi_lang && let Some(explicit) = &cli.output {
            explicit.clone()
        } else if multi_lang {
            out_dir.join(format!("{stem}_{lang_tag}_cc.mp4"))
        } else {
            out_dir.join(format!("{stem}_cc.mp4"))
        };

        eprintln!(
            "      Burning {} captions ({} chunks) -> {}...",
            lang_tag,
            chunks.len(),
            out_mp4.display()
        );
        burn_ass(
            &trimmed_path,
            &ass_path,
            &out_mp4,
            &trimmed_info,
            encoder,
            cli.bitrate.as_deref(),
        )?;

        let qa = verify_output(&out_mp4, Some(&srt_path), cli.denoise, cli.lufs)?;
        qa_results.push(qa);
        captioned_outputs.push(CaptionedArtifact {
            language: lang_tag.clone(),
            video: Some(out_mp4),
            srt: srt_path,
        });
    }

    // =========================================================================
    // Stage 7: QA Gate Summary
    // =========================================================================
    if !qa_results.is_empty() {
        eprintln!("[7/7] QA Verification Gate:");
        print_qa_summary(&qa_results);
    }

    if cli.json_report {
        let report = PipelineReport {
            input,
            source_duration: src_info.video_duration,
            vfr_normalized,
            audio_before,
            audio_after,
            edit_plan,
            layout: Some(layout),
            trimmed_output: cli.keep_trimmed.then_some(trimmed_path),
            captioned_outputs,
            qa_results: qa_results.clone(),
        };
        println!("{}", serde_json::to_string_pretty(&report)?);
    }

    let failed: Vec<&QaResult> = qa_results.iter().filter(|q| !q.passed).collect();
    if !failed.is_empty() && !cli.allow_qa_warn {
        let msgs: Vec<String> = failed
            .iter()
            .flat_map(|q| q.warnings.iter().cloned())
            .collect();
        bail!("QA gate failed: {}", msgs.join("; "));
    }

    let _ = ffmpeg::has_videotoolbox; // keep utility exported cleanly
    Ok(())
}

fn print_qa_summary(results: &[QaResult]) {
    for r in results {
        let badge = if r.passed { "PASS" } else { "WARN" };
        eprintln!(
            "      [{badge}] {} | dur={:.2}s | A/V drift={:.1}ms | CFR={} | {:.1} LUFS (peak {:.1} dBFS) | cues={:?}",
            r.path.display(),
            r.video_duration,
            r.av_drift_ms,
            r.is_cfr,
            r.loudness.integrated_lufs,
            r.loudness.true_peak_dbfs,
            r.srt_cues
        );
        for w in &r.warnings {
            eprintln!("        ! {w}");
        }
    }
}
