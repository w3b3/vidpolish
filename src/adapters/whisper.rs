use crate::core::captions::{TranscriptDoc, TranscriptSegment};
use crate::core::cuts::WordToken;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscribeMode {
    /// Filler-primed, verbatim pass (`suppress_tokens=[]`, `condition_on_previous_text=False`)
    VerbatimProbe,
    /// Clean caption pass (`condition_on_previous_text=True`)
    CleanCaption,
}

pub trait Transcriber {
    fn transcribe(
        &self,
        media_path: &Path,
        out_json: &Path,
        lang: Option<&str>,
        mode: TranscribeMode,
    ) -> Result<TranscriptDoc>;
}

#[derive(Debug, Clone)]
pub struct MlxWhisperTranscriber {
    pub model: String,
}

impl MlxWhisperTranscriber {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawWhisperWord {
    word: Option<String>,
    start: Option<f64>,
    end: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct RawWhisperSegment {
    start: f64,
    end: f64,
    text: Option<String>,
    #[serde(default)]
    words: Vec<RawWhisperWord>,
}

#[derive(Debug, Deserialize)]
struct RawWhisperOutput {
    language: Option<String>,
    text: Option<String>,
    #[serde(default)]
    segments: Vec<RawWhisperSegment>,
}

pub fn parse_whisper_json(raw_json: &str) -> Result<TranscriptDoc> {
    let parsed: RawWhisperOutput = serde_json::from_str(raw_json)?;
    let mut segments = Vec::with_capacity(parsed.segments.len());

    for (idx, seg) in parsed.segments.into_iter().enumerate() {
        let text = seg.text.unwrap_or_default().trim().to_string();
        if text.is_empty() {
            continue;
        }
        let words = seg
            .words
            .into_iter()
            .filter_map(|w| {
                let t = w.word?.trim().to_string();
                if t.is_empty() {
                    return None;
                }
                let s = w.start.unwrap_or(seg.start);
                let e = w.end.unwrap_or((s + 0.08).max(seg.end)).max(s + 0.01);
                Some(WordToken {
                    text: t,
                    start: s,
                    end: e,
                })
            })
            .collect();
        segments.push(TranscriptSegment {
            id: idx,
            start: seg.start,
            end: seg.end,
            text,
            words,
        });
    }

    Ok(TranscriptDoc {
        language: parsed.language.unwrap_or_else(|| "en".to_string()),
        text: parsed.text.unwrap_or_default().trim().to_string(),
        segments,
    })
}

impl Transcriber for MlxWhisperTranscriber {
    fn transcribe(
        &self,
        media_path: &Path,
        out_json: &Path,
        lang: Option<&str>,
        mode: TranscribeMode,
    ) -> Result<TranscriptDoc> {
        if out_json.exists() {
            let cached = std::fs::read_to_string(out_json)?;
            return parse_whisper_json(&cached);
        }

        let lang_arg = match lang {
            Some(l) if !l.is_empty() && !l.eq_ignore_ascii_case("auto") => l,
            _ => "",
        };

        let py_script = match mode {
            TranscribeMode::VerbatimProbe => {
                "import json, sys, mlx_whisper; \
                 res = mlx_whisper.transcribe(\
                   sys.argv[1], path_or_hf_repo=sys.argv[3], \
                   language=sys.argv[2] or None, \
                   word_timestamps=True, condition_on_previous_text=False, \
                   suppress_tokens=[], temperature=0.0, \
                   initial_prompt='Um, uh, uhm, erm, ah, eh, hmm, like, you know, so, yeah... what what, with with...'\
                 ); \
                 open(sys.argv[4], 'w', encoding='utf-8').write(json.dumps(res, ensure_ascii=False, indent=2))"
            }
            TranscribeMode::CleanCaption => {
                "import json, sys, mlx_whisper; \
                 res = mlx_whisper.transcribe(\
                   sys.argv[1], path_or_hf_repo=sys.argv[3], \
                   language=sys.argv[2] or None, \
                   word_timestamps=True, condition_on_previous_text=True\
                 ); \
                 open(sys.argv[4], 'w', encoding='utf-8').write(json.dumps(res, ensure_ascii=False, indent=2))"
            }
        };

        let status = Command::new("uv")
            .args(["run", "--with", "mlx-whisper", "python3", "-c", py_script])
            .arg(media_path)
            .arg(lang_arg)
            .arg(&self.model)
            .arg(out_json)
            .status()
            .context("Failed to launch `uv run --with mlx-whisper`")?;

        if !status.success() {
            bail!("mlx-whisper exited with {status}");
        }

        let raw = std::fs::read_to_string(out_json)
            .with_context(|| format!("mlx-whisper did not write {}", out_json.display()))?;
        parse_whisper_json(&raw)
    }
}
