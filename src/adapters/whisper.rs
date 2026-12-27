use crate::adapters::ffmpeg::run_ffmpeg;
use crate::core::captions::{TranscriptDoc, TranscriptSegment};
use crate::core::cuts::WordToken;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscribeMode {
    /// Primed with hesitations so fillers show up in the transcript
    VerbatimProbe,
    /// Plain transcript for captions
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

    /// `(start, end)` seconds in which someone is speaking.
    fn speech_ranges(&self, media_path: &Path, work_dir: &Path) -> Result<Vec<(f64, f64)>>;

    /// Text of each clip, where a clip is `(start, end)` ranges of `media_path` joined together.
    fn transcribe_clips(
        &self,
        media_path: &Path,
        out_json: &Path,
        lang: &str,
        clips: &[Vec<(f64, f64)>],
    ) -> Result<Vec<String>>;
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

    fn run_script(&self, media_path: &Path, lang: &str, out_json: &Path, mode: &str) -> Result<()> {
        let status = Command::new("uv")
            .args(["run", "-q", "--no-project"])
            .args(["--with", "mlx-whisper", "python3", "-c"])
            .arg(include_str!("transcribe.py"))
            .arg(media_path)
            .arg(lang)
            .arg(&self.model)
            .arg(out_json)
            .arg(mode)
            .status()
            .context("Failed to launch `uv run --with mlx-whisper`")?;

        if !status.success() {
            bail!("mlx-whisper exited with {status}");
        }
        Ok(())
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

        let mode_arg = match mode {
            TranscribeMode::VerbatimProbe => "verbatim",
            TranscribeMode::CleanCaption => "clean",
        };

        self.run_script(media_path, lang_arg, out_json, mode_arg)?;
        let raw = std::fs::read_to_string(out_json)
            .with_context(|| format!("mlx-whisper did not write {}", out_json.display()))?;
        parse_whisper_json(&raw)
    }

    fn speech_ranges(&self, media_path: &Path, work_dir: &Path) -> Result<Vec<(f64, f64)>> {
        let wav = work_dir.join("vad_16k.wav");
        run_ffmpeg("resample", |c| {
            c.arg("-i").arg(media_path);
            c.args(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
                .arg(&wav);
        })?;
        let json = work_dir.join("speech_ranges.json");
        let status = Command::new("uv")
            .args(["run", "-q", "--no-project", "--with", "pysilero-vad==3.4.1"])
            .args(["python3", "-c", include_str!("speech_ranges.py")])
            .args([&wav, &json])
            .status()
            .context("Failed to launch uv")?;
        if !status.success() {
            bail!("voice detection exited with {status}");
        }
        Ok(serde_json::from_str(&std::fs::read_to_string(json)?)?)
    }

    fn transcribe_clips(
        &self,
        media_path: &Path,
        out_json: &Path,
        lang: &str,
        clips: &[Vec<(f64, f64)>],
    ) -> Result<Vec<String>> {
        self.run_script(media_path, lang, out_json, &serde_json::to_string(clips)?)?;
        let texts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(out_json)?)?;
        if texts.len() != clips.len() {
            bail!(
                "expected {} clip transcripts, got {}",
                clips.len(),
                texts.len()
            );
        }
        Ok(texts)
    }
}
