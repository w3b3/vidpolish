use crate::core::captions::{
    TranscriptDoc, TranscriptSegment, project_word_timestamps, realign_words,
};
use crate::core::cuts::CutCandidate;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct OllamaCloudClient {
    pub base_url: String,
    pub api_key: Option<String>,
    pub primary_model: String,
    pub fallback_model: String,
    http: reqwest::blocking::Client,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CutDecision {
    pub id: usize,
    pub action: String, // "cut" | "keep"
    #[serde(default)]
    pub reason: String,
}

impl OllamaCloudClient {
    pub fn new(
        base_url: String,
        api_key: Option<String>,
        primary_model: String,
        fallback_model: String,
    ) -> Result<Self> {
        let http = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            primary_model,
            fallback_model,
            http,
        })
    }

    /// Normalize model name: when talking directly to `https://ollama.com`, strip `:cloud` suffix;
    /// when talking to local Ollama proxy (`127.0.0.1:11434`), keep `:cloud` as given.
    fn effective_model_name(&self, model: &str) -> String {
        if self.base_url.contains("ollama.com") {
            model.strip_suffix(":cloud").unwrap_or(model).to_string()
        } else {
            model.to_string()
        }
    }

    fn think_value_for(model: &str) -> Value {
        let lower = model.to_ascii_lowercase();
        if lower.contains("deepseek") {
            json!(false)
        } else {
            json!("low")
        }
    }

    fn post_chat(&self, model: &str, system: &str, user: &str) -> Result<String> {
        let eff_model = self.effective_model_name(model);
        let body = json!({
            "model": eff_model,
            "stream": false,
            "format": "json",
            "think": Self::think_value_for(&eff_model),
            "options": { "temperature": 0.15 },
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ]
        });

        let url = format!("{}/api/chat", self.base_url);
        let mut req = self.http.post(&url).json(&body);
        if let Some(key) = &self.api_key
            && !key.is_empty()
        {
            req = req.bearer_auth(key);
        }

        let resp = req
            .send()
            .with_context(|| format!("Ollama Cloud request failed ({url}, model={eff_model})"))?;
        let status = resp.status();
        let text = resp.text()?;
        if !status.is_success() {
            bail!("Ollama Cloud HTTP {status} for {eff_model}: {text}");
        }
        let val: Value = serde_json::from_str(&text)
            .with_context(|| format!("Invalid Ollama response JSON: {text}"))?;
        let content = val["message"]["content"]
            .as_str()
            .context("Ollama response missing message.content")?;
        Ok(content.to_string())
    }

    /// Execute a JSON chat call with automatic cloud-only fallback (primary -> fallback).
    pub fn chat_json(&self, system: &str, user: &str) -> Result<Value> {
        let first = &self.primary_model;
        match self.post_chat(first, system, user) {
            Ok(raw) => extract_json_value(&raw),
            Err(first_err) => {
                if self.fallback_model.is_empty() || self.fallback_model == *first {
                    return Err(first_err);
                }
                eprintln!(
                    "    Ollama primary ({first}) failed ({first_err}); retrying via cloud fallback ({})...",
                    self.fallback_model
                );
                let raw = self.post_chat(&self.fallback_model, system, user)?;
                extract_json_value(&raw)
            }
        }
    }

    /// Stage 2b: Ask Ollama Cloud Editorial Judge which filler/stutter/voiced-island candidates to CUT vs KEEP.
    pub fn judge_cuts(
        &self,
        full_transcript: &str,
        candidates: &[CutCandidate],
    ) -> Result<Vec<CutDecision>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        #[derive(Serialize)]
        struct CandidateView<'a> {
            id: usize,
            kind: &'a str,
            start: f64,
            end: f64,
            duration_s: f64,
            token: &'a str,
            before: &'a str,
            after: &'a str,
        }

        let views: Vec<CandidateView<'_>> = candidates
            .iter()
            .map(|c| CandidateView {
                id: c.id,
                kind: match c.kind {
                    crate::core::cuts::CutKind::LexicalFiller => "lexical_filler",
                    crate::core::cuts::CutKind::RepeatStutter => "repeat_stutter",
                    crate::core::cuts::CutKind::VoicedIsland => "voiced_gap_island",
                    crate::core::cuts::CutKind::Silence => "silence",
                    crate::core::cuts::CutKind::FastForward => "fast_forward",
                    crate::core::cuts::CutKind::Manual => "manual",
                },
                start: (c.start * 100.0).round() / 100.0,
                end: (c.end * 100.0).round() / 100.0,
                duration_s: ((c.end - c.start) * 100.0).round() / 100.0,
                token: &c.token,
                before: &c.context_before,
                after: &c.context_after,
            })
            .collect();

        let system = "You are a precision video dialogue editor. You review candidate audio cuts \
            (lexical fillers like um/uh, consecutive repeated words/stutters, and untranscribed voiced \
            hesitations sitting inside inter-word gaps). Decide for each candidate whether to 'cut' or 'keep'. \
            Rules: \
            0) The transcript may be Portuguese, English or another language. In Portuguese 'um', 'em', 'é' and 'né' are normally real words. \
            1) CUT true disfluencies: um, uh, erm, ah, eh, voiced inter-word hesitation islands (unless clearly a real word or laugh), \
               and accidental word stutters ('what [before what]', 'with [before with]', 'start [before started]'). \
            2) KEEP intentional emphasis or grammatically needed words (e.g., 'like' in 'look like', 'tipo' in 'um tipo de', enthusiastic 'I'm so, I'm so excited' if clearly emphatic). \
            3) Return ONLY valid JSON: {\"decisions\": [{\"id\": 0, \"action\": \"cut\"|\"keep\", \"reason\": \"short\"}]} covering every candidate id.";

        let user = format!(
            "Full transcript:\n{}\n\nCandidates:\n{}",
            full_transcript,
            serde_json::to_string_pretty(&views)?
        );

        let val = self.chat_json(system, &user)?;
        let arr = val["decisions"]
            .as_array()
            .context("Ollama cut-judge response missing 'decisions' array")?;
        let mut decisions = Vec::with_capacity(arr.len());
        for item in arr {
            if let Ok(d) = serde_json::from_value::<CutDecision>(item.clone()) {
                decisions.push(d);
            }
        }
        Ok(decisions)
    }

    /// Stage 4a: Proofread Whisper transcript — fix obvious ASR word errors & drop trailing hallucinations.
    pub fn proofread_transcript(&self, doc: &TranscriptDoc) -> Result<TranscriptDoc> {
        if doc.segments.is_empty() {
            return Ok(doc.clone());
        }

        // Ordered, so the model reads the speech in sequence.
        let seg_map: BTreeMap<usize, &str> = doc
            .segments
            .iter()
            .map(|s| (s.id, s.text.as_str()))
            .collect();

        let system = "You are proofreading an automatic speech-to-text (Whisper) caption transcript. \
            Rules: \
            1) Fix ONLY obvious ASR transcription mistakes (wrong verb tense like 'I use the report' -> 'I used the report', wrong article like 'with a report' -> 'with the report', obvious misheard tech/proper nouns, punctuation). \
            2) Do NOT rewrite the speaker's style or shorten real sentences. \
            3) If a trailing segment is an obvious Whisper silence hallucination (e.g. 'Thank you.', 'Thanks for watching.', 'Subscribe', 'Subtitles by...'), set its value to empty string \"\". \
            4) Return ONLY a JSON object mapping EVERY input string key to its corrected string (or \"\" to drop a hallucination).";

        let user = format!(
            "Language: {}\nTranscript segments JSON:\n{}",
            doc.language,
            serde_json::to_string(&seg_map)?
        );

        let val = self.chat_json(system, &user)?;
        let obj = val
            .as_object()
            .context("Proofread response was not a JSON object")?;

        let mut out_segments = Vec::with_capacity(doc.segments.len());
        for seg in &doc.segments {
            let key = seg.id.to_string();
            let corrected = obj
                .get(&key)
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| seg.text.clone());

            if corrected.is_empty() {
                continue; // Dropped hallucination
            }

            let words = if corrected == seg.text && !seg.words.is_empty() {
                seg.words.clone()
            } else {
                realign_words(&seg.words, &corrected, seg.start, seg.end)
            };

            out_segments.push(TranscriptSegment {
                id: out_segments.len(),
                start: seg.start,
                end: seg.end,
                text: corrected,
                words,
            });
        }

        let full_text = out_segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");

        Ok(TranscriptDoc {
            language: doc.language.clone(),
            text: full_text,
            segments: out_segments,
        })
    }

    /// Stage 4b: Translate segments into `target_locale` with resilient batching and projected word timestamps.
    pub fn translate_transcript(
        &self,
        doc: &TranscriptDoc,
        source_locale: &str,
        target_locale: &str,
        batch_size: usize,
    ) -> Result<TranscriptDoc> {
        let system = build_translation_prompt(source_locale, target_locale);
        let mut out_segments = Vec::with_capacity(doc.segments.len());
        let mut prev_context: Vec<String> = Vec::new();

        for chunk in doc.segments.chunks(batch_size.max(1)) {
            let translated = self.translate_batch_resilient(chunk, &prev_context, &system)?;
            for seg in chunk {
                let text = translated
                    .get(&seg.id.to_string())
                    .cloned()
                    .unwrap_or_else(|| seg.text.clone());
                let words = project_word_timestamps(&text, seg.start, seg.end);
                prev_context.push(text.clone());
                out_segments.push(TranscriptSegment {
                    id: seg.id,
                    start: seg.start,
                    end: seg.end,
                    text,
                    words,
                });
            }
        }

        let full_text = out_segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");

        Ok(TranscriptDoc {
            language: target_locale.to_string(),
            text: full_text,
            segments: out_segments,
        })
    }

    fn translate_batch_resilient(
        &self,
        batch: &[TranscriptSegment],
        prev_context: &[String],
        system: &str,
    ) -> Result<HashMap<String, String>> {
        let payload: BTreeMap<usize, &str> =
            batch.iter().map(|s| (s.id, s.text.as_str())).collect();
        let ctx = if prev_context.is_empty() {
            String::new()
        } else {
            let tail = &prev_context[prev_context.len().saturating_sub(2)..];
            format!(
                "Previous translated lines (context only, do not include in output):\n{}\n\n",
                tail.join("\n")
            )
        };
        let user = format!(
            "{ctx}Translate this JSON object:\n{}",
            serde_json::to_string(&payload)?
        );

        let mut last_err = None;
        for _ in 0..2 {
            match self.chat_json(system, &user) {
                Ok(val) => {
                    if let Some(obj) = val.as_object() {
                        let mut map = HashMap::new();
                        let mut all_ok = true;
                        for s in batch {
                            let k = s.id.to_string();
                            match obj.get(&k).and_then(|v| v.as_str()).map(|v| v.trim()) {
                                Some(v) if !v.is_empty() => {
                                    map.insert(k, v.to_string());
                                }
                                _ => {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if all_ok {
                            return Ok(map);
                        }
                        last_err = Some(anyhow::anyhow!("Translation batch missing keys"));
                    } else {
                        last_err = Some(anyhow::anyhow!("Translation response not a JSON object"));
                    }
                }
                Err(e) => last_err = Some(e),
            }
        }

        if batch.len() > 1 {
            let mid = batch.len() / 2;
            let mut left = self.translate_batch_resilient(&batch[..mid], prev_context, system)?;
            let left_ctx: Vec<String> = batch[..mid]
                .iter()
                .filter_map(|s| left.get(&s.id.to_string()).cloned())
                .collect();
            let right = self.translate_batch_resilient(&batch[mid..], &left_ctx, system)?;
            left.extend(right);
            return Ok(left);
        }

        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("Translation failed")))
    }
}

fn build_translation_prompt(source_locale: &str, target_locale: &str) -> String {
    let ca_rules = if matches!(
        target_locale.to_ascii_lowercase().as_str(),
        "en-ca" | "en_ca"
    ) {
        " Use authentic Canadian English (en-CA) spelling and idioms: \
         -our (colour, behaviour, favour), -re (centre, metre), -ll- (travelling, cancelled), \
         -ize verbs (organize, realize, prioritize), and keep 'program' for software."
    } else {
        ""
    };
    format!(
        "You are an expert subtitle translator converting spoken {source_locale} video captions into \
         natural, concise {target_locale}.{ca_rules} \
         Rules: 1) Keep technical/software terms natural and accurate. \
         2) Keep each segment punchy for on-screen social captions. \
         3) Return ONLY a valid JSON object mapping every input string key to its translated string, with zero omitted or added keys."
    )
}

/// Extract a JSON object/value even if wrapped in markdown code fences or extra prose.
pub fn extract_json_value(raw: &str) -> Result<Value> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Ok(v);
    }
    // Strip ```json ... ``` fences if present
    let stripped = if let Some(start) = trimmed.find("```") {
        let rest = &trimmed[start + 3..];
        let rest = rest.strip_prefix("json").unwrap_or(rest);
        if let Some(end) = rest.find("```") {
            rest[..end].trim()
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    if let Ok(v) = serde_json::from_str::<Value>(stripped) {
        return Ok(v);
    }
    if let (Some(first), Some(last)) = (stripped.find('{'), stripped.rfind('}'))
        && last > first
    {
        return Ok(serde_json::from_str(&stripped[first..=last])?);
    }
    bail!("Could not extract valid JSON from Ollama response: {raw}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn extract_json_handles_raw_and_fenced() {
        let v1 = extract_json_value(r#"{"ok": true}"#).unwrap();
        assert_eq!(v1["ok"], true);
        let v2 = extract_json_value("Here you go:\n```json\n{\"a\": 1}\n```").unwrap();
        assert_eq!(v2["a"], 1);
    }

    #[test]
    fn cloud_client_falls_back_from_primary_to_secondary() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let handle = thread::spawn(move || {
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                if attempt == 0 {
                    assert!(req.contains("glm-5.3-flash:cloud"));
                    let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\n\r\nbusy";
                    stream.write_all(resp.as_bytes()).unwrap();
                } else {
                    assert!(req.contains("deepseek-v4.1-flash:cloud"));
                    let body = r#"{"message":{"content":"{\"decisions\":[{\"id\":0,\"action\":\"cut\",\"reason\":\"filler\"}]}"}}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                }
            }
        });

        let client = OllamaCloudClient::new(
            format!("http://{addr}"),
            None,
            "glm-5.3-flash:cloud".into(),
            "deepseek-v4.1-flash:cloud".into(),
        )
        .unwrap();

        let cand = CutCandidate {
            id: 0,
            kind: crate::core::cuts::CutKind::VoicedIsland,
            start: 1.0,
            end: 1.4,
            token: "<voiced-gap>".into(),
            context_before: "right?".into(),
            context_after: "this is".into(),
            approved: true,
            reason: "gap".into(),
        };
        let dec = client.judge_cuts("right? this is", &[cand]).unwrap();
        assert_eq!(dec.len(), 1);
        assert_eq!(dec[0].action, "cut");
        handle.join().unwrap();
    }
}
