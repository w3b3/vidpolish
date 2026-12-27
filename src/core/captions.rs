use crate::core::cuts::WordToken;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

const COLOR_WHITE: &str = "&H00FFFFFF&";
const COLOR_OUTLINE: &str = "&H001A1008&"; // Deep navy-black (#08101A)
const COLOR_SHADOW: &str = "&H80060A12&"; // Soft dark navy shadow

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub words: Vec<WordToken>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptDoc {
    pub language: String,
    pub text: String,
    pub segments: Vec<TranscriptSegment>,
}

/// Convert `#RRGGBB` into ASS `&HAABBGGRR&`.
pub fn hex_to_ass_bgr(hex_color: &str, alpha: &str) -> Result<String> {
    let h = hex_color.trim().trim_start_matches('#');
    if h.len() != 6 || !h.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("Expected 6-digit hex color (e.g. #34D399), got {hex_color:?}");
    }
    let r = h[0..2].to_ascii_uppercase();
    let g = h[2..4].to_ascii_uppercase();
    let b = h[4..6].to_ascii_uppercase();
    Ok(format!("&H{}{b}{g}{r}&", alpha.to_ascii_uppercase()))
}

pub fn fmt_ass_time(sec: f64) -> String {
    let cs = (sec.max(0.0) * 100.0).round() as u64;
    let h = cs / 360_000;
    let rem = cs % 360_000;
    let m = rem / 6_000;
    let rem = rem % 6_000;
    let s = rem / 100;
    let c = rem % 100;
    format!("{h}:{m:02}:{s:02}.{c:02}")
}

pub fn fmt_srt_time(sec: f64) -> String {
    let ms = (sec.max(0.0) * 1000.0).round() as u64;
    let h = ms / 3_600_000;
    let rem = ms % 3_600_000;
    let m = rem / 60_000;
    let rem = rem % 60_000;
    let s = rem / 1_000;
    let m_s = rem % 1_000;
    format!("{h:02}:{m:02}:{s:02},{m_s:03}")
}

pub fn ass_escape(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('{', "\\{")
        .replace('}', "\\}")
}

/// Remove segments "heard" mostly where nobody speaks (Whisper invents "Thank you." on noise) and
/// words rejected by `keep`, then rebuild the segment texts.
pub fn filter_words(
    doc: &TranscriptDoc,
    speech: &[(f64, f64)],
    keep: impl Fn(&str) -> bool,
) -> TranscriptDoc {
    const SLACK: f64 = 0.2;
    let spoken = |w: &WordToken| {
        speech
            .iter()
            .any(|(a, b)| w.end > a - SLACK && w.start < b + SLACK)
    };
    let segments: Vec<TranscriptSegment> = doc
        .segments
        .iter()
        .filter_map(|seg| {
            let one = TranscriptDoc {
                segments: vec![seg.clone()],
                ..doc.clone()
            };
            let heard = extract_words(&one);
            if heard.iter().filter(|w| spoken(w)).count() * 3 < heard.len() * 2 {
                return None;
            }
            let words: Vec<WordToken> = heard.into_iter().filter(|w| keep(&w.text)).collect();
            Some(TranscriptSegment {
                id: seg.id,
                start: words.first()?.start,
                end: words.last()?.end,
                text: join_words(&words),
                words,
            })
        })
        .collect();
    TranscriptDoc {
        language: doc.language.clone(),
        text: segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        segments,
    }
}

fn join_words(words: &[WordToken]) -> String {
    words
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Extract normalized monotonic word stream from a `TranscriptDoc`.
pub fn extract_words(doc: &TranscriptDoc) -> Vec<WordToken> {
    let mut words = Vec::new();
    for seg in &doc.segments {
        if !seg.words.is_empty() {
            for w in &seg.words {
                let txt = w.text.trim();
                if txt.is_empty() {
                    continue;
                }
                let s = w.start;
                let e = if w.end < s { s + 0.08 } else { w.end };
                words.push(WordToken {
                    text: txt.to_string(),
                    start: s,
                    end: e,
                });
            }
        } else {
            let txt = seg.text.trim();
            if !txt.is_empty() {
                words.extend(project_word_timestamps(txt, seg.start, seg.end));
            }
        }
    }
    for i in 1..words.len() {
        if words[i].start < words[i - 1].start {
            words[i].start = words[i - 1].start;
        }
        if words[i].end < words[i].start {
            words[i].end = words[i].start + 0.08;
        }
    }
    words
}

/// Proportionally distribute character-weighted word timestamps across `[start, end]`.
pub fn project_word_timestamps(text: &str, start: f64, end: f64) -> Vec<WordToken> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    let span = (end - start).max(0.08);
    let weights: Vec<usize> = tokens
        .iter()
        .map(|t| (t.chars().count() + 1).max(1))
        .collect();
    let total_w: usize = weights.iter().sum();

    let mut out = Vec::with_capacity(tokens.len());
    let mut cur = start;
    for (i, (tok, w)) in tokens.iter().zip(weights.iter()).enumerate() {
        let dur = span * (*w as f64 / total_w as f64);
        let w_end = if i + 1 == tokens.len() {
            end.max(cur + 0.01)
        } else {
            ((cur + dur) * 1000.0).round() / 1000.0
        };
        let w_start = (cur * 1000.0).round() / 1000.0;
        let clamped_end = w_end.max(w_start + 0.01);
        out.push(WordToken {
            text: (*tok).to_string(),
            start: w_start,
            end: clamped_end,
        });
        cur = clamped_end;
    }
    out
}

pub fn chunk_words(
    words: &[WordToken],
    max_words: usize,
    max_chars: usize,
    pause_split: f64,
) -> Vec<Vec<WordToken>> {
    let mut chunks = Vec::new();
    let mut cur: Vec<WordToken> = Vec::new();
    let mut cur_chars = 0usize;

    for w in words {
        let gap = cur.last().map(|p| w.start - p.end).unwrap_or(0.0);
        let would_exceed_words = cur.len() >= max_words;
        let would_exceed_chars =
            !cur.is_empty() && (cur_chars + 1 + w.text.chars().count() > max_chars);
        let after_sentence_end = cur
            .last()
            .map(|p| p.text.ends_with(['.', '!', '?', '…']))
            .unwrap_or(false);
        let after_comma_long = cur
            .last()
            .map(|p| p.text.ends_with(',') && (cur.len() >= 3 || cur_chars >= 18))
            .unwrap_or(false);

        if !cur.is_empty()
            && (gap >= pause_split
                || would_exceed_words
                || would_exceed_chars
                || after_sentence_end
                || after_comma_long)
        {
            chunks.push(std::mem::take(&mut cur));
            cur_chars = 0;
        }

        if cur_chars > 0 {
            cur_chars += 1;
        }
        cur_chars += w.text.chars().count();
        cur.push(w.clone());
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

pub fn format_two_lines(words: &[WordToken], active_idx: usize, highlight_bgr: &str) -> String {
    let plain: String = words
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");

    let mut split_at: Option<usize> = None;
    if plain.chars().count() > 20 && words.len() >= 3 {
        let mut best_diff = usize::MAX;
        for i in 1..words.len() {
            let left_len: usize = words[..i]
                .iter()
                .map(|w| w.text.chars().count())
                .sum::<usize>()
                + (i - 1);
            let right_len: usize = words[i..]
                .iter()
                .map(|w| w.text.chars().count())
                .sum::<usize>()
                + (words.len() - i - 1);
            let diff = left_len.abs_diff(right_len);
            if diff < best_diff {
                best_diff = diff;
                split_at = Some(i);
            }
        }
    }

    let rendered: Vec<String> = words
        .iter()
        .enumerate()
        .map(|(idx, w)| {
            let esc = ass_escape(&w.text);
            if idx == active_idx {
                format!(
                    "{{\\c{highlight_bgr}\\fscx106\\fscy106}}{esc}{{\\c{COLOR_WHITE}\\fscx100\\fscy100}}"
                )
            } else {
                esc
            }
        })
        .collect();

    if let Some(i) = split_at {
        format!("{}\\N{}", rendered[..i].join(" "), rendered[i..].join(" "))
    } else {
        rendered.join(" ")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_ass(
    chunks: &[Vec<WordToken>],
    width: u32,
    height: u32,
    font_name: &str,
    font_size: u32,
    margin_h: u32,
    margin_v: u32,
    highlight_bgr: &str,
) -> String {
    let outline = (font_size as f64 * 0.085).clamp(3.5, 12.0);
    let shadow = (font_size as f64 * 0.055).clamp(2.0, 8.0);
    // Anchored by the middle of a two-line block, so one-line captions do not jump.
    let anchor = format!(
        "\\an5\\pos({},{})",
        width / 2,
        height as i64 - margin_v as i64 - (font_size as f64 * 1.37) as i64
    );
    let mut out = format!(
        "[Script Info]\n\
         ScriptType: v4.00+\n\
         PlayResX: {width}\n\
         PlayResY: {height}\n\
         WrapStyle: 2\n\
         ScaledBorderAndShadow: yes\n\n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Social,{font_name},{font_size},{COLOR_WHITE},{highlight_bgr},{COLOR_OUTLINE},{COLOR_SHADOW},-1,0,0,0,100,100,0.5,0,1,{outline:.1},{shadow:.1},2,{margin_h},{margin_h},{margin_v},1\n\n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    );

    for (c_idx, chunk) in chunks.iter().enumerate() {
        let next_chunk_start = chunks
            .get(c_idx + 1)
            .and_then(|c| c.first())
            .map(|w| w.start);
        for (w_idx, w) in chunk.iter().enumerate() {
            let ev_start = w.start;
            let ev_end = if w_idx + 1 < chunk.len() {
                (ev_start + 0.04).max(chunk[w_idx + 1].start)
            } else {
                let mut hold = w.end + 0.12;
                if let Some(ncs) = next_chunk_start {
                    hold = hold.min(ncs);
                }
                (ev_start + 0.06).max(hold)
            };
            let text = format_two_lines(chunk, w_idx, highlight_bgr);
            out.push_str(&format!(
                "Dialogue: 0,{},{},Social,,0,0,0,,{{{anchor}\\blur0.8}}{text}\n",
                fmt_ass_time(ev_start),
                fmt_ass_time(ev_end)
            ));
        }
    }
    out
}

pub fn build_srt(chunks: &[Vec<WordToken>]) -> String {
    let mut blocks = Vec::with_capacity(chunks.len());
    for (idx, chunk) in chunks.iter().enumerate() {
        let start = chunk.first().map(|w| w.start).unwrap_or(0.0);
        let next = chunks
            .get(idx + 1)
            .and_then(|c| c.first())
            .map_or(f64::INFINITY, |w| w.start);
        let end = chunk.last().map_or(start, |w| w.end);
        // Hold short cues for a readable second, without running into the next one.
        let end = end.max(start + 1.0).min(next).max(start + 0.2);
        let text = chunk
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        blocks.push(format!(
            "{}\n{} --> {}\n{}\n",
            idx + 1,
            fmt_srt_time(start),
            fmt_srt_time(end),
            wrap_srt(&text)
        ));
    }
    blocks.join("\n")
}

/// Group words into subtitle-file cues: up to two lines of 42 characters, broken at sentence ends
/// and pauses. Burned-in captions use much shorter chunks.
pub fn chunk_for_srt(words: &[WordToken]) -> Vec<Vec<WordToken>> {
    const MAX_CHARS: usize = 84;
    let mut out: Vec<Vec<WordToken>> = Vec::new();
    let mut cur: Vec<WordToken> = Vec::new();
    for w in words {
        if let (Some(first), Some(last)) = (cur.first(), cur.last()) {
            let chars: usize = cur.iter().map(|x| x.text.chars().count() + 1).sum();
            let ends = last.text.ends_with(['.', '!', '?', '…']);
            if chars + w.text.chars().count() > MAX_CHARS
                || w.end - first.start > 6.0
                || w.start - last.end > 0.8
                || (ends && last.end - first.start >= 1.2)
            {
                out.push(std::mem::take(&mut cur));
            }
        }
        cur.push(w.clone());
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn wrap_srt(text: &str) -> String {
    let n = text.chars().count();
    if n <= 42 {
        return text.to_string();
    }
    let best = text
        .char_indices()
        .enumerate()
        .filter(|(_, (_, c))| *c == ' ')
        .min_by_key(|(i, _)| i.abs_diff(n / 2))
        .map(|(_, (byte, _))| byte);
    match best {
        Some(b) => format!("{}\n{}", &text[..b], &text[b + 1..]),
        None => text.to_string(),
    }
}

/// Give corrected text the original word timings. Words that survived the correction keep theirs;
/// changed ones share the gap between their neighbours.
pub fn realign_words(old: &[WordToken], corrected: &str, start: f64, end: f64) -> Vec<WordToken> {
    let new: Vec<&str> = corrected.split_whitespace().collect();
    if old.is_empty() || new.is_empty() {
        return project_word_timestamps(corrected, start, end);
    }
    if old.len() == new.len() {
        return old
            .iter()
            .zip(&new)
            .map(|(w, t)| WordToken {
                text: (*t).to_string(),
                ..w.clone()
            })
            .collect();
    }
    let norm = |s: &str| -> String {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect()
    };
    let a: Vec<String> = old.iter().map(|w| norm(&w.text)).collect();
    let b: Vec<String> = new.iter().map(|w| norm(w)).collect();
    // Longest common subsequence.
    let mut lcs = vec![vec![0u32; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            lcs[i][j] = if a[i] == b[j] {
                lcs[i + 1][j + 1] + 1
            } else {
                lcs[i + 1][j].max(lcs[i][j + 1])
            };
        }
    }
    let mut anchor: HashMap<usize, usize> = HashMap::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            anchor.insert(j, i);
            i += 1;
            j += 1;
        } else if lcs[i + 1][j] >= lcs[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    let mut out: Vec<WordToken> = Vec::with_capacity(new.len());
    let mut j = 0;
    while j < new.len() {
        if let Some(&i) = anchor.get(&j) {
            out.push(WordToken {
                text: new[j].to_string(),
                ..old[i].clone()
            });
            j += 1;
            continue;
        }
        let stop = (j..new.len())
            .find(|k| anchor.contains_key(k))
            .unwrap_or(new.len());
        let from = out.last().map_or(start.min(old[0].start), |w| w.end);
        let to = anchor.get(&stop).map_or(end, |&i| old[i].start);
        out.extend(project_word_timestamps(
            &new[j..stop].join(" "),
            from,
            to.max(from),
        ));
        j = stop;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_to_ass_bgr_converts_and_validates() {
        assert_eq!(hex_to_ass_bgr("#38BDF8", "00").unwrap(), "&H00F8BD38&");
        assert_eq!(hex_to_ass_bgr("34D399", "00").unwrap(), "&H0099D334&");
        assert_eq!(hex_to_ass_bgr("#08101A", "80").unwrap(), "&H801A1008&");
        assert!(hex_to_ass_bgr("#12345", "00").is_err());
    }

    #[test]
    fn time_formatters_match_ass_and_srt_specs() {
        assert_eq!(fmt_ass_time(0.0), "0:00:00.00");
        assert_eq!(fmt_ass_time(65.432), "0:01:05.43");
        assert_eq!(fmt_srt_time(0.0), "00:00:00,000");
        assert_eq!(fmt_srt_time(3661.25), "01:01:01,250");
    }

    #[test]
    fn project_word_timestamps_spans_segment_cleanly() {
        let ws = project_word_timestamps("Hello world from Canada", 1.0, 3.0);
        assert_eq!(ws.len(), 4);
        assert!((ws[0].start - 1.0).abs() < 1e-3);
        assert!((ws[3].end - 3.0).abs() < 1e-3);
        for i in 1..ws.len() {
            assert!(ws[i].start >= ws[i - 1].start);
            assert!(ws[i].end > ws[i].start);
        }
    }

    #[test]
    fn proofreading_keeps_timing_of_untouched_words() {
        let old: Vec<WordToken> = ["I", "use", "the", "get", "hub", "report", "today"]
            .iter()
            .enumerate()
            .map(|(i, t)| WordToken {
                text: (*t).into(),
                start: i as f64,
                end: i as f64 + 0.5,
            })
            .collect();
        let new = realign_words(&old, "I used the GitHub report today.", 0.0, 6.5);
        let at = |t: &str| new.iter().find(|w| w.text == t).unwrap().clone();
        assert_eq!(new.len(), 6);
        assert_eq!(at("the").start, 2.0);
        assert_eq!(at("report").start, 5.0);
        assert_eq!(at("today.").end, 6.5);
        let gh = at("GitHub");
        assert!(gh.start >= 2.5 && gh.end <= 5.0, "{gh:?}");
    }

    #[test]
    fn invented_and_filler_words_are_removed() {
        let segment = |id, text: &str, start, end| TranscriptSegment {
            id,
            start,
            end,
            text: text.into(),
            words: project_word_timestamps(text, start, end),
        };
        let doc = TranscriptDoc {
            language: "en".into(),
            text: String::new(),
            segments: vec![
                segment(0, "So uh here it is", 0.0, 2.0),
                segment(1, "Thank you.", 9.0, 10.0),
            ],
        };
        let out = filter_words(&doc, &[(0.0, 2.1)], |w| w != "uh");
        assert_eq!(out.text, "So here it is");
        assert_eq!(out.segments.len(), 1);
    }

    #[test]
    fn srt_cues_are_sentence_sized_and_wrapped() {
        let text =
            "This is a first sentence that is reasonably long for one cue. Then another one.";
        let words = project_word_timestamps(text, 0.0, 5.0);
        let cues = chunk_for_srt(&words);
        assert_eq!(cues.len(), 2);
        let srt = build_srt(&cues);
        let longest = srt.lines().map(|l| l.chars().count()).max().unwrap();
        assert!(longest <= 42, "{srt}");
    }

    #[test]
    fn ass_and_srt_escape_and_highlight() {
        let chunks = vec![vec![
            WordToken {
                text: "100% {ok}".into(),
                start: 1.0,
                end: 1.5,
            },
            WordToken {
                text: "here.".into(),
                start: 1.5,
                end: 2.0,
            },
        ]];
        let ass = build_ass(
            &chunks,
            1080,
            1350,
            "Avenir Next",
            66,
            72,
            195,
            "&H00F8BD38&",
        );
        assert!(ass.contains("PlayResX: 1080"));
        assert!(ass.contains(r"\{ok\}"));
        assert_eq!(ass.matches("Dialogue:").count(), 2);

        let srt = build_srt(&chunks);
        assert!(srt.contains("00:00:01,000 --> 00:00:02,000"));
        assert!(srt.contains("100% {ok} here."));
    }
}
