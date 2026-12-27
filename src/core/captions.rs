use crate::cli::CaptionPreset;
use crate::core::cuts::WordToken;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

const COLOR_WHITE: &str = "&H00FFFFFF&";
const COLOR_OUTLINE: &str = "&H001A1008&"; // Deep navy-black (#08101A)
const COLOR_SHADOW: &str = "&H80060A12&"; // Soft dark navy shadow

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CaptionLayout {
    pub layout_name: String,
    pub margin_v: u32,
    pub margin_h: u32,
    pub font_size: u32,
    pub highlight_hex: String,
    pub reason: String,
}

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
                "Dialogue: 0,{},{},Social,,0,0,0,,{{\\blur0.8}}{text}\n",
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
        let end = chunk
            .last()
            .map(|w| w.end.max(start + 0.2))
            .unwrap_or(start + 0.2);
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
            text
        ));
    }
    blocks.join("\n")
}

/// Deterministic layout presets scaled proportionally to frame dimensions.
pub fn preset_layout(preset: CaptionPreset, width: u32, height: u32) -> CaptionLayout {
    let scale_w = width as f64 / 1080.0;
    let scale_h = height as f64 / 1350.0;
    let effective = match preset {
        CaptionPreset::Auto => {
            let ratio = width as f64 / height.max(1) as f64;
            if ratio > 1.2 {
                CaptionPreset::Landscape16x9
            } else if ratio > 0.72 {
                CaptionPreset::Linkedin4x5
            } else {
                CaptionPreset::Reels9x16
            }
        }
        other => other,
    };

    match effective {
        CaptionPreset::IosSim => CaptionLayout {
            layout_name: "ios_simulator".into(),
            margin_v: ((height as f64 * 0.015).round() as u32).clamp(20, 48),
            margin_h: ((width as f64 * 0.05).round() as u32).clamp(36, 80),
            font_size: ((width as f64 * 0.048).round() as u32).clamp(36, 62),
            highlight_hex: "#34D399".into(),
            reason: "iOS Simulator lower black bezel safe zone".into(),
        },
        CaptionPreset::Linkedin4x5 => CaptionLayout {
            layout_name: "linkedin_4x5".into(),
            margin_v: (195.0 * scale_h).round() as u32,
            margin_h: (72.0 * scale_w).round() as u32,
            font_size: ((66.0 * scale_w).round() as u32).clamp(40, 84),
            highlight_hex: "#38BDF8".into(),
            reason: "4:5 LinkedIn frame safe zone above 135px footer".into(),
        },
        CaptionPreset::Reels9x16 => CaptionLayout {
            layout_name: "reels_9x16".into(),
            margin_v: ((height as f64 * 0.14).round() as u32).clamp(160, 320),
            margin_h: ((width as f64 * 0.065).round() as u32).clamp(44, 96),
            font_size: ((width as f64 * 0.056).round() as u32).clamp(40, 72),
            highlight_hex: "#38BDF8".into(),
            reason: "9:16 vertical safe zone above platform chrome".into(),
        },
        CaptionPreset::Landscape16x9 | CaptionPreset::Auto => CaptionLayout {
            layout_name: "landscape_16x9".into(),
            margin_v: ((height as f64 * 0.075).round() as u32).clamp(48, 240),
            margin_h: ((width as f64 * 0.08).round() as u32).clamp(64, 320),
            font_size: ((height as f64 * 0.052).round() as u32).clamp(42, 140),
            highlight_hex: "#38BDF8".into(),
            reason: "16:9 standard lower-third safe zone".into(),
        },
    }
}

/// Clamp LLM/Vision-suggested layout values into safe physical bounds so ASS rendering never breaks.
pub fn clamp_layout(mut layout: CaptionLayout, width: u32, height: u32) -> CaptionLayout {
    let min_font = ((height as f64 * 0.025).round() as u32).max(28);
    let max_font = ((height as f64 * 0.085).round() as u32).max(64);
    layout.margin_v = layout.margin_v.clamp(16, (height / 2).max(32));
    layout.margin_h = layout.margin_h.clamp(24, (width / 5).max(40));
    layout.font_size = layout.font_size.clamp(min_font, max_font);
    if hex_to_ass_bgr(&layout.highlight_hex, "00").is_err() {
        layout.highlight_hex = "#38BDF8".to_string();
    }
    layout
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
