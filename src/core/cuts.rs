use crate::core::pcm::{PcmAudio, VoicedIsland, snap_cut_to_valleys};
use num_rational::Ratio;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WordToken {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CutKind {
    Silence,
    LexicalFiller,
    RepeatStutter,
    VoicedIsland,
    Manual,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CutCandidate {
    pub id: usize,
    pub kind: CutKind,
    pub start: f64,
    pub end: f64,
    pub token: String,
    pub context_before: String,
    pub context_after: String,
    pub approved: bool,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EditPlan {
    pub fps_num: i64,
    pub fps_den: i64,
    pub total_frames: u64,
    pub source_duration: f64,
    pub speed: f64,
    pub candidates: Vec<CutCandidate>,
    pub merged_cut_frames: Vec<(u64, u64)>,
    pub keep_frames: Vec<(u64, u64)>,
    pub removed_seconds: f64,
    pub projected_duration: f64,
}

const LEXICAL_FILLERS: &[&str] = &[
    "um", "umm", "ummm", "uh", "uhh", "uhhh", "uhm", "uhmm", "erm", "err", "mm", "mmm", "hmm",
    "hm", "ah", "ahh", "ahm", "ahmm", "eh", "ehh", "er", "em", "hã", "hum", "éé", "ééé", "tipo",
];

fn normalize_word(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_alphabetic() || *c == '\'')
        .collect::<String>()
        .to_lowercase()
}

fn context_slice(words: &[WordToken], start_idx: usize, end_idx: usize) -> String {
    let lo = start_idx.min(words.len());
    let hi = end_idx.min(words.len());
    words[lo..hi]
        .iter()
        .map(|w| w.text.trim())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Find explicit lexical fillers, consecutive duplicate/stuttered words, and voiced inter-word islands.
pub fn build_filler_candidates(
    words: &[WordToken],
    islands: &[VoicedIsland],
    audio: Option<&PcmAudio>,
) -> Vec<CutCandidate> {
    let mut out = Vec::new();
    let mut next_id = 0usize;

    for i in 0..words.len() {
        let norm = normalize_word(&words[i].text);
        if norm.is_empty() {
            continue;
        }
        let before = context_slice(words, i.saturating_sub(4), i);
        let after = context_slice(words, i + 1, (i + 5).min(words.len()));

        if LEXICAL_FILLERS.contains(&norm.as_str()) {
            let (s, e) = if let Some(pcm) = audio {
                snap_cut_to_valleys(pcm, words[i].start, words[i].end, 0.06)
            } else {
                (words[i].start, words[i].end)
            };
            out.push(CutCandidate {
                id: next_id,
                kind: CutKind::LexicalFiller,
                start: s,
                end: e,
                token: words[i].text.trim().to_string(),
                context_before: before,
                context_after: after,
                approved: true,
                reason: "explicit lexical filler".to_string(),
            });
            next_id += 1;
            continue;
        }

        // Consecutive duplicate word or truncated stutter ("what what", "start started")
        if i + 1 < words.len() {
            let next_norm = normalize_word(&words[i + 1].text);
            let gap = words[i + 1].start - words[i].end;
            let is_exact_repeat = !next_norm.is_empty() && norm == next_norm && gap < 0.60;
            let is_prefix_stutter = norm.len() >= 3
                && next_norm.len() > norm.len()
                && next_norm.starts_with(&norm)
                && gap < 0.35;
            if is_exact_repeat || is_prefix_stutter {
                let (s, e) = if let Some(pcm) = audio {
                    snap_cut_to_valleys(pcm, words[i].start, words[i].end, 0.05)
                } else {
                    (words[i].start, words[i].end)
                };
                out.push(CutCandidate {
                    id: next_id,
                    kind: CutKind::RepeatStutter,
                    start: s,
                    end: e,
                    token: format!(
                        "{} [before {}]",
                        words[i].text.trim(),
                        words[i + 1].text.trim()
                    ),
                    context_before: before,
                    context_after: after,
                    approved: true,
                    reason: if is_exact_repeat {
                        "consecutive duplicate word".to_string()
                    } else {
                        "prefix stutter".to_string()
                    },
                });
                next_id += 1;
            }
        }
    }

    for isl in islands {
        let i = isl.gap_index;
        let before = context_slice(words, i.saturating_sub(3), (i + 1).min(words.len()));
        let after = context_slice(words, (i + 1).min(words.len()), (i + 5).min(words.len()));
        let (s, e) = if let Some(pcm) = audio {
            snap_cut_to_valleys(pcm, isl.start, isl.end, 0.08)
        } else {
            (isl.start, isl.end)
        };
        out.push(CutCandidate {
            id: next_id,
            kind: CutKind::VoicedIsland,
            start: s,
            end: e,
            token: format!("<voiced-gap {:.2}s, {:.1}dB>", e - s, isl.peak_rms_db),
            context_before: before,
            context_after: after,
            approved: true,
            reason: "untranscribed voiced hesitation inside inter-word gap".to_string(),
        });
        next_id += 1;
    }

    out.sort_by(|a, b| a.start.total_cmp(&b.start));
    for (idx, c) in out.iter_mut().enumerate() {
        c.id = idx;
    }
    out
}

/// Convert silences (with breath padding) + approved filler candidates into merged frame cuts and keep ranges.
#[allow(clippy::too_many_arguments)]
pub fn finalize_edit_plan(
    silences: &[(f64, f64)],
    candidates: Vec<CutCandidate>,
    total_frames: u64,
    fps: Ratio<i64>,
    source_duration: f64,
    pad_before: f64,
    pad_after: f64,
    min_gap_frames: u64,
    base_speed: f64,
    target_seconds: f64,
    max_auto_speed: f64,
) -> EditPlan {
    let fps_f = *fps.numer() as f64 / *fps.denom() as f64;
    let mut raw_cuts: Vec<(u64, u64)> = Vec::new();
    let mut all_candidates = candidates;

    for &(s, e) in silences {
        // Leading / trailing silence gets trimmed tighter (only keep a tiny lead/tail breath)
        let is_leading = s <= 0.05;
        let is_trailing = (source_duration - e).abs() <= 0.05;
        let cut_s = if is_leading { 0.0 } else { s + pad_before };
        let cut_e = if is_trailing {
            source_duration
        } else {
            e - pad_after
        };
        if cut_e > cut_s {
            let fs = (cut_s * fps_f).round().max(0.0) as u64;
            let fe = ((cut_e * fps_f).round().max(0.0) as u64).min(total_frames);
            if fe.saturating_sub(fs) >= min_gap_frames {
                raw_cuts.push((fs, fe));
                let id = all_candidates.len();
                all_candidates.push(CutCandidate {
                    id,
                    kind: CutKind::Silence,
                    start: cut_s,
                    end: cut_e,
                    token: format!("<silence {:.2}s>", cut_e - cut_s),
                    context_before: String::new(),
                    context_after: String::new(),
                    approved: true,
                    reason: "dead air silence trim".to_string(),
                });
            }
        }
    }

    for c in &all_candidates {
        if c.approved && c.kind != CutKind::Silence && c.end > c.start {
            let fs = (c.start * fps_f).round().max(0.0) as u64;
            let fe = ((c.end * fps_f).round().max(0.0) as u64).min(total_frames);
            if fe > fs {
                raw_cuts.push((fs, fe));
            }
        }
    }

    raw_cuts.sort_unstable();
    let mut merged_cuts: Vec<(u64, u64)> = Vec::new();
    for (fs, fe) in raw_cuts {
        if let Some(last) = merged_cuts.last_mut()
            && fs <= last.1 + min_gap_frames
        {
            last.1 = last.1.max(fe);
        } else {
            merged_cuts.push((fs, fe));
        }
    }

    let mut keeps: Vec<(u64, u64)> = Vec::new();
    let mut pos = 0u64;
    for &(cs, ce) in &merged_cuts {
        if cs > pos {
            keeps.push((pos, cs));
        }
        pos = pos.max(ce);
    }
    if pos < total_frames {
        keeps.push((pos, total_frames));
    }
    if keeps.is_empty() && total_frames > 0 {
        keeps.push((0, total_frames));
    }

    // Merge tiny keep slivers separated by fewer than min_gap_frames
    let mut clean_keeps: Vec<(u64, u64)> = Vec::new();
    for (ks, ke) in keeps {
        if let Some(last) = clean_keeps.last_mut()
            && ks.saturating_sub(last.1) < min_gap_frames
        {
            last.1 = ke;
        } else {
            clean_keeps.push((ks, ke));
        }
    }

    let kept_frames: u64 = clean_keeps.iter().map(|(s, e)| e - s).sum();
    let kept_dur = kept_frames as f64 / fps_f;
    let removed_dur = (total_frames.saturating_sub(kept_frames)) as f64 / fps_f;

    let mut speed = base_speed.max(0.25);
    if target_seconds > 0.0 && kept_dur / speed > target_seconds {
        let needed = kept_dur / target_seconds;
        let cap = max_auto_speed.max(base_speed);
        speed = needed.min(cap).max(base_speed);
    }
    let projected_duration = kept_dur / speed;

    all_candidates.sort_by(|a, b| a.start.total_cmp(&b.start));
    for (idx, c) in all_candidates.iter_mut().enumerate() {
        c.id = idx;
    }

    EditPlan {
        fps_num: *fps.numer(),
        fps_den: *fps.denom(),
        total_frames,
        source_duration,
        speed,
        candidates: all_candidates,
        merged_cut_frames: merged_cuts,
        keep_frames: clean_keeps,
        removed_seconds: removed_dur,
        projected_duration,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_filler_and_repeat_detection() {
        let words = vec![
            WordToken {
                text: "ideas".into(),
                start: 1.0,
                end: 1.4,
            },
            WordToken {
                text: "um,".into(),
                start: 1.5,
                end: 1.8,
            },
            WordToken {
                text: "what".into(),
                start: 2.0,
                end: 2.2,
            },
            WordToken {
                text: "what".into(),
                start: 2.25,
                end: 2.5,
            },
            WordToken {
                text: "the".into(),
                start: 2.5,
                end: 2.7,
            },
            WordToken {
                text: "start".into(),
                start: 3.0,
                end: 3.2,
            },
            WordToken {
                text: "started".into(),
                start: 3.25,
                end: 3.6,
            },
        ];
        let islands = vec![VoicedIsland {
            start: 4.1,
            end: 4.5,
            peak_rms_db: -18.0,
            gap_index: 5,
        }];
        let cands = build_filler_candidates(&words, &islands, None);
        assert_eq!(cands.len(), 4);
        assert_eq!(cands[0].kind, CutKind::LexicalFiller);
        assert_eq!(cands[1].kind, CutKind::RepeatStutter);
        assert_eq!(cands[2].kind, CutKind::RepeatStutter);
        assert_eq!(cands[3].kind, CutKind::VoicedIsland);
    }

    #[test]
    fn finalize_edit_plan_merges_cuts_and_scales_speed_for_long_videos() {
        // 1000s video at 30fps with 20s of silence -> 980s kept.
        // base_speed=1.0, target=890s -> needed ~1.101x (< 1.25 cap)
        let plan = finalize_edit_plan(
            &[(100.0, 120.25)],
            vec![],
            30_000,
            Ratio::new(30, 1),
            1000.0,
            0.12,
            0.13,
            4,
            1.0,
            890.0,
            1.25,
        );
        assert!((plan.removed_seconds - 20.0).abs() < 0.1);
        assert!((plan.projected_duration - 890.0).abs() < 0.5);
        assert!(plan.speed > 1.09 && plan.speed < 1.12);
    }

    #[test]
    fn edit_plan_json_roundtrip() {
        let plan = finalize_edit_plan(
            &[(2.0, 4.0)],
            vec![],
            300,
            Ratio::new(30, 1),
            10.0,
            0.12,
            0.13,
            4,
            1.20,
            890.0,
            1.25,
        );
        let s = serde_json::to_string(&plan).unwrap();
        let back: EditPlan = serde_json::from_str(&s).unwrap();
        assert_eq!(plan, back);
    }
}
