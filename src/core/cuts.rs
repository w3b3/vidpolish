use crate::core::pcm::{PcmAudio, VoicedIsland, snap_cut_to_valleys};
use crate::core::timeline::Span;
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
    /// Nobody talks but the screen keeps changing: played fast and muted instead of cut.
    FastForward,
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

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Pacing {
    pub speed: f64,
    pub target_seconds: f64,
    pub max_auto_speed: f64,
    pub min_gap_frames: u64,
}

/// Everything below `candidates` is derived; edit a candidate's `approved`, `start`, `end` or
/// `kind` and `rebuild` recomputes the rest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EditPlan {
    pub fps: u32,
    pub source_duration: f64,
    pub pacing: Pacing,
    pub candidates: Vec<CutCandidate>,
    #[serde(default)]
    pub speed: f64,
    #[serde(default)]
    pub spans: Vec<Span>,
    #[serde(default)]
    pub projected_duration: f64,
}

/// Sounds that are never words in that language, so they are safe to cut without review.
pub fn is_filler_sound(word: &str, lang: &str) -> bool {
    let word = &*normalize_word(word);
    const ANY: &[&str] = &[
        "uh", "uhh", "uhhh", "uhm", "uhmm", "umm", "ummm", "erm", "mm", "mmm", "hmm", "hm", "ahm",
        "ahmm", "ehh", "ahh",
    ];
    const EN: &[&str] = &["um", "er", "err", "ah", "eh"];
    const PT: &[&str] = &["hum", "hã", "ãh", "ahn", "ãhn", "éé", "ééé", "aham"];
    ANY.contains(&word)
        || match base_lang(lang) {
            "en" => EN.contains(&word),
            "pt" => PT.contains(&word),
            _ => false,
        }
}

/// Real words often used as fillers. Proposed, but only cut when the editorial judge agrees.
fn is_maybe_filler(word: &str, lang: &str) -> bool {
    match base_lang(lang) {
        "en" => ["like", "basically"].contains(&word),
        "pt" => ["tipo", "né", "ah", "eh"].contains(&word),
        _ => false,
    }
}

fn base_lang(lang: &str) -> &str {
    lang.split(['-', '_']).next().unwrap_or("")
}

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

fn repeats_phrase(words: &[WordToken], i: usize, n: usize) -> bool {
    let Some(w) = words.get(i..i + 2 * n) else {
        return false;
    };
    let norm: Vec<String> = w.iter().map(|w| normalize_word(&w.text)).collect();
    norm[..n] == norm[n..]
        && norm.iter().all(|w| !w.is_empty())
        // One word said over and over is emphasis or a stutter, handled word by word.
        && norm[..n].iter().any(|w| *w != norm[0])
        && w[n].start - w[n - 1].end < 1.0
}

/// Find explicit lexical fillers, consecutive duplicate/stuttered words, and voiced inter-word islands.
pub fn build_filler_candidates(
    words: &[WordToken],
    islands: &[VoicedIsland],
    audio: Option<&PcmAudio>,
    lang: &str,
) -> Vec<CutCandidate> {
    let lang = &lang.to_lowercase();
    let mut out = Vec::new();
    let mut next_id = 0usize;

    let mut skip_until = 0;
    for i in 0..words.len() {
        let norm = normalize_word(&words[i].text);
        if norm.is_empty() || i < skip_until {
            continue;
        }
        let before = context_slice(words, i.saturating_sub(4), i);
        let after = context_slice(words, i + 1, (i + 5).min(words.len()));

        let certain = is_filler_sound(&norm, lang);
        if certain || is_maybe_filler(&norm, lang) {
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
                approved: certain,
                reason: if certain {
                    "filler sound"
                } else {
                    "possible filler word, needs review"
                }
                .to_string(),
            });
            next_id += 1;
            continue;
        }

        // Restarted phrase: "with the with the", "I don't I don't". The first take goes.
        if let Some(n) = (2..=4).rev().find(|n| repeats_phrase(words, i, *n)) {
            let (start, end) = (words[i].start, words[i + n].start);
            let (s, e) = match audio {
                Some(pcm) => snap_cut_to_valleys(pcm, start, end, 0.05),
                None => (start, end),
            };
            out.push(CutCandidate {
                id: next_id,
                kind: CutKind::RepeatStutter,
                start: s,
                end: e,
                token: context_slice(words, i, i + n),
                context_before: before,
                context_after: context_slice(words, i + n, i + n + 5),
                approved: true,
                reason: "restarted phrase".to_string(),
            });
            next_id += 1;
            skip_until = i + n;
            continue;
        }

        // Consecutive duplicate word or truncated stutter ("what what", "start started")
        if i + 1 < words.len() {
            let next_norm = normalize_word(&words[i + 1].text);
            let gap = words[i + 1].start - words[i].end;
            let is_exact_repeat = !next_norm.is_empty() && norm == next_norm && gap < 0.60;
            let is_prefix_stutter = norm.chars().count() >= 3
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
                    // "com como", "the then": a prefix is often a real word, so it needs review.
                    approved: is_exact_repeat,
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
            // Could be a word the recogniser missed; see `lost_words`.
            approved: false,
            reason: "untranscribed sound between words".to_string(),
        });
        next_id += 1;
    }

    out.sort_by(|a, b| a.start.total_cmp(&b.start));
    for (idx, c) in out.iter_mut().enumerate() {
        c.id = idx;
    }
    out
}

/// Words heard in `with` that are gone from `without`, ignoring filler sounds. Comparing a clip
/// before and after a cut shows whether the cut would swallow speech.
pub fn lost_words(with: &str, without: &str, lang: &str) -> Vec<String> {
    let mut rest: Vec<String> = without.split_whitespace().map(normalize_word).collect();
    with.split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty() && !is_filler_sound(w, lang))
        .filter(|w| match rest.iter().position(|r| r == w) {
            Some(i) => {
                rest.swap_remove(i);
                false
            }
            None => true,
        })
        .collect()
}

/// Turn detected silences into candidates, leaving a breath on each side. `screen_change(a, b)`
/// is the share of the screen that changes in that time.
pub fn silence_candidates(
    silences: &[(f64, f64)],
    source_duration: f64,
    pad_before: f64,
    pad_after: f64,
    screen_change: impl Fn(f64, f64) -> f64,
) -> Vec<CutCandidate> {
    let mut out = Vec::new();
    for &(s, e) in silences {
        let leading = s <= 0.05;
        let trailing = source_duration - e <= 0.05;
        let start = if leading { 0.0 } else { s + pad_before };
        let end = if trailing {
            source_duration
        } else {
            e - pad_after
        };
        if end <= start {
            continue;
        }
        let watchable =
            !leading && !trailing && end - start >= 2.0 && screen_change(start, end) >= 0.04;
        out.push(CutCandidate {
            id: 0,
            kind: if watchable {
                CutKind::FastForward
            } else {
                CutKind::Silence
            },
            start,
            end,
            token: format!("<silence {:.2}s>", end - start),
            context_before: String::new(),
            context_after: String::new(),
            approved: true,
            reason: if watchable {
                "silent, but the screen is changing"
            } else {
                "dead air"
            }
            .to_string(),
        });
    }
    out
}

/// Any wait, however long, plays back in about 1.5 s.
fn fast_forward_rate(seconds: f64) -> u32 {
    (seconds / 1.5).ceil().clamp(2.0, 60.0) as u32
}

impl EditPlan {
    pub fn new(
        candidates: Vec<CutCandidate>,
        fps: u32,
        source_duration: f64,
        pacing: Pacing,
    ) -> Self {
        let mut plan = Self {
            fps,
            source_duration,
            pacing,
            candidates,
            speed: pacing.speed,
            spans: Vec::new(),
            projected_duration: 0.0,
        };
        plan.rebuild();
        plan
    }

    /// Recompute spans and speed from the approved candidates.
    pub fn rebuild(&mut self) {
        let fps = self.fps as f64;
        let total = (self.source_duration * fps).round().max(1.0) as usize;
        self.candidates.sort_by(|a, b| a.start.total_cmp(&b.start));
        for (i, c) in self.candidates.iter_mut().enumerate() {
            c.id = i;
        }

        // Playback rate per source frame; 0 is removed. Cuts are painted last so they win.
        let mut rate = vec![1u32; total];
        let mut approved: Vec<&CutCandidate> =
            self.candidates.iter().filter(|c| c.approved).collect();
        approved.sort_by_key(|c| c.kind != CutKind::FastForward);
        for c in approved {
            let a = ((c.start * fps).round().max(0.0) as usize).min(total);
            let b = ((c.end * fps).round().max(0.0) as usize).min(total);
            if c.kind == CutKind::Silence
                && b.saturating_sub(a) < self.pacing.min_gap_frames as usize
            {
                continue;
            }
            let r = match c.kind {
                CutKind::FastForward => fast_forward_rate(c.end - c.start),
                _ => 0,
            };
            if a < b {
                rate[a..b].fill(r);
            }
        }

        let mut runs: Vec<Span> = Vec::new();
        for (i, r) in rate.iter().enumerate() {
            match runs.last_mut() {
                Some(s) if s.rate == *r => s.end += 1,
                _ => runs.push(Span {
                    start: i as u64,
                    end: i as u64 + 1,
                    rate: *r,
                }),
            }
        }
        // A sliver of picture between two cuts only flashes.
        let sliver = |i: usize| {
            runs[i].rate == 1
                && runs[i].end - runs[i].start <= self.pacing.min_gap_frames
                && i > 0
                && i + 1 < runs.len()
                && runs[i - 1].rate == 0
                && runs[i + 1].rate == 0
        };
        self.spans = (0..runs.len())
            .filter(|&i| runs[i].rate > 0 && !sliver(i))
            .map(|i| runs[i])
            .collect();
        if self.spans.is_empty() {
            self.spans.push(Span {
                start: 0,
                end: total as u64,
                rate: 1,
            });
        }

        let kept: f64 = self.spans.iter().map(Span::played_frames).sum::<f64>() / fps;
        let base = self.pacing.speed.max(0.25);
        self.speed = base;
        if self.pacing.target_seconds > 0.0 && kept / base > self.pacing.target_seconds {
            self.speed = (kept / self.pacing.target_seconds)
                .min(self.pacing.max_auto_speed)
                .max(base);
        }
        self.projected_duration = kept / self.speed;
    }

    pub fn timeline(&self) -> crate::core::timeline::Timeline {
        crate::core::timeline::Timeline::new(&self.spans, self.fps as f64, self.speed)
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
        let cands = build_filler_candidates(&words, &islands, None, "en");
        assert_eq!(cands.len(), 4);
        assert_eq!(cands[0].kind, CutKind::LexicalFiller);
        assert_eq!(cands[1].kind, CutKind::RepeatStutter);
        assert_eq!(cands[2].kind, CutKind::RepeatStutter);
        assert_eq!(cands[3].kind, CutKind::VoicedIsland);
    }

    fn word(text: &str, start: f64) -> WordToken {
        WordToken {
            text: text.into(),
            start,
            end: start + 0.2,
        }
    }

    fn approved_tokens(words: &[&str], lang: &str) -> Vec<String> {
        let words: Vec<WordToken> = words
            .iter()
            .enumerate()
            .map(|(i, w)| word(w, i as f64 * 0.3))
            .collect();
        build_filler_candidates(&words, &[], None, lang)
            .into_iter()
            .filter(|c| c.approved)
            .map(|c| c.token)
            .collect()
    }

    #[test]
    fn portuguese_articles_are_not_fillers() {
        let pt = [
            "Eu", "fiz", "um", "teste", "em", "casa,", "hum,", "tipo", "assim",
        ];
        assert_eq!(approved_tokens(&pt, "pt"), ["hum,"]);
        assert_eq!(approved_tokens(&pt, "pt-BR"), ["hum,"]);
        assert_eq!(approved_tokens(&["so", "um,", "yes"], "en"), ["um,"]);
    }

    #[test]
    fn real_words_that_prefix_the_next_one_need_review() {
        assert!(approved_tokens(&["com", "como", "the", "then"], "pt").is_empty());
        assert_eq!(approved_tokens(&["what", "what", "is"], "en").len(), 1);
    }

    #[test]
    fn restarted_phrases_are_cut_once() {
        assert_eq!(
            approved_tokens(&["go", "with", "the", "with", "the", "plan"], "en"),
            ["with the"]
        );
        assert_eq!(
            approved_tokens(&["I", "don't", "I", "don't", "know"], "en"),
            ["I don't"]
        );
    }

    #[test]
    fn a_cut_that_swallows_a_word_is_noticed() {
        let lost = |a, b| lost_words(a, b, "pt");
        assert_eq!(
            lost("Vocal, articulado, alto.", "vocal alto"),
            ["articulado"]
        );
        assert_eq!(lost("isso isso mesmo", "isso mesmo"), ["isso"]);
        assert!(lost("E ele, hum, fica.", "e ele fica").is_empty());
    }

    const PACING: Pacing = Pacing {
        speed: 1.0,
        target_seconds: 890.0,
        max_auto_speed: 1.25,
        min_gap_frames: 4,
    };

    #[test]
    fn speeds_up_only_as_needed_to_fit_the_target() {
        let c = silence_candidates(&[(100.0, 120.25)], 1000.0, 0.12, 0.13, |_, _| 0.0);
        let plan = EditPlan::new(c, 30, 1000.0, PACING);
        assert!((plan.projected_duration - 890.0).abs() < 0.5);
        assert!((1.09..1.12).contains(&plan.speed));
    }

    #[test]
    fn silent_screen_activity_is_fast_forwarded_and_still_silence_is_cut() {
        let c = silence_candidates(&[(10.0, 22.0), (30.0, 34.0)], 60.0, 0.0, 0.0, |s, _| {
            if s < 20.0 { 0.5 } else { 0.0 }
        });
        let plan = EditPlan::new(c, 30, 60.0, PACING);
        assert_eq!(plan.spans.len(), 4, "{:?}", plan.spans);
        assert_eq!(
            plan.spans[1],
            Span {
                start: 300,
                end: 660,
                rate: 8
            }
        );
        assert!((plan.projected_duration - (60.0 - 12.0 - 4.0 + 1.5)).abs() < 1e-9);
    }

    #[test]
    fn editing_approval_in_saved_plan_changes_the_cut() {
        let c = silence_candidates(&[(2.0, 4.0)], 10.0, 0.0, 0.0, |_, _| 0.0);
        let plan = EditPlan::new(c, 30, 10.0, PACING);
        assert!((plan.projected_duration - 8.0).abs() < 1e-9);
        let json = serde_json::to_string(&plan)
            .unwrap()
            .replace("\"approved\":true", "\"approved\":false");
        let mut edited: EditPlan = serde_json::from_str(&json).unwrap();
        edited.rebuild();
        assert!((edited.projected_duration - 10.0).abs() < 1e-9);
    }
}
