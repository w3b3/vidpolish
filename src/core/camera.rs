//! Virtual camera: decides which part of a wide screen recording a vertical viewport shows.
//!
//! Three framings: wide (as much of the screen as is changing), full height (a page scrolls or
//! loads) and close (typing, clicking, a form). Videos open on the whole screen. A shot is framed
//! for all the activity it covers and lined up with the text column it is about, so the camera
//! moves once per topic and does not slice lines in half.
use crate::core::activity::{ActivityTrack, Rect};
use crate::core::timeline::Timeline;

const WINDOW: f64 = 0.5;
const MIN_SHOT: f64 = 2.5;
const SETTLE: f64 = 1.5;
const EASE: f64 = 0.8;
/// Motion that never leaves a spot this wide (share of the source width, two analysis cells) is a
/// spinner or an animated icon. Typing and pointing travel.
const SPOT: f64 = 0.051;
/// Activity must stay inside this share of the crop, otherwise the camera reframes.
const SAFE: f64 = 0.75;

#[derive(Debug, Clone)]
pub struct Camera {
    /// `(output time the framing is due, crop rect in source pixels)`; crops share one aspect ratio.
    pub shots: Vec<(f64, Rect)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Level {
    Wide,
    Tall,
    Close,
}

#[derive(Clone)]
struct Shot {
    start: f64,
    level: Level,
    focus: Rect,
}

struct Framer {
    src_w: f64,
    src_h: f64,
    aspect: f64,
    close_w: f64,
}

impl Framer {
    fn overview(&self) -> Rect {
        let w = self.src_w.max(self.src_h * self.aspect);
        let h = w / self.aspect;
        Rect {
            x: (self.src_w - w) / 2.0,
            y: (self.src_h - h) / 2.0,
            w,
            h,
        }
    }

    fn tall_w(&self) -> f64 {
        self.src_h * self.aspect
    }

    fn close_need(&self, b: &Rect) -> f64 {
        (b.w / SAFE).max(b.h / SAFE * self.aspect)
    }

    /// Tightest framing that holds `b`.
    fn level(&self, b: &Rect) -> Level {
        let gains = |w: f64| w <= self.src_w * 0.85;
        if gains(self.close_w)
            && self.close_w <= self.tall_w()
            && self.close_need(b) <= self.close_w * 1.2
        {
            Level::Close
        } else if gains(self.tall_w()) && b.w <= self.tall_w() * 0.98 {
            Level::Tall
        } else {
            Level::Wide
        }
    }

    /// `column` is the extent of the text block the shot is about, if known.
    fn crop(&self, shot: &Shot, column: Option<(f64, f64)>) -> Rect {
        let (mut cx, cy) = shot.focus.center();
        let mut w = match shot.level {
            // Leave out the parts of the screen that never change, unless that gains little or
            // would cut into the text.
            Level::Wide => {
                let (l, r) = column.unwrap_or((shot.focus.x, shot.focus.x));
                let l = l.min(shot.focus.x);
                let r = r.max(shot.focus.x + shot.focus.w);
                let w = ((r - l) / 0.94).max(self.tall_w());
                if w > self.src_w * 0.85 {
                    return self.overview();
                }
                cx = (l + r) / 2.0;
                w
            }
            Level::Tall => self.tall_w(),
            Level::Close => self.close_w.max(self.close_need(&shot.focus)),
        };
        let pad = 0.03;
        if let Some((l, r)) = column.filter(|_| shot.level != Level::Wide) {
            // Widen a little when that is all it takes to show complete lines.
            let whole = (r - l) / (1.0 - 2.0 * pad);
            if whole > w && whole <= (w * 1.35).min(self.tall_w()) {
                w = whole;
            }
        }
        let h = w / self.aspect;
        let x = match column {
            _ if shot.level == Level::Wide => cx - w / 2.0,
            Some((l, r)) if r - l <= w => (l + r - w) / 2.0,
            // Longer than the view: show line starts as long as the action stays visible.
            Some((l, _)) if shot.focus.x + shot.focus.w <= l + w * (1.0 - 2.0 * pad) => l - w * pad,
            _ => cx - w / 2.0,
        };
        Rect {
            x: x.clamp(0.0, (self.src_w - w).max(0.0)),
            y: if h >= self.src_h {
                (self.src_h - h) / 2.0
            } else {
                (cy - h / 2.0).clamp(0.0, self.src_h - h)
            },
            w,
            h,
        }
    }
}

impl Camera {
    pub fn overview(src_w: u32, src_h: u32, view_w: u32, view_h: u32) -> Self {
        let f = Framer {
            src_w: src_w as f64,
            src_h: src_h as f64,
            aspect: view_w as f64 / view_h as f64,
            close_w: f64::INFINITY,
        };
        Self {
            shots: vec![(0.0, f.overview())],
        }
    }

    pub fn follow(
        track: &ActivityTrack,
        timeline: &Timeline,
        (src_w, src_h): (u32, u32),
        (view_w, view_h): (u32, u32),
    ) -> Self {
        let (sw, sh) = (src_w as f64, src_h as f64);
        let f = Framer {
            src_w: sw,
            src_h: sh,
            aspect: view_w as f64 / view_h as f64,
            // ~0.85 canvas px per source px keeps Retina UI text readable on a phone.
            close_w: (view_w as f64 / 0.85).max(sw * 0.36),
        };

        let n = (timeline.duration() / WINDOW).ceil() as usize;
        let boxes: Vec<Option<Rect>> = (0..n)
            .map(|i| {
                let t = i as f64 * WINDOW;
                let cells =
                    track.cells_between(timeline.source_at(t), timeline.source_at(t + WINDOW));
                track.focus_box(&cells, sw, sh)
            })
            .collect();

        let shots = group_shots(&f, &boxes);
        Self {
            shots: shots
                .iter()
                .map(|s| {
                    let t = timeline.source_at(s.start + 0.5);
                    (
                        s.start,
                        f.crop(s, track.content_column(t, &s.focus, sw, sh)),
                    )
                })
                .collect(),
        }
    }

    /// Crop rectangle at output time `t`, eased around shot changes.
    pub fn at(&self, t: f64) -> Rect {
        let i = self
            .shots
            .partition_point(|s| s.0 - EASE / 2.0 <= t)
            .saturating_sub(1);
        let (start, to) = self.shots[i];
        if i == 0 {
            return to;
        }
        let k = ((t - (start - EASE / 2.0)) / EASE).clamp(0.0, 1.0);
        let k = k * k * k * (k * (k * 6.0 - 15.0) + 10.0);
        let from = self.shots[i - 1].1;
        let mix = |a: f64, b: f64| a + (b - a) * k;
        Rect {
            x: mix(from.x, to.x),
            y: mix(from.y, to.y),
            w: mix(from.w, to.w),
            h: mix(from.h, to.h),
        }
    }
}

fn group_shots(f: &Framer, boxes: &[Option<Rect>]) -> Vec<Shot> {
    let mut shots = vec![Shot {
        start: 0.0,
        level: Level::Wide,
        focus: f.overview(),
    }];
    // Close activity that does not belong to the current shot; it becomes one if it lasts.
    let mut pending: Option<(f64, Rect)> = None;

    for (i, b) in boxes.iter().enumerate() {
        let t = i as f64 * WINDOW;
        if let Some(b) = b {
            let level = f.level(b);
            let cur = shots.last_mut().expect("never empty");
            let joined = cur.focus.union(b);
            if level != Level::Close {
                // Page change, scroll or window switch.
                pending = None;
                if cur.level == level && f.level(&joined) == level {
                    cur.focus = joined;
                } else if cur.level != level || level == Level::Tall {
                    shots.push(Shot {
                        start: t,
                        level,
                        focus: *b,
                    });
                }
                continue;
            }
            if cur.level == Level::Close && f.level(&joined) == Level::Close {
                cur.focus = joined;
                pending = None;
                continue;
            }
            pending = match pending {
                Some((since, p)) if f.level(&p.union(b)) == Level::Close => {
                    Some((since, p.union(b)))
                }
                _ => Some((t, *b)),
            };
        }
        if let Some((since, focus)) = pending
            && t + WINDOW - since >= SETTLE
            && focus.w.max(focus.h) > f.src_w * SPOT
        {
            shots.push(Shot {
                start: since,
                level: Level::Close,
                focus,
            });
            pending = None;
        }
    }

    // A shot too short to read is skipped: the previous framing simply holds.
    let end = boxes.len() as f64 * WINDOW;
    let mut kept: Vec<Shot> = Vec::new();
    for (i, s) in shots.iter().enumerate() {
        let next = shots.get(i + 1).map_or(end, |n| n.start);
        let gap_ok = kept.last().is_none_or(|p| s.start - p.start >= MIN_SHOT);
        if kept.is_empty() || (next - s.start >= MIN_SHOT && gap_ok) {
            kept.push(s.clone());
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::activity::testing::track;
    use crate::core::timeline::Span;

    const SRC: (u32, u32) = (3200, 2000);
    const VIEW: (u32, u32) = (1032, 1000);

    fn realtime(secs: u64) -> Timeline {
        Timeline::new(
            &[Span {
                start: 0,
                end: secs * 30,
                rate: 1,
            }],
            30.0,
            1.0,
        )
    }

    fn contains(r: &Rect, x: f64, y: f64) -> bool {
        x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h
    }

    #[test]
    fn zooms_into_typing_and_pulls_back_on_page_change() {
        // Typing bottom-right from 5s to 12s, full page change at 15s.
        let tr = track(20.0, |t| {
            if (5.0..12.0).contains(&t) {
                Some((240 + (t * 4.0) as usize % 30, 160, 3, 6))
            } else if (15.0..15.4).contains(&t) {
                Some((0, 0, 320, 200))
            } else {
                None
            }
        });
        let cam = Camera::follow(&tr, &realtime(20), SRC, VIEW);
        assert_eq!(cam.at(2.0).w, 3200.0, "starts on the whole screen");
        let typing = cam.at(9.0);
        assert!(typing.w < 1400.0, "zoomed in: {typing:?}");
        assert!(contains(&typing, 2550.0, 1630.0), "{typing:?}");
        assert_eq!(cam.at(18.0).w, 3200.0, "pulled back");
    }

    #[test]
    fn wide_shots_keep_line_starts() {
        let f = Framer {
            src_w: 3200.0,
            src_h: 2000.0,
            aspect: 1.0,
            close_w: 1200.0,
        };
        let shot = Shot {
            start: 0.0,
            level: Level::Wide,
            focus: Rect {
                x: 700.0,
                y: 0.0,
                w: 1900.0,
                h: 1500.0,
            },
        };
        let trimmed = f.crop(&shot, Some((500.0, 2600.0)));
        assert!(trimmed.w < 2400.0 && trimmed.x < 500.0, "{trimmed:?}");
        assert_eq!(f.crop(&shot, Some((40.0, 3150.0))), f.overview());
    }

    #[test]
    fn small_moves_do_not_move_the_camera_and_crop_stays_on_screen() {
        let tr = track(20.0, |t| Some((20 + ((t * 7.0) as usize % 60), 20, 4, 5)));
        let cam = Camera::follow(&tr, &realtime(20), SRC, VIEW);
        assert!(cam.shots.len() <= 2, "{:?}", cam.shots);
        for (_, r) in cam.shots.iter().filter(|s| s.1.w < 3200.0) {
            assert!(r.x >= 0.0 && r.y >= 0.0 && r.x + r.w <= 3200.0 && r.y + r.h <= 2000.0);
        }
    }

    #[test]
    fn webcam_style_constant_motion_is_ignored() {
        let tr = track(30.0, |_| Some((270, 140, 40, 50)));
        let cam = Camera::follow(&tr, &realtime(30), SRC, VIEW);
        assert_eq!(cam.shots.len(), 1);
    }

    #[test]
    fn an_icon_animating_in_place_does_not_attract_the_camera() {
        // A 16 px avatar that moves 2 s out of every 6: too rarely to count as constant motion.
        let tr = track(40.0, |t| (t % 6.0 > 4.0).then_some((0, 8, 16, 16)));
        let cam = Camera::follow(&tr, &realtime(40), SRC, VIEW);
        assert_eq!(cam.shots.len(), 1, "{:?}", cam.shots);
    }

    #[test]
    fn easing_is_continuous() {
        let tr = track(20.0, |t| {
            (t > 6.0).then_some((10 + (t * 9.0) as usize % 40, 20, 4, 5))
        });
        let cam = Camera::follow(&tr, &realtime(20), SRC, VIEW);
        assert!(cam.shots.len() >= 2);
        let mut prev = cam.at(0.0);
        for i in 1..600 {
            let r = cam.at(i as f64 / 30.0);
            assert!((r.w - prev.w).abs() < 200.0, "jump at frame {i}");
            prev = r;
        }
    }
}
