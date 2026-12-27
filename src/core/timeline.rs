//! Maps source time to output time once cuts, fast-forwards and the global speedup are applied.
use serde::{Deserialize, Serialize};

/// Source frames `[start, end)` played at `rate`x. `rate == 1` is normal speech; `rate > 1` is a
/// silent stretch where the screen kept changing, played fast and muted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub start: u64,
    pub end: u64,
    pub rate: u32,
}

impl Span {
    /// Length in frames before the global speedup.
    pub fn played_frames(&self) -> f64 {
        self.end.saturating_sub(self.start) as f64 / self.rate.max(1) as f64
    }
}

#[derive(Debug, Clone)]
pub struct Timeline {
    /// `(source_start, source_end, output_start, output_end)` in seconds.
    pieces: Vec<(f64, f64, f64, f64)>,
}

impl Timeline {
    pub fn new(spans: &[Span], fps: f64, speed: f64) -> Self {
        let mut out = 0.0;
        let pieces = spans
            .iter()
            .filter(|s| s.end > s.start)
            .map(|s| {
                let start = out;
                out += s.played_frames() / fps / speed;
                (s.start as f64 / fps, s.end as f64 / fps, start, out)
            })
            .collect();
        Self { pieces }
    }

    pub fn duration(&self) -> f64 {
        self.pieces.last().map_or(0.0, |p| p.3)
    }

    /// Source time shown at output time `t`.
    pub fn source_at(&self, t: f64) -> f64 {
        let i = self
            .pieces
            .partition_point(|p| p.3 <= t)
            .min(self.pieces.len().saturating_sub(1));
        let Some(&(s0, s1, o0, o1)) = self.pieces.get(i) else {
            return 0.0;
        };
        let frac = ((t - o0) / (o1 - o0).max(1e-9)).clamp(0.0, 1.0);
        s0 + frac * (s1 - s0)
    }

    /// ffmpeg `setpts` expression. Frames inside a cut collapse onto the cut point instead of being
    /// dropped: screen captures are VFR, so the last frame before a kept range is often the only one
    /// that shows what is on screen when the range starts.
    pub fn setpts_expr(&self) -> String {
        let mut leaves: Vec<(f64, String)> = Vec::new();
        let mut prev_end = 0.0;
        for &(s0, s1, o0, o1) in &self.pieces {
            if s0 > prev_end + 1e-9 {
                leaves.push((s0, format!("{o0:.6}")));
            }
            let slope = (o1 - o0) / (s1 - s0);
            leaves.push((s1, format!("{:.6}+T*{slope:.9}", o0 - s0 * slope)));
            prev_end = s1;
        }
        leaves.push((f64::INFINITY, format!("{:.6}", self.duration() + 1.0)));
        format!("({})/TB", balanced_if(&leaves))
    }
}

/// Balanced so nesting stays logarithmic: ffmpeg's parser rejects deep linear chains.
fn balanced_if(leaves: &[(f64, String)]) -> String {
    if leaves.len() == 1 {
        return leaves[0].1.clone();
    }
    let mid = leaves.len() / 2;
    format!(
        "if(lt(T,{:.6}),{},{})",
        leaves[mid - 1].0,
        balanced_if(&leaves[..mid]),
        balanced_if(&leaves[mid..])
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: u64, end: u64, rate: u32) -> Span {
        Span { start, end, rate }
    }

    #[test]
    fn maps_cuts_fast_forward_and_speed() {
        // 0-1s kept, 1-2s cut, 2-6s at 4x, 6-7s kept; everything at 1.25x.
        let tl = Timeline::new(
            &[span(0, 30, 1), span(60, 180, 4), span(180, 210, 1)],
            30.0,
            1.25,
        );
        assert!((tl.duration() - 3.0 / 1.25).abs() < 1e-9);
        assert!((tl.source_at(0.4) - 0.5).abs() < 1e-9);
        assert!((tl.source_at(1.2) - 4.0).abs() < 1e-9);
        assert!((tl.source_at(2.0) - 6.5).abs() < 1e-9);
        assert!((tl.source_at(99.0) - 7.0).abs() < 1e-9);
    }

    #[test]
    fn setpts_nesting_stays_logarithmic() {
        let spans: Vec<Span> = (0..400).map(|i| span(i * 20, i * 20 + 10, 1)).collect();
        let expr = Timeline::new(&spans, 30.0, 1.2).setpts_expr();
        let (mut depth, mut max) = (0i32, 0i32);
        for c in expr.chars() {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            max = max.max(depth);
        }
        assert_eq!(depth, 0);
        assert!(max < 16, "max depth {max}");
    }
}
