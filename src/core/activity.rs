//! Where and when the screen changes, measured on tiny grayscale frames.

pub const ANALYSIS_WIDTH: usize = 320;
pub const ANALYSIS_FPS: f64 = 10.0;
const CELL: usize = 8;
/// Cells changing in more than this share of half-second windows are webcams, tickers, spinners.
const PERSISTENT: f64 = 0.5;
const PIXEL_DELTA: u8 = 10;
/// Contrast inside a cell that counts as content (text, icons, edges).
const INK_CONTRAST: u8 = 28;
/// Content is sampled twice a second; it is only needed to frame shots.
const INK_EVERY: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub fn union(&self, o: &Rect) -> Rect {
        let x = self.x.min(o.x);
        let y = self.y.min(o.y);
        Rect {
            x,
            y,
            w: (self.x + self.w).max(o.x + o.w) - x,
            h: (self.y + self.h).max(o.y + o.h) - y,
        }
    }
    pub fn center(&self) -> (f64, f64) {
        (self.x + self.w / 2.0, self.y + self.h / 2.0)
    }
}

#[derive(Debug, Clone, Default)]
pub struct ActivityTrack {
    width: usize,
    height: usize,
    /// Per analysis step: `(cell index, changed pixels)`, only cells that changed.
    steps: Vec<Vec<(u16, u8)>>,
    /// Which cells hold content, every `INK_EVERY` steps.
    ink: Vec<Vec<bool>>,
    /// Cells in constant motion, which say nothing about what the presenter is doing.
    persistent: Vec<bool>,
}

impl ActivityTrack {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            steps: vec![Vec::new()],
            ink: Vec::new(),
            persistent: vec![false; width.div_ceil(CELL) * height.div_ceil(CELL)],
        }
    }

    fn cols(&self) -> usize {
        self.width.div_ceil(CELL)
    }

    pub fn cell_count(&self) -> usize {
        self.cols() * self.height.div_ceil(CELL)
    }

    pub fn push(&mut self, prev: &[u8], cur: &[u8]) {
        let cols = self.cols();
        let mut counts = vec![0u8; self.cell_count()];
        for (y, (a, b)) in prev
            .chunks_exact(self.width)
            .zip(cur.chunks_exact(self.width))
            .enumerate()
        {
            for (x, (p, c)) in a.iter().zip(b).enumerate() {
                if p.abs_diff(*c) > PIXEL_DELTA {
                    counts[(y / CELL) * cols + x / CELL] += 1;
                }
            }
        }
        self.steps.push(
            counts
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(i, n)| (i as u16, *n))
                .collect(),
        );
    }

    /// Record what is on screen; call once per frame, before `push` moves on.
    pub fn observe(&mut self, frame: &[u8]) {
        if self.steps.len() % INK_EVERY != 1 {
            return;
        }
        let cols = self.cols();
        let mut lo = vec![255u8; self.cell_count()];
        let mut hi = vec![0u8; self.cell_count()];
        for (y, row) in frame.chunks_exact(self.width).enumerate() {
            for (x, p) in row.iter().enumerate() {
                let c = (y / CELL) * cols + x / CELL;
                lo[c] = lo[c].min(*p);
                hi[c] = hi[c].max(*p);
            }
        }
        self.ink.push(
            lo.iter()
                .zip(&hi)
                .map(|(l, h)| h - l > INK_CONTRAST)
                .collect(),
        );
    }

    /// Horizontal extent `(left, right)` in source pixels of the content column that `focus`
    /// sits in or next to, looking at the rows around it at source time `t`.
    pub fn content_column(
        &self,
        t: f64,
        focus: &Rect,
        src_w: f64,
        src_h: f64,
    ) -> Option<(f64, f64)> {
        let i = (t * ANALYSIS_FPS / INK_EVERY as f64) as usize;
        let ink = self.ink.get(i.min(self.ink.len().checked_sub(1)?))?;
        let (cols, rows) = (self.cols(), self.height.div_ceil(CELL));
        let cell_w = src_w * CELL as f64 / self.width as f64;
        let cell_h = src_h * CELL as f64 / self.height as f64;
        let reach = rows as f64 * 0.2;
        let top = ((focus.y / cell_h - reach).max(0.0)) as usize;
        let bottom = (((focus.y + focus.h) / cell_h + reach).ceil() as usize).min(rows);
        let filled = |c: usize| (top..bottom).filter(|r| ink[r * cols + c]).count() >= 2;

        // Columns separated by at least two empty cells.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for c in (0..cols).filter(|c| filled(*c)) {
            match runs.last_mut() {
                Some(r) if c <= r.1 + 1 => r.1 = c + 1,
                _ => runs.push((c, c + 1)),
            }
        }
        let (fx0, fx1) = (focus.x / cell_w, (focus.x + focus.w) / cell_w);
        // Positive: cells shared with the focus. Negative: distance to it.
        let overlap = |r: &(usize, usize)| (r.1 as f64).min(fx1) - (r.0 as f64).max(fx0);
        // Icons in a sidebar are not a column worth framing.
        let (a, b) = runs
            .into_iter()
            .filter(|r| r.1 - r.0 >= 4)
            .max_by(|p, q| overlap(p).total_cmp(&overlap(q)))?;
        Some((a as f64 * cell_w, (b as f64 * cell_w).min(src_w)))
    }

    /// Call after the last frame to learn which cells never rest. Needs 20 s to tell.
    pub fn finish(&mut self) {
        const WINDOW_STEPS: usize = 5;
        let windows = self.steps.len().div_ceil(WINDOW_STEPS);
        if windows < 40 {
            return;
        }
        let mut busy = vec![0usize; self.cell_count()];
        for w in self.steps.chunks(WINDOW_STEPS) {
            let mut seen: Vec<u16> = w.iter().flatten().map(|c| c.0).collect();
            seen.sort_unstable();
            seen.dedup();
            seen.iter().for_each(|c| busy[*c as usize] += 1);
        }
        let limit = windows as f64 * PERSISTENT;
        self.persistent = busy.iter().map(|b| *b as f64 > limit).collect();
    }

    fn range(&self, start: f64, end: f64) -> &[Vec<(u16, u8)>] {
        let hi = ((end * ANALYSIS_FPS).ceil().max(0.0) as usize).min(self.steps.len());
        let lo = ((start * ANALYSIS_FPS).floor().max(0.0) as usize).min(hi);
        &self.steps[lo..hi]
    }

    /// Changed pixels per cell summed over `[start, end)` source seconds, constant motion excluded.
    pub fn cells_between(&self, start: f64, end: f64) -> Vec<u32> {
        let mut sum = vec![0u32; self.cell_count()];
        for step in self.range(start, end) {
            for &(i, n) in step {
                if !self.persistent[i as usize] {
                    sum[i as usize] += n as u32;
                }
            }
        }
        sum
    }

    /// Share of the screen that changed at least once. A moving cursor stays around 1%.
    pub fn changed_share(&self, start: f64, end: f64) -> f64 {
        let cells = self.cells_between(start, end);
        cells.iter().filter(|n| **n >= 6).count() as f64 / cells.len().max(1) as f64
    }

    fn is_still(step: &[(u16, u8)]) -> bool {
        step.iter().map(|c| c.1 as u32).sum::<u32>() < 4
    }

    /// A pure screen recording rests now and then; a picture with a camera in it never does.
    pub fn includes_camera(&self) -> bool {
        let still = self.steps.iter().filter(|s| Self::is_still(s)).count();
        (still as f64) < self.steps.len() as f64 * 0.05
    }

    /// Stretches of at least `min_sec` in which nothing on screen moves.
    pub fn idle_ranges(&self, min_sec: f64) -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        let mut start = None;
        for i in 0..=self.steps.len() {
            let still = self.steps.get(i).is_some_and(|s| Self::is_still(s));
            match (still, start) {
                (true, None) => start = Some(i),
                (false, Some(s)) => {
                    let (a, b) = (s as f64 / ANALYSIS_FPS, i as f64 / ANALYSIS_FPS);
                    if b - a >= min_sec {
                        out.push((a, b));
                    }
                    start = None;
                }
                _ => {}
            }
        }
        out
    }

    /// Box holding the bulk of the activity (5th to 95th percentile per axis), in source pixels.
    pub fn focus_box(&self, cells: &[u32], src_w: f64, src_h: f64) -> Option<Rect> {
        let cols = self.cols();
        let rows = self.height.div_ceil(CELL);
        let total: u32 = cells.iter().sum();
        if total < 4 {
            return None;
        }
        let mut xs = vec![0u32; cols];
        let mut ys = vec![0u32; rows];
        for (i, n) in cells.iter().enumerate() {
            xs[i % cols] += n;
            ys[i / cols] += n;
        }
        let bounds = |hist: &[u32]| {
            let cut = total as f64 * 0.05;
            let mut acc = 0.0;
            let mut lo = 0;
            let mut hi = hist.len() - 1;
            let mut lo_set = false;
            for (i, n) in hist.iter().enumerate() {
                acc += *n as f64;
                if !lo_set && acc > cut {
                    lo = i;
                    lo_set = true;
                }
                if acc >= total as f64 - cut {
                    hi = i;
                    break;
                }
            }
            (lo as f64, (hi + 1) as f64)
        };
        let (x0, x1) = bounds(&xs);
        let (y0, y1) = bounds(&ys);
        let sx = src_w * CELL as f64 / self.width as f64;
        let sy = src_h * CELL as f64 / self.height as f64;
        let x = x0 * sx;
        let y = y0 * sy;
        Some(Rect {
            x,
            y,
            w: (x1 * sx).min(src_w) - x,
            h: (y1 * sy).min(src_h) - y,
        })
    }
}

#[cfg(test)]
pub mod testing {
    use super::*;

    /// Track of a 320x200 screen. `paint(t)` returns the `(x, y, w, h)` box that flickers at `t`.
    pub fn track(
        secs: f64,
        paint: impl Fn(f64) -> Option<(usize, usize, usize, usize)>,
    ) -> ActivityTrack {
        let (w, h) = (320, 200);
        let mut tr = ActivityTrack::new(w, h);
        let mut prev = vec![0u8; w * h];
        tr.observe(&prev);
        for i in 1..(secs * ANALYSIS_FPS) as usize {
            let mut cur = prev.clone();
            if let Some((x, y, bw, bh)) = paint(i as f64 / ANALYSIS_FPS) {
                for row in y..y + bh {
                    for px in &mut cur[row * w + x..row * w + x + bw] {
                        *px = if *px == 0 { 200 } else { 0 };
                    }
                }
            }
            tr.push(&prev, &cur);
            tr.observe(&cur);
            prev = cur;
        }
        tr.finish();
        tr
    }
}

#[cfg(test)]
mod tests {
    use super::testing::track;
    use super::*;

    #[test]
    fn finds_idle_stretches_and_focus() {
        let tr = track(10.0, |t| (t < 2.0 || t >= 7.0).then_some((160, 96, 16, 8)));
        let idle = tr.idle_ranges(1.5);
        assert_eq!(idle.len(), 1, "{idle:?}");
        assert!((idle[0].0 - 2.0).abs() < 0.11 && (idle[0].1 - 7.0).abs() < 0.11);

        let b = tr
            .focus_box(&tr.cells_between(0.0, 2.0), 3200.0, 2000.0)
            .unwrap();
        assert_eq!((b.x, b.y, b.w, b.h), (1600.0, 960.0, 160.0, 80.0));
        assert!(
            tr.focus_box(&tr.cells_between(3.0, 6.0), 3200.0, 2000.0)
                .is_none()
        );
    }

    #[test]
    fn content_column_is_the_text_block_next_to_the_cursor() {
        // Sidebar icons at x 8..16, text lines at x 100..220.
        let (w, h) = (320, 200);
        let mut f = vec![255u8; w * h];
        for y in (0..h).filter(|y| y % 8 < 4) {
            for x in (8..16).chain(100..220) {
                f[y * w + x] = if x % 3 == 0 { 0 } else { 255 };
            }
        }
        let mut tr = ActivityTrack::new(w, h);
        tr.observe(&f);
        let cursor = Rect {
            x: 2300.0,
            y: 1000.0,
            w: 40.0,
            h: 40.0,
        };
        let (a, b) = tr.content_column(0.0, &cursor, 3200.0, 2000.0).unwrap();
        assert!(
            (960.0..=1000.0).contains(&a) && (2200.0..=2240.0).contains(&b),
            "{a} {b}"
        );
    }

    #[test]
    fn content_column_is_the_one_most_of_the_activity_is_in() {
        // Sidebar at x 0..48, document at x 80..256; a scroll changes parts of both.
        let (w, h) = (320, 200);
        let mut f = vec![255u8; w * h];
        for y in (0..h).filter(|y| y % 8 < 4) {
            for x in (0..48).chain(80..256) {
                f[y * w + x] = if x % 3 == 0 { 0 } else { 255 };
            }
        }
        let mut tr = ActivityTrack::new(w, h);
        tr.observe(&f);
        let scroll = Rect {
            x: 0.0,
            y: 100.0,
            w: 1900.0,
            h: 1000.0,
        };
        let (a, b) = tr.content_column(0.0, &scroll, 3200.0, 2000.0).unwrap();
        assert!(a >= 720.0 && b >= 2500.0, "{a} {b}");
    }

    fn page_like() -> ActivityTrack {
        track(30.0, |t| (t % 5.0 < 2.0).then_some((0, 0, 200, 100)))
    }

    #[test]
    fn page_load_changes_far_more_screen_than_a_cursor() {
        let cursor = track(3.0, |t| Some(((t * 20.0) as usize, 50, 4, 5)));
        let webcam = track(30.0, |_| Some((200, 100, 100, 90)));
        assert_eq!(webcam.changed_share(5.0, 10.0), 0.0);
        assert!(webcam.includes_camera() && !page_like().includes_camera());
        let page = track(3.0, |t| (t < 1.0).then_some((0, 0, 320, 150)));
        assert!(cursor.changed_share(0.0, 3.0) < 0.02);
        assert!(page.changed_share(0.0, 3.0) > 0.5);
    }
}
