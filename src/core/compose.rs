//! Draws a crop of a yuv420p frame onto a canvas with rounded corners, one plane at a time.
use crate::core::activity::Rect;
use crate::core::layout::Layout;
use anyhow::Result;
use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};

/// Limited-range BT.709 for #0F1722, a neutral dark slate.
const BACKGROUND: [u8; 3] = [35, 132, 125];

pub fn yuv420_len(w: u32, h: u32) -> usize {
    (w * h + 2 * (w / 2) * (h / 2)) as usize
}

pub struct Compositor {
    layout: Layout,
    src_w: u32,
    src_h: u32,
    canvas: Vec<u8>,
    scratch: Vec<u8>,
    resizer: Resizer,
    drawn: Option<Rect>,
}

/// Portion of the canvas covered by the recording and the matching source area.
fn visible(crop: &Rect, view: &crate::core::layout::PxRect, sw: f64, sh: f64) -> ([u32; 4], Rect) {
    let scale = view.w as f64 / crop.w;
    let axis = |origin: f64, src: f64, off: u32, len: u32| {
        let lo = off as f64 + (-origin * scale).max(0.0);
        let hi = off as f64 + ((src - origin) * scale).min(len as f64);
        let lo = ((lo / 2.0).round() * 2.0) as u32;
        let hi = ((hi / 2.0).round() * 2.0) as u32;
        let a = (origin + (lo - off) as f64 / scale).clamp(0.0, src - 2.0);
        let b = (origin + (hi - off) as f64 / scale).clamp(a + 2.0, src);
        (lo, hi - lo, a, b - a)
    };
    let (dx, dw, sx, sw) = axis(crop.x, sw, view.x, view.w);
    let (dy, dh, sy, sh) = axis(crop.y, sh, view.y, view.h);
    (
        [dx, dy, dw, dh],
        Rect {
            x: sx,
            y: sy,
            w: sw,
            h: sh,
        },
    )
}

impl Compositor {
    pub fn new(layout: Layout, src_w: u32, src_h: u32) -> Self {
        let canvas = vec![0; yuv420_len(layout.canvas_w, layout.canvas_h)];
        Self {
            layout,
            src_w,
            src_h,
            canvas,
            scratch: Vec::new(),
            resizer: Resizer::new(),
            drawn: None,
        }
    }

    /// Returns the composed canvas. `unchanged` means `frame` equals the previous call's frame;
    /// most screen-recording frames do, so a still camera reuses the finished canvas.
    pub fn draw(&mut self, frame: &[u8], unchanged: bool, crop: Rect) -> Result<&[u8]> {
        if unchanged && self.drawn == Some(crop) {
            return Ok(&self.canvas);
        }
        self.drawn = Some(crop);

        let (cw, ch) = (self.layout.canvas_w, self.layout.canvas_h);
        let ([dx, dy, dw, dh], area) = visible(
            &crop,
            &self.layout.view,
            self.src_w as f64,
            self.src_h as f64,
        );
        let mut src_off = 0usize;
        let mut dst_off = 0usize;
        for (plane, bg) in BACKGROUND.iter().enumerate() {
            let d = if plane == 0 { 1 } else { 2 };
            let (sw, sh) = (self.src_w / d, self.src_h / d);
            let (pw, ph) = (cw / d, ch / d);
            let src = &frame[src_off..src_off + (sw * sh) as usize];
            let dst = &mut self.canvas[dst_off..dst_off + (pw * ph) as usize];
            src_off += src.len();
            dst_off += dst.len();

            dst.fill(*bg);
            let (x, y, w, h) = (dx / d, dy / d, dw / d, dh / d);
            self.scratch.resize((w * h) as usize, 0);
            let f = d as f64;
            let opts = ResizeOptions::new()
                .resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3))
                .crop(
                    area.x / f,
                    area.y / f,
                    (area.w / f).min(sw as f64 - area.x / f),
                    (area.h / f).min(sh as f64 - area.y / f),
                );
            self.resizer.resize(
                &ImageRef::new(sw, sh, src, PixelType::U8)?,
                &mut Image::from_slice_u8(w, h, &mut self.scratch, PixelType::U8)?,
                &opts,
            )?;
            round_corners(&mut self.scratch, w, h, self.layout.radius as f64 / f, *bg);
            for (row, line) in self.scratch.chunks_exact(w as usize).enumerate() {
                let at = ((y + row as u32) * pw + x) as usize;
                dst[at..at + w as usize].copy_from_slice(line);
            }
        }
        Ok(&self.canvas)
    }
}

fn round_corners(px: &mut [u8], w: u32, h: u32, r: f64, bg: u8) {
    let n = (r.ceil() as u32).min(w / 2).min(h / 2);
    for y in 0..n {
        for x in 0..n {
            let (dx, dy) = (r - x as f64 - 0.5, r - y as f64 - 0.5);
            let cover = (r - dx.hypot(dy) + 0.5).clamp(0.0, 1.0);
            if cover >= 1.0 {
                continue;
            }
            for (cx, cy) in [
                (x, y),
                (w - 1 - x, y),
                (x, h - 1 - y),
                (w - 1 - x, h - 1 - y),
            ] {
                let p = &mut px[(cy * w + cx) as usize];
                *p = (*p as f64 * cover + bg as f64 * (1.0 - cover)).round() as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::camera::Camera;
    use crate::core::layout::{Format, layout_for};

    /// Left half luma 60, right half luma 200.
    fn split_frame(w: u32, h: u32) -> Vec<u8> {
        let mut f = vec![128u8; yuv420_len(w, h)];
        for y in 0..h {
            for x in 0..w {
                f[(y * w + x) as usize] = if x < w / 2 { 60 } else { 200 };
            }
        }
        f
    }

    #[test]
    fn overview_letterboxes_and_crop_fills_the_view() {
        let (w, h) = (1600, 1000);
        let layout = layout_for(Format::Linkedin, w, h);
        let v = layout.view;
        let frame = split_frame(w, h);
        let mut c = Compositor::new(layout.clone(), w, h);
        let luma = |c: &[u8], x: u32, y: u32| c[(y * 1080 + x) as usize];

        let whole = Camera::overview(w, h, v.w, v.h).at(0.0);
        let out = c.draw(&frame, false, whole).unwrap();
        assert_eq!(luma(out, 540, v.y + 4), BACKGROUND[0], "bar above");
        assert_eq!(luma(out, 200, v.y + v.h / 2), 60);
        assert_eq!(luma(out, 900, v.y + v.h / 2), 200);

        let crop = Rect {
            x: 900.0,
            y: 0.0,
            w: 600.0,
            h: 600.0 * v.h as f64 / v.w as f64,
        };
        let out = c.draw(&frame, true, crop).unwrap();
        assert_eq!(luma(out, 540, v.y + 4), 200, "crop fills the view");
        assert_eq!(luma(out, v.x, v.y), BACKGROUND[0], "rounded corner");
        assert_eq!(
            luma(out, 540, v.y + v.h + 10),
            BACKGROUND[0],
            "caption band"
        );
    }

    #[test]
    fn full_bleed_covers_every_pixel() {
        let (w, h) = (3840, 2160);
        let layout = layout_for(Format::Youtube, w, h);
        let crop = Camera::overview(w, h, layout.view.w, layout.view.h).at(0.0);
        let mut c = Compositor::new(layout, w, h);
        let out = c.draw(&split_frame(w, h), false, crop).unwrap();
        assert_eq!((out[0], out[1919]), (60, 200));
        assert_eq!((out[1079 * 1920], out[1080 * 1920 - 1]), (60, 200));
    }
}
