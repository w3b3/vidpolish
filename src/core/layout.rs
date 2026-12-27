//! Canvas geometry per publishing target.
use clap::ValueEnum;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    /// 1920x1080
    Youtube,
    /// 1080x1350, or 1080x1920 when the recording itself is phone-shaped
    Linkedin,
    /// 1080x1920 for Shorts, Reels and LinkedIn's full-screen feed
    Vertical,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Format::Youtube => "youtube",
            Format::Linkedin => "linkedin",
            Format::Vertical => "vertical",
        }
    }
}

/// Integer pixel box; every field is even so 4:2:0 chroma lines up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PxRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Layout {
    pub canvas_w: u32,
    pub canvas_h: u32,
    /// Where the recording is drawn.
    pub view: PxRect,
    /// Rounded-corner radius; 0 when the recording fills the canvas.
    pub radius: u32,
    /// The camera may zoom and pan inside `view`.
    pub follow: bool,
    pub caption_margin_v: u32,
    pub caption_margin_h: u32,
    pub caption_size: u32,
}

const INSET: u32 = 24;

pub fn layout_for(format: Format, src_w: u32, src_h: u32) -> Layout {
    let ratio = src_w as f64 / src_h.max(1) as f64;
    let (cw, ch) = match format {
        Format::Youtube => (1920, 1080),
        Format::Linkedin if ratio >= 0.7 => (1080, 1350),
        Format::Linkedin | Format::Vertical => (1080, 1920),
    };
    let full_bleed = (ratio / (cw as f64 / ch as f64) - 1.0).abs() < 0.015;
    let tall = ch > 1350;

    // Captions sit in a reserved band below the recording, so they never cover code. Only a
    // recording already framed for the platform (e.g. an OBS vertical scene) gets an overlay.
    let (view, margin_v) = if format == Format::Youtube || full_bleed {
        let inset = if full_bleed { 0 } else { INSET };
        let margin = match format {
            Format::Youtube => 70,
            _ if tall => 480,
            _ => 195,
        };
        (
            PxRect {
                x: inset,
                y: inset,
                w: cw - 2 * inset,
                h: ch - 2 * inset,
            },
            margin,
        )
    } else if tall {
        // LinkedIn, Shorts and Reels draw their own controls over the top and bottom.
        let phone = ratio < 0.7;
        let (y, h) = if phone { (60, 1500) } else { (220, 1130) };
        (
            PxRect {
                x: INSET,
                y,
                w: cw - 2 * INSET,
                h,
            },
            if phone { 130 } else { 340 },
        )
    } else {
        (
            PxRect {
                x: INSET,
                y: INSET,
                w: cw - 2 * INSET,
                h: 1050,
            },
            62,
        )
    };

    Layout {
        canvas_w: cw,
        canvas_h: ch,
        view,
        radius: if full_bleed { 0 } else { 18 },
        follow: format != Format::Youtube && !full_bleed && ratio >= 0.7,
        caption_margin_v: margin_v,
        caption_margin_h: if format == Format::Youtube { 160 } else { 60 },
        caption_size: if format == Format::Youtube { 56 } else { 72 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canvas_follows_platform_and_source_shape() {
        let size = |f, w, h| {
            let l = layout_for(f, w, h);
            (l.canvas_w, l.canvas_h, l.follow, l.radius == 0)
        };
        assert_eq!(size(Format::Youtube, 4096, 2304), (1920, 1080, false, true));
        assert_eq!(
            size(Format::Youtube, 2704, 1698),
            (1920, 1080, false, false)
        );
        assert_eq!(
            size(Format::Linkedin, 2704, 1698),
            (1080, 1350, true, false)
        );
        assert_eq!(
            size(Format::Linkedin, 1080, 1350),
            (1080, 1350, false, true)
        );
        assert_eq!(
            size(Format::Linkedin, 990, 1906),
            (1080, 1920, false, false)
        );
        assert_eq!(
            size(Format::Linkedin, 1080, 1920),
            (1080, 1920, false, true)
        );
    }

    #[test]
    fn captions_never_overlap_a_framed_recording() {
        for f in [Format::Linkedin, Format::Vertical] {
            for (w, h) in [(2704, 1698), (5120, 2880), (990, 1906), (1754, 1608)] {
                let l = layout_for(f, w, h);
                // Two lines at ~1.4x line height for Avenir Next.
                let caption_top = l.canvas_h - l.caption_margin_v - l.caption_size * 28 / 10;
                assert!(caption_top >= l.view.y + l.view.h, "{f:?} {w}x{h}: {l:?}");
            }
        }
    }
}
