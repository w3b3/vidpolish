//! HDR (PQ / BT.2020) screen captures to SDR.
//!
//! macOS HDR captures place UI white wherever the display brightness was, so fixed-white
//! converters come out grey. The table is anchored on the white measured in the recording.
use std::fmt::Write;

const M1: f64 = 0.1593017578125;
const M2: f64 = 78.84375;
const C1: f64 = 0.8359375;
const C2: f64 = 18.8515625;
const C3: f64 = 18.6875;

/// PQ code value (0..1) to nits.
pub fn pq_to_nits(code: f64) -> f64 {
    let p = code.clamp(0.0, 1.0).powf(1.0 / M2);
    10_000.0 * ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1)
}

fn srgb_encode(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// White level in nits from 10-bit limited-range luma samples of a few frames. Uses the brightest
/// frame's 99th percentile so dark slides do not lower the estimate.
pub fn paper_white(frames: &[Vec<u16>]) -> f64 {
    let code = frames
        .iter()
        .filter(|f| !f.is_empty())
        .map(|f| {
            let mut s = f.clone();
            let k = s.len() * 99 / 100;
            *s.select_nth_unstable(k).1
        })
        .max()
        .unwrap_or(573);
    pq_to_nits((code as f64 - 64.0) / 876.0).clamp(80.0, 1000.0)
}

/// 3D LUT (`.cube`) from PQ BT.2020 RGB to sRGB-encoded BT.709 RGB.
pub fn pq_to_sdr_cube(white_nits: f64) -> String {
    const N: usize = 49;
    let lin: Vec<f64> = (0..N)
        .map(|i| pq_to_nits(i as f64 / (N - 1) as f64) / white_nits)
        .collect();
    let mut out = format!("LUT_3D_SIZE {N}\n");
    for b in &lin {
        for g in &lin {
            for r in &lin {
                let rgb = [
                    1.660491 * r - 0.587641 * g - 0.072850 * b,
                    -0.124550 * r + 1.132900 * g - 0.008349 * b,
                    -0.018151 * r - 0.100579 * g + 1.118730 * b,
                ];
                let [r, g, b] = rgb.map(srgb_encode);
                let _ = writeln!(out, "{r:.6} {g:.6} {b:.6}");
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_reference_points() {
        assert!((pq_to_nits(1.0) - 10_000.0).abs() < 1.0);
        assert!((pq_to_nits(0.5081) - 100.0).abs() < 1.0);
        assert!(pq_to_nits(0.0) < 1e-6);
    }

    #[test]
    fn paper_white_ignores_dark_frames_and_specks() {
        let bright: Vec<u16> = std::iter::repeat_n(520, 990).chain([900; 5]).collect();
        let white = paper_white(&[vec![100; 1000], bright]);
        assert!((white - pq_to_nits((520.0 - 64.0) / 876.0)).abs() < 1e-6);
    }

    #[test]
    fn cube_is_complete_and_ends_white() {
        let cube = pq_to_sdr_cube(200.0);
        assert_eq!(cube.lines().count(), 1 + 49 * 49 * 49);
        assert_eq!(cube.lines().nth(1), Some("0.000000 0.000000 0.000000"));
        assert_eq!(cube.lines().last(), Some("1.000000 1.000000 1.000000"));
    }
}
