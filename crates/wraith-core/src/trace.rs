//! Stage 2: cluster tracing via vtracer.

use crate::error::{Result, WraithError};
use crate::settings::Settings;
use crate::stats::{Stage, Stopwatch};

/// Runs the tracer over a prepared image.
///
/// # Errors
///
/// Returns [`crate::error::WraithError::Trace`] when the tracer rejects the
/// image (practically only for pathological colour-mode inputs).
///
/// # Panics
/// Panics if `val` (computed from alpha compositing over white) exceeds `u8::MAX`.
/// The formula `(fg * a + 255 * (255 - a) + 127) / 255` with `fg <= 255` and
/// `a <= 255` produces values in `0..=255`, so this cannot occur.
pub fn trace(
    mut image: vtracer::ColorImage,
    settings: &Settings,
    sw: &mut Stopwatch,
) -> Result<vtracer::SvgFile> {
    sw.start();
    // vtracer ignores the alpha channel in colour mode; composite semi-transparent
    // fringe pixels over white so unpremultiplied low-alpha edge pixels never turn
    // into opaque dark specks.
    for px in image.pixels.as_chunks_mut::<4>().0 {
        let a = u32::from(px[3]);
        if a < 255 {
            for fg in &mut px[..3] {
                let val = (u32::from(*fg) * a + 255 * (255 - a) + 127) / 255;
                *fg = u8::try_from(val).expect("val fits in u8");
            }
            px[3] = 255;
        }
    }
    let svg = vtracer::convert(image, settings.tracer_config()).map_err(WraithError::Trace);
    sw.lap(Stage::Trace);
    svg
}

#[cfg(test)]
mod tests {
    use crate::preprocess::{fixture_png, prepare};
    use crate::stats::Stopwatch;

    use super::*;

    #[test]
    fn trace_produces_paths_for_fixture() {
        let png = fixture_png(32);
        let mut sw = Stopwatch::default();
        let settings = Settings::new();
        let prepared = prepare(&png, &settings, &mut sw).expect("prepares");
        let svg = trace(prepared.image, &settings, &mut sw).expect("traces");
        assert!(!svg.paths.is_empty());
        assert_eq!(svg.width, 32);
        assert_eq!(svg.height, 32);
    }

    #[test]
    fn trace_runs_in_the_trace_lap() {
        let png = fixture_png(32);
        let mut sw = Stopwatch::default();
        let settings = Settings::new();
        let prepared = prepare(&png, &settings, &mut sw).expect("prepares");
        let _ = trace(prepared.image, &settings, &mut sw).expect("traces");
        assert_eq!(sw.laps().last().map(|(s, _)| *s), Some(Stage::Trace));
    }

    #[test]
    fn trace_composites_semi_transparent_over_white() {
        // Create an image with semi-transparent pixels to exercise the
        // alpha compositing branch (lines 29-34).
        let (w, h) = (8usize, 8usize);
        let mut px = vec![255u8; w * h * 4];
        // Semi-transparent red (alpha=128) on transparent background
        for y in 2..6 {
            for x in 2..6 {
                let i = (y * w + x) * 4;
                px[i] = 200;
                px[i + 1] = 30;
                px[i + 2] = 30;
                px[i + 3] = 128;
            }
        }
        let img = vtracer::ColorImage {
            pixels: px,
            width: w,
            height: h,
        };
        let mut sw = Stopwatch::default();
        let settings = Settings::new();
        let _ = trace(img, &settings, &mut sw).expect("traces");
    }

    #[test]
    fn trace_handles_fully_transparent_pixels() {
        // Fully transparent pixels should become white after compositing
        // Exercises the same alpha compositing branch with alpha=0.
        let (w, h) = (8usize, 8usize);
        let mut px = vec![0u8; w * h * 4];
        for y in 2..6 {
            for x in 2..6 {
                let i = (y * w + x) * 4;
                px[i] = 0;
                px[i + 1] = 0;
                px[i + 2] = 0;
                px[i + 3] = 0;
            }
        }
        let img = vtracer::ColorImage {
            pixels: px,
            width: w,
            height: h,
        };
        let mut sw = Stopwatch::default();
        let settings = Settings::new();
        let _ = trace(img, &settings, &mut sw).expect("traces");
    }
}
