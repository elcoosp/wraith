//! celab: A/B lab for the cel-art preset.
//!
//! celab <input.png> <outdir> [name:key=val,key=val ...]
//! Every variant starts from `ContentPreset::CelArt`; `key=val` pairs override
//! single knobs. Writes <name>.svg, <name>.diff.png (heatmap), prints a metrics row.

use std::path::Path;
use wraith_core::settings::{ColorSettings, Colors, LineworkPolicy, Gradients, Mode, ContentPreset, Minify};
use wraith_core::{Settings, convert};

fn srgb_lin(c: f32) -> f32 {
    let c = c / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}
fn oklab(p: [u8; 3]) -> [f32; 3] {
    let (r, g, b) = (
        srgb_lin(f32::from(p[0])),
        srgb_lin(f32::from(p[1])),
        srgb_lin(f32::from(p[2])),
    );
    let l = (0.412_221_47 * r + 0.536_332_54 * g + 0.051_445_99 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_04 * l + 0.782_771_8 * m - 0.808_675_8 * s,
    ]
}

/// Applies key-value overrides to a  instance.
///
/// # Panics
/// Panics if  fails to parse as the expected type (f32, u8, or bool).
/// Caller should validate inputs before calling.
pub fn apply(c: &mut ColorSettings, k: &str, v: &str) {
    let f = || v.parse::<f32>().unwrap();
    let u = || v.parse::<u8>().unwrap();
    let b = || v == "1" || v == "true";
    match k {
        "colors" => c.max_colors = Colors::Max(u()),
        "merge" => c.merge_distance = f(),
        "tol" => c.tolerance_px = f(),
        "corner" => c.corner_angle_deg = f(),
        "trap" => c.trap_px = f(),
        "min_area" => c.min_area_px2 = f(),
        "smooth" => c.smooth_iters = u(),
        "blur" => c.field_blur = u(),
        "ss" => c.supersample = u(),
        "prefilter" => c.prefilter = b(),
        "local_mix" => c.local_mixture = b(),
        "edge_bands" => c.edge_bands = b(),
        "prims" => c.primitives = b(),
        "refine" => c.refine_iters = u(),
        "blotch_frac" => c.denoise.max_blotch_fraction = f(),
        "blotch_ok" => c.denoise.blotch_oklab_threshold = f(),
        "sever" => c.denoise.sever_noise_bridges = u(),
        "ink" => {
            c.linework = if b() {
                LineworkPolicy::TopInkOverlay
            } else {
                LineworkPolicy::AreaSorted
            }
        }
        "grad" => {
            c.gradients = match v {
                "off" => Gradients::Off,
                "linear" => Gradients::Linear,
                _ => Gradients::LinearRadial,
            }
        }
        _ => panic!("unknown knob {k}"),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let png = std::fs::read(&a[0]).unwrap();
    let out = Path::new(&a[1]);
    std::fs::create_dir_all(out).unwrap();
    let img = image::load_from_memory(&png).unwrap().to_rgba8();
    let (w, h) = img.dimensions();
    let mut refrgb = Vec::with_capacity((w * h * 3) as usize);
    for p in img.pixels() {
        let al = u32::from(p[3]);
        for c in 0..3 {
            refrgb.push(((u32::from(p[c]) * al + 255 * (255 - al)) / 255) as u8);
        }
    }
    let ink_ref: Vec<bool> = refrgb.chunks(3).map(|p| luma(p) < 70.0).collect();
    println!(
        "{:<22}{:>7}{:>6}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}",
        "variant", "ms", "pal", "paths", "kB", "rmse", "bad%", "dE", "dE99", "ssim", "inkIoU"
    );
    for spec in &a[2..] {
        let (name, kv) = spec.split_once(':').unwrap_or((spec.as_str(), ""));
        let mut s = Settings::new();
        s.mode = Mode::Color;
        s.color = s.color.with_preset(ContentPreset::CelArt);
        for pair in kv.split(',').filter(|x| !x.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap();
            apply(&mut s.color, k, v);
        }
        s.color = s.color.clamped();
        s.minify = Minify::Off;
        let t0 = std::time::Instant::now();
        let o = convert(&png, &s).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        std::fs::write(out.join(format!("{name}.svg")), &o.svg).unwrap();
        let ren = wraith_core::render_svg(&o.svg, w, h).unwrap();
        let n = (w * h) as usize;
        let (mut s2, mut bad) = (0f64, 0usize);
        let mut des = Vec::with_capacity(n);
        let mut heat = image::RgbImage::new(w, h);
        let (mut inter, mut uni) = (0usize, 0usize);
        for i in 0..n {
            let (r0, r1) = (&refrgb[i * 3..i * 3 + 3], &ren[i * 3..i * 3 + 3]);
            let mut mx = 0i32;
            for c in 0..3 {
                let d = i32::from(r0[c]) - i32::from(r1[c]);
                s2 += f64::from(d * d);
                mx = mx.max(d.abs());
            }
            if mx > 40 {
                bad += 1;
            }
            let (la, lb) = (oklab([r0[0], r0[1], r0[2]]), oklab([r1[0], r1[1], r1[2]]));
            let de = ((la[0] - lb[0]).powi(2) + (la[1] - lb[1]).powi(2) + (la[2] - lb[2]).powi(2))
                .sqrt();
            des.push(de);
            let ink_o = luma(r1) < 70.0;
            if ink_o && ink_ref[i] {
                inter += 1;
            }
            if ink_o || ink_ref[i] {
                uni += 1;
            }
            let t = (mx as f32 / 128.0).min(1.0);
            let px = if mx < 8 {
                [0, 0, 0]
            } else if t < 0.5 {
                [
                    (t * 2.0 * 255.0) as u8,
                    (t * 2.0 * 255.0) as u8,
                    255 - (t * 2.0 * 255.0) as u8,
                ]
            } else {
                [255, (255.0 * (1.0 - (t - 0.5) * 2.0)) as u8, 0]
            };
            heat.put_pixel((i as u32) % w, (i as u32) / w, image::Rgb(px));
        }
        heat.save(out.join(format!("{name}.diff.png"))).unwrap();
        image::RgbImage::from_raw(w, h, ren.clone())
            .unwrap()
            .save(out.join(format!("{name}.render.png")))
            .unwrap();
        des.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let de_mean = des.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        let de99 = des[(n as f64 * 0.99) as usize];
        let rmse = (s2 / (3.0 * n as f64)).sqrt();
        let m = wraith_core::compare(&refrgb, &ren, 3);
        println!(
            "{:<22}{:>7.0}{:>6}{:>8}{:>8.1}{:>8.2}{:>8.3}{:>8.4}{:>8.3}{:>8.4}{:>8.4}",
            name,
            ms,
            o.stats.palette_size,
            o.stats.path_count,
            o.svg.len() as f64 / 1024.0,
            rmse,
            bad as f64 * 100.0 / n as f64,
            de_mean,
            de99,
            m.ssim,
            inter as f64 / uni.max(1) as f64
        );
    }
}
fn luma(p: &[u8]) -> f32 {
    0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2])
}
