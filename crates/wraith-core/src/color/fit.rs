//! Ring fitting: corner reconstruction, TLS line snapping and error-bounded
//! Schneider cubic fitting with G1 continuity at smooth joins (prototype
//! §4.5, roadmap M1/M4).
//!
//! Non-obvious part — **chamfer reconstruction**: the iso-contour of a
//! bilinear field chamfers sharp corners. A "chamfer" is 1–3 short RDP
//! segments between two long ones with a large total turn: the rounded
//! footprint of a sharp corner. The chain is replaced by the intersection of
//! the two long segments' lines. Straight pieces (TLS deviation below
//! tolerance, chord ≥ 4 px) become exact line segments, and a corner between
//! two snapped lines moves to their intersection — restoring sharp, exact
//! corners.

use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};

use crate::color::contour::P;

/// A fitted ring segment: line, cubic, or elliptical arc to the end point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Seg {
    /// Straight line to the end point.
    Line(P),
    /// Cubic Bézier (interior controls + end point).
    Cubic(P, P, P),
    /// Elliptical arc (SVG `A` command, produced by primitive detection).
    Arc {
        /// x radius.
        rx: f64,
        /// y radius.
        ry: f64,
        /// x-axis rotation in degrees.
        rot_deg: f64,
        /// Large-arc flag.
        large_arc: bool,
        /// Sweep flag.
        sweep: bool,
        /// End point.
        p: P,
    },
}

pub(crate) fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}

pub(crate) fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}

pub(crate) fn mul(a: P, s: f64) -> P {
    [a[0] * s, a[1] * s]
}

pub(crate) fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

pub(crate) fn len(a: P) -> f64 {
    dot(a, a).sqrt()
}

pub(crate) fn unit(a: P) -> P {
    let l = len(a);
    if l < 1e-12 {
        [0.0, 0.0]
    } else {
        mul(a, 1.0 / l)
    }
}

/// Perpendicular distance from `p` to the segment `a–b`.
#[must_use]
pub fn seg_dist(p: P, a: P, b: P) -> f64 {
    let ab = sub(b, a);
    let den = dot(ab, ab);
    let t = if den < 1e-12 {
        0.0
    } else {
        (dot(sub(p, a), ab) / den).clamp(0.0, 1.0)
    };
    len(sub(p, add(a, mul(ab, t))))
}

/// Signed area of a closed ring (shoelace).
#[must_use]
pub fn area(r: &[P]) -> f64 {
    let mut s = 0.0;
    for i in 0..r.len() {
        let (a, b) = (r[i], r[(i + 1) % r.len()]);
        s += a[0] * b[1] - b[0] * a[1];
    }
    s * 0.5
}

/// Intersection of the lines through `p1–p2` and `p3–p4`, if any.
#[must_use]
pub fn line_isect(p1: P, p2: P, p3: P, p4: P) -> Option<P> {
    let (r_vec, s_vec) = (sub(p2, p1), sub(p4, p3));
    let den = r_vec[0] * s_vec[1] - r_vec[1] * s_vec[0];
    if den.abs() < 1e-9 {
        return None;
    }
    let t_val = ((p3[0] - p1[0]) * s_vec[1] - (p3[1] - p1[1]) * s_vec[0]) / den;
    Some(add(p1, mul(r_vec, t_val)))
}

/// Turn angle (radians) at `center` between segments `p1–center` and `center–p2`.
fn turn_angle(p1: P, center: P, p2: P) -> f64 {
    let (u, v) = (unit(sub(center, p1)), unit(sub(p2, center)));
    dot(u, v).clamp(-1.0, 1.0).acos()
}

/// Ring-adapted Ramer–Douglas–Peucker: returns kept indices.
fn rdp_ring(pts: &[P], eps: f64) -> Vec<usize> {
    let n = pts.len();
    if n < 4 {
        return (0..n).collect();
    }
    let far = (1..n)
        .max_by(|&a, &b| {
            len(sub(pts[a], pts[0]))
                .partial_cmp(&len(sub(pts[b], pts[0])))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[far] = true;
    for (a, b) in [(0_usize, far), (far, n)] {
        let mut st = vec![(a, b)];
        while let Some((a, b)) = st.pop() {
            if b <= a + 1 {
                continue;
            }
            let (pa, pb) = (pts[a % n], pts[b % n]);
            let (mut md, mut mi) = (0.0_f64, a);
            for i in a + 1..b {
                let d = seg_dist(pts[i % n], pa, pb);
                if d > md {
                    md = d;
                    mi = i;
                }
            }
            if md > eps {
                keep[mi % n] = true;
                st.push((a, mi));
                st.push((mi, b));
            }
        }
    }
    (0..n).filter(|&i| keep[i]).collect()
}

/// Returns the ring with chamfered corners rebuilt as sharp corners, plus a
/// per-point corner flag. `corner_rad` is the minimum turn (radians) that
/// counts as a corner.
#[must_use]
pub fn find_corners(dense: &[P], corner_rad: f64) -> (Vec<P>, Vec<bool>) {
    let chamfer_rad = corner_rad.max(0.05);
    let flag_rad = chamfer_rad + 0.1;
    let dense_len = dense.len();
    let idx = rdp_ring(dense, 0.2);
    let idx_len = idx.len();
    if idx_len < 4 {
        return (dense.to_vec(), vec![false; dense_len]);
    }
    let verts: Vec<P> = idx.iter().map(|&i| dense[i]).collect();
    let edge_len = |a: usize, b: usize| len(sub(verts[a % idx_len], verts[b % idx_len]));
    // Chamfer detection: chain verts j..j+chain_ext (each < 2 px, total < 4.5 px)
    // followed by a long segment (≥ 3 px), with a large total turn.
    let mut chamfer: Vec<Option<(P, usize)>> = vec![None; idx_len]; // (corner, chain length in verts)
    let mut used = vec![false; idx_len];
    for j in 0..idx_len {
        if used[j] {
            continue;
        }
        let pj = (j + idx_len - 1) % idx_len;
        if used[pj] || edge_len(pj, j) < 3.0 {
            continue;
        }
        for chain_ext in 1..=3_usize {
            let next_idx = (j + chain_ext) % idx_len;
            if (0..chain_ext).any(|q| edge_len(j + q, j + q + 1) >= 2.0) {
                break;
            }
            if (0..chain_ext).map(|q| edge_len(j + q, j + q + 1)).sum::<f64>() > 4.5 {
                break;
            }
            if (0..=chain_ext).any(|q| used[(j + q) % idx_len]) {
                break;
            }
            if edge_len(next_idx, next_idx + 1) < 3.0 {
                continue;
            }
            let (prev_prev, prev, curr, next) = (verts[pj], verts[j], verts[next_idx], verts[(next_idx + 1) % idx_len]);
            let ang = dot(unit(sub(prev, prev_prev)), unit(sub(next, curr)))
                .clamp(-1.0, 1.0)
                .acos();
            if ang < chamfer_rad {
                continue;
            }
            if let Some(x) = line_isect(prev_prev, prev, curr, next) {
                let mid = mul(add(prev, curr), 0.5);
                if len(sub(x, mid)) < 2.5 {
                    chamfer[j] = Some((x, chain_ext + 1));
                    for q in 0..=chain_ext {
                        used[(j + q) % idx_len] = true;
                    }
                    break;
                }
            }
        }
    }
    let mut skip_first = vec![false; idx_len];
    let mut skip_chunk = vec![false; idx_len];
    for j in 0..idx_len {
        if let Some((_, nv)) = chamfer[j] {
            // chunks j..j+nv-2 are dropped; the first point of chunk j+nv-1 too
            for q in 0..nv - 1 {
                skip_chunk[(j + q) % idx_len] = true;
            }
            skip_first[(j + nv - 1) % idx_len] = true;
        }
    }
    let mut out = Vec::with_capacity(dense_len);
    let mut cor = Vec::with_capacity(dense_len);
    for j in 0..idx_len {
        let (s0, e0) = (idx[j], idx[(j + 1) % idx_len]);
        let chunk: Vec<P> = if j + 1 < idx_len {
            dense[s0..e0].to_vec()
        } else {
            dense[s0..]
                .iter()
                .chain(dense[..e0].iter())
                .copied()
                .collect()
        };
        if let Some((x, _)) = chamfer[j] {
            out.push(x);
            cor.push(true);
        }
        if skip_chunk[j] {
            continue;
        }
        let start = usize::from(skip_first[j]);
        let is_corner = !used[j] && {
            let (prev, curr, next) = (verts[(j + idx_len - 1) % idx_len], verts[j], verts[(j + 1) % idx_len]);
            len(sub(curr, prev)) >= 3.8
                && len(sub(next, curr)) >= 3.8
                && turn_angle(prev, curr, next) >= flag_rad
        };
        for (k, p) in chunk.iter().enumerate().skip(start) {
            out.push(*p);
            cor.push(k == 0 && is_corner);
        }
    }
    (out, cor)
}

/// Binomial smoothing of the dense ring; corners stay pinned.
pub(crate) fn smooth_ring(r: &mut [P], cor: &[bool], iters: usize) {
    let ring_len = r.len();
    if ring_len < 5 {
        return;
    }
    for _ in 0..iters {
        let old = r.to_vec();
        for i in 0..ring_len {
            if cor[i] {
                continue;
            }
            let d1 = cor[(i + ring_len - 1) % ring_len] || cor[(i + 1) % ring_len];
            let d2 = cor[(i + ring_len - 2) % ring_len] || cor[(i + 2) % ring_len];
            let weight = if d1 {
                0.25
            } else if d2 {
                0.5
            } else {
                1.0
            };
            let (prev, next) = (old[(i + ring_len - 1) % ring_len], old[(i + 1) % ring_len]);
            let avg_x = (prev[0] + 2.0 * old[i][0] + next[0]) * 0.25;
            let avg_y = (prev[1] + 2.0 * old[i][1] + next[1]) * 0.25;
            r[i] = [
                old[i][0] + weight * (avg_x - old[i][0]),
                old[i][1] + weight * (avg_y - old[i][1]),
            ];
        }
    }
}

// ---- Schneider fitting -----------------------------------------------------

type Cubic = [P; 4];

fn bez(c: &Cubic, t: f64) -> P {
    let u = 1.0 - t;
    let (b0, b1, b2, b3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    [
        b0 * c[0][0] + b1 * c[1][0] + b2 * c[2][0] + b3 * c[3][0],
        b0 * c[0][1] + b1 * c[1][1] + b2 * c[2][1] + b3 * c[3][1],
    ]
}

fn bez1(c: &Cubic, t: f64) -> P {
    let one_minus_t = 1.0 - t;
    let derivs = [sub(c[1], c[0]), sub(c[2], c[1]), sub(c[3], c[2])];
    let (coeff_a, coeff_b, coeff_c) = (3.0 * one_minus_t * one_minus_t, 6.0 * one_minus_t * t, 3.0 * t * t);
    [
        coeff_a * derivs[0][0] + coeff_b * derivs[1][0] + coeff_c * derivs[2][0],
        coeff_a * derivs[0][1] + coeff_b * derivs[1][1] + coeff_c * derivs[2][1],
    ]
}

fn bez2(c: &Cubic, t: f64) -> P {
    let one_minus_t = 1.0 - t;
    let derivs = [sub(c[1], c[0]), sub(c[2], c[1]), sub(c[3], c[2])];
    let second_derivs = [sub(derivs[1], derivs[0]), sub(derivs[2], derivs[1])];
    [
        6.0 * (one_minus_t * second_derivs[0][0] + t * second_derivs[1][0]),
        6.0 * (one_minus_t * second_derivs[0][1] + t * second_derivs[1][1]),
    ]
}

fn chord_param(d: &[P]) -> Vec<f64> {
    let mut u = vec![0.0; d.len()];
    for i in 1..d.len() {
        u[i] = u[i - 1] + len(sub(d[i], d[i - 1]));
    }
    let tot = u[d.len() - 1].max(1e-12);
    for x in &mut u {
        *x /= tot;
    }
    u
}

fn gen_bezier(data: &[P], params: &[f64], tangent1: P, tangent2: P) -> Cubic {
    let num_points = data.len();
    let (p0, p3) = (data[0], data[num_points - 1]);
    let (mut c00, mut c01, mut c11, mut x0, mut x1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..num_points {
        let t = params[i];
        let s = 1.0 - t;
        let (b0, b1, b2, b3) = (s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
        let a1 = mul(tangent1, b1);
        let a2 = mul(tangent2, b2);
        c00 += dot(a1, a1);
        c01 += dot(a1, a2);
        c11 += dot(a2, a2);
        let tmp = sub(data[i], add(mul(p0, b0 + b1), mul(p3, b2 + b3)));
        x0 += dot(a1, tmp);
        x1 += dot(a2, tmp);
    }
    let det = c00 * c11 - c01 * c01;
    let (mut al, mut ar) = if det.abs() > 1e-12 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (0.0, 0.0)
    };
    let seg = len(sub(p3, p0));
    // Near-parallel end tangents yield tiny det = c00*c11 - c01^2 and huge
    // positive alpha (thousands of pixels on a 1px chord), shooting needle
    // spikes out of smooth segments. Fall back to symmetric 1/3 chord handles
    // whenever alpha is negative or exceeds 3x chord length.
    if al < 1e-6 * seg || ar < 1e-6 * seg || al > seg * 3.0 || ar > seg * 3.0 {
        al = seg / 3.0;
        ar = seg / 3.0;
    }
    [p0, add(p0, mul(tangent1, al)), add(p3, mul(tangent2, ar)), p3]
}

fn max_err(data: &[P], cubic: &Cubic, params: &[f64]) -> (f64, usize) {
    let (mut max_err_val, mut max_err_idx) = (0.0, data.len() / 2);
    for i in 1..data.len() - 1 {
        let diff = sub(bez(cubic, params[i]), data[i]);
        let e = dot(diff, diff);
        if e > max_err_val {
            max_err_val = e;
            max_err_idx = i;
        }
    }
    (max_err_val, max_err_idx)
}

fn reparam(d: &[P], u: &[f64], c: &Cubic) -> Vec<f64> {
    d.iter()
        .zip(u)
        .map(|(p, &t)| {
            let q = sub(bez(c, t), *p);
            let (q1, q2) = (bez1(c, t), bez2(c, t));
            let num = dot(q, q1);
            let den = dot(q1, q1) + dot(q, q2);
            if den.abs() < 1e-12 {
                t
            } else {
                (t - num / den).clamp(0.0, 1.0)
            }
        })
        .collect()
}

/// Schneider fit of one open piece, splitting recursively until the max
/// squared error is within `e2` (the error bound is the whole point: the
/// smoothness/fidelity trade-off is a *guarantee*, not a heuristic).
fn fit_cubic(data: &[P], tangent1: P, tangent2: P, error_bound: f64, out: &mut Vec<Cubic>) {
    let num_points = data.len();
    if num_points < 2 {
        return;
    }
    if num_points == 2 {
        let dist = len(sub(data[1], data[0])) / 3.0;
        out.push([
            data[0],
            add(data[0], mul(tangent1, dist)),
            add(data[1], mul(tangent2, dist)),
            data[1],
        ]);
        return;
    }
    let mut params = chord_param(data);
    let mut cubic = gen_bezier(data, &params, tangent1, tangent2);
    let (mut max_err_val, mut split_idx) = max_err(data, &cubic, &params);
    if max_err_val < error_bound {
        out.push(cubic);
        return;
    }
    if max_err_val < error_bound * 16.0 {
        for _ in 0..5 {
            params = reparam(data, &params, &cubic);
            cubic = gen_bezier(data, &params, tangent1, tangent2);
            let r = max_err(data, &cubic, &params);
            max_err_val = r.0;
            split_idx = r.1;
            if max_err_val < error_bound {
                out.push(cubic);
                return;
            }
        }
    }
    let split_idx = split_idx.clamp(1, num_points - 2);
    let center_tangent = unit(sub(data[split_idx - 1], data[split_idx + 1]));
    fit_cubic(&data[..=split_idx], tangent1, center_tangent, error_bound, out);
    fit_cubic(&data[split_idx..], mul(center_tangent, -1.0), tangent2, error_bound, out);
}

/// Point `dist` pixels away from `ring[i]` along `dir` (±1), wrapping.
fn arc_pt(ring: &[P], i: usize, dir: isize, dist: f64) -> P {
    let n = isize::try_from(ring.len()).expect("ring length fits in isize");
    let mut acc = 0.0;
    let mut j = isize::try_from(i).expect("index fits in isize");
    for _ in 0..n {
        let nj = (j + dir).rem_euclid(n);
        acc += len(sub(ring[usize::try_from(nj).expect("nj fits in usize")], ring[usize::try_from(j).expect("j fits in usize")]));
        j = nj;
        if acc >= dist {
            break;
        }
    }
    ring[usize::try_from(j).expect("j fits in usize")]
}

/// Total-least-squares line through `pts`: (centroid, unit direction, max
/// deviation).
///
/// # Panics
///
/// Panics if `pts.len()` exceeds `u32::MAX`.
#[must_use]
pub fn tls_line(pts: &[P]) -> (P, P, f64) {
    // Number of points fits in u32, so cast via u32 to f64 is exact
    let num_pts = f64::from(u32::try_from(pts.len()).expect("pts.len() fits in u32"));
    let centroid = [
        pts.iter().map(|p| p[0]).sum::<f64>() / num_pts,
        pts.iter().map(|p| p[1]).sum::<f64>() / num_pts,
    ];
    let (mut sum_sq_x, mut sum_xy, mut sum_sq_y) = (0.0, 0.0, 0.0);
    for p in pts {
        let (dx, dy) = (p[0] - centroid[0], p[1] - centroid[1]);
        sum_sq_x += dx * dx;
        sum_xy += dx * dy;
        sum_sq_y += dy * dy;
    }
    let theta = 0.5 * (2.0 * sum_xy).atan2(sum_sq_x - sum_sq_y);
    let direction = [theta.cos(), theta.sin()];
    let max_dev = pts
        .iter()
        .map(|p| {
            let v = sub(*p, centroid);
            (v[0] * direction[1] - v[1] * direction[0]).abs()
        })
        .fold(0.0, f64::max);
    (centroid, direction, max_dev)
}

/// Least-squares sagitta of `pts` about their TLS line: fits the signed
/// residual `r(s) = α·s² + β·s + γ` against arc position `s` and returns
/// `|α|·L²/4`, the bow a circular arc of that run would have. Straight but
/// noisy edges have α≈0; arcs have a bow that grows with run length.
fn bow(pts: &[P], centroid: P, direction: P) -> f64 {
    let [dir_x, dir_y] = direction;
    let normal = [-dir_y, dir_x];
    // Number of points fits in u32, so cast via u32 to f64 is exact
    let num_pts = f64::from(u32::try_from(pts.len()).expect("pts.len() fits in u32"));
    let (mut sum_s, mut sum_s_sq, mut sum_s_cb, mut sum_s_4th) = (0.0, 0.0, 0.0, 0.0);
    let (mut sum_r, mut sum_r_s, mut sum_r_s2) = (0.0, 0.0, 0.0);
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for p in pts {
        let v = sub(*p, centroid);
        let (s, r) = (dot(v, direction), dot(v, normal));
        lo = lo.min(s);
        hi = hi.max(s);
        sum_s += s;
        sum_s_sq += s * s;
        sum_s_cb += s * s * s;
        sum_s_4th += s * s * s * s;
        sum_r += r;
        sum_r_s += r * s;
        sum_r_s2 += r * s * s;
    }
    let a = [[num_pts, sum_s, sum_s_sq], [sum_s, sum_s_sq, sum_s_cb], [sum_s_sq, sum_s_cb, sum_s_4th]];
    let det3 = |mat: [[f64; 3]; 3]| {
        let [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = mat;
        m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20)
            + m02 * (m10 * m21 - m11 * m20)
    };
    let dd = det3(a);
    if dd.abs() < 1e-12 {
        return 0.0;
    }
    let ma = [[num_pts, sum_s, sum_r], [sum_s, sum_s_sq, sum_r_s], [sum_s_sq, sum_s_cb, sum_r_s2]];
    let alpha = det3(ma) / dd;
    let length = hi - lo;
    alpha.abs() * length * length / 4.0
}

/// Detects maximal straight runs of a ring and pins their end points as
/// cuts, so [`fit_ring`] snaps each run to its TLS line and rebuilds the
/// corners between runs as exact line intersections.
pub(crate) fn snap_straight_runs(ring: &[P], cor: &mut [bool], line_tol: f64) -> Vec<bool> {
    const MIN_LEN: f64 = 8.5;
    let ring_len = ring.len();
    let mut run_start = vec![false; ring_len];
    if ring_len < 12 {
        return run_start;
    }
    let ok = |start_idx: usize, len_pts: usize| -> bool {
        let pts: Vec<P> = (0..=len_pts).map(|k| ring[(start_idx + k) % ring_len]).collect();
        let (centroid, direction, dev) = tls_line(&pts);
        dev < line_tol && bow(&pts, centroid, direction) < 0.45 * line_tol
    };
    let arc_len = |start_idx: usize, len_pts: usize| -> f64 {
        (0..len_pts)
            .map(|k| len(sub(ring[(start_idx + k + 1) % ring_len], ring[(start_idx + k) % ring_len])))
            .sum()
    };
    let start = cor.iter().position(|&c| c).unwrap_or(0);
    let mut off = 0_usize;
    while off + 3 < ring_len {
        let start_idx = (start + off) % ring_len;
        let max_len = (ring_len - 1 - off).min(ring_len - 2);
        let mut limit = max_len;
        for k in 1..=max_len {
            if cor[(start_idx + k) % ring_len] {
                limit = k;
                break;
            }
        }
        if limit < 3 || !ok(start_idx, 3) {
            off += 1;
            continue;
        }
        let (mut good, mut step) = (3_usize, 4_usize);
        while good + step <= limit && ok(start_idx, good + step) {
            good += step;
            step *= 2;
        }
        let (mut lo, mut hi) = (good, (good + step).min(limit + 1));
        while hi - lo > 1 {
            let mid = usize::midpoint(lo, hi);
            if ok(start_idx, mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let good = lo;
        if arc_len(start_idx, good) >= MIN_LEN {
            cor[start_idx] = true;
            cor[(start_idx + good) % ring_len] = true;
            run_start[start_idx] = true;
            off += good;
        } else {
            off += (good / 2).max(1);
        }
    }
    run_start
}

/// Fits one closed ring into straight lines and cubic Bézier curves.
#[must_use]
pub fn fit_ring(ring: &[P], corner: &[bool], tol: f64) -> (P, Vec<Seg>) {
    fit_ring_ex(ring, corner, tol, &vec![false; ring.len()], tol)
}

/// [`fit_ring`] with forced-line pieces: a piece that starts at an index
/// flagged in `run_start` snaps to its TLS line under `line_tol` instead of
/// `tol`.
#[must_use]
pub(crate) fn fit_ring_ex(
    ring: &[P],
    corner: &[bool],
    tol: f64,
    run_start: &[bool],
    line_tol: f64,
) -> (P, Vec<Seg>) {
    let n = ring.len();
    let mut cuts: Vec<usize> = (0..n).filter(|&i| corner[i]).collect();
    let smooth_cut = cuts.is_empty();
    if smooth_cut {
        cuts = vec![0, n / 2];
    }
    let nc = cuts.len();
    // Pieces between consecutive cuts.
    let mut pieces: Vec<Vec<P>> = Vec::with_capacity(nc);
    for ci in 0..nc {
        let (s, e) = (cuts[ci], cuts[(ci + 1) % nc]);
        let mut piece = vec![ring[s]];
        let mut i = s;
        while piece.len() <= n {
            i = (i + 1) % n;
            piece.push(ring[i]);
            if i == e {
                break;
            }
        }
        pieces.push(piece);
    }
    // Straight pieces snap to their TLS line; corners between two snapped
    // lines become the lines' intersection.
    let lines: Vec<Option<(P, P)>> = pieces
        .iter()
        .enumerate()
        .map(|(ci, pc)| {
            if smooth_cut || pc.len() < 4 {
                return None;
            }
            let (c, d, dev) = tls_line(pc);
            let chord = len(sub(pc[pc.len() - 1], pc[0]));
            let lim = if run_start[cuts[ci]] {
                line_tol.max(tol)
            } else {
                tol
            };
            (chord >= 4.0 && dev < lim).then_some((c, d))
        })
        .collect();
    let mut cpos: Vec<P> = cuts.iter().map(|&i| ring[i]).collect();
    if !smooth_cut {
        for ci in 0..nc {
            let (prev, next) = (lines[(ci + nc - 1) % nc], lines[ci]);
            if let (Some((c1, d1)), Some((c2, d2))) = (prev, next)
                && let Some(x) = line_isect(c1, add(c1, d1), c2, add(c2, d2))
                && len(sub(x, cpos[ci])) < 2.5
            {
                cpos[ci] = x;
            }
        }
    }
    let mut segs = Vec::new();
    for ci in 0..nc {
        let piece = &mut pieces[ci];
        let last = piece.len() - 1;
        piece[0] = cpos[ci];
        piece[last] = cpos[(ci + 1) % nc];
        let (p0, p1) = (piece[0], piece[last]);
        if piece.len() == 2 || lines[ci].is_some() {
            segs.push(Seg::Line(p1));
            continue;
        }
        let dev = piece
            .iter()
            .map(|p| seg_dist(*p, p0, p1))
            .fold(0.0, f64::max);
        if dev < 0.12 {
            segs.push(Seg::Line(p1));
            continue;
        }
        let (s, e) = (cuts[ci], cuts[(ci + 1) % nc]);
        let t1 = if smooth_cut {
            unit(sub(arc_pt(ring, s, 1, 1.5), arc_pt(ring, s, -1, 1.5)))
        } else {
            unit(sub(arc_pt(ring, s, 1, 1.5), ring[s]))
        };
        let t2 = if smooth_cut {
            unit(sub(arc_pt(ring, e, -1, 1.5), arc_pt(ring, e, 1, 1.5)))
        } else {
            unit(sub(arc_pt(ring, e, -1, 1.5), ring[e]))
        };
        let mut cs = Vec::new();
        fit_cubic(piece, t1, t2, tol * tol, &mut cs);
        for c in cs {
            segs.push(Seg::Cubic(c[1], c[2], c[3]));
        }
    }
    (cpos[0], segs)
}

/// Fits many rings in parallel (M2: rings are independent).
pub(crate) fn fit_rings_parallel(
    rings: &[Vec<P>],
    tol: f64,
    corner_rad: f64,
    smooth: usize,
) -> Vec<(P, Vec<Seg>)> {
    rings
        .par_iter()
        .map(|ring| {
            let mut pre = ring.clone();
            if smooth > 0 {
                let no_cor = vec![false; pre.len()];
                smooth_ring(&mut pre, &no_cor, smooth.min(3));
            }
            let eff_corner = if smooth >= 5 {
                corner_rad.max(1.05)
            } else {
                corner_rad
            };
            let (mut processed_ring, mut corners) = find_corners(&pre, eff_corner);
            let line_tol = (3.0 * tol).clamp(0.6, 1.2);
            smooth_ring(&mut processed_ring, &corners, smooth);
            let run_start = snap_straight_runs(&processed_ring, &mut corners, line_tol);
            fit_ring_ex(&processed_ring, &corners, tol, &run_start, line_tol)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dense ring of a unit square (CW or CCW), sampled at 0.25 px.
    fn square_ring(side: f64, origin: P) -> Vec<P> {
        let mut ring = Vec::new();
        let n = (side / 0.25).round() as usize;
        for i in 0..n {
            let t = side * i as f64 / n as f64;
            ring.push([origin[0] + t, origin[1]]);
        }
        for i in 0..n {
            let t = side * i as f64 / n as f64;
            ring.push([origin[0] + side, origin[1] + t]);
        }
        for i in 0..n {
            let t = side * i as f64 / n as f64;
            ring.push([origin[0] + side - t, origin[1] + side]);
        }
        for i in 0..n {
            let t = side * i as f64 / n as f64;
            ring.push([origin[0], origin[1] + side - t]);
        }
        ring
    }

    #[test]
    fn corners_of_a_square_are_found() {
        let ring = square_ring(10.0, [0.0, 0.0]);
        let (pts, cor) = find_corners(&ring, 40.0_f64.to_radians());
        let n_corners = cor.iter().filter(|&&c| c).count();
        assert_eq!(n_corners, 4, "square must have exactly 4 corners");
        // The corner points must sit at (0,0), (10,0), (10,10), (0,10).
        let mut found = 0;
        for (&c, p) in cor.iter().zip(&pts) {
            if c {
                found += 1;
                assert!(
                    (p[0] < 0.5 || (p[0] - 10.0).abs() < 0.5)
                        && (p[1] < 0.5 || (p[1] - 10.0).abs() < 0.5),
                    "corner at {p:?}"
                );
            }
        }
        assert_eq!(found, 4);
    }

    #[test]
    fn schneider_fit_respects_error_bound() {
        // A quarter circle sampled densely must be fitted within tolerance.
        let arc: Vec<P> = (0..=64)
            .map(|i| {
                let t = std::f64::consts::FRAC_PI_2 * f64::from(i) / 64.0;
                [t.cos() * 50.0, t.sin() * 50.0]
            })
            .collect();
        let t1 = [0.0, 1.0];
        let t2 = [1.0, 0.0];
        let mut out = Vec::new();
        fit_cubic(&arc, t1, t2, 0.3_f64 * 0.3, &mut out);
        assert_ne!(out.len(), 0);
        // Max deviation of the union of cubics vs the source arc.
        for c in &out {
            for i in 0..=32 {
                let t = f64::from(i) / 32.0;
                let p = bez(c, t);
                // Nearest source sample (arc is densely sampled).
                let md = arc.iter().map(|q| len(sub(*q, p))).fold(f64::MAX, f64::min);
                assert!(md <= 0.35, "deviation {md:.3} exceeds bound");
            }
        }
    }

    #[test]
    fn fit_ring_snaps_straight_pieces_to_lines() {
        let ring = square_ring(20.0, [3.0, 3.0]);
        let (pts, cor) = find_corners(&ring, 40.0_f64.to_radians());
        let (start, segs) = fit_ring(&pts, &cor, 0.3);
        // A perfect square: 4 segments, all lines.
        assert_eq!(segs.len(), 4);
        assert!(segs.iter().all(|s| matches!(s, Seg::Line(_))));
        // Corners restored to exact intersections.
        let ends = std::iter::once(start)
            .chain(segs.iter().map(|s| match s {
                Seg::Line(p) | Seg::Cubic(_, _, p) | Seg::Arc { p, .. } => *p,
            }))
            .collect::<Vec<_>>();
        for p in &ends {
            assert!(
                (p[0] - 3.0).abs() < 0.1
                    || (p[0] - 23.0).abs() < 0.1
                    || (p[1] - 3.0).abs() < 0.1
                    || (p[1] - 23.0).abs() < 0.1,
                "end {p:?} not on square edge"
            );
        }
    }

    #[test]
    fn tls_line_recovers_orientation() {
        let pts: Vec<P> = (0..20)
            .map(|i| [f64::from(i) * 1.0, f64::from(i) * 0.5 + 0.01])
            .collect();
        let (c, d, dev) = tls_line(&pts);
        assert!(dev < 0.05, "deviation {dev}");
        // Direction ~ (1, 0.5) normalised.
        let u = unit([1.0, 0.5]);
        assert!((dot(d, u) - 1.0).abs() < 1e-6 || (dot(d, u) + 1.0).abs() < 1e-6);
        assert!((c[1] - 4.75).abs() < 0.1);
    }

    #[test]
    fn chamfer_reconstruction_sharpens_a_cut_corner() {
        // A square whose top-right corner (10,10) carries a 45° chamfer
        // chain: two 1.31-px segments between two ≥3-px segments. The chain
        // must be replaced by the sharp corner at the lines' intersection.
        let ring: Vec<P> = vec![
            [0.0, 0.0],
            [5.0, 0.0],
            [10.0, 0.0],
            [10.0, 5.0],
            [10.0, 8.0],
            [9.07, 9.07],
            [8.0, 10.0],
            [4.0, 10.0],
            [0.0, 10.0],
            [0.0, 5.0],
        ];
        let (pts, cor) = find_corners(&ring, 40.0_f64.to_radians());
        // The chamfered corner should reconstruct near (10, 10).
        let sharp = pts
            .iter()
            .zip(&cor)
            .filter(|(_, c)| **c)
            .map(|(p, _)| *p)
            .find(|p| p[0] > 7.5 && p[1] > 7.5);
        assert!(sharp.is_some(), "chamfer not reconstructed: {cor:?}");
        let p = sharp.unwrap_or([0.0, 0.0]);
        assert!(
            (p[0] - 10.0).abs() < 0.6 && (p[1] - 10.0).abs() < 0.6,
            "{p:?}"
        );
    }

    #[test]
    fn area_sign_tracks_orientation() {
        let ring = square_ring(4.0, [0.0, 0.0]);
        assert!((area(&ring).abs() - 16.0).abs() < 1e-6);
    }
}
