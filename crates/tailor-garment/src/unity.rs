//! Small helpers reproducing Unity's `Mathf` / `Vector2` semantics, so the ported float code makes the same decisions
//! as the C# original (rounding mode, clamping, `normalized` threshold, `Sign(0) = 1`, ...).

use tailor_geom::glam::{Vec2, Vec3};

/// `Mathf.RoundToInt` (banker's rounding).
#[inline]
pub fn round_to_int(f: f32) -> i32 {
    f.round_ties_even() as i32
}
#[inline]
pub fn floor_to_int(f: f32) -> i32 {
    f.floor() as i32
}
#[inline]
pub fn ceil_to_int(f: f32) -> i32 {
    f.ceil() as i32
}
#[inline]
pub fn clamp01(t: f32) -> f32 {
    t.clamp(0.0, 1.0)
}
/// `Mathf.Clamp` (never panics, unlike `f32::clamp` with min > max).
#[inline]
pub fn clamp(v: f32, min: f32, max: f32) -> f32 {
    if v < min {
        min
    } else if v > max {
        max
    } else {
        v
    }
}
/// `Mathf.Lerp` (t clamped).
#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * clamp01(t)
}
/// `Vector2.LerpUnclamped`. Unity's Mono JIT evaluates a float expression in double precision and rounds once when
/// the result is stored (this was found by comparing resampled polylines: the dense points of a straight edge carry
/// the rounding noise of the double evaluation, which decides borderline `RoundToInt`s of the seam sample count), so
/// the expression is evaluated in f64 here.
#[inline]
pub fn lerp_unclamped2(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    let t = t as f64;
    Vec2::new(
        (a.x as f64 + (b.x as f64 - a.x as f64) * t) as f32,
        (a.y as f64 + (b.y as f64 - a.y as f64) * t) as f32,
    )
}
/// `Vector2.Lerp` (t clamped).
#[inline]
pub fn lerp2(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    a + (b - a) * clamp01(t)
}
#[inline]
pub fn lerp3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + (b - a) * clamp01(t)
}
/// `Mathf.Sign`: +1 for 0 (unlike `f32::signum` for -0.0 / `f32::signum(0.0)` which is also +1; kept explicit).
#[inline]
pub fn sign(f: f32) -> f32 {
    if f >= 0.0 {
        1.0
    } else {
        -1.0
    }
}
/// `Mathf.Repeat`.
#[inline]
pub fn repeat(t: f32, length: f32) -> f32 {
    (t - (t / length).floor() * length).clamp(0.0, length)
}
/// `Mathf.InverseLerp`.
#[inline]
pub fn inverse_lerp(a: f32, b: f32, v: f32) -> f32 {
    if a != b {
        clamp01((v - a) / (b - a))
    } else {
        0.0
    }
}
/// `Mathf.SmoothStep`.
#[inline]
pub fn smooth_step(from: f32, to: f32, t: f32) -> f32 {
    let t = clamp01(t);
    let t = -2.0 * t * t * t + 3.0 * t * t;
    to * t + from * (1.0 - t)
}
/// `Mathf.Approximately`.
#[inline]
pub fn approximately(a: f32, b: f32) -> bool {
    (b - a).abs() < (1e-6 * a.abs().max(b.abs())).max(1.1754944e-38 * 8.0)
}
/// `Vector2.normalized` (zero below 1e-5).
#[inline]
pub fn normalized2(v: Vec2) -> Vec2 {
    let m = mag2(v);
    if m > 1e-5 {
        v / m
    } else {
        Vec2::ZERO
    }
}
/// `Vector3.normalized` (zero below 1e-5).
#[inline]
pub fn normalized3(v: Vec3) -> Vec3 {
    let m = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
    if m > 1e-5 {
        v / m
    } else {
        Vec3::ZERO
    }
}
// The helpers below evaluate their expression in f64 and round once (see `lerp_unclamped2`).
#[inline]
pub fn dist2(a: Vec2, b: Vec2) -> f32 {
    let (x, y) = ((a.x - b.x) as f64, (a.y - b.y) as f64);
    (x * x + y * y).sqrt() as f32
}
#[inline]
pub fn mag2(v: Vec2) -> f32 {
    let (x, y) = (v.x as f64, v.y as f64);
    (x * x + y * y).sqrt() as f32
}
#[inline]
pub fn sqr_mag2(v: Vec2) -> f32 {
    let (x, y) = (v.x as f64, v.y as f64);
    (x * x + y * y) as f32
}
#[inline]
pub fn dot2(a: Vec2, b: Vec2) -> f32 {
    (a.x as f64 * b.x as f64 + a.y as f64 * b.y as f64) as f32
}
#[inline]
pub fn cross2(a: Vec2, b: Vec2) -> f32 {
    (a.x as f64 * b.y as f64 - a.y as f64 * b.x as f64) as f32
}
