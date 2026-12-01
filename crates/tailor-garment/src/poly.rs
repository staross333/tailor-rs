//! 2D polyline helpers of Unity `Poly2D` that the meshing / arranging code needs (Catmull-Rom, area, ... are in
//! `tailor_geom::poly2d`). Same float semantics as the C# originals.

use crate::unity::*;
use tailor_geom::glam::Vec2;

/// Unity `Rect` built with `MinMaxRect` (only the members the port uses).
#[derive(Debug, Clone, Copy)]
pub struct Rect {
    pub x_min: f32,
    pub y_min: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    pub fn x_max(&self) -> f32 {
        self.width + self.x_min
    }
    pub fn y_max(&self) -> f32 {
        self.height + self.y_min
    }
    pub fn center(&self) -> Vec2 {
        Vec2::new(self.x_min + self.width / 2.0, self.y_min + self.height / 2.0)
    }
}

pub fn bounds(p: &[Vec2]) -> Rect {
    let mut mn = Vec2::splat(f32::MAX);
    let mut mx = -mn;
    for &v in p {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    Rect { x_min: mn.x, y_min: mn.y, width: mx.x - mn.x, height: mx.y - mn.y }
}

pub fn length(pl: &[Vec2]) -> f32 {
    let mut l = 0.0;
    for i in 1..pl.len() {
        l += dist2(pl[i - 1], pl[i]);
    }
    l
}

pub fn cumulative(pl: &[Vec2]) -> Vec<f32> {
    let mut c = vec![0.0f32; pl.len()];
    for i in 1..pl.len() {
        c[i] = c[i - 1] + dist2(pl[i - 1], pl[i]);
    }
    c
}

/// Point at arc length `s` along an open polyline (clamped).
pub fn sample_at(pl: &[Vec2], cum: &[f32], s: f32) -> Vec2 {
    if pl.len() == 1 || s <= 0.0 {
        return pl[0];
    }
    let total = cum[cum.len() - 1];
    if s >= total {
        return pl[pl.len() - 1];
    }
    let (mut lo, mut hi) = (0usize, cum.len() - 1);
    while hi - lo > 1 {
        let mid = (lo + hi) >> 1;
        if cum[mid] <= s {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let seg = cum[hi] - cum[lo];
    let t = if seg > 1e-6 { ((s as f64 - cum[lo] as f64) / seg as f64) as f32 } else { 0.0 };
    lerp_unclamped2(pl[lo], pl[hi], t)
}

pub fn resample_count(pl: &[Vec2], count: usize) -> Vec<Vec2> {
    let cum = cumulative(pl);
    let total = cum[cum.len() - 1];
    (0..count)
        .map(|i| {
            let s = if count == 1 { 0.0 } else { (total as f64 * i as f64 / (count - 1) as f64) as f32 };
            sample_at(pl, &cum, s)
        })
        .collect()
}

pub fn resample_spacing(pl: &[Vec2], spacing: f32) -> Vec<Vec2> {
    let len = length(pl);
    let count = (ceil_to_int(len / spacing) + 1).max(2) as usize;
    resample_count(pl, count)
}

pub fn distance_to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let l2 = sqr_mag2(ab);
    let t = if l2 > 1e-12 { clamp01(dot2(p - a, ab) / l2) } else { 0.0 };
    dist2(p, a + ab * t)
    // (`Vector2 * float` and `+` are separate operator calls in C#: rounded per operation, as here)
}
