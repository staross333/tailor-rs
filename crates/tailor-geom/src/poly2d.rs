//! 2D polyline / polygon helpers (port of Unity `Poly2D`). Pattern space is centimetres, y up.
//! A polygon is CCW when `signed_area > 0` (the Unity convention: pattern outlines are CCW seen from outside the garment).

use glam::Vec2;

pub fn signed_area(p: &[Vec2]) -> f32 {
    let n = p.len();
    let mut a = 0.0;
    for i in 0..n {
        let (u, v) = (p[i], p[(i + 1) % n]);
        a += u.x * v.y - v.x * u.y;
    }
    0.5 * a
}

pub fn length(pl: &[Vec2]) -> f32 {
    pl.windows(2).map(|w| w[0].distance(w[1])).sum()
}

pub fn point_in_polygon(pt: Vec2, poly: &[Vec2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n.wrapping_sub(1);
    for i in 0..n {
        let (a, b) = (poly[i], poly[j]);
        if (a.y > pt.y) != (b.y > pt.y) {
            let x = (b.x - a.x) * (pt.y - a.y) / (b.y - a.y) + a.x;
            if pt.x < x {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Catmull-Rom through the control points (open), `samples` per segment; returns the dense polyline.
pub fn catmull_rom(ctrl: &[Vec2], samples: usize) -> Vec<Vec2> {
    let n = ctrl.len();
    if n < 2 {
        return ctrl.to_vec();
    }
    let mut res = Vec::with_capacity((n - 1) * samples + 1);
    for i in 0..n - 1 {
        let p0 = if i == 0 { ctrl[0] * 2.0 - ctrl[1] } else { ctrl[i - 1] };
        let p1 = ctrl[i];
        let p2 = ctrl[i + 1];
        let p3 = if i + 2 < n { ctrl[i + 2] } else { ctrl[n - 1] * 2.0 - ctrl[n - 2] };
        for k in 0..samples {
            let t = k as f32 / samples as f32;
            res.push(cr(p0, p1, p2, p3, t));
        }
    }
    res.push(ctrl[n - 1]);
    res
}

fn cr(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

pub fn cross(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Proper (crossing) segment-segment intersection.
pub fn segments_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let d1 = cross(d - c, a - c);
    let d2 = cross(d - c, b - c);
    let d3 = cross(b - a, c - a);
    let d4 = cross(b - a, d - a);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}

/// Number of crossings between non-adjacent segments of a closed polygon (0 = simple).
pub fn self_intersections(poly: &[Vec2]) -> usize {
    let n = poly.len();
    let mut count = 0;
    for i in 0..n {
        let (a0, a1) = (poly[i], poly[(i + 1) % n]);
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue; // adjacent through the closing segment
            }
            if segments_intersect(a0, a1, poly[j], poly[(j + 1) % n]) {
                count += 1;
            }
        }
    }
    count
}

/// (min, max) corners.
pub fn bounds(p: &[Vec2]) -> (Vec2, Vec2) {
    let mut mn = Vec2::splat(f32::MAX);
    let mut mx = Vec2::splat(f32::MIN);
    for &v in p {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    (mn, mx)
}

/// Unity `Mathf.Lerp` (t clamped to 0..1).
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

/// Unity `Vector2.Lerp` (t clamped to 0..1).
pub fn lerp2(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_is_ccw_and_simple() {
        let sq = [Vec2::new(0.0, 0.0), Vec2::new(2.0, 0.0), Vec2::new(2.0, 2.0), Vec2::new(0.0, 2.0)];
        assert!((signed_area(&sq) - 4.0).abs() < 1e-6);
        assert_eq!(self_intersections(&sq), 0);
        let bow = [Vec2::new(0.0, 0.0), Vec2::new(2.0, 2.0), Vec2::new(2.0, 0.0), Vec2::new(0.0, 2.0)];
        assert_eq!(self_intersections(&bow), 1);
        assert!(point_in_polygon(Vec2::new(1.0, 1.0), &sq));
    }

    #[test]
    fn catmull_rom_passes_through_controls() {
        let c = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(2.0, 0.0)];
        let d = catmull_rom(&c, 10);
        assert_eq!(d.len(), 21);
        assert!(d[10].distance(c[1]) < 1e-6 && d[20] == c[2]);
    }
}
