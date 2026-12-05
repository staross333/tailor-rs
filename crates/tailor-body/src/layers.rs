//! Collision layers: several body fields stacked in one `SdfGrid` (same grid, layer k at `k * cells()`), so the cloth
//! can collide with the body parts that matter for it only. This is the "collision locality" of production cloth
//! (per-cloth collider sets in game engines, collision groups in Marvelous / Houdini, skirt proxy colliders), and
//! it removes the pinches of Baraff, Witkin & Kass "Untangling Cloth" (2003) at the source: a torso panel no longer
//! sees the arm that squeezes it against the ribs, so it cannot be pushed out on the wrong side of the arm.
//!
//! | layer | field                                                                                    |
//! |-------|------------------------------------------------------------------------------------------|
//! | 0     | full body                                                                                |
//! | 1     | no arms: core + legs + feet (shoulder openings capped)                                   |
//! | 2     | skirt: layer 1 united with the convex hull of the legs per height (the gap between the   |
//! |       | legs is filled, so a skirt drapes over both legs instead of being pulled between them)   |
//! | 3     | arms only (capped at the shoulder)                                                       |
//!
//! Part subsets are open meshes (cut where the part labels change). Every boundary loop is closed with a fan around
//! its centroid, so each subset bakes as a closed surface with a sound inside / outside.

use crate::parts::{FOOT_L, FOOT_R, LEG_L, LEG_R, LOWER_ARM_L, LOWER_ARM_R, UPPER_ARM_L, UPPER_ARM_R};
use crate::sdf::{bake_in, grid_bounds, SdfGrid};
use glam::{Vec2, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;

pub const LAYER_FULL: u8 = 0;
pub const LAYER_NO_ARMS: u8 = 1;
pub const LAYER_SKIRT: u8 = 2;
pub const LAYER_ARMS: u8 = 3;
pub const LAYER_COUNT: usize = 4;
pub const LAYER_NAMES: [&str; LAYER_COUNT] = ["full", "no arms", "skirt", "arms"];

const BAND: usize = 3;

pub fn is_arm(p: u8) -> bool {
    matches!(p, UPPER_ARM_L | LOWER_ARM_L | UPPER_ARM_R | LOWER_ARM_R)
}

pub fn is_leg(p: u8) -> bool {
    matches!(p, LEG_L | LEG_R | FOOT_L | FOOT_R)
}

/// Part of a triangle: the part of at least two of its vertices, else the first vertex's.
fn tri_part(parts: &[u8], t: &[u32]) -> u8 {
    let (a, b, c) = (parts[t[0] as usize], parts[t[1] as usize], parts[t[2] as usize]);
    if b == c {
        b
    } else {
        a
    }
}

/// The triangles whose part passes `keep`, plus a fan cap over every boundary loop (centroid vertices appended to the
/// vertex list). Returns (vertices, triangles).
pub fn capped_subset(verts: &[Vec3], tris: &[u32], parts: &[u8], keep: impl Fn(u8) -> bool) -> (Vec<Vec3>, Vec<u32>) {
    let mut out: Vec<u32> = Vec::new();
    // directed edge (a, b) of a kept triangle; boundary = its reverse is not in a kept triangle
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for t in tris.chunks_exact(3) {
        if !keep(tri_part(parts, t)) {
            continue;
        }
        out.extend_from_slice(t);
        for k in 0..3 {
            *edges.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
        }
    }
    let boundary: Vec<(u32, u32)> = edges.keys().filter(|&&(a, b)| !edges.contains_key(&(b, a))).copied().collect();
    let mut v = verts.to_vec();
    if boundary.is_empty() {
        return (v, out);
    }
    // connected components of the boundary edges (union-find over their vertices)
    let mut id: HashMap<u32, usize> = HashMap::new();
    for &(a, b) in &boundary {
        for x in [a, b] {
            let n = id.len();
            id.entry(x).or_insert(n);
        }
    }
    let mut parent: Vec<usize> = (0..id.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for &(a, b) in &boundary {
        let (ra, rb) = (find(&mut parent, id[&a]), find(&mut parent, id[&b]));
        if ra != rb {
            parent[ra] = rb;
        }
    }
    let mut sum: HashMap<usize, (Vec3, u32)> = HashMap::new();
    for (&x, &i) in &id {
        let r = find(&mut parent, i);
        let e = sum.entry(r).or_insert((Vec3::ZERO, 0));
        e.0 += verts[x as usize];
        e.1 += 1;
    }
    let mut centre: HashMap<usize, u32> = HashMap::new();
    let mut roots: Vec<_> = sum.into_iter().collect();
    roots.sort_by_key(|(r, _)| *r);
    for (r, (s, c)) in roots {
        centre.insert(r, v.len() as u32);
        v.push(s / c as f32);
    }
    for &(a, b) in &boundary {
        let c = centre[&find(&mut parent, id[&a])];
        out.extend_from_slice(&[b, a, c]);
    }
    (v, out)
}

/// Convex hull (monotone chain), counter-clockwise, no collinear points.
fn convex_hull(mut p: Vec<Vec2>) -> Vec<Vec2> {
    p.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap().then(a.y.partial_cmp(&b.y).unwrap()));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a - o).perp_dot(b - o);
    let mut h: Vec<Vec2> = Vec::with_capacity(2 * p.len());
    for &q in &p {
        while h.len() >= 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    let lower = h.len() + 1;
    for &q in p.iter().rev().skip(1) {
        while h.len() >= lower && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
            h.pop();
        }
        h.push(q);
    }
    h.pop();
    h
}

/// Signed distance to a convex CCW polygon (negative inside).
fn polygon_sd(h: &[Vec2], q: Vec2) -> f32 {
    let n = h.len();
    let mut inside = true;
    let mut best = f32::MAX;
    for i in 0..n {
        let (a, b) = (h[i], h[(i + 1) % n]);
        let e = b - a;
        if e.perp_dot(q - a) < 0.0 {
            inside = false;
        }
        let t = ((q - a).dot(e) / e.length_squared().max(1e-12)).clamp(0.0, 1.0);
        best = best.min((a + e * t).distance(q));
    }
    if inside {
        -best
    } else {
        best
    }
}

/// Bake the collision layers (see the module doc) of a posed body. Two bakes (no arms, arms); layer 0 = their union, on
/// the grid of `bake_with(verts, tris, cell, pad, 3)` (same values outside the body, up to the shoulder caps inside).
pub fn bake_layers(verts: &[Vec3], tris: &[u32], parts: &[u8], cell: f32, pad: f32) -> SdfGrid {
    let (origin, dims) = grid_bounds(verts, cell, pad, BAND);
    let (no_arms_v, no_arms_t) = capped_subset(verts, tris, parts, |p| !is_arm(p));
    let (arms_v, arms_t) = capped_subset(verts, tris, parts, is_arm);
    let bake = |v: &[Vec3], t: &[u32]| if t.len() >= 3 { Some(bake_in(v, t, origin, dims, cell, BAND)) } else { None };
    let (no_arms, arms) = rayon::join(|| bake(&no_arms_v, &no_arms_t), || bake(&arms_v, &arms_t));
    let cells = (dims.x * dims.y * dims.z) as usize;
    if no_arms.is_none() || arms.is_none() {
        // no arm labels (or nothing but arms): every layer is the whole body
        let full = bake_in(verts, tris, origin, dims, cell, BAND);
        let mut d = full.d.clone();
        for _ in 1..LAYER_COUNT {
            d.extend_from_slice(&full.d);
        }
        return SdfGrid { origin, cell, dims, d };
    }
    let (no_arms, arms) = (no_arms.unwrap().d, arms.unwrap().d);
    // the whole body = union of the two closed halves (exact outside, the shared shoulder caps are inside both)
    let full: Vec<f32> = no_arms.par_iter().zip(arms.par_iter()).map(|(a, b)| a.min(*b)).collect();
    // skirt: the no-arms field united with the per-height convex hull of the leg vertices (horizontal distance)
    let (nx, ny) = (dims.x as usize, dims.y as usize);
    let mut skirt = no_arms.clone();
    let legs: Vec<Vec3> = verts.iter().zip(parts).filter(|(_, &p)| is_leg(p)).map(|(v, _)| *v).collect();
    if !legs.is_empty() {
        let hulls: Vec<Vec<Vec2>> = (0..ny)
            .into_par_iter()
            .map(|y| {
                let wy = origin.y + y as f32 * cell;
                let slab: Vec<Vec2> = legs.iter().filter(|v| (v.y - wy).abs() <= 0.75 * cell).map(|v| Vec2::new(v.x, v.z)).collect();
                if slab.len() < 3 {
                    Vec::new()
                } else {
                    convex_hull(slab)
                }
            })
            .collect();
        skirt.par_chunks_mut(nx * ny).enumerate().for_each(|(z, slab)| {
            for y in 0..ny {
                let h = &hulls[y];
                if h.len() < 3 {
                    continue;
                }
                for x in 0..nx {
                    let q = Vec2::new(origin.x + x as f32 * cell, origin.z + z as f32 * cell);
                    let i = x + nx * y;
                    slab[i] = slab[i].min(polygon_sd(h, q));
                }
            }
        });
    }
    let mut d = full;
    d.reserve(3 * cells);
    d.extend_from_slice(&no_arms);
    d.extend_from_slice(&skirt);
    d.extend_from_slice(&arms);
    SdfGrid { origin, cell, dims, d }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hull_and_distance() {
        let h = convex_hull(vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0), Vec2::new(0.5, 0.5)]);
        assert_eq!(h.len(), 4);
        assert!((polygon_sd(&h, Vec2::new(0.5, 0.5)) + 0.5).abs() < 1e-6);
        assert!((polygon_sd(&h, Vec2::new(2.0, 0.5)) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn capped_subset_is_closed() {
        // a cube split in two parts: each half capped has no boundary edges left
        let v = vec![
            Vec3::new(0., 0., 0.), Vec3::new(1., 0., 0.), Vec3::new(1., 1., 0.), Vec3::new(0., 1., 0.),
            Vec3::new(0., 0., 1.), Vec3::new(1., 0., 1.), Vec3::new(1., 1., 1.), Vec3::new(0., 1., 1.),
        ];
        let t: Vec<u32> = vec![0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3];
        let parts = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let (_, ct) = capped_subset(&v, &t, &parts, |p| p == 0);
        let mut e: HashMap<(u32, u32), i32> = HashMap::new();
        for tr in ct.chunks_exact(3) {
            for k in 0..3 {
                *e.entry((tr[k], tr[(k + 1) % 3])).or_insert(0) += 1;
            }
        }
        assert!(e.keys().all(|&(a, b)| e.contains_key(&(b, a))), "open edges left");
    }
}
