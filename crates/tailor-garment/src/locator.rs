//! Point location in the flat pattern of a garment, per piece (bucketed triangles). Port of Unity `PatternLocator`
//! (Runtime/Studio/GameGarmentBuilder.cs) + `FlatLocator.Bary`. Used to bind the retopo (game) vertices to the triangles of
//! the simulation mesh of the same piece: the retopo mesh then follows the cloth through barycentric interpolation.

use crate::builder::GarmentData;
use crate::quadplanes::QuadGarment;
use crate::unity::*;
use std::collections::HashMap;
use tailor_geom::glam::{Vec2, Vec3};

const CELL: f32 = 4.0;

/// `FlatLocator.Bary`: barycentric coordinates of `p` in triangle `(a, b, c)`.
pub fn bary(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> [f32; 3] {
    let (v0, v1, v2) = (b - a, c - a, p - a);
    let (d00, d01, d11) = (dot2(v0, v0), dot2(v0, v1), dot2(v1, v1));
    let (d20, d21) = (dot2(v2, v0), dot2(v2, v1));
    let den = (d00 as f64 * d11 as f64 - d01 as f64 * d01 as f64) as f32;
    if den.abs() < 1e-12 {
        return [1.0, 0.0, 0.0];
    }
    let bb = ((d11 as f64 * d20 as f64 - d01 as f64 * d21 as f64) / den as f64) as f32;
    let cc = ((d00 as f64 * d21 as f64 - d01 as f64 * d20 as f64) / den as f64) as f32;
    [(1.0 - bb as f64 - cc as f64) as f32, bb, cc]
}

pub struct PatternLocator<'a> {
    pat: &'a [Vec2],
    tris: &'a [u32],
    buckets: HashMap<(u32, i32, i32), Vec<u32>>,
    by_piece: HashMap<u32, Vec<u32>>,
}

impl<'a> PatternLocator<'a> {
    /// `pat` / `piece` per vertex, `tris` = triples of vertex indices.
    pub fn new(pat: &'a [Vec2], piece: &[u32], tris: &'a [u32]) -> PatternLocator<'a> {
        let mut buckets: HashMap<(u32, i32, i32), Vec<u32>> = HashMap::new();
        let mut by_piece: HashMap<u32, Vec<u32>> = HashMap::new();
        for (t, tri) in tris.chunks_exact(3).enumerate() {
            let pc = piece[tri[0] as usize];
            by_piece.entry(pc).or_default().push(t as u32);
            let (a, b, d) = (pat[tri[0] as usize], pat[tri[1] as usize], pat[tri[2] as usize]);
            let (mn, mx) = (a.min(b.min(d)), a.max(b.max(d)));
            for y in floor_to_int(mn.y / CELL)..=floor_to_int(mx.y / CELL) {
                for x in floor_to_int(mn.x / CELL)..=floor_to_int(mx.x / CELL) {
                    buckets.entry((pc, x, y)).or_default().push(t as u32);
                }
            }
        }
        PatternLocator { pat, tris, buckets, by_piece }
    }

    /// Containing triangle (or the nearest one, clamped barycentrics) of piece `pc`: (triangle number, barycentrics in
    /// the order of the triangle's vertices).
    pub fn find(&self, pc: u32, q: Vec2) -> Option<(u32, [f32; 3], bool)> {
        let all = self.by_piece.get(&pc)?;
        let near = self.buckets.get(&(pc, floor_to_int(q.x / CELL), floor_to_int(q.y / CELL)));
        let mut best = f32::MIN;
        let mut tri: i64 = -1;
        let mut bc = [0.0f32; 3];
        let lists: Vec<&Vec<u32>> = match near {
            Some(n) => vec![n, all],
            None => vec![all],
        };
        for list in lists {
            for &t in list {
                let v = &self.tris[t as usize * 3..t as usize * 3 + 3];
                let b = bary(q, self.pat[v[0] as usize], self.pat[v[1] as usize], self.pat[v[2] as usize]);
                let s = b[0].min(b[1].min(b[2]));
                if s > best {
                    best = s;
                    tri = t as i64;
                    bc = b;
                }
                if s >= -1e-4 {
                    break;
                }
            }
            if best >= -1e-4 {
                break;
            }
        }
        if tri < 0 {
            return None;
        }
        let clamped = best < 0.0;
        if clamped {
            for v in bc.iter_mut() {
                *v = v.max(0.0);
            }
            let s = (bc[0] + bc[1] + bc[2]).max(1e-6);
            for v in bc.iter_mut() {
                *v /= s;
            }
        }
        Some((tri as u32, bc, clamped))
    }
}

/// Binding of the retopo vertices of one garment to its simulation mesh.
#[derive(Debug, Clone, Default)]
pub struct Binding {
    /// per retopo vertex: the 3 simulation vertices (garment-local indices + `vertex_offset`)
    pub verts: Vec<[u32; 3]>,
    pub bary: Vec<[f32; 3]>,
    /// vertices outside every triangle of their piece (clamped to the nearest one)
    pub clamped: usize,
    /// vertices of pieces without a simulation triangle (bound to vertex `vertex_offset`)
    pub unbound: usize,
}

/// Bind every vertex of `q` to the containing (or nearest) triangle of the simulation mesh `sim` of the same piece.
pub fn bind(q: &QuadGarment, sim: &GarmentData, vertex_offset: u32) -> Binding {
    let loc = PatternLocator::new(&sim.pat, &sim.piece, &sim.tris);
    let mut b = Binding::default();
    for (v, &p) in q.pat.iter().enumerate() {
        match loc.find(q.piece[v], p) {
            Some((t, bc, clamped)) => {
                let tv = &sim.tris[t as usize * 3..t as usize * 3 + 3];
                b.verts.push([tv[0] + vertex_offset, tv[1] + vertex_offset, tv[2] + vertex_offset]);
                b.bary.push(bc);
                if clamped {
                    b.clamped += 1;
                }
            }
            None => {
                b.verts.push([vertex_offset; 3]);
                b.bary.push([1.0, 0.0, 0.0]);
                b.unbound += 1;
            }
        }
    }
    b
}

/// Position of every retopo vertex from the simulation positions `pos` (global indices of the binding).
pub fn pose(b: &Binding, pos: &[Vec3], out: &mut Vec<Vec3>) {
    for (v, w) in b.verts.iter().zip(&b.bary) {
        out.push(pos[v[0] as usize] * w[0] + pos[v[1] as usize] * w[1] + pos[v[2] as usize] * w[2]);
    }
}

/// A pattern-point -> 3D placer from the arranged simulation mesh (for the seam direction of the retopo layout).
pub fn sim_placer<'a>(sim: &'a GarmentData) -> impl FnMut(usize, Vec2) -> Vec3 + 'a {
    let loc = PatternLocator::new(&sim.pat, &sim.piece, &sim.tris);
    move |pc: usize, p: Vec2| match loc.find(pc as u32, p) {
        Some((t, bc, _)) => {
            let tv = &sim.tris[t as usize * 3..t as usize * 3 + 3];
            sim.pos[tv[0] as usize] * bc[0] + sim.pos[tv[1] as usize] * bc[1] + sim.pos[tv[2] as usize] * bc[2]
        }
        None => Vec3::ZERO,
    }
}
