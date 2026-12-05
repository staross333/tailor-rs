//! Signed distance grid of a triangle mesh (not necessarily closed). Port of Unity `MeshSdfBaker`:
//!
//! 1. exact unsigned distance in a narrow band around the triangles (triangles bucketed in 4x4x4-cell
//!    blocks), signed by the face normal of the closest triangle;
//! 2. beyond the band: flood fill from the grid border = outside, unreached = inside (holes smaller
//!    than the band do not leak);
//! 3. chamfer distance transform outwards / inwards from the band.
//!
//! Convention: outward face normal = cross(b - a, c - a) (right-handed). The mesh orientation is
//! checked with the signed volume and flipped automatically when it is inside-out.
//! Distances are negative inside, positive outside, in the units of the mesh (metres).

use glam::{UVec3, Vec3};
use rayon::prelude::*;

const BLOCK: usize = 4;
const NO_VALUE: f32 = f32::MAX;

#[derive(Debug, Clone)]
pub struct SdfGrid {
    pub origin: Vec3,
    pub cell: f32,
    pub dims: UVec3,
    /// x-fastest: `d[x + nx * (y + ny * z)]`
    pub d: Vec<f32>,
}

impl SdfGrid {
    /// Cells of one layer.
    #[inline]
    pub fn cells(&self) -> usize {
        self.dims.x as usize * self.dims.y as usize * self.dims.z as usize
    }

    /// Number of stacked fields in `d` (same grid, layer k at `k * cells()`); `sample` / `gradient` read layer 0.
    /// Layered body grids (`Body::bake_layers`) hold the full body, then body parts for collision locality.
    #[inline]
    pub fn layers(&self) -> usize {
        (self.d.len() / self.cells().max(1)).max(1)
    }

    #[inline]
    pub fn index(&self, x: usize, y: usize, z: usize) -> usize {
        x + self.dims.x as usize * (y + self.dims.y as usize * z)
    }

    /// Trilinear sample. Outside the grid the value of the nearest border cell plus the distance to the box.
    pub fn sample(&self, p: Vec3) -> f32 {
        let q = (p - self.origin) / self.cell;
        let maxq = (self.dims.as_vec3() - Vec3::ONE).max(Vec3::ZERO);
        let qc = q.clamp(Vec3::ZERO, maxq);
        let outside = (q - qc).length() * self.cell;
        let nx = self.dims.x as usize;
        let ny = self.dims.y as usize;
        let nz = self.dims.z as usize;
        let ix = (qc.x.floor() as usize).min(nx.saturating_sub(2));
        let iy = (qc.y.floor() as usize).min(ny.saturating_sub(2));
        let iz = (qc.z.floor() as usize).min(nz.saturating_sub(2));
        let f = qc - Vec3::new(ix as f32, iy as f32, iz as f32);
        let (jx, jy, jz) = ((ix + 1).min(nx - 1), (iy + 1).min(ny - 1), (iz + 1).min(nz - 1));
        let g = |x: usize, y: usize, z: usize| self.d[x + nx * (y + ny * z)];
        let c00 = g(ix, iy, iz) * (1.0 - f.x) + g(jx, iy, iz) * f.x;
        let c10 = g(ix, jy, iz) * (1.0 - f.x) + g(jx, jy, iz) * f.x;
        let c01 = g(ix, iy, jz) * (1.0 - f.x) + g(jx, iy, jz) * f.x;
        let c11 = g(ix, jy, jz) * (1.0 - f.x) + g(jx, jy, jz) * f.x;
        let c0 = c00 * (1.0 - f.y) + c10 * f.y;
        let c1 = c01 * (1.0 - f.y) + c11 * f.y;
        c0 * (1.0 - f.z) + c1 * f.z + outside
    }

    /// Central-difference gradient (points outward, |g| ~ 1 near the surface).
    pub fn gradient(&self, p: Vec3) -> Vec3 {
        let h = self.cell;
        Vec3::new(
            self.sample(p + Vec3::X * h) - self.sample(p - Vec3::X * h),
            self.sample(p + Vec3::Y * h) - self.sample(p - Vec3::Y * h),
            self.sample(p + Vec3::Z * h) - self.sample(p - Vec3::Z * h),
        ) / (2.0 * h)
    }

    /// Horizontal slice at height `y` (trilinear in y), layout `[ix * nz + iz]` (nx x nz values).
    pub fn slice_y(&self, y: f32) -> Vec<f32> {
        let (nx, nz) = (self.dims.x as usize, self.dims.z as usize);
        let mut out = vec![0f32; nx * nz];
        out.par_chunks_mut(nz).enumerate().for_each(|(ix, row)| {
            for (iz, o) in row.iter_mut().enumerate() {
                let p = self.origin + Vec3::new(ix as f32, 0.0, iz as f32) * self.cell;
                *o = self.sample(Vec3::new(p.x, y, p.z));
            }
        });
        out
    }

    pub fn world_extent(&self) -> Vec3 {
        (self.dims.as_vec3() - Vec3::ONE) * self.cell
    }
}

struct Tri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    /// outward (oriented) face normal, unnormalised
    n: Vec3,
}

/// Bake the SDF of a mesh with the default 3-cell band. `pad` = margin around the bounding box (m).
pub fn bake(verts: &[Vec3], tris: &[u32], cell: f32, pad: f32) -> SdfGrid {
    bake_with(verts, tris, cell, pad, 3)
}

pub fn bake_with(verts: &[Vec3], tris: &[u32], cell: f32, pad: f32, band_cells: usize) -> SdfGrid {
    assert!(cell > 0.0 && !verts.is_empty() && tris.len() >= 3);
    let (origin, dims) = grid_bounds(verts, cell, pad, band_cells);
    bake_in(verts, tris, origin, dims, cell, band_cells)
}

/// Grid origin / dims that `bake_with` uses for these vertices.
pub fn grid_bounds(verts: &[Vec3], cell: f32, pad: f32, band_cells: usize) -> (Vec3, UVec3) {
    let band = band_cells as f32 * cell;
    // The border must be outside the band so the flood fill has seeds.
    let pad = pad.max(band + 2.0 * cell);
    let mut mn = Vec3::splat(f32::MAX);
    let mut mx = Vec3::splat(f32::MIN);
    for &v in verts {
        mn = mn.min(v);
        mx = mx.max(v);
    }
    let origin = mn - Vec3::splat(pad);
    let ext = mx + Vec3::splat(pad) - origin;
    let dims_f = (ext / cell).ceil() + Vec3::ONE;
    (origin, UVec3::new(dims_f.x as u32, dims_f.y as u32, dims_f.z as u32))
}

/// Bake into a given grid (e.g. a sub-mesh on the grid of the whole body). The grid border must be outside the band.
pub fn bake_in(verts: &[Vec3], tris: &[u32], origin: Vec3, dims: UVec3, cell: f32, band_cells: usize) -> SdfGrid {
    assert!(cell > 0.0 && !verts.is_empty() && tris.len() >= 3);
    let band = band_cells as f32 * cell;
    let (nx, ny, nz) = (dims.x as usize, dims.y as usize, dims.z as usize);

    // orientation from the signed volume
    let mut vol = 0f64;
    for t in tris.chunks_exact(3) {
        let (a, b, c) = (verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
        vol += a.as_dvec3().dot(b.as_dvec3().cross(c.as_dvec3()));
    }
    let flip = if vol < 0.0 { -1.0 } else { 1.0 };
    let tri: Vec<Tri> = tris
        .chunks_exact(3)
        .map(|t| {
            let (a, b, c) = (verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
            Tri { a, b, c, n: (b - a).cross(c - a) * flip }
        })
        .collect();

    // ---- bucket triangles per block (CSR)
    let (bx, by, bz) = (nx.div_ceil(BLOCK), ny.div_ceil(BLOCK), nz.div_ceil(BLOCK));
    let nb = bx * by * bz;
    let bs = cell * BLOCK as f32;
    let range = |t: &Tri| {
        let lo = ((t.a.min(t.b).min(t.c) - Vec3::splat(band) - origin) / bs).floor();
        let hi = ((t.a.max(t.b).max(t.c) + Vec3::splat(band) - origin) / bs).floor();
        let cl = |v: f32, m: usize| (v.max(0.0) as usize).min(m - 1);
        ([cl(lo.x, bx), cl(lo.y, by), cl(lo.z, bz)], [cl(hi.x, bx), cl(hi.y, by), cl(hi.z, bz)])
    };
    let mut start = vec![0u32; nb + 1];
    for t in &tri {
        let (lo, hi) = range(t);
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    start[x + bx * (y + by * z) + 1] += 1;
                }
            }
        }
    }
    for i in 0..nb {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut list = vec![0u32; start[nb] as usize];
    for (ti, t) in tri.iter().enumerate() {
        let (lo, hi) = range(t);
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    let b = x + bx * (y + by * z);
                    list[fill[b] as usize] = ti as u32;
                    fill[b] += 1;
                }
            }
        }
    }

    // ---- band: exact distance + sign, parallel over z slices
    let mut d = vec![NO_VALUE; nx * ny * nz];
    d.par_chunks_mut(nx * ny).enumerate().for_each(|(z, slab)| {
        for y in 0..ny {
            for x in 0..nx {
                let b = x / BLOCK + bx * (y / BLOCK + by * (z / BLOCK));
                let (s0, s1) = (start[b] as usize, start[b + 1] as usize);
                if s0 == s1 {
                    continue;
                }
                let p = origin + Vec3::new(x as f32, y as f32, z as f32) * cell;
                let mut best = f32::MAX;
                let mut sgn = 1.0f32;
                let mut best_cos = -1.0f32;
                for &ti in &list[s0..s1] {
                    let t = &tri[ti as usize];
                    let q = closest_on_triangle(p, t.a, t.b, t.c);
                    let dv = p - q;
                    let d2 = dv.dot(dv);
                    if d2 > best * 1.0001 + 1e-12 {
                        continue;
                    }
                    let cs = dv.dot(t.n) / (t.n.dot(t.n) * d2).max(1e-30).sqrt();
                    // several triangles tie at a shared edge / vertex: the one facing the point most
                    // directly gives the reliable sign
                    if d2 < best * 0.9999 || cs.abs() > best_cos {
                        if d2 < best {
                            best = d2;
                        }
                        best_cos = cs.abs();
                        sgn = if cs >= 0.0 { 1.0 } else { -1.0 };
                    }
                }
                let dist = best.sqrt();
                if dist <= band {
                    slab[x + nx * y] = dist * sgn;
                }
            }
        }
    });

    sign_and_spread(&mut d, [nx, ny, nz], cell);
    SdfGrid { origin, cell, dims: UVec3::new(nx as u32, ny as u32, nz as u32), d }
}

/// Flood fill the far field from the border (outside), then chamfer-propagate magnitudes from the band.
fn sign_and_spread(grid: &mut [f32], dims: [usize; 3], cell: f32) {
    let [nx, ny, nz] = dims;
    let n = grid.len();
    let (sx, sy, sz) = (1usize, nx, nx * ny);
    // 0 = far unknown, 1 = far outside, 2 = band (fixed)
    let mut state = vec![0u8; n];
    for i in 0..n {
        if grid[i] != NO_VALUE {
            state[i] = 2;
        }
    }
    let mut queue: Vec<u32> = Vec::with_capacity(n / 2);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if x != 0 && y != 0 && z != 0 && x != nx - 1 && y != ny - 1 && z != nz - 1 {
                    continue;
                }
                let i = x + sy * y + sz * z;
                if state[i] == 0 {
                    state[i] = 1;
                    queue.push(i as u32);
                }
            }
        }
    }
    let mut qh = 0;
    while qh < queue.len() {
        let i = queue[qh] as usize;
        qh += 1;
        let (x, y, z) = (i % nx, (i / nx) % ny, i / sz);
        let mut push = |j: usize, queue: &mut Vec<u32>| {
            if state[j] == 0 {
                state[j] = 1;
                queue.push(j as u32);
            }
        };
        if x > 0 {
            push(i - sx, &mut queue);
        }
        if x < nx - 1 {
            push(i + sx, &mut queue);
        }
        if y > 0 {
            push(i - sy, &mut queue);
        }
        if y < ny - 1 {
            push(i + sy, &mut queue);
        }
        if z > 0 {
            push(i - sz, &mut queue);
        }
        if z < nz - 1 {
            push(i + sz, &mut queue);
        }
    }
    drop(queue);

    // far cells: magnitude unknown (large), sign from the fill
    let mut mag: Vec<f32> = (0..n).map(|i| if state[i] == 2 { grid[i].abs() } else { 1e3 }).collect();
    let w = [0.0, cell, cell * std::f32::consts::SQRT_2, cell * 1.732_050_8];
    // 3x3x3 chamfer, forward + backward pass (twice for concave far regions).
    // Forward neighbours: the 13 offsets already visited in a +x,+y,+z sweep.
    let mut fwd: Vec<(isize, usize)> = Vec::new(); // (linear offset, weight index)
    let mut fwd_d: Vec<(i32, i32, i32, usize)> = Vec::new();
    for dz in -1i32..=0 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if dz == 0 && (dy > 0 || (dy == 0 && dx >= 0)) {
                    continue;
                }
                let k = (dx.abs() + dy.abs() + dz.abs()) as usize;
                fwd.push((dx as isize * sx as isize + dy as isize * sy as isize + dz as isize * sz as isize, k));
                fwd_d.push((dx, dy, dz, k));
            }
        }
    }
    let relax = |mag: &mut [f32], x: usize, y: usize, z: usize, dir: i32| {
        let i = x + sy * y + sz * z;
        if state[i] == 2 {
            return;
        }
        let mut m = mag[i];
        for (k, &(dx, dy, dz, wi)) in fwd_d.iter().enumerate() {
            let (ox, oy, oz) = (dx * -dir, dy * -dir, dz * -dir);
            let (px, py, pz) = (x as i32 + ox, y as i32 + oy, z as i32 + oz);
            if px < 0 || py < 0 || pz < 0 || px >= nx as i32 || py >= ny as i32 || pz >= nz as i32 {
                continue;
            }
            // forward sweep (dir = -1): neighbour = i + fwd offset; backward: i - fwd offset
            let off = fwd[k].0 * -(dir as isize);
            let j = (i as isize + off) as usize;
            m = m.min(mag[j] + w[wi]);
        }
        mag[i] = m;
    };
    for _pass in 0..2 {
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    relax(&mut mag, x, y, z, -1);
                }
            }
        }
        for z in (0..nz).rev() {
            for y in (0..ny).rev() {
                for x in (0..nx).rev() {
                    relax(&mut mag, x, y, z, 1);
                }
            }
        }
    }
    for i in 0..n {
        grid[i] = match state[i] {
            2 => grid[i],
            1 => mag[i],
            _ => -mag[i],
        };
    }
}

/// Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5).
pub fn closest_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Octahedron subdivided `level` times, projected on a sphere. Outward winding (cross(b-a, c-a)).
    fn sphere(center: Vec3, r: f32, level: u32) -> (Vec<Vec3>, Vec<u32>) {
        let mut tris: Vec<[Vec3; 3]> = Vec::new();
        for &sx in &[1.0f32, -1.0] {
            for &sy in &[1.0f32, -1.0] {
                for &sz in &[1.0f32, -1.0] {
                    let (a, b, c) = (Vec3::X * sx, Vec3::Y * sy, Vec3::Z * sz);
                    tris.push(if sx * sy * sz > 0.0 { [a, b, c] } else { [a, c, b] });
                }
            }
        }
        for _ in 0..level {
            let mut next = Vec::with_capacity(tris.len() * 4);
            for [a, b, c] in tris {
                let (ab, bc, ca) = (((a + b) * 0.5).normalize(), ((b + c) * 0.5).normalize(), ((c + a) * 0.5).normalize());
                next.push([a, ab, ca]);
                next.push([ab, b, bc]);
                next.push([ca, bc, c]);
                next.push([ab, bc, ca]);
            }
            tris = next;
        }
        let mut pos = Vec::new();
        for t in &tris {
            for &v in t {
                pos.push(center + v * r);
            }
        }
        let idx = (0..pos.len() as u32).collect();
        (pos, idx)
    }

    fn check_sphere(flip: bool) {
        let (center, r, cell) = (Vec3::new(0.1, 0.2, -0.1), 0.5f32, 0.02f32);
        let (pos, mut idx) = sphere(center, r, 4);
        if flip {
            for t in idx.chunks_exact_mut(3) {
                t.swap(1, 2);
            }
        }
        let g = bake(&pos, &idx, cell, 0.1);
        let mut worst_near = 0f32;
        let mut worst_far = 0f32;
        let mut n_in = 0;
        let mut n_out = 0;
        for z in 0..g.dims.z as usize {
            for y in 0..g.dims.y as usize {
                for x in 0..g.dims.x as usize {
                    let p = g.origin + Vec3::new(x as f32, y as f32, z as f32) * cell;
                    let truth = (p - center).length() - r;
                    let v = g.d[g.index(x, y, z)];
                    // exact band (3 cells) + 2 cells of chamfer propagation
                    if truth.abs() <= 5.0 * cell {
                        worst_near = worst_near.max((v - truth).abs());
                    }
                    if truth.abs() > 2.0 * cell {
                        assert_eq!(v < 0.0, truth < 0.0, "sign at {p:?}: {v} vs {truth}");
                        if truth < 0.0 { n_in += 1 } else { n_out += 1 }
                    }
                    if truth.abs() <= 0.3 {
                        worst_far = worst_far.max((v - truth).abs() / truth.abs().max(cell));
                    }
                }
            }
        }
        assert!(n_in > 100 && n_out > 100);
        assert!(worst_near < 0.5 * cell, "near-field error {worst_near} (cell {cell})");
        assert!(worst_far < 0.2, "relative error {worst_far}");
        // trilinear sample + gradient
        let p = center + Vec3::new(0.0, 0.0, r + 0.05);
        assert!((g.sample(p) - 0.05).abs() < 0.5 * cell);
        let gr = g.gradient(p);
        assert!((gr - Vec3::Z).length() < 0.15, "{gr:?}");
        assert!(g.sample(center) < -0.4);
        // far outside the grid: positive and growing
        assert!(g.sample(center + Vec3::X * 5.0) > 3.0);
    }

    #[test]
    fn sphere_sdf_matches_analytic() {
        check_sphere(false);
    }

    #[test]
    fn inside_out_mesh_is_reoriented() {
        check_sphere(true);
    }

    #[test]
    fn slice_matches_samples() {
        let (pos, idx) = sphere(Vec3::ZERO, 0.4, 3);
        let g = bake(&pos, &idx, 0.025, 0.1);
        let s = g.slice_y(0.05);
        let (nx, nz) = (g.dims.x as usize, g.dims.z as usize);
        assert_eq!(s.len(), nx * nz);
        let (ix, iz) = (nx / 2, nz / 2);
        let p = g.origin + Vec3::new(ix as f32, 0.0, iz as f32) * g.cell;
        assert!((s[ix * nz + iz] - g.sample(Vec3::new(p.x, 0.05, p.z))).abs() < 1e-6);
    }

    #[test]
    fn closest_point_cases() {
        let (a, b, c) = (Vec3::ZERO, Vec3::X, Vec3::Y);
        assert!((closest_on_triangle(Vec3::new(0.2, 0.2, 1.0), a, b, c) - Vec3::new(0.2, 0.2, 0.0)).length() < 1e-6);
        assert!((closest_on_triangle(Vec3::new(2.0, -1.0, 0.0), a, b, c) - b).length() < 1e-6);
        assert!((closest_on_triangle(Vec3::new(0.5, -1.0, 0.0), a, b, c) - Vec3::new(0.5, 0.0, 0.0)).length() < 1e-6);
    }
}
