//! Cloth mesher: Bowyer-Watson Delaunay over boundary samples + a warp / weft aligned interior lattice
//! (port of Unity `Triangulator.BuildClothMesh`, `MeshSizing`, `SegmentGrid`, Hilbert insertion order).
//!
//! Boundary vertex indices are preserved (0..n-1) so seams can reference them. All float arithmetic follows the C#
//! code (f32 for points, f64 inside the Delaunay) so that the same input gives the same mesh.

use crate::poly::{self, Rect};
use crate::unity::*;
use serde::{Deserialize, Serialize};
use std::cell::OnceCell;
use std::collections::HashMap;
use tailor_geom::glam::Vec2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MeshStyle {
    /// Interior points on a warp / weft aligned square lattice (right triangles, edges in 4 directions).
    #[default]
    Grid,
    /// Blue-noise interior points (near-equilateral triangles in every orientation, no preferred fold lines).
    Irregular,
}

impl MeshStyle {
    pub fn parse(s: &str) -> Option<MeshStyle> {
        match s.to_ascii_lowercase().as_str() {
            "grid" => Some(MeshStyle::Grid),
            "irregular" => Some(MeshStyle::Irregular),
            _ => None,
        }
    }
}

type Cells = HashMap<(i32, i32), Vec<usize>>;

/// Target edge length over a piece: `fine` on the feature lines (fold lines), growing by `grade` cm per cm of
/// distance, capped at `coarse`.
pub struct MeshSizing {
    pub coarse: f32,
    pub fine: f32,
    pub grade: f32,
    a: Vec<Vec2>,
    b: Vec<Vec2>,
    cells: OnceCell<(Cells, f32, f32)>, // cells, cell size, reach
}

impl MeshSizing {
    pub fn new(coarse: f32, fine: f32) -> MeshSizing {
        MeshSizing { coarse, fine: fine.min(coarse), grade: 0.4, a: vec![], b: vec![], cells: OnceCell::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.a.is_empty()
    }

    pub fn add_line(&mut self, pl: &[Vec2]) {
        for i in 0..pl.len().saturating_sub(1) {
            self.a.push(pl[i]);
            self.b.push(pl[i + 1]);
        }
        self.cells = OnceCell::new();
    }

    fn build_cells(&self) -> (Cells, f32, f32) {
        let reach = ((self.coarse - self.fine) / self.grade.max(1e-4)).max(1e-3);
        let cell = reach.max(1.0);
        let mut cells: Cells = HashMap::new();
        for i in 0..self.a.len() {
            let x0 = floor_to_int((self.a[i].x.min(self.b[i].x) - reach) / cell);
            let x1 = floor_to_int((self.a[i].x.max(self.b[i].x) + reach) / cell);
            let y0 = floor_to_int((self.a[i].y.min(self.b[i].y) - reach) / cell);
            let y1 = floor_to_int((self.a[i].y.max(self.b[i].y) + reach) / cell);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    cells.entry((x, y)).or_default().push(i);
                }
            }
        }
        (cells, cell, reach)
    }

    pub fn at(&self, p: Vec2) -> f32 {
        if self.a.is_empty() {
            return self.coarse;
        }
        let (cells, cell, reach) = self.cells.get_or_init(|| self.build_cells());
        let Some(list) = cells.get(&(floor_to_int(p.x / cell), floor_to_int(p.y / cell))) else {
            return self.coarse;
        };
        let mut best = *reach;
        for &i in list {
            best = best.min(poly::distance_to_segment(p, self.a[i], self.b[i]));
        }
        self.coarse.min(self.fine + self.grade * best)
    }
}

// ------------------------------------------------------------------------------------------------ hashing
fn hash(x: i32, y: i32) -> f32 {
    let mut h = (x.wrapping_mul(73856093) as u32) ^ (y.wrapping_mul(19349663) as u32);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1e995);
    h ^= h >> 15;
    // C#: (h & 0xffff) / 65535f - 0.5f, evaluated in double (see unity::lerp_unclamped2)
    ((h & 0xffff) as f64 / 65535.0 - 0.5) as f32
}

/// `a * b * c` of three floats in one C# expression (double evaluation, one rounding).
#[inline]
fn mul3(a: f32, b: f32, c: f32) -> f32 {
    (a as f64 * b as f64 * c as f64) as f32
}

// ------------------------------------------------------------------------------------------------ SegmentGrid
/// Boundary segments bucketed by horizontal band (inside test) and by cell (distance query).
struct SegmentGrid {
    p: Vec<Vec2>,
    cell: f32,
    x0: f32,
    y0: f32,
    gw: i32,
    gh: i32,
    rows: Vec<Vec<usize>>,
    cells: Vec<Vec<usize>>,
}

impl SegmentGrid {
    fn new(poly: &[Vec2], cell_size: f32) -> SegmentGrid {
        let n = poly.len();
        let r = poly::bounds(poly);
        let cell = cell_size.max(1e-4);
        let x0 = r.x_min - cell;
        let y0 = r.y_min - cell;
        let gw = ceil_to_int((r.width + 2.0 * cell) / cell) + 1;
        let gh = ceil_to_int((r.height + 2.0 * cell) / cell) + 1;
        let mut g = SegmentGrid {
            p: poly.to_vec(),
            cell,
            x0,
            y0,
            gw,
            gh,
            rows: vec![Vec::new(); gh as usize],
            cells: vec![Vec::new(); (gw * gh) as usize],
        };
        for i in 0..n {
            let (a, b) = (g.p[i], g.p[(i + 1) % n]);
            let (ry0, ry1) = (g.row(a.y.min(b.y)), g.row(a.y.max(b.y)));
            let (cx0, cx1) = (g.col(a.x.min(b.x)), g.col(a.x.max(b.x)));
            for y in ry0..=ry1 {
                g.rows[y as usize].push(i);
                for x in cx0..=cx1 {
                    g.cells[(y * gw + x) as usize].push(i);
                }
            }
        }
        g
    }

    fn row(&self, y: f32) -> i32 {
        floor_to_int((y - self.y0) / self.cell).clamp(0, self.gh - 1)
    }
    fn col(&self, x: f32) -> i32 {
        floor_to_int((x - self.x0) / self.cell).clamp(0, self.gw - 1)
    }

    fn inside(&self, q: Vec2) -> bool {
        let list = &self.rows[self.row(q.y) as usize];
        let mut inside = false;
        let n = self.p.len();
        for &i in list {
            let (a, b) = (self.p[(i + 1) % n], self.p[i]);
            if (a.y > q.y) != (b.y > q.y) {
                let x = ((b.x as f64 - a.x as f64) * (q.y as f64 - a.y as f64) / (b.y as f64 - a.y as f64) + a.x as f64) as f32;
                if q.x < x {
                    inside = !inside;
                }
            }
        }
        inside
    }

    /// Distance to the boundary, exact when below `max_d` (otherwise >= max_d).
    fn distance(&self, q: Vec2, max_d: f32) -> f32 {
        let k = ceil_to_int(max_d / self.cell);
        let (cx, cy) = (self.col(q.x), self.row(q.y));
        let n = self.p.len();
        let mut best = f32::MAX;
        for y in (cy - k).max(0)..=(cy + k).min(self.gh - 1) {
            for x in (cx - k).max(0)..=(cx + k).min(self.gw - 1) {
                for &i in &self.cells[(y * self.gw + x) as usize] {
                    best = best.min(poly::distance_to_segment(q, self.p[i], self.p[(i + 1) % n]));
                }
            }
        }
        best
    }
}

// ------------------------------------------------------------------------------------------------ mesh
pub struct ClothMesh {
    /// boundary vertices first (order preserved), then fold-line vertices, then interior points
    pub verts: Vec<Vec2>,
    /// CCW triangles (indices into `verts`; may reference unused vertices - the caller compacts)
    pub tris: Vec<usize>,
    /// per fold line: vertex ids along the line (boundary ids at the end points)
    pub line_verts: Vec<Vec<usize>>,
}

const MAX_LEVEL: i32 = 2;

/// `boundary`: CCW polygon (already sampled at the desired boundary resolution). `spacing`: interior lattice spacing
/// (same units); the lattice is axis aligned (x = weft, y = warp).
pub fn build_cloth_mesh(
    boundary: &[Vec2],
    spacing: f32,
    style: MeshStyle,
    lines: Option<&[Vec<Vec2>]>,
    sizing: Option<&MeshSizing>,
) -> ClothMesh {
    let mut verts: Vec<Vec2> = boundary.to_vec();
    let nb = boundary.len();
    let r = poly::bounds(boundary);
    let h_of = |p: Vec2| -> f32 {
        match sizing {
            Some(s) => spacing.min(s.at(p)),
            None => spacing,
        }
    };
    let index = SegmentGrid::new(boundary, spacing * 2.0);

    // internal lines (fold lines): dense points along the line, grid points kept away from it, so the Delaunay
    // triangulation contains the line's segments as edges (empty diametral circles)
    let mut line_hash: Option<HashMap<(i32, i32), Vec<(Vec2, f32)>>> = None;
    let mut line_verts: Vec<Vec<usize>> = Vec::new();
    if let Some(lines) = lines {
        let mut lh: HashMap<(i32, i32), Vec<(Vec2, f32)>> = HashMap::new();
        for line in lines {
            let mut ids: Vec<usize> = Vec::new();
            if line.len() < 2 {
                line_verts.push(ids);
                continue;
            }
            let hl = h_of(line[0]);
            let pts = poly::resample_spacing(line, hl * 0.7);
            for (k, &p) in pts.iter().enumerate() {
                let mut id: Option<usize> = None;
                if k == 0 || k == pts.len() - 1 {
                    // end points: the nearest boundary vertex (fold lines end at corners)
                    let mut best = hl * 0.6;
                    for i in 0..nb {
                        let d = dist2(boundary[i], p);
                        if d < best {
                            best = d;
                            id = Some(i);
                        }
                    }
                } else if index.inside(p) && index.distance(p, hl * 0.35) >= hl * 0.35 {
                    id = Some(verts.len());
                    verts.push(p);
                }
                let Some(id) = id else { continue };
                ids.push(id);
                let key = (floor_to_int(p.x / spacing), floor_to_int(p.y / spacing));
                lh.entry(key).or_default().push((verts[id], hl));
            }
            line_verts.push(ids);
        }
        line_hash = Some(lh);
    }
    let near_line = |p: Vec2| -> bool {
        let Some(lh) = &line_hash else { return false };
        let (cx, cy) = (floor_to_int(p.x / spacing), floor_to_int(p.y / spacing));
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(l) = lh.get(&(cx + dx, cy + dy)) {
                    for &(qp, qh) in l {
                        let lim = qh * 0.6;
                        if sqr_mag2(qp - p) < lim * lim {
                            return true;
                        }
                    }
                }
            }
        }
        false
    };

    // Interior points: nested lattices aligned with the fabric axes (spacing, spacing/2, spacing/4), anchored at the
    // fabric origin (see the C# comments).
    let local_step = |p: Vec2| -> f32 {
        if sizing.is_none() {
            return spacing;
        }
        let h = h_of(p);
        let mut step = spacing;
        let mut k = 0;
        while k < MAX_LEVEL && h <= 0.75 * step {
            step *= 0.5;
            k += 1;
        }
        step
    };
    let try_add = |p: Vec2, vl: &mut Vec<Vec2>| {
        if !index.inside(p) {
            return;
        }
        let min_dist = local_step(p) * 0.55;
        if index.distance(p, min_dist) < min_dist {
            return;
        }
        if near_line(p) {
            return;
        }
        vl.push(p);
    };
    let ix0 = floor_to_int(r.x_min / spacing);
    let ix1 = ceil_to_int(r.x_max() / spacing);
    let iy0 = floor_to_int(r.y_min / spacing);
    let iy1 = ceil_to_int(r.y_max() / spacing);
    if style == MeshStyle::Irregular {
        let pts = irregular_points(&verts, spacing, (ix0, ix1, iy0, iy1), sizing.is_some(), &local_step, &|p| index.inside(p));
        for p in pts {
            try_add(p, &mut verts);
        }
    } else {
        for iy in iy0..=iy1 {
            for ix in ix0..=ix1 {
                // tiny deterministic jitter breaks co-circular degeneracy of the regular grid
                let jx = mul3(hash(ix, iy), 0.01, spacing);
                let jy = mul3(hash(iy + 7919, ix), 0.01, spacing);
                try_add(
                    Vec2::new(
                        (ix as f32 as f64 * spacing as f64 + jx as f64) as f32,
                        (iy as f32 as f64 * spacing as f64 + jy as f64) as f32,
                    ),
                    &mut verts,
                );
                let Some(sz) = sizing else { continue };
                // finest level this cell may need (size grows at most sizing.grade per cm)
                let c = Vec2::new((ix as f32 + 0.5) * spacing, (iy as f32 + 0.5) * spacing);
                let h_min = h_of(c) - sz.grade * spacing * 0.75;
                for k in 1..=MAX_LEVEL {
                    let step = spacing / (1 << k) as f32;
                    let coarser = step * 2.0;
                    if h_min > coarser * 0.75 {
                        break;
                    }
                    let sub = 1 << k;
                    for sy in 0..sub {
                        for sx in 0..sub {
                            if (sx & 1) == 0 && (sy & 1) == 0 {
                                continue; // on a coarser lattice
                            }
                            let mut p = Vec2::new(ix as f32 * spacing + sx as f32 * step, iy as f32 * spacing + sy as f32 * step);
                            if h_of(p) > coarser * 0.75 {
                                continue;
                            }
                            let (hx, hy) = (ix * sub + sx, iy * sub + sy);
                            p.x += hash(hx + 31 * k, hy) * 0.01 * step;
                            p.y += hash(hy + 7919, hx - 17 * k) * 0.01 * step;
                            try_add(p, &mut verts);
                        }
                    }
                }
            }
        }
    }

    // bins sized for the finest triangles
    let dt = delaunay(&verts, match sizing {
        Some(s) => s.fine.max(spacing * 0.25),
        None => spacing,
    });

    // keep triangles whose centroid lies inside the polygon
    let mut tris = Vec::with_capacity(dt.len() * 3);
    for t in &dt {
        let cen = (verts[t.a] + verts[t.b] + verts[t.c]) / 3.0;
        if !index.inside(cen) {
            continue;
        }
        // also reject triangles that span across the outside through two non-adjacent boundary verts
        if edge_outside(t.a, t.b, nb, &verts, &index) || edge_outside(t.b, t.c, nb, &verts, &index) || edge_outside(t.c, t.a, nb, &verts, &index) {
            continue;
        }
        let area = cross2(verts[t.b] - verts[t.a], verts[t.c] - verts[t.a]);
        if area.abs() < 1e-8 {
            continue;
        }
        if area > 0.0 {
            tris.extend_from_slice(&[t.a, t.b, t.c]);
        } else {
            tris.extend_from_slice(&[t.a, t.c, t.b]);
        }
    }
    ClothMesh { verts, tris, line_verts }
}

fn edge_outside(i: usize, j: usize, nb: usize, v: &[Vec2], index: &SegmentGrid) -> bool {
    if i >= nb || j >= nb {
        return false;
    }
    let d = i.abs_diff(j);
    if d == 1 || d == nb - 1 {
        return false;
    }
    let mid = (v[i] + v[j]) * 0.5;
    !index.inside(mid)
}

/// Irregular interior points, same density as the lattice (one point per lattice cell): every lattice point is moved by
/// a hashed jitter of one cell, then a few rounds of short range repulsion spread them into blue noise. Boundary and
/// fold line points (`fixed`) do not move. Returns the relaxed points (the caller filters them with `try_add`).
fn irregular_points(
    fixed: &[Vec2],
    spacing: f32,
    (ix0, ix1, iy0, iy1): (i32, i32, i32, i32),
    _has_sizing: bool,
    local_step: &dyn Fn(Vec2) -> f32,
    inside: &dyn Fn(Vec2) -> bool,
) -> Vec<Vec2> {
    const JITTER: f32 = 1.0;
    const PACKING: f32 = 1.0746; // sqrt(2 / sqrt(3)): equilateral spacing at density 1 / step^2
    const ROUNDS: usize = 8;
    let n_fixed = fixed.len();
    let mut pts: Vec<Vec2> = fixed.to_vec();
    let mut step: Vec<f32> = fixed.iter().map(|&p| local_step(p)).collect();
    let cand = |p: Vec2, h: f32, pts: &mut Vec<Vec2>, step: &mut Vec<f32>| {
        if !inside(p) {
            return;
        }
        pts.push(p);
        step.push(h);
    };
    for iy in iy0..=iy1 {
        for ix in ix0..=ix1 {
            let c = Vec2::new(ix as f32 * spacing, iy as f32 * spacing);
            let h0 = local_step(c);
            if h0 >= spacing * 0.99 {
                cand(c + Vec2::new(hash(ix, iy), hash(iy + 7919, ix)) * (JITTER * spacing), spacing, &mut pts, &mut step);
                continue;
            }
            // finer level wanted here (sizing field): sub-lattice of this cell, jittered at its own scale
            let sub = round_to_int(spacing / h0).clamp(1, 4);
            let st = spacing / sub as f32;
            for sy in 0..sub {
                for sx in 0..sub {
                    let (hx, hy) = (ix * sub + sx, iy * sub + sy);
                    let p = c
                        + Vec2::new(sx as f32, sy as f32) * st
                        + Vec2::new(hash(hx + 31 * sub, hy), hash(hy + 7919, hx - 17 * sub)) * (JITTER * st);
                    cand(p, st, &mut pts, &mut step);
                }
            }
        }
    }

    // relaxation: counting-sort grid over all points (cells larger than the interaction radius)
    let n = pts.len();
    if n == n_fixed {
        return Vec::new();
    }
    let cell = spacing * PACKING * 1.05;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for p in &pts {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    let gw = ceil_to_int((max_x - min_x) / cell) + 3;
    let gh = ceil_to_int((max_y - min_y) / cell) + 3;
    let mut start = vec![0usize; (gw * gh + 1) as usize];
    let mut order = vec![0usize; n];
    let mut cell_of = vec![0i32; n];
    let mut delta = vec![Vec2::ZERO; n];
    for _round in 0..ROUNDS {
        start.iter_mut().for_each(|s| *s = 0);
        for i in 0..n {
            let cx = (floor_to_int((pts[i].x - min_x) / cell) + 1).clamp(0, gw - 1);
            let cy = (floor_to_int((pts[i].y - min_y) / cell) + 1).clamp(0, gh - 1);
            cell_of[i] = cx + cy * gw;
            start[cell_of[i] as usize + 1] += 1;
        }
        for k in 0..(gw * gh) as usize {
            start[k + 1] += start[k];
        }
        let mut cursor = start.clone();
        for i in 0..n {
            order[cursor[cell_of[i] as usize]] = i;
            cursor[cell_of[i] as usize] += 1;
        }
        for i in n_fixed..n {
            let p = pts[i];
            let mut d = Vec2::ZERO;
            let (cx, cy) = (cell_of[i] % gw, cell_of[i] / gw);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (cx + dx, cy + dy);
                    if nx < 0 || ny < 0 || nx >= gw || ny >= gh {
                        continue;
                    }
                    let (k0, k1) = (start[(nx + ny * gw) as usize], start[(nx + ny * gw) as usize + 1]);
                    for k in k0..k1 {
                        let j = order[k];
                        if j == i {
                            continue;
                        }
                        let mut e = p - pts[j];
                        let r0 = PACKING * 0.5 * (step[i] + step[j]);
                        let l2 = sqr_mag2(e);
                        if l2 >= r0 * r0 {
                            continue;
                        }
                        let mut l = l2.sqrt();
                        if l < 1e-6 {
                            e = Vec2::new(hash(i as i32, j as i32), hash(j as i32, i as i32));
                            l = mag2(e).max(1e-6);
                        }
                        // a fixed neighbour takes none of the correction
                        let share = if j < n_fixed { 1.0 } else { 0.5 };
                        d += e / l * ((r0 - l) * share);
                    }
                }
            }
            let lim = 0.3 * step[i];
            let dl = mag2(d);
            delta[i] = if dl > lim { d * (lim / dl) } else { d };
        }
        for i in n_fixed..n {
            pts[i] += delta[i];
        }
    }
    pts[n_fixed..].to_vec()
}

// ------------------------------------------------------------------------------------------------ Delaunay
#[derive(Clone, Copy)]
struct Tri {
    a: usize,
    b: usize,
    c: usize,
    ccx: f64,
    ccy: f64,
    r2: f64,
}

/// Bowyer-Watson with a uniform grid over circumcircles: each triangle is registered in the cells its circumcircle's
/// bounding box overlaps, so an inserted point only tests the triangles of its own cell (plus the few huge triangles
/// still attached to the super triangle). Points are inserted along a Hilbert curve.
fn delaunay(pts: &[Vec2], spacing: f32) -> Vec<Tri> {
    // Double precision, centred coordinates: float incircle tests against a large super triangle misfire for
    // cm-sized triangles and leave holes in the mesh.
    let r: Rect = poly::bounds(pts);
    let c = r.center();
    let (cx, cy) = (c.x as f64, c.y as f64);
    let size = r.width.max(r.height) as f64 * 4.0 + 10.0;
    let n = pts.len();
    let mut px = vec![0f64; n + 3];
    let mut py = vec![0f64; n + 3];
    for i in 0..n {
        px[i] = pts[i].x as f64 - cx;
        py[i] = pts[i].y as f64 - cy;
    }
    px[n] = -size;
    py[n] = -size;
    px[n + 1] = size;
    py[n + 1] = -size;
    px[n + 2] = 0.0;
    py[n + 2] = size;

    let cell = (spacing as f64 * 2.0).max(1e-3);
    let x0 = r.x_min as f64 - cx - cell;
    let y0 = r.y_min as f64 - cy - cell;
    let gw = (((r.width as f64 + 2.0 * cell) / cell).ceil() as i64 + 1).max(1);
    let gh = (((r.height as f64 + 2.0 * cell) / cell).ceil() as i64 + 1).max(1);
    let big_r = cell * 6.0;
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); (gw * gh) as usize];
    let mut big: Vec<usize> = Vec::new();
    let mut tris: Vec<Tri> = Vec::new();
    let mut alive: Vec<bool> = Vec::new();

    let register = |t: usize, tris: &Vec<Tri>, cells: &mut Vec<Vec<usize>>, big: &mut Vec<usize>| {
        let tr = tris[t];
        let rr = tr.r2.sqrt();
        let ax = ((tr.ccx - rr - x0) / cell).floor() as i64;
        let bx = ((tr.ccx + rr - x0) / cell).floor() as i64;
        let ay = ((tr.ccy - rr - y0) / cell).floor() as i64;
        let by = ((tr.ccy + rr - y0) / cell).floor() as i64;
        if rr > big_r || ax < 0 || ay < 0 || bx >= gw || by >= gh {
            big.push(t);
            return;
        }
        for yy in ay..=by {
            for xx in ax..=bx {
                cells[(yy * gw + xx) as usize].push(t);
            }
        }
    };

    tris.push(make_tri(n, n + 1, n + 2, &px, &py));
    alive.push(true);
    register(0, &tris, &mut cells, &mut big);
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut bad: Vec<usize> = Vec::new();

    // Insertion order along a Hilbert curve (see the C# comments).
    let mut order: Vec<usize> = (0..n).collect();
    {
        let span = (r.width.max(r.height) as f64).max(1e-3);
        let hkey: Vec<i64> = (0..n)
            .map(|i| {
                let hx = (65535.0f64).min((pts[i].x - r.x_min) as f64 / span * 65535.0) as i32;
                let hy = (65535.0f64).min((pts[i].y - r.y_min) as f64 / span * 65535.0) as i32;
                hilbert_index(hx, hy)
            })
            .collect();
        order.sort_by_key(|&i| hkey[i]);
    }

    for &i in &order {
        let (x, y) = (px[i], py[i]);
        bad.clear();
        let test = |t: usize, tris: &Vec<Tri>| -> bool {
            let tr = &tris[t];
            let (dx, dy) = (tr.ccx - x, tr.ccy - y);
            dx * dx + dy * dy < tr.r2 * (1.0 - 1e-12)
        };
        // huge triangles (compacting dead entries on the way)
        let mut k = big.len() as isize - 1;
        while k >= 0 {
            let t = big[k as usize];
            if !alive[t] {
                let last = big.len() - 1;
                big[k as usize] = big[last];
                big.pop();
            } else if test(t, &tris) {
                bad.push(t);
            }
            k -= 1;
        }
        let gx = ((x - x0) / cell).floor() as i64;
        let gy = ((y - y0) / cell).floor() as i64;
        let ci = (gy.clamp(0, gh - 1) * gw + gx.clamp(0, gw - 1)) as usize;
        let list = &mut cells[ci];
        let mut k = list.len() as isize - 1;
        while k >= 0 {
            let t = list[k as usize];
            if !alive[t] {
                let last = list.len() - 1;
                list[k as usize] = list[last];
                list.pop();
            } else if test(t, &tris) && !bad.contains(&t) {
                bad.push(t);
            }
            k -= 1;
        }

        edges.clear();
        for &t in &bad {
            let tr = tris[t];
            add_edge(&mut edges, tr.a, tr.b);
            add_edge(&mut edges, tr.b, tr.c);
            add_edge(&mut edges, tr.c, tr.a);
            alive[t] = false;
        }
        for &(e0, e1) in &edges {
            let nt = make_tri(e0, e1, i, &px, &py);
            if nt.r2 > 0.0 {
                tris.push(nt);
                alive.push(true);
                let id = tris.len() - 1;
                register(id, &tris, &mut cells, &mut big);
            }
        }
    }
    let mut result = Vec::with_capacity(tris.len() / 2);
    for t in 0..tris.len() {
        if !alive[t] {
            continue;
        }
        let tr = tris[t];
        if tr.a >= n || tr.b >= n || tr.c >= n {
            continue;
        }
        result.push(tr);
    }
    result
}

/// Position of (x, y) on the order-16 Hilbert curve over [0, 65535]^2.
fn hilbert_index(mut x: i32, mut y: i32) -> i64 {
    let mut d: i64 = 0;
    let mut s: i32 = 1 << 15;
    while s > 0 {
        let rx = if (x & s) > 0 { 1 } else { 0 };
        let ry = if (y & s) > 0 { 1 } else { 0 };
        d += s as i64 * s as i64 * ((3 * rx) ^ ry) as i64;
        if ry == 0 {
            if rx == 1 {
                x = 65535 - x;
                y = 65535 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s >>= 1;
    }
    d
}

fn add_edge(edges: &mut Vec<(usize, usize)>, a: usize, b: usize) {
    for i in 0..edges.len() {
        let e = edges[i];
        if (e.0 == b && e.1 == a) || (e.0 == a && e.1 == b) {
            let last = edges.len() - 1;
            edges[i] = edges[last];
            edges.pop();
            return;
        }
    }
    edges.push((a, b));
}

fn make_tri(a: usize, b: usize, c: usize, px: &[f64], py: &[f64]) -> Tri {
    let (ax, ay, bx, by, cx, cy) = (px[a], py[a], px[b], py[b], px[c], py[c]);
    let d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    let mut t = Tri { a, b, c, ccx: 0.0, ccy: 0.0, r2: 0.0 };
    if d.abs() < 1e-14 {
        t.r2 = -1.0;
        return t;
    }
    let (a2, b2, c2) = (ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy);
    t.ccx = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d;
    t.ccy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
    let (dx, dy) = (t.ccx - ax, t.ccy - ay);
    t.r2 = dx * dx + dy * dy;
    t
}
