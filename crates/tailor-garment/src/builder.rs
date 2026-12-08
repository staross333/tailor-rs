//! Garment mesh builder (port of Unity `GarmentBuilder.Build` + `GarmentData` + `StudioPattern.ToBuilderInput` +
//! `CutPiece` / `SewnSeam`, meshing half). Units: pattern / uv in cm, positions in metres, mass in kg.
//!
//! Winding: Unity stored `tris` as `(a, c, b)` of the CCW (in pattern space, seen from outside) triangle `(a, b, c)`
//! because its front faces are clockwise. tailor-rs is right-handed (outward normal = `cross(b - a, c - a)`), so
//! `GarmentData::tris` stores the CCW triangle `(a, b, c)` itself; with the arranged positions this gives outward
//! normals (Unity's z axis is mirrored, which flips both conventions at once). `tris_unity_order()` gives the C# list.
//!
//! Without a body the positions are the flat pattern (`x * 0.01, y * 0.01, 0`); [`crate::arrange`] places them.

use crate::fabric::Fabric;
use crate::poly;
use crate::triangulator::{build_cloth_mesh, MeshSizing, MeshStyle};
use crate::unity::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;
use tailor_geom::glam::{Vec2, Vec3};
use tailor_pattern::{preset, SGarment, Slot};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BendKind {
    /// flat rest state inside a piece
    Regular,
    /// rests folded 180 degrees (pleat crease, collar roll); negative compliance = gated when `gated`
    Fold,
    /// across a seam (negative compliance: faded in once the seam has closed)
    Seam,
}

#[derive(Debug, Clone, Serialize)]
pub struct SeamInfo {
    /// index into `pattern.seams`
    pub def: u32,
    pub label: String,
    pub samples: usize,
    pub pairs: usize,
}

/// Simulation-ready garment (Unity `GarmentData`). Units: metres, kg.
#[derive(Debug, Clone)]
pub struct GarmentData {
    pub name: String,
    /// preset id of the pattern (`SGarment::id`)
    pub id: String,
    pub slot: Option<Slot>,
    pub fabric: Fabric,
    pub color: [f32; 3],
    /// optional colour per piece (index = piece; alpha 0 = `color`)
    pub piece_colors: Vec<[f32; 4]>,
    /// helper pieces (`SPiece::helper`: simulated, not exported), per piece
    pub piece_helper: Vec<bool>,
    /// timing breakdown of the build (diagnostics)
    pub build_profile: String,
    pub warnings: Vec<String>,

    pub pos: Vec<Vec3>,
    /// fabric space (cm). Fabric space == pattern space for studio garments
    pub uv: Vec<Vec2>,
    /// pattern space (cm)
    pub pat: Vec<Vec2>,
    pub piece: Vec<u32>,
    pub mass: Vec<f32>,
    pub near_seam: Vec<bool>,
    /// CCW triangles `(a, b, c)` in pattern space, outward normal = `cross(b - a, c - a)` once arranged
    pub tris: Vec<u32>,

    pub stretch: Vec<[u32; 2]>,
    pub stretch_rest: Vec<f32>,
    pub stretch_compliance: Vec<f32>,
    /// per triangle membrane (continuum) stretch: vertices (CCW in fabric space), inverse rest matrix in the weft (x) /
    /// warp (y) frame (m00, m01, m10, m11; metres) and compliances (weft, warp, shear, 0) = 1 / (k * area)
    pub membrane: Vec<[u32; 3]>,
    pub mem_inv_dm: Vec<[f32; 4]>,
    pub mem_compliance: Vec<[f32; 4]>,
    /// Bergou hinges: (edge a, edge b, opposite o1, opposite o2)
    pub bend: Vec<[u32; 4]>,
    pub bend_k: Vec<[f32; 4]>,
    /// negative = gated (seam hinges, gated folds): the solver fades them in once the seams are closed
    pub bend_compliance: Vec<f32>,
    pub bend_kind: Vec<BendKind>,
    /// seam particle pairs (a on the A side, b on the B side)
    pub seams: Vec<[u32; 2]>,
    pub seam_labels: Vec<String>,
    /// index of the seam definition (`pattern.seams`) of each pair
    pub seam_of: Vec<u32>,
    /// per resolved seam: number of samples sewn per side and how many of them ended up as particle pairs
    pub seam_info: Vec<SeamInfo>,

    pub piece_names: Vec<String>,
    /// per vertex: on a pressed fold line (pleat crease, collar roll)
    pub crease: Vec<bool>,
    /// optional per-vertex symmetry plane mode (0 free, 1 x >= 0, 2 on x = 0); unused by the studio
    pub plane: Option<Vec<u8>>,
    /// render a mirror image across x = 0 (half draping); unused by the studio
    pub mirror_render: bool,
    /// boundary loop of single-piece garments (drape sheets); unused by the studio
    pub boundary_loop: Option<Vec<u32>>,

    /// the pattern this was built from (mirrors synced); the arranger needs the piece outlines / placements
    pub pattern: SGarment,
}

impl GarmentData {
    pub fn vertex_count(&self) -> usize {
        self.pos.len()
    }
    pub fn triangle_count(&self) -> usize {
        self.tris.len() / 3
    }
    pub fn total_mass(&self) -> f32 {
        self.mass.iter().sum()
    }
    /// The triangle list as Unity stored it: `(a, c, b)` per triangle.
    pub fn tris_unity_order(&self) -> Vec<u32> {
        self.tris.chunks_exact(3).flat_map(|t| [t[0], t[2], t[1]]).collect()
    }
}

#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub spacing_cm: f32,
    pub style: MeshStyle,
    /// `None` = the preset's default material (poplin / twill / knit)
    pub fabric: Option<Fabric>,
    /// target edge length on fold lines relative to the piece's spacing (1 = off, the Unity default)
    pub fold_refine: f32,
}

impl BuildOptions {
    pub fn new(spacing_cm: f32, style: MeshStyle) -> BuildOptions {
        BuildOptions { spacing_cm, style, fabric: None, fold_refine: 1.0 }
    }
}

/// `build_garment(pattern, spacing_cm, style)`: mesh a pattern with the preset's default fabric.
pub fn build_garment(pattern: &SGarment, spacing_cm: f32, style: MeshStyle) -> Result<GarmentData, String> {
    build_garment_with(pattern, &BuildOptions::new(spacing_cm, style))
}

struct CutFold {
    pts: Vec<Vec2>,
    strength: f32,
    gated: bool,
}

/// A piece as the builder sees it (Unity `CutPiece`): fabric space == pattern space, edges are the dense polylines.
struct CutPiece {
    id: String,
    edges: Vec<Vec<Vec2>>,
    folds: Vec<CutFold>,
    mesh_scale: f32,
}

struct SeamSample {
    seam: usize,
    index: usize,
    is_a: bool,
    s: f32,
}

pub fn build_garment_with(pattern: &SGarment, opt: &BuildOptions) -> Result<GarmentData, String> {
    let spacing_cm = opt.spacing_cm;
    if !(0.2..=10.0).contains(&spacing_cm) {
        return Err(format!("spacing {spacing_cm} cm out of range"));
    }
    let mut pat = pattern.clone();
    pat.sync_mirrors();
    let info = preset(&pat.id);
    let fabric = opt.fabric.clone().unwrap_or_else(|| Fabric::for_slot(info.map(|i| i.fabric).unwrap_or("shirting")));

    // ---- ToBuilderInput
    let pieces: Vec<CutPiece> = pat
        .pieces
        .iter()
        .map(|p| CutPiece {
            id: p.id.clone(),
            edges: (0..p.edge_count()).map(|k| p.edge_polyline(k)).collect(),
            folds: p.folds.iter().map(|f| CutFold { pts: f.pts.clone(), strength: f.strength, gated: f.gated }).collect(),
            mesh_scale: if p.mesh_scale > 0.0 { p.mesh_scale.clamp(0.25, 4.0) } else { 1.0 },
        })
        .collect();
    let by_id: HashMap<&str, usize> = pieces.iter().enumerate().map(|(i, p)| (p.id.as_str(), i)).collect();

    let mut g = GarmentData {
        name: pat.name.clone(),
        id: pat.id.clone(),
        slot: info.map(|i| i.slot),
        fabric,
        color: pat.color,
        piece_colors: pat.pieces.iter().map(|p| p.color).collect(),
        piece_helper: pat.pieces.iter().map(|p| p.helper).collect(),
        build_profile: String::new(),
        warnings: vec![],
        pos: vec![],
        uv: vec![],
        pat: vec![],
        piece: vec![],
        mass: vec![],
        near_seam: vec![],
        tris: vec![],
        stretch: vec![],
        stretch_rest: vec![],
        stretch_compliance: vec![],
        membrane: vec![],
        mem_inv_dm: vec![],
        mem_compliance: vec![],
        bend: vec![],
        bend_k: vec![],
        bend_compliance: vec![],
        bend_kind: vec![],
        seams: vec![],
        seam_labels: vec![],
        seam_of: vec![],
        seam_info: vec![],
        piece_names: vec![],
        crease: vec![],
        plane: None,
        mirror_render: false,
        boundary_loop: None,
        pattern: pat.clone(),
    };
    let t_start = Instant::now();
    let (mut t_mesh, mut t_cons) = (0.0f64, 0.0f64);
    let piece_spacing = |pi: usize| spacing_cm * if pieces[pi].mesh_scale > 0.0 { pieces[pi].mesh_scale } else { 1.0 };

    // ---------------------------------------------------------- resolve seams (single edge chains)
    struct Seam {
        def: usize,
        pa: usize,
        ea: usize,
        pb: usize,
        eb: usize,
        reversed: bool,
        no_hinge: bool,
        label: String,
    }
    let mut seams: Vec<Seam> = Vec::new();
    for (si, s) in pat.seams.iter().enumerate() {
        let (Some(&pa), Some(&pb)) = (by_id.get(s.a.as_str()), by_id.get(s.b.as_str())) else {
            g.warnings.push(format!("seam {}: missing piece", s.label()));
            continue;
        };
        if s.ea >= pieces[pa].edges.len() || s.eb >= pieces[pb].edges.len() {
            g.warnings.push(format!("seam {}: missing edges", s.label()));
            continue;
        }
        seams.push(Seam {
            def: si,
            pa,
            ea: s.ea,
            pb,
            eb: s.eb,
            reversed: s.reversed,
            no_hinge: s.tack,
            label: format!("s{}:{}", si, s.label()),
        });
    }

    // ---------------------------------------------------------- final edge polylines (no cut deviation / allowance)
    let mut final_edges: Vec<Vec<Vec<Vec2>>> = Vec::new();
    for p in &pieces {
        let mut list: Vec<Vec<Vec2>> = p.edges.iter().map(|e| poly::resample_spacing(e, 0.5)).collect();
        // weld corners
        let n = list.len();
        for ei in 0..n {
            let next = (ei + 1) % n;
            let last = *list[ei].last().unwrap();
            let first = list[next][0];
            let m = (last + first) * 0.5;
            *list[ei].last_mut().unwrap() = m;
            list[next][0] = m;
        }
        final_edges.push(list);
    }

    // ---------------------------------------------------------- seam sample params per edge
    let mut forced: HashMap<(usize, usize), Vec<SeamSample>> = HashMap::new();
    let mut seam_counts: Vec<usize> = Vec::new();
    for (si, s) in seams.iter().enumerate() {
        let la = poly::length(&final_edges[s.pa][s.ea]);
        let lb = poly::length(&final_edges[s.pb][s.eb]);
        // seams are sampled denser than free edges so the two layers close without slits (finer piece decides)
        let hs = piece_spacing(s.pa).min(piece_spacing(s.pb));
        let n = (round_to_int(la.max(lb) / (hs * 0.5)) + 1).max(2) as usize;
        seam_counts.push(n);
        for i in 0..n {
            let u = i as f32 / (n - 1) as f32;
            // single-edge chains: acc = 0, the sample lands on that edge, clamped to its length
            forced.entry((s.pa, s.ea)).or_default().push(SeamSample { seam: si, index: i, is_a: true, s: (u * la).clamp(0.0, la) });
            let ub = if s.reversed { 1.0 - u } else { u };
            forced.entry((s.pb, s.eb)).or_default().push(SeamSample { seam: si, index: i, is_a: false, s: (ub * lb).clamp(0.0, lb) });
        }
    }
    let mut seam_vert_a: Vec<Vec<i64>> = seam_counts.iter().map(|&n| vec![-1; n]).collect();
    let mut seam_vert_b: Vec<Vec<i64>> = seam_counts.iter().map(|&n| vec![-1; n]).collect();

    // ---------------------------------------------------------- per piece mesh
    for (pi, p) in pieces.iter().enumerate() {
        g.piece_names.push(p.id.clone());
        let fe = &final_edges[pi];
        let hp = piece_spacing(pi);
        let bs = hp * 0.7; // interior / boundary spacing
        // graded mesh: fine along the fold lines (off unless fold_refine < 0.99)
        let mut sizing: Option<MeshSizing> = None;
        if !p.folds.is_empty() && opt.fold_refine < 0.99 {
            let mut s = MeshSizing::new(hp, hp * opt.fold_refine);
            for f in &p.folds {
                s.add_line(&f.pts);
            }
            sizing = Some(s);
        }
        let mut boundary: Vec<Vec2> = Vec::new();
        let mut corner_idx = vec![0usize; fe.len()];
        // (boundary idx, seam, index, is_a)
        let mut bseam: Vec<(usize, usize, usize, bool)> = Vec::new();
        let mut pend: Vec<(usize, usize, usize, bool)> = Vec::new(); // (edge, seam, index, is_a)
        for ei in 0..fe.len() {
            let pl = &fe[ei];
            let cum = poly::cumulative(pl);
            let len = cum[cum.len() - 1];
            corner_idx[ei] = boundary.len();
            boundary.push(pl[0]);
            let eps = (0.2 * bs).min(0.25 * len);
            if let Some(fl) = forced.get_mut(&(pi, ei)) {
                fl.sort_by(|x, y| x.s.partial_cmp(&y.s).unwrap_or(std::cmp::Ordering::Equal));
                let mut last_s = 0.0f32;
                let mut last_idx = corner_idx[ei];
                for smp in fl.iter() {
                    if smp.s <= eps {
                        bseam.push((corner_idx[ei], smp.seam, smp.index, smp.is_a));
                        continue;
                    }
                    if smp.s >= len - eps {
                        pend.push((ei, smp.seam, smp.index, smp.is_a));
                        continue;
                    }
                    if smp.s - last_s < 0.25 * bs && last_idx != corner_idx[ei] {
                        bseam.push((last_idx, smp.seam, smp.index, smp.is_a));
                        continue;
                    }
                    last_idx = boundary.len();
                    last_s = smp.s;
                    boundary.push(poly::sample_at(pl, &cum, smp.s));
                    bseam.push((last_idx, smp.seam, smp.index, smp.is_a));
                }
            } else if sizing.is_none() {
                let m = round_to_int(len / bs).max(1);
                for k in 1..m {
                    boundary.push(poly::sample_at(pl, &cum, (len as f64 * k as f64 / m as f64) as f32));
                }
            } else {
                let sz = sizing.as_ref().unwrap();
                // samples follow the size field: equal steps of the integrated sample density 1/(0.7 h)
                let kk = ceil_to_int(len / 0.2).max(2) as usize;
                let mut dens = vec![0.0f32; kk + 1];
                for k in 1..=kk {
                    let s = len * (k as f32 - 0.5) / kk as f32;
                    let h = hp.min(sz.at(poly::sample_at(pl, &cum, s)));
                    dens[k] = dens[k - 1] + (len / kk as f32) / (0.7 * h);
                }
                let m = round_to_int(dens[kk]).max(1);
                let mut j = 1usize;
                for k in 1..m {
                    let target = dens[kk] * k as f32 / m as f32;
                    while j < kk && dens[j] < target {
                        j += 1;
                    }
                    let t = (target - dens[j - 1]) / (dens[j] - dens[j - 1]).max(1e-6);
                    boundary.push(poly::sample_at(pl, &cum, len * ((j - 1) as f32 + t) / kk as f32));
                }
            }
        }
        for pe in &pend {
            bseam.push((corner_idx[(pe.0 + 1) % fe.len()], pe.1, pe.2, pe.3));
        }

        // triangulate in fabric space (grid aligned with warp / weft); fabric space == pattern space
        if tailor_geom::poly2d::signed_area(&boundary) < 0.0 {
            g.warnings.push(format!("{}: boundary not CCW", p.id));
        }
        let fold_lines: Option<Vec<Vec<Vec2>>> = if p.folds.is_empty() { None } else { Some(p.folds.iter().map(|f| f.pts.clone()).collect()) };
        let t0 = Instant::now();
        let mesh = build_cloth_mesh(&boundary, hp, opt.style, fold_lines.as_deref(), sizing.as_ref());
        t_mesh += t0.elapsed().as_secs_f64() * 1000.0;

        // compact (drop unreferenced vertices)
        let mut used = vec![false; mesh.verts.len()];
        for &t in &mesh.tris {
            used[t] = true;
        }
        let mut remap = vec![-1i64; mesh.verts.len()];
        let base = g.pos.len();
        let mut count = 0usize;
        for i in 0..mesh.verts.len() {
            if !used[i] {
                continue;
            }
            remap[i] = (base + count) as i64;
            count += 1;
            let f = mesh.verts[i];
            g.uv.push(f);
            g.pat.push(f);
            g.pos.push(Vec3::new(f.x * 0.01, f.y * 0.01, 0.0));
            g.piece.push(pi as u32);
            g.mass.push(0.0);
            g.near_seam.push(false);
        }
        for &(bidx, seam, index, is_a) in &bseam {
            let gi = remap[bidx];
            if is_a {
                seam_vert_a[seam][index] = gi;
            } else {
                seam_vert_b[seam][index] = gi;
            }
        }

        // fold lines -> mesh edges whose hinges rest folded
        let mut fold_edges: Option<HashMap<u64, f32>> = None;
        for (li, ids) in mesh.line_verts.iter().enumerate() {
            for k in 0..ids.len().saturating_sub(1) {
                let (a, b) = (remap[ids[k]], remap[ids[k + 1]]);
                if a < 0 || b < 0 || a == b {
                    continue;
                }
                // negative = gated (faded in once the seams have closed)
                let sgn = if p.folds[li].gated { -1.0 } else { 1.0 };
                fold_edges.get_or_insert_with(HashMap::new).insert(edge_key(a as u32, b as u32), sgn * p.folds[li].strength.max(0.01));
            }
        }

        // triangles (CCW in fabric space) + stretch / bending constraints
        let tri: Vec<u32> = mesh.tris.iter().map(|&t| remap[t] as u32).collect();
        let t1 = Instant::now();
        add_triangles_and_constraints(&mut g, &tri, fold_edges.as_ref());
        t_cons += t1.elapsed().as_secs_f64() * 1000.0;
        if fold_edges.is_some() {
            g.crease.resize(g.pos.len(), false);
            for ids in &mesh.line_verts {
                for &id in ids {
                    if remap[id] >= 0 {
                        g.crease[remap[id] as usize] = true;
                    }
                }
            }
        }
    }
    g.crease.resize(g.pos.len(), false);
    let t_pieces = t_start.elapsed().as_secs_f64() * 1000.0;

    // ---------------------------------------------------------- seam constraints
    for (si, s) in seams.iter().enumerate() {
        let mut info = SeamInfo { def: s.def as u32, label: s.label.clone(), samples: seam_counts[si], pairs: 0 };
        for i in 0..seam_counts[si] {
            let (a, b) = (seam_vert_a[si][i], seam_vert_b[si][i]);
            if a < 0 || b < 0 || a == b {
                continue;
            }
            info.pairs += 1;
            g.seams.push([a as u32, b as u32]);
            g.seam_labels.push(format!("{}{}", s.label, if s.reversed { " (rev)" } else { "" }));
            g.seam_of.push(s.def as u32);
            g.near_seam[a as usize] = true;
            g.near_seam[b as usize] = true;
        }
        g.seam_info.push(info);
    }
    let hinged: Vec<bool> = seams.iter().map(|s| !s.no_hinge).collect();
    add_seam_hinges(&mut g, &seam_vert_a, &seam_vert_b, &seam_counts, &hinged);
    let t_hinge = t_start.elapsed().as_secs_f64() * 1000.0;
    // widen "near seam" flag by 2 rings using pattern distance
    mark_near_seam(&mut g, spacing_cm * 2.6);
    let t_near = t_start.elapsed().as_secs_f64() * 1000.0;

    for m in g.mass.iter_mut() {
        if *m <= 0.0 {
            *m = 1e-5;
        }
    }
    g.build_profile = format!(
        "total {:.0} ms: mesh {:.0}, constraints {:.0}, seams+hinges {:.0}, nearSeam {:.0}",
        t_near,
        t_mesh,
        t_cons,
        t_hinge - t_pieces,
        t_near - t_hinge
    );
    Ok(g)
}

#[inline]
/// The game mesh (`QuadGarment`) of `src` as a simulation garment at `pos` (metres): same fabric, constraints made by
/// the same code as the simulation mesh (membrane, edges, Bergou hinges from the flat pattern), seam pairs kept (rest 0).
pub fn garment_from_quads(q: &crate::QuadGarment, src: &GarmentData, pos: Vec<Vec3>) -> Result<GarmentData, String> {
    let n = q.pat.len();
    if pos.len() != n {
        return Err(format!("{} positions for {} game vertices", pos.len(), n));
    }
    let mut g = GarmentData {
        name: src.name.clone(),
        id: src.id.clone(),
        slot: src.slot.clone(),
        fabric: src.fabric.clone(),
        color: src.color,
        piece_colors: src.piece_colors.clone(),
        piece_helper: src.piece_helper.clone(),
        build_profile: String::new(),
        warnings: vec![],
        pos,
        uv: q.pat.clone(),
        pat: q.pat.clone(),
        piece: q.piece.clone(),
        mass: vec![0.0; n],
        near_seam: vec![false; n],
        tris: vec![],
        stretch: vec![],
        stretch_rest: vec![],
        stretch_compliance: vec![],
        membrane: vec![],
        mem_inv_dm: vec![],
        mem_compliance: vec![],
        bend: vec![],
        bend_k: vec![],
        bend_compliance: vec![],
        bend_kind: vec![],
        seams: q.seams.clone(),
        seam_labels: q.seam_labels.clone(),
        seam_of: vec![0; q.seams.len()],
        seam_info: vec![],
        piece_names: q.piece_names.clone(),
        crease: vec![false; n],
        plane: None,
        mirror_render: false,
        boundary_loop: None,
        pattern: src.pattern.clone(),
    };
    add_triangles_and_constraints(&mut g, &q.tris, None);
    // vertices of no triangle (should not happen) still need a finite mass
    let m_min = g.mass.iter().copied().filter(|&m| m > 0.0).fold(f32::INFINITY, f32::min);
    for m in g.mass.iter_mut() {
        if *m <= 0.0 {
            *m = if m_min.is_finite() { m_min } else { 1e-4 };
        }
    }
    Ok(g)
}

pub fn edge_key(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    ((lo as u64) << 32) | hi as u64
}

fn tri_area(g: &GarmentData, a: u32, b: u32, c: u32) -> f32 {
    let (pa, pb, pc) = (g.pat[a as usize], g.pat[b as usize], g.pat[c as usize]);
    cross2(pb - pa, pc - pa).abs() * 0.5 * 1e-4
}

struct EdgeOpp {
    a: u32,
    b: u32,
    o1: u32,
    o2: i64,
}

fn add_triangles_and_constraints(g: &mut GarmentData, tri: &[u32], folds: Option<&HashMap<u64, f32>>) {
    let density = g.fabric.density_kg_m2();
    let shear_g = g.fabric.shear_modulus();
    let (weft, warp) = (g.fabric.weft, g.fabric.warp);
    let mut edge_opp: Vec<EdgeOpp> = Vec::new();
    let mut edge_index: HashMap<u64, usize> = HashMap::with_capacity(tri.len());
    let mut add_edge_opp = |a: u32, b: u32, opp: u32, list: &mut Vec<EdgeOpp>| {
        let (lo, hi) = (a.min(b), a.max(b));
        let key = ((lo as u64) << 32) | hi as u64;
        if let Some(&i) = edge_index.get(&key) {
            list[i].o2 = opp as i64;
        } else {
            edge_index.insert(key, list.len());
            list.push(EdgeOpp { a: lo, b: hi, o1: opp, o2: -1 });
        }
    };
    for t in tri.chunks_exact(3) {
        let (a, b, c) = (t[0], t[1], t[2]);
        g.tris.extend_from_slice(&[a, b, c]);
        let area = tri_area(g, a, b, c);
        let m3 = area * density / 3.0;
        g.mass[a as usize] += m3;
        g.mass[b as usize] += m3;
        g.mass[c as usize] += m3;
        add_edge_opp(a, b, c, &mut edge_opp);
        add_edge_opp(b, c, a, &mut edge_opp);
        add_edge_opp(c, a, b, &mut edge_opp);

        // membrane: F = [x1-x0, x2-x0] * Dm^-1, Dm = rest edges in the fabric frame (x = weft, y = warp)
        let e1 = (g.uv[b as usize] - g.uv[a as usize]) * 0.01;
        let e2 = (g.uv[c as usize] - g.uv[a as usize]) * 0.01;
        let det = e1.x * e2.y - e2.x * e1.y;
        let area_m = det.abs() * 0.5;
        if area_m < 1e-9 {
            continue;
        }
        g.membrane.push([a, b, c]);
        g.mem_inv_dm.push([e2.y / det, -e2.x / det, -e1.y / det, e1.x / det]);
        g.mem_compliance.push([1.0 / (weft * area_m), 1.0 / (warp * area_m), 1.0 / (shear_g * area_m), 0.0]);
    }
    for e in &edge_opp {
        let (pa, pb) = (g.pat[e.a as usize], g.pat[e.b as usize]);
        let rest = dist2(pa, pb) * 0.01;
        if rest < 1e-5 {
            continue;
        }
        let fd = normalized2(g.uv[e.b as usize] - g.uv[e.a as usize]);
        let cos_warp = fd.y.abs();
        let mut area_e = tri_area(g, e.a, e.b, e.o1) + if e.o2 >= 0 { tri_area(g, e.a, e.b, e.o2 as u32) } else { 0.0 };
        if e.o2 < 0 {
            area_e *= 2.0;
        }
        let k = g.fabric.stiffness_at(cos_warp) * area_e / (rest * rest);
        g.stretch.push([e.a, e.b]);
        g.stretch_rest.push(rest);
        g.stretch_compliance.push(1.0 / k.max(1e-3));
        let mut fold_k = 0.0f32;
        let fold = e.o2 >= 0
            && match folds.and_then(|f| f.get(&(((e.a as u64) << 32) | e.b as u64))) {
                Some(&v) => {
                    fold_k = v;
                    true
                }
                None => false,
            };
        if e.o2 < 0 {
            continue;
        }
        let o2 = e.o2 as u32;
        let (p1, p2) = (g.pat[e.o1 as usize], g.pat[o2 as usize]);
        let kw = if fold { fold_weights(pa, pb, p1, p2) } else { bend_weights(pa, pb, p1, p2) };
        if let Some(k4) = kw {
            // E = 1/2 * (3 B / (A0 + A1)) * |sum K_i x_i|^2  (Bergou et al. 2006, flat rest state)
            let mut kq = 3.0 * g.fabric.bending / area_e.max(1e-8);
            if fold {
                kq *= fold_k.abs();
            }
            g.bend.push([e.a, e.b, e.o1, o2]);
            g.bend_k.push(k4);
            // negative compliance: gated like the seam hinges (solver fades it in once the seams are closed)
            g.bend_compliance.push((if fold && fold_k < 0.0 { -1.0 } else { 1.0 }) / kq.max(1e-9));
            g.bend_kind.push(if fold { BendKind::Fold } else { BendKind::Regular });
        }
    }
}

fn finite_small(k: [f32; 4]) -> bool {
    k.iter().all(|v| v.is_finite()) && k.iter().fold(0.0f32, |m, v| m.max(v.abs())) < 50.0
}

/// Cotangent weights of the hinge x0-x1 with opposite vertices x2, x3 (flat rest positions):
/// K = (c03 + c04, c01 + c02, -c01 - c03, -c02 - c04). Sum K = 0, and sum K_i x_i = 0 for any planar state.
/// `None` for slivers (huge cotangents): the neighbouring hinges carry the bending.
pub fn bend_weights(x0: Vec2, x1: Vec2, x2: Vec2, x3: Vec2) -> Option<[f32; 4]> {
    let cot = |u: Vec2, v: Vec2| -> f32 {
        let cr = (u.x * v.y - u.y * v.x).abs();
        if cr < 1e-9 {
            f32::NAN
        } else {
            dot2(u, v) / cr
        }
    };
    let (e0, e1, e2, e3, e4) = (x1 - x0, x2 - x0, x3 - x0, x2 - x1, x3 - x1);
    let c01 = cot(e0, e1);
    let c02 = cot(e0, e2);
    let c03 = cot(-e0, e3);
    let c04 = cot(-e0, e4);
    let k = [c03 + c04, c01 + c02, -c01 - c03, -c02 - c04];
    finite_small(k).then_some(k)
}

/// Weights of a hinge whose rest state is pressed folded (180 degrees): x3 is reflected across the hinge onto x2's
/// side and K is the affine null vector of that planar configuration (same scale as the flat hinge).
pub fn fold_weights(x0: Vec2, x1: Vec2, x2: Vec2, x3: Vec2) -> Option<[f32; 4]> {
    let flat = bend_weights(x0, x1, x2, x3)?;
    let (r1, r2, mut r3) = (x1 - x0, x2 - x0, x3 - x0);
    let e = normalized2(r1);
    let n = Vec2::new(-e.y, e.x);
    let (s2, s3) = (dot2(r2, n), dot2(r3, n));
    if s2 * s3 < 0.0 {
        r3 -= n * (2.0 * s3);
    }
    let det = r1.x * r3.y - r1.y * r3.x;
    if det.abs() < 1e-9 {
        return None;
    }
    let k2 = flat[2];
    let rhs = r2 * -k2;
    let k1 = (rhs.x * r3.y - rhs.y * r3.x) / det;
    let k3 = (r1.x * rhs.y - r1.y * rhs.x) / det;
    let k = [-(k1 + k2 + k3), k1, k2, k3];
    finite_small(k).then_some(k)
}

/// Bending across seams: for each seam segment (a_i, a_i+1) ~ (b_i, b_i+1) a Bergou hinge between the triangle on the A
/// side and the one on the B side, with B's opposite vertex unfolded flat across A's edge. Compliance is negative
/// (gated). Particles on more than one seam (junctions) take no hinges.
fn add_seam_hinges(g: &mut GarmentData, va: &[Vec<i64>], vb: &[Vec<i64>], counts: &[usize], hinged: &[bool]) {
    // boundary edge -> opposite vertex (edges used by exactly one triangle)
    let mut opp: HashMap<u64, u32> = HashMap::with_capacity(g.tris.len());
    let mut uses: HashMap<u64, u32> = HashMap::with_capacity(g.tris.len());
    for t in g.tris.chunks_exact(3) {
        let (a, b, c) = (t[0], t[1], t[2]);
        for (x, y, o) in [(a, b, c), (b, c, a), (c, a, b)] {
            let k = edge_key(x, y);
            *uses.entry(k).or_insert(0) += 1;
            opp.insert(k, o);
        }
    }
    let boundary = |a: u32, b: u32| -> Option<u32> {
        let k = edge_key(a, b);
        if uses.get(&k) == Some(&1) {
            opp.get(&k).copied()
        } else {
            None
        }
    };
    // junctions
    let mut seams_of: HashMap<i64, i64> = HashMap::new();
    for si in 0..va.len() {
        for side in 0..2 {
            let list = if side == 0 { &va[si] } else { &vb[si] };
            for &v in list {
                if v < 0 {
                    continue;
                }
                match seams_of.get(&v) {
                    None => {
                        seams_of.insert(v, si as i64);
                    }
                    Some(&prev) if prev != si as i64 => {
                        seams_of.insert(v, -1);
                    }
                    _ => {}
                }
            }
        }
    }
    let junction = |v: i64| seams_of.get(&v).map_or(false, |&k| k < 0);

    for si in 0..va.len() {
        if !hinged[si] {
            continue;
        }
        for i in 0..counts[si].saturating_sub(1) {
            let (a0, a1, b0, b1) = (va[si][i], va[si][i + 1], vb[si][i], vb[si][i + 1]);
            if a0 < 0 || a1 < 0 || b0 < 0 || b1 < 0 || a0 == a1 || b0 == b1 {
                continue;
            }
            if junction(a0) || junction(a1) || junction(b0) || junction(b1) {
                continue;
            }
            let (Some(oa), Some(ob)) = (boundary(a0 as u32, a1 as u32), boundary(b0 as u32, b1 as u32)) else { continue };
            let (oa, ob) = (oa as i64, ob as i64);
            if oa == ob || ob == a0 || ob == a1 || oa == b0 || oa == b1 || junction(oa) || junction(ob) {
                continue;
            }
            let p = |v: i64| g.pat[v as usize];
            let (pa0, pa1, poa) = (p(a0), p(a1), p(oa));
            let (pb0, pb1, pob) = (p(b0), p(b1), p(ob));
            let (la, lb) = (dist2(pa0, pa1), dist2(pb0, pb1));
            if la < 1e-4 || lb < 1e-4 {
                continue;
            }
            // ob in B's edge frame (fraction along, distance off), placed on the far side of A's edge
            let (tb, ta) = ((pb1 - pb0) / lb, (pa1 - pa0) / la);
            let (nb, na) = (Vec2::new(-tb.y, tb.x), Vec2::new(-ta.y, ta.x));
            let u = dot2(pob - pb0, tb) / lb;
            let off = dot2(pob - pb0, nb).abs();
            let side_a = sign(dot2(poa - pa0, na));
            let obu = pa0 + ta * (u * la) - na * (side_a * off);
            let Some(k) = bend_weights(pa0, pa1, poa, obu) else { continue };
            let area = tri_area(g, a0 as u32, a1 as u32, oa as u32) + tri_area(g, b0 as u32, b1 as u32, ob as u32);
            let kq = 3.0 * g.fabric.bending / area.max(1e-8);
            g.bend.push([a0 as u32, a1 as u32, oa as u32, ob as u32]);
            g.bend_k.push(k);
            g.bend_compliance.push(-1.0 / kq.max(1e-9));
            g.bend_kind.push(BendKind::Seam);
        }
    }
}

fn mark_near_seam(g: &mut GarmentData, radius_cm: f32) {
    // seam vertices hashed by (piece, cell of size radius): each vertex checks its 3x3 cells only
    let r2 = radius_cm * radius_cm;
    let inv = 1.0 / radius_cm.max(1e-4);
    let mut cells: HashMap<(u32, i32, i32), Vec<usize>> = HashMap::new();
    for i in 0..g.near_seam.len() {
        if !g.near_seam[i] {
            continue;
        }
        let key = (g.piece[i], floor_to_int(g.pat[i].x * inv), floor_to_int(g.pat[i].y * inv));
        cells.entry(key).or_default().push(i);
    }
    let mut flags = vec![false; g.pos.len()];
    for i in 0..g.pos.len() {
        let (cx, cy) = (floor_to_int(g.pat[i].x * inv), floor_to_int(g.pat[i].y * inv));
        'cell: for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(l) = cells.get(&(g.piece[i], cx + dx, cy + dy)) {
                    for &s in l {
                        if sqr_mag2(g.pat[s] - g.pat[i]) < r2 {
                            flags[i] = true;
                            break 'cell;
                        }
                    }
                }
            }
        }
    }
    g.near_seam = flags;
}
