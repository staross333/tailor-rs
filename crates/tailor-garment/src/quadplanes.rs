//! Game topology made on the flat pattern pieces ("retopo planes"), automatic multi-patch layout. Line-by-line port of
//! Unity `QuadPlanes.Build` (Runtime/Studio/QuadPlanes.cs):
//!  1. the outline of each piece is labelled by grain direction (E / N / W / S, pattern x / y axes); a label change
//!     turning left is a quad corner, one turning right is a reflex corner (armhole scoop, neckline);
//!  2. every reflex corner is resolved by a straight axis cut into the piece (two facing reflex corners share one
//!     chord), so each region has 4 corners = one quad patch;
//!  3. integer segment counts are solved so opposite patch sides, both sides of every seam and mirrored segments match;
//!     nodes along each pattern edge are then moved to uniform positions so sewn edges pair vertex to vertex;
//!  4. each patch is a Coons grid; shared cuts share their vertices.
//!
//! Output ([`QuadGarment`]): retopo vertices in pattern space (cm) + piece id, quads (`q00, q10, q11, q01`, CCW in pattern
//! space) with their patch id, the quads split along the shorter diagonal into triangles stored `(a, b, c)` CCW like
//! [`crate::GarmentData::tris`] (Unity stored `(a, c, b)`), seam vertex pairs and a per piece log. Fold lines are used as
//! forced cuts only when straight, as in Unity. Seam direction: Unity decides it from the 3D placer positions; here the
//! optional `placer` does the same, without one the seam's `reversed` flag (the rule of [`crate::build_garment`]) is used.

use crate::poly;
use crate::unity::*;
use serde::Serialize;
use std::collections::HashSet;
use tailor_geom::glam::{Vec2, Vec3};
use tailor_pattern::SGarment;

const MIN_RUN: f32 = 1.0; // cm: shorter direction runs are noise
const SNAP_JUNCTION: f32 = 1.5; // cm: label corners this close to an edge junction move onto it
const NODE_MERGE: f32 = 0.3;
const DIRS: [Vec2; 4] = [Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0), Vec2::new(-1.0, 0.0), Vec2::new(0.0, -1.0)];
const RAD2DEG: f32 = 57.29578;
const SLIT_LEG: f32 = 1.5; // cm of each dart leg that gives its direction at the tip
const SLIT_TURN_COS: f32 = -0.5; // a dart tip turns back by more than 120 degrees
const SLIT_CHORD_COS: f32 = 0.966; // a dart tip chords with a reflex corner within 15 degrees of its line

#[inline]
fn f(x: f32) -> f64 {
    x as f64
}
/// `Vector2.Lerp` (clamped t, evaluated like the C# on Mono).
#[inline]
fn lerp_c(a: Vec2, b: Vec2, t: f32) -> Vec2 {
    lerp_unclamped2(a, b, clamp01(t))
}
#[inline]
fn cross(a: Vec2, b: Vec2) -> f32 {
    cross2(a, b)
}
/// `Mathf.Log`
#[inline]
fn mlog(x: f32) -> f32 {
    (x as f64).ln() as f32
}
#[inline]
fn cmp(a: f32, b: f32) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
}

// ------------------------------------------------------------------ data
struct Outline {
    p: Vec<Vec2>,
    cum: Vec<f32>,
    total: f32,
    edge_arc: Vec<f32>,
    n: usize,
}

impl Outline {
    fn new(edges: &[Vec<Vec2>]) -> Outline {
        let mut p: Vec<Vec2> = Vec::new();
        let mut starts = Vec::new();
        for e in edges {
            starts.push(p.len());
            let rs = poly::resample_spacing(e, 0.5);
            for i in 0..rs.len() - 1 {
                p.push(rs[i]);
            }
        }
        let n = p.len();
        let mut cum = vec![0.0f32; n + 1];
        for i in 0..n {
            cum[i + 1] = cum[i] + dist2(p[i], p[(i + 1) % n]);
        }
        let total = cum[n];
        let mut edge_arc = vec![0.0f32; edges.len() + 1];
        for k in 0..edges.len() {
            edge_arc[k] = cum[starts[k]];
        }
        edge_arc[edges.len()] = total;
        Outline { p, cum, total, edge_arc, n }
    }
    fn n_edges(&self) -> usize {
        self.edge_arc.len() - 1
    }
    fn wrap(&self, a: f32) -> f32 {
        let a = a % self.total;
        if a < 0.0 {
            a + self.total
        } else {
            a
        }
    }
    fn fwd(&self, a: f32, b: f32) -> f32 {
        self.wrap(b - a)
    }
    fn dist(&self, a: f32, b: f32) -> f32 {
        let d = self.fwd(a, b);
        d.min(self.total - d)
    }
    fn seg_at(&self, a: f32) -> usize {
        let a = self.wrap(a);
        let (mut lo, mut hi) = (0usize, self.n);
        while hi - lo > 1 {
            let m = (lo + hi) >> 1;
            if self.cum[m] <= a {
                lo = m;
            } else {
                hi = m;
            }
        }
        lo
    }
    fn at(&self, a: f32) -> Vec2 {
        let a = self.wrap(a);
        let i = self.seg_at(a);
        let l = self.cum[i + 1] - self.cum[i];
        let t = if l > 1e-6 { ((f(a) - f(self.cum[i])) / f(l)) as f32 } else { 0.0 };
        lerp_c(self.p[i], self.p[(i + 1) % self.n], t)
    }
    /// Polyline forward from arc a over length len.
    fn sub(&self, a: f32, len: f32) -> Vec<Vec2> {
        let a = self.wrap(a);
        let mut r = vec![self.at(a)];
        let mut j = self.seg_at(a) + 1;
        for _ in 0..=self.n {
            let arc = (f(self.cum[j % self.n]) + f(self.total) * (j / self.n) as f64) as f32;
            if f(arc) >= f(a) + f(len) - f(1e-4f32) {
                break;
            }
            r.push(self.p[j % self.n]);
            j += 1;
        }
        r.push(self.at(a + len));
        r
    }
    fn edge_at(&self, a: f32) -> i32 {
        let a = self.wrap(a);
        for k in (0..=self.edge_arc.len() - 2).rev() {
            if f(self.edge_arc[k]) <= f(a) + f(1e-5f32) {
                return k as i32;
            }
        }
        0
    }
}

#[derive(Clone)]
struct Node {
    p: Vec2,
    on_outline: bool,
    arc: f32,
    host_t: f32,
    reflex: bool,
    lin: i32,
    lout: i32,
    vid: i64,
}

impl Node {
    fn blank() -> Node {
        Node { p: Vec2::ZERO, on_outline: false, arc: 0.0, host_t: 0.0, reflex: false, lin: 0, lout: 0, vid: -1 }
    }
}

#[derive(Clone)]
struct Cut {
    a: usize,
    b: usize,
    mids: Vec<usize>,
}

struct Seg {
    a: usize,
    b: usize,
    cut: i32,
    edge: i32,
    label: i32,
    count: i32,
    ta: f32,
    tb: f32,
    outline: bool,
    len: f32,
    verts: Vec<usize>,
    gid: usize,
}

impl Seg {
    fn new(a: usize, b: usize) -> Seg {
        Seg { a, b, cut: -1, edge: -1, label: 0, count: 0, ta: 0.0, tb: 0.0, outline: false, len: 0.0, verts: vec![], gid: 0 }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct HalfEdge {
    seg: usize,
    fwd: bool,
}

struct Face {
    hes: Vec<HalfEdge>,
    corners: Option<Vec<usize>>,
}

struct Layout {
    piece: usize,
    /// mean target edge (scores slivers)
    h: f32,
    /// target edge along pattern x (segments labelled E / W) and along y (N / S)
    hx: f32,
    hy: f32,
    o: Outline,
    runs: Vec<(f32, i32)>,
    nodes: Vec<Node>,
    cuts: Vec<Cut>,
    segs: Vec<Seg>,
    faces: Vec<Face>,
    symmetric: bool,
    invalid_faces: i32,
    fallback_faces: i32,
    /// Pressed fold lines (end points): forced cuts, so creases run along grid lines.
    folds: Vec<(Vec2, Vec2)>,
}

/// Per piece result of the layout.
#[derive(Debug, Clone, Serialize)]
pub struct QuadPieceInfo {
    pub id: String,
    pub vertices: usize,
    pub quads: usize,
    pub patches: usize,
    pub symmetric: bool,
    pub fallback: usize,
    pub invalid: usize,
}

/// Retopo mesh of one garment (Unity `GarmentData` built by `QuadPlanes.Build`, pattern space only).
#[derive(Debug, Clone)]
pub struct QuadGarment {
    pub name: String,
    pub id: String,
    pub piece_names: Vec<String>,
    /// vertices in pattern space (cm)
    pub pat: Vec<Vec2>,
    pub piece: Vec<u32>,
    /// quads `q00, q10, q11, q01` (CCW in pattern space)
    pub quads: Vec<[u32; 4]>,
    /// patch id per quad (0.. within this garment)
    pub quad_patch: Vec<u32>,
    /// 2 triangles per quad, CCW `(a, b, c)`
    pub tris: Vec<u32>,
    /// welded seam vertex pairs
    pub seams: Vec<[u32; 2]>,
    pub seam_labels: Vec<String>,
    pub pieces: Vec<QuadPieceInfo>,
    pub patch_count: usize,
    pub log: String,
}

impl QuadGarment {
    /// The triangle list as Unity stored it: `(a, c, b)` per triangle.
    pub fn tris_unity_order(&self) -> Vec<u32> {
        self.tris.chunks_exact(3).flat_map(|t| [t[0], t[2], t[1]]).collect()
    }
}

pub type Placer<'a> = &'a mut dyn FnMut(usize, Vec2) -> Vec3;

// ------------------------------------------------------------------ entry
pub fn build_quadplanes(pattern: &SGarment, spacing_cm: f32, placer: Option<Placer<'_>>) -> Result<QuadGarment, String> {
    build_quadplanes_res(pattern, spacing_cm, None, placer)
}

/// [`build_quadplanes`] with a target edge per piece: `res[piece] = (hx, hy)` cm along pattern x and y (before the
/// piece's `mesh_scale`); pieces past the end of `res` (or `None`) use `spacing_cm` both ways. Sewn edges still pair
/// vertex to vertex: the coarser side of a seam gets the finer side's count.
pub fn build_quadplanes_res(pattern: &SGarment, spacing_cm: f32, res: Option<&[(f32, f32)]>, mut placer: Option<Placer<'_>>) -> Result<QuadGarment, String> {
    if !(0.2..=20.0).contains(&spacing_cm) {
        return Err(format!("spacing {spacing_cm} cm out of range"));
    }
    if let Some(&(x, y)) = res.and_then(|r| r.iter().find(|(x, y)| !(0.2..=20.0).contains(x) || !(0.2..=20.0).contains(y))) {
        return Err(format!("piece mesh size {x} x {y} cm out of range"));
    }
    let mut snap = pattern.clone();
    snap.sync_mirrors();
    let name = snap.name.clone();
    let mut g = QuadGarment {
        name: name.clone(),
        id: snap.id.clone(),
        piece_names: vec![],
        pat: vec![],
        piece: vec![],
        quads: vec![],
        quad_patch: vec![],
        tris: vec![],
        seams: vec![],
        seam_labels: vec![],
        pieces: vec![],
        patch_count: 0,
        log: String::new(),
    };
    let mut layouts: Vec<Layout> = Vec::new();
    for (pi, sp) in snap.pieces.iter().enumerate() {
        let edges: Vec<Vec<Vec2>> = (0..sp.edge_count()).map(|k| sp.edge_polyline(k)).collect();
        let mesh_scale = if sp.mesh_scale > 0.0 { sp.mesh_scale.clamp(0.25, 4.0) } else { 1.0 };
        let (bx, by) = res.and_then(|r| r.get(pi).copied()).unwrap_or((spacing_cm, spacing_cm));
        let (hx, hy) = (bx * mesh_scale, by * mesh_scale);
        let o = Outline::new(&edges);
        let mut l = Layout {
            piece: pi,
            h: (hx * hy).sqrt(),
            hx,
            hy,
            symmetric: false,
            o,
            runs: vec![],
            nodes: vec![],
            cuts: vec![],
            segs: vec![],
            faces: vec![],
            invalid_faces: 0,
            fallback_faces: 0,
            folds: vec![],
        };
        l.symmetric = is_symmetric(&l.o);
        // straight fold lines only (cuts are straight; a collar's curved roll line would cut across the arc)
        for fo in &sp.folds {
            if fo.pts.len() < 2 {
                continue;
            }
            let (fa, fb) = (fo.pts[0], fo.pts[fo.pts.len() - 1]);
            let mut dev = 0.0f32;
            for &q in &fo.pts {
                dev = dev.max(poly::distance_to_segment(q, fa, fb));
            }
            if dev < 0.5 {
                l.folds.push((fa, fb));
            }
        }
        make_layout(&mut l);
        let before = l.faces.len();
        l.faces.retain(|f| f.hes.len() >= 4);
        l.invalid_faces += (before - l.faces.len()) as i32;
        layouts.push(l);
    }

    // ---- constraints
    let mut seg_len: Vec<f32> = Vec::new();
    let mut counts: Vec<i32> = Vec::new();
    for l in layouts.iter_mut() {
        let (hx, hy) = (l.hx, l.hy);
        for s in l.segs.iter_mut() {
            s.gid = seg_len.len();
            // E / W segments run along x, N / S along y
            let h = if s.label % 2 == 0 { hx } else { hy };
            s.count = i32::max(1, round_to_int(s.len / h));
            seg_len.push(s.len);
            counts.push(s.count);
        }
    }
    let mut cons: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for l in &layouts {
        for fc in &l.faces {
            let sides = sides_of(l, fc);
            let gids = |v: &Vec<usize>| v.iter().map(|&i| l.segs[i].gid).collect::<Vec<usize>>();
            cons.push((gids(&sides[0]), gids(&sides[2])));
            cons.push((gids(&sides[1]), gids(&sides[3])));
        }
    }
    // seams
    struct SeamDef {
        la: usize,
        ea: usize,
        lb: usize,
        eb: usize,
        rev: bool,
        label: String,
    }
    let mut seam_defs: Vec<SeamDef> = Vec::new();
    for s in &snap.seams {
        let (Some(ia), Some(ib)) = (snap.pieces.iter().position(|q| q.id == s.a), snap.pieces.iter().position(|q| q.id == s.b)) else { continue };
        let (la, lb) = (&layouts[ia], &layouts[ib]);
        if s.ea >= la.o.n_edges() || s.eb >= lb.o.n_edges() {
            continue;
        }
        let ga = edge_segs(la, s.ea);
        let gb = edge_segs(lb, s.eb);
        if ga.is_empty() || gb.is_empty() {
            continue;
        }
        let rev = match placer.as_mut() {
            Some(pl) => {
                let (a0, a1) = (la.o.at(la.o.edge_arc[s.ea]), la.o.at(la.o.edge_arc[s.ea + 1]));
                let (b0, b1) = (lb.o.at(lb.o.edge_arc[s.eb]), lb.o.at(lb.o.edge_arc[s.eb + 1]));
                let (pa0, pa1, pb0, pb1) = (pl(ia, a0), pl(ia, a1), pl(ib, b0), pl(ib, b1));
                let d = |a: Vec3, b: Vec3| a.distance(b);
                d(pa0, pb0) + d(pa1, pb1) > d(pa0, pb1) + d(pa1, pb0)
            }
            None => s.reversed,
        };
        seam_defs.push(SeamDef { la: ia, ea: s.ea, lb: ib, eb: s.eb, rev, label: s.label() });
        let gid = |l: &Layout, v: &Vec<usize>| v.iter().map(|&i| l.segs[i].gid).collect::<Vec<usize>>();
        cons.push((gid(la, &ga), gid(lb, &gb)));
    }
    // symmetry: left / right halves of a piece, mirrored pieces
    let (mut sym_pairs, mut sym_missing) = (0usize, 0usize);
    for pi in 0..snap.pieces.len() {
        let sp = &snap.pieces[pi];
        let mut partner: Option<usize> = None;
        let mut flip = true;
        if let Some(m) = sp.mirror_of.as_deref().filter(|m| !m.is_empty()) {
            if let Some(si) = snap.pieces.iter().position(|q| q.id == m) {
                partner = Some(si);
                flip = !sp.same_side;
            }
        } else if layouts[pi].symmetric {
            partner = Some(pi);
        }
        let Some(pt) = partner else { continue };
        let (l, pl) = (&layouts[pi], &layouts[pt]);
        for s in &l.segs {
            let mut m = seg_mid(l, s);
            if flip {
                m.x = -m.x;
            }
            let mut best: Option<&Seg> = None;
            let mut bd = 0.35f32;
            for t in &pl.segs {
                if f((t.len - s.len).abs()) > f(0.1f32) * f(s.len) + f(0.3f32) {
                    continue;
                }
                let d = dist2(seg_mid(pl, t), m);
                if d < bd {
                    bd = d;
                    best = Some(t);
                }
            }
            let Some(best) = best else {
                sym_missing += 1;
                continue;
            };
            if best.gid != s.gid {
                cons.push((vec![s.gid], vec![best.gid]));
                sym_pairs += 1;
            }
        }
    }

    // ---- integer counts: raise the smaller group (its coarsest segment) until every constraint holds
    let sum = |counts: &Vec<i32>, g: &Vec<usize>| g.iter().map(|&i| counts[i]).sum::<i32>();
    let mut steps = 0;
    let mut changed = true;
    while changed && steps < 50000 {
        changed = false;
        for (a, b) in &cons {
            let (sa, sb) = (sum(&counts, a), sum(&counts, b));
            if sa == sb {
                continue;
            }
            let low = if sa < sb { a } else { b };
            if low.is_empty() {
                continue;
            }
            let d = (sa - sb).abs();
            for _ in 0..d {
                let mut best = low[0];
                for &s in low {
                    if f(seg_len[s]) / counts[s] as f64 > f(seg_len[best]) / counts[best] as f64 + f(1e-4f32) {
                        best = s;
                    }
                }
                counts[best] += 1;
            }
            changed = true;
            steps += d;
        }
    }
    let bad = cons.iter().filter(|(a, b)| sum(&counts, a) != sum(&counts, b)).count();
    for l in layouts.iter_mut() {
        for s in l.segs.iter_mut() {
            s.count = counts[s.gid];
        }
    }

    // ---- uniform samples along every pattern edge, then the mesh
    let (mut patches, mut inverted) = (0usize, 0usize);
    let mut rep = String::new();
    let mut patch_counter = 0u32;
    for pi in 0..layouts.len() {
        let l = &mut layouts[pi];
        snap_nodes(l);
        g.piece_names.push(snap.pieces[pi].id.clone());
        let (v0, q0) = (g.pat.len(), g.quads.len());
        mesh_piece(l, &mut g, &mut inverted, &mut patch_counter);
        patches += l.faces.len();
        rep.push_str(&format!(
            "{} {}{}{}{} ",
            snap.pieces[pi].id,
            l.faces.len(),
            if l.symmetric { "s" } else { "" },
            if l.fallback_faces > 0 { format!("({} fallback)", l.fallback_faces) } else { String::new() },
            if l.invalid_faces > 0 { format!("({} INVALID)", l.invalid_faces) } else { String::new() }
        ));
        g.pieces.push(QuadPieceInfo {
            id: snap.pieces[pi].id.clone(),
            vertices: g.pat.len() - v0,
            quads: g.quads.len() - q0,
            patches: l.faces.len(),
            symmetric: l.symmetric,
            fallback: l.fallback_faces as usize,
            invalid: l.invalid_faces as usize,
        });
    }
    g.patch_count = patches;

    // ---- seam pairs (vertex to vertex)
    let mut mism = 0usize;
    for sd in &seam_defs {
        let va = edge_verts(&layouts[sd.la], sd.ea);
        let vb = edge_verts(&layouts[sd.lb], sd.eb);
        if va.len() != vb.len() {
            mism += 1;
        }
        let n = va.len().max(vb.len());
        for k in 0..n {
            let u = if n > 1 { k as f32 / (n - 1) as f32 } else { 0.0 };
            let ia = round_to_int(u * (va.len() as f32 - 1.0)) as usize;
            let ib = round_to_int(((if sd.rev { 1.0 - f(u) } else { f(u) }) * (vb.len() as f64 - 1.0)) as f32) as usize;
            g.seams.push([va[ia] as u32, vb[ib] as u32]);
            g.seam_labels.push(sd.label.clone());
        }
    }
    g.log = format!(
        "{}: quad planes {} quads in {} patches [{}], {} vertices before welding, {} mirrored segment pairs{}{}{}{}. ",
        name,
        g.quads.len(),
        patches,
        rep,
        g.pat.len(),
        sym_pairs,
        if sym_missing > 0 { format!(" ({sym_missing} without a mirror)") } else { String::new() },
        if bad > 0 { format!(", {bad} count constraints UNSOLVED") } else { String::new() },
        if mism > 0 { format!(", {mism} seams with unequal counts") } else { String::new() },
        if inverted > 0 { format!(", {inverted} folded quads") } else { String::new() },
    );
    Ok(g)
}

// ------------------------------------------------------------------ layout
fn quant(v: Vec2) -> i32 {
    let ang = ((v.y as f64).atan2(v.x as f64) as f32) * RAD2DEG;
    let fl = ((f(ang) + 45.0 + 720.0) / 90.0) as f32;
    (fl.floor() as i32) % 4
}

fn is_symmetric(o: &Outline) -> bool {
    let mut i = 0;
    while i < o.n {
        let m = Vec2::new(-o.p[i].x, o.p[i].y);
        let mut best = f32::MAX;
        for j in 0..o.n {
            best = best.min(poly::distance_to_segment(m, o.p[j], o.p[(j + 1) % o.n]));
        }
        if best > 0.15 {
            return false;
        }
        i += 2;
    }
    true
}

/// Dart tips ("slits"): outline nodes where the outline turns back on itself to the right (concave) by more than
/// `SLIT_TURN_COS`. The direction labels of the two legs are opposite (or, for a slanted dart, anything), so the label
/// rule never sees them as reflex corners and the notch ended up inside one patch, folded. Each tip becomes a reflex
/// node whose cut direction is the dart's line continued into the piece: `(node, unit direction)`.
fn find_slit_tips(l: &mut Layout) -> Vec<(usize, Vec2)> {
    let mut out: Vec<(usize, Vec2)> = Vec::new();
    for i in 0..l.nodes.len() {
        if !l.nodes[i].on_outline {
            continue;
        }
        let a = l.nodes[i].arc;
        let tip = l.o.at(a);
        let din = (tip - l.o.at(a - SLIT_LEG)).normalize_or_zero();
        let dout = (l.o.at(a + SLIT_LEG) - tip).normalize_or_zero();
        if cross(din, dout) >= 0.0 || dot2(din, dout) > SLIT_TURN_COS {
            continue;
        }
        let dir = (din - dout).normalize_or_zero();
        if dir == Vec2::ZERO {
            continue;
        }
        // the nearest grain direction, for the chords with facing reflex corners
        let ax = (0..4).max_by(|&x, &y| cmp(dot2(DIRS[x], dir), dot2(DIRS[y], dir))).unwrap() as i32;
        let n = &mut l.nodes[i];
        n.reflex = true;
        n.lin = ax;
        n.lout = (ax + 2) % 4;
        out.push((i, dir));
    }
    out
}

fn run_len(o: &Outline, runs: &[(f32, i32)], r: usize) -> f32 {
    let d = o.fwd(runs[r].0, runs[(r + 1) % runs.len()].0);
    if d > 0.0 {
        d
    } else {
        o.total
    }
}

fn cands(n: &Node) -> [i32; 2] {
    [n.lin, (n.lout + 2) % 4]
}

fn make_layout(l: &mut Layout) {
    // ---- direction runs
    let mut runs: Vec<(f32, i32)> = Vec::new();
    {
        let o = &l.o;
        let mut prev = -1;
        for i in 0..o.n {
            let lb = quant(o.p[(i + 1) % o.n] - o.p[i]);
            if lb != prev {
                runs.push((o.cum[i], lb));
                prev = lb;
            }
        }
        if runs.len() > 1 && runs[runs.len() - 1].1 == runs[0].1 {
            runs[0] = (runs[runs.len() - 1].0, runs[0].1);
            runs.pop();
        }
        while runs.len() > 4 {
            let mut best: i64 = -1;
            let mut bl = MIN_RUN;
            for r in 0..runs.len() {
                let ln = run_len(o, &runs, r);
                if ln >= bl {
                    continue;
                }
                let lp = runs[(r + runs.len() - 1) % runs.len()].1;
                let lnx = runs[(r + 1) % runs.len()].1;
                if (lp - lnx + 4) % 4 == 2 {
                    continue;
                }
                best = r as i64;
                bl = ln;
            }
            if best < 0 {
                break;
            }
            let best = best as usize;
            let c = runs.len();
            let (pr, nx) = ((best + c - 1) % c, (best + 1) % c);
            if runs[pr].1 == runs[nx].1 {
                // prev absorbs run + next
                let (hi, lo) = (best.max(nx), best.min(nx));
                runs.remove(hi);
                runs.remove(lo);
            } else {
                let mid = o.wrap((f(runs[best].0) + f(0.5f32) * f(run_len(o, &runs, best))) as f32);
                runs[nx] = (mid, runs[nx].1);
                runs.remove(best);
            }
        }
    }
    l.runs = runs.clone();

    // ---- outline nodes: edge junctions + label corners (snapped onto nearby junctions)
    let n_edges = l.o.n_edges();
    for k in 0..n_edges {
        let a = l.o.edge_arc[k];
        add_outline_node(l, a);
    }
    for r in 0..runs.len() {
        let lin = runs[(r + runs.len() - 1) % runs.len()].1;
        let lout = runs[r].1;
        let mut a = runs[r].0;
        let mut bj = SNAP_JUNCTION;
        let mut jk: i64 = -1;
        for k in 0..n_edges {
            let d = l.o.dist(a, l.o.edge_arc[k]);
            if d < bj {
                bj = d;
                jk = k as i64;
            }
        }
        if jk >= 0 {
            a = l.o.edge_arc[jk as usize];
        }
        let id = add_outline_node(l, a);
        if (lout - lin + 4) % 4 == 3 {
            l.nodes[id].reflex = true;
            l.nodes[id].lin = lin;
            l.nodes[id].lout = lout;
        }
    }
    let slits = find_slit_tips(l);

    // ---- fold lines reaching the outline at both ends: forced cuts
    let folds = l.folds.clone();
    for (fa, fb) in folds {
        let (aa, da) = nearest_arc(&l.o, fa);
        let (ab, db) = nearest_arc(&l.o, fb);
        if da > 0.6 || db > 0.6 {
            continue;
        }
        let na = add_outline_node(l, aa);
        let nb2 = add_outline_node(l, ab);
        if na == nb2 {
            continue;
        }
        let crosses = l.cuts.iter().any(|k| seg_cross(l.nodes[na].p, l.nodes[nb2].p, l.nodes[k.a].p, l.nodes[k.b].p));
        if !crosses {
            l.cuts.push(Cut { a: na, b: nb2, mids: vec![] });
        }
    }

    // ---- cuts from reflex corners: chords between facing reflex corners first, then single rays
    let reflex: Vec<usize> = (0..l.nodes.len()).filter(|&i| l.nodes[i].reflex).collect();
    let mut used: HashSet<usize> = HashSet::new();
    let mut chords: Vec<(usize, usize, f32)> = Vec::new();
    for &r in &reflex {
        for d in cands(&l.nodes[r]) {
            let dir = DIRS[d as usize];
            let hit = cast(l, r, dir);
            for &r2 in &reflex {
                if r2 == r {
                    continue;
                }
                let v = l.nodes[r2].p - l.nodes[r].p;
                let t2 = dot2(v, dir);
                if t2 <= 0.5 {
                    continue;
                }
                let perp = cross(dir, v).abs();
                if perp > 1.5f32.max(0.1 * t2) {
                    continue;
                }
                let facing = cands(&l.nodes[r2]).iter().any(|&d2| d2 == (d + 2) % 4);
                if !facing || hit.t < t2 - 1.0 {
                    continue;
                }
                // a dart tip only chords along its own line (its axis candidate is just the nearest grain direction)
                let off_line = |n: usize, w: Vec2| slits.iter().any(|s| s.0 == n && dot2(s.1, w.normalize()) < SLIT_CHORD_COS);
                if off_line(r, v) || off_line(r2, -v) {
                    continue;
                }
                let (lo, hi) = (r.min(r2), r.max(r2));
                if !chords.iter().any(|c| c.0 == lo && c.1 == hi) {
                    chords.push((lo, hi, mag2(v)));
                }
            }
        }
    }
    chords.sort_by(|x, y| cmp(x.2, y.2));
    for c in &chords {
        if used.contains(&c.0) || used.contains(&c.1) {
            continue;
        }
        let crosses = l.cuts.iter().any(|k| seg_cross(l.nodes[c.0].p, l.nodes[c.1].p, l.nodes[k.a].p, l.nodes[k.b].p));
        if crosses {
            continue;
        }
        l.cuts.push(Cut { a: c.0, b: c.1, mids: vec![] });
        used.insert(c.0);
        used.insert(c.1);
    }
    // dart tips left over: a forced cut continuing the dart's line into the piece (an axis cut would leave a > 180
    // degree corner on one side of the tip, the patch folds there)
    for &(n, dir) in &slits {
        if used.contains(&n) {
            continue;
        }
        used.insert(n);
        let hit = cast(l, n, dir);
        if hit.t < 0.5 || hit.t == f32::MAX {
            continue;
        }
        let end = if hit.cut < 0 { add_outline_node(l, hit.arc) } else { add_cut_node(l, hit.cut as usize, hit.param) };
        if end != n {
            l.cuts.push(Cut { a: n, b: end, mids: vec![] });
        }
    }
    // rays: in mirror pairs (cast against the same cuts) so a symmetric piece gets a symmetric layout;
    // order by height then distance from the piece centre (the same for a mirrored piece)
    let mut cx = 0.0f32;
    for q in &l.o.p {
        cx += q.x;
    }
    cx /= (l.o.n.max(1)) as f32;
    let mut rest: Vec<usize> = reflex.iter().copied().filter(|r| !used.contains(r)).collect();
    {
        let nodes = &l.nodes;
        rest.sort_by(|&x, &y| {
            let c = cmp(nodes[y].p.y, nodes[x].p.y); // -(x.y.CompareTo(y.y))
            if c != std::cmp::Ordering::Equal {
                c
            } else {
                cmp((nodes[x].p.x - cx).abs(), (nodes[y].p.x - cx).abs())
            }
        });
    }
    let mut batches: Vec<Vec<usize>> = Vec::new();
    for &r in &rest {
        if used.contains(&r) {
            continue;
        }
        let mut batch = vec![r];
        used.insert(r);
        if l.symmetric {
            let mp = Vec2::new(-l.nodes[r].p.x, l.nodes[r].p.y);
            for &r2 in &rest {
                if !used.contains(&r2) && dist2(l.nodes[r2].p, mp) < 0.4 {
                    batch.push(r2);
                    used.insert(r2);
                    break;
                }
            }
        }
        batches.push(batch);
    }
    // each reflex corner (pair) can cut either way: every combination is laid out and scored
    let base_nodes = clone_nodes(&l.nodes);
    let base_cuts = l.cuts.clone();
    let nb = batches.len().min(8);
    let combos = 1usize << nb;
    let mut best_combo = 0usize;
    let mut best_score = f32::MAX;
    for combo in 0..combos {
        restore(l, &base_nodes, &base_cuts);
        shoot_rays(l, &batches, combo);
        finish_layout(l);
        let s = score(l);
        if f(s) < f(best_score) - f(1e-4f32) {
            best_score = s;
            best_combo = combo;
        }
    }
    restore(l, &base_nodes, &base_cuts);
    shoot_rays(l, &batches, best_combo);
    finish_layout(l);
}

fn shoot_rays(l: &mut Layout, batches: &[Vec<usize>], combo: usize) {
    for (bi, batch) in batches.iter().enumerate() {
        let choice = if bi < 8 { (combo >> bi) & 1 } else { 0 };
        let mut shots: Vec<(usize, Hit)> = Vec::new();
        let mut first_dir: i32 = -1;
        for &b in batch {
            let cs = cands(&l.nodes[b]);
            // the mirror partner takes the mirrored direction of the first corner's choice
            let mut want = if first_dir < 0 {
                cs[choice]
            } else if first_dir == 0 {
                2
            } else if first_dir == 2 {
                0
            } else {
                first_dir
            };
            if !cs.contains(&want) {
                want = cs[choice];
            }
            let mut hh = cast(l, b, DIRS[want as usize]);
            if hh.t < 0.5 || hh.t == f32::MAX {
                want = if cs[0] == want { cs[1] } else { cs[0] };
                hh = cast(l, b, DIRS[want as usize]);
                if hh.t < 0.5 || hh.t == f32::MAX {
                    continue;
                }
            }
            if first_dir < 0 {
                first_dir = want;
            }
            shots.push((b, hh));
        }
        for (b, hit) in shots {
            let end = if hit.cut < 0 { add_outline_node(l, hit.arc) } else { add_cut_node(l, hit.cut as usize, hit.param) };
            if end != b {
                l.cuts.push(Cut { a: b, b: end, mids: vec![] });
            }
        }
    }
}

fn score(l: &Layout) -> f32 {
    let mut s = (f(10.0) * l.invalid_faces as f64 + f(3.0) * l.fallback_faces as f64 + f(0.3f32) * l.faces.len() as f64) as f32;
    for fc in &l.faces {
        if fc.corners.is_none() {
            s += 10.0;
            continue;
        }
        let sides = sides_of(l, fc);
        let mut ln = [0.0f32; 4];
        for k in 0..4 {
            for &x in &sides[k] {
                ln[k] += l.segs[x].len;
            }
            ln[k] = ln[k].max(1e-3);
        }
        s = (f(s) + (f(mlog(ln[0] / ln[2]).abs()) + f(mlog(ln[1] / ln[3]).abs()))) as f32;
        let mn = ln[0].min(ln[1]).min(ln[2].min(ln[3]));
        // strips a cell or two wide are slivers (bad edge flow, stretched quads when skinned)
        if mn < 2.5 * l.h {
            s = (f(s) + f(3.0) * (f(2.5f32) * f(l.h) - f(mn)) / f(l.h)) as f32;
        }
    }
    s
}

fn clone_nodes(l: &[Node]) -> Vec<Node> {
    l.iter().map(|n| Node { vid: -1, ..n.clone() }).collect()
}

fn restore(l: &mut Layout, nodes: &[Node], cuts: &[Cut]) {
    l.nodes = clone_nodes(nodes);
    l.cuts = cuts.to_vec();
}

/// Segments + faces (splitting segments of faces with fewer than 4 nodes), then patch corners.
fn finish_layout(l: &mut Layout) {
    l.fallback_faces = 0;
    for _pass in 0..6 {
        rebuild(l);
        // (outline, len, a, cut, ta, tb) of the longest segment of the first face with fewer than 4 half edges
        let mut split: Option<(bool, f32, usize, usize, f32, f32)> = None;
        for fc in &l.faces {
            if fc.hes.len() < 4 {
                let mut best: Option<usize> = None;
                for he in &fc.hes {
                    if best.is_none() || l.segs[he.seg].len > l.segs[best.unwrap()].len {
                        best = Some(he.seg);
                    }
                }
                if let Some(b) = best {
                    let s = &l.segs[b];
                    split = Some((s.outline, s.len, s.a, s.cut.max(0) as usize, s.ta, s.tb));
                }
                break;
            }
        }
        let Some((outline, len, a, cut, ta, tb)) = split else { break };
        if outline {
            let arc = (f(len) * f(0.5f32) + f(l.nodes[a].arc)) as f32;
            add_outline_node(l, arc);
        } else {
            add_cut_node(l, cut, 0.5 * (ta + tb));
        }
    }
    for fi in 0..l.faces.len() {
        if l.faces[fi].hes.len() >= 4 {
            let (c, fallback) = pick_face_corners(l, &l.faces[fi]);
            l.faces[fi].corners = Some(c);
            if fallback {
                l.fallback_faces += 1;
            }
        } else {
            l.faces[fi].corners = None;
        }
    }
}

fn nearest_arc(o: &Outline, q: Vec2) -> (f32, f32) {
    let mut dist = f32::MAX;
    let mut arc = 0.0f32;
    for i in 0..o.n {
        let (a, b) = (o.p[i], o.p[(i + 1) % o.n]);
        let e = b - a;
        let l = sqr_mag2(e);
        let t = if l > 1e-9 { clamp01(dot2(q - a, e) / l) } else { 0.0 };
        let d = dist2(q, a + e * t);
        if d < dist {
            dist = d;
            arc = (f(o.cum[i]) + f(t) * (f(o.cum[i + 1]) - f(o.cum[i]))) as f32;
        }
    }
    (arc, dist)
}

fn add_outline_node(l: &mut Layout, arc: f32) -> usize {
    let arc = l.o.wrap(arc);
    for i in 0..l.nodes.len() {
        if l.nodes[i].on_outline && l.o.dist(l.nodes[i].arc, arc) < NODE_MERGE {
            return i;
        }
    }
    let p = l.o.at(arc);
    l.nodes.push(Node { on_outline: true, arc, p, ..Node::blank() });
    l.nodes.len() - 1
}

fn add_cut_node(l: &mut Layout, c: usize, t: f32) -> usize {
    let (ca, cb) = (l.cuts[c].a, l.cuts[c].b);
    let len = dist2(l.nodes[ca].p, l.nodes[cb].p);
    if t * len < NODE_MERGE {
        return ca;
    }
    if (f(1.0) - f(t)) * f(len) < f(NODE_MERGE) {
        return cb;
    }
    for &m in &l.cuts[c].mids {
        if (l.nodes[m].host_t - t).abs() * len < NODE_MERGE {
            return m;
        }
    }
    let p = lerp_c(l.nodes[ca].p, l.nodes[cb].p, t);
    l.nodes.push(Node { host_t: t, p, ..Node::blank() });
    let id = l.nodes.len() - 1;
    l.cuts[c].mids.push(id);
    id
}

#[derive(Clone, Copy)]
struct Hit {
    t: f32,
    cut: i32,
    arc: f32,
    param: f32,
}

fn cast(l: &Layout, from: usize, d: Vec2) -> Hit {
    let o = &l.o;
    let org = &l.nodes[from];
    let mut best = Hit { t: f32::MAX, cut: -1, arc: 0.0, param: 0.0 };
    for i in 0..o.n {
        if org.on_outline && (o.dist(o.cum[i], org.arc) < 0.5 || o.dist(o.cum[i + 1], org.arc) < 0.5) {
            continue;
        }
        let (p, q) = (o.p[i], o.p[(i + 1) % o.n]);
        if let Some((t, u)) = ray_seg(org.p, d, p, q) {
            if t > 0.05 && t < best.t {
                best = Hit { t, cut: -1, arc: (f(o.cum[i]) + f(u) * (f(o.cum[i + 1]) - f(o.cum[i]))) as f32, param: 0.0 };
            }
        }
    }
    for (c, k) in l.cuts.iter().enumerate() {
        if k.a == from || k.b == from {
            continue;
        }
        if let Some((t, u)) = ray_seg(org.p, d, l.nodes[k.a].p, l.nodes[k.b].p) {
            if t > 0.05 && t < best.t {
                best = Hit { t, cut: c as i32, arc: 0.0, param: u };
            }
        }
    }
    best
}

/// `(t, u)` when the ray hits the segment (C# returns t / u also when it does not; they are unused then).
fn ray_seg(o: Vec2, d: Vec2, p: Vec2, q: Vec2) -> Option<(f32, f32)> {
    let e = q - p;
    let den = cross(d, e);
    if den.abs() < 1e-9 {
        return None;
    }
    let t = cross(p - o, e) / den;
    let u = cross(p - o, d) / den;
    if u >= -1e-4 && f(u) <= f(1.0) + f(1e-4f32) {
        Some((t, u))
    } else {
        None
    }
}

fn seg_cross(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    if dist2(a, c) < 1e-3 || dist2(a, d) < 1e-3 || dist2(b, c) < 1e-3 || dist2(b, d) < 1e-3 {
        return false;
    }
    let (d1, d2, d3, d4) = (cross(b - a, c - a), cross(b - a, d - a), cross(d - c, a - c), cross(d - c, b - c));
    f(d1) * f(d2) < 0.0 && f(d3) * f(d4) < 0.0
}

// ------------------------------------------------------------------ graph
fn seg_pts(l: &Layout, s: &Seg) -> Vec<Vec2> {
    if s.outline {
        return l.o.sub(l.nodes[s.a].arc, s.len);
    }
    vec![l.nodes[s.a].p, l.nodes[s.b].p]
}

fn seg_mid(l: &Layout, s: &Seg) -> Vec2 {
    if s.outline {
        return l.o.at((f(l.nodes[s.a].arc) + f(0.5f32) * f(s.len)) as f32);
    }
    (l.nodes[s.a].p + l.nodes[s.b].p) * 0.5
}

fn rebuild(l: &mut Layout) {
    let mut segs: Vec<Seg> = Vec::new();
    // outline segments between consecutive outline nodes
    let mut on: Vec<usize> = (0..l.nodes.len()).filter(|&i| l.nodes[i].on_outline).collect();
    on.sort_by(|&x, &y| cmp(l.nodes[x].arc, l.nodes[y].arc));
    for k in 0..on.len() {
        let (a, b) = (on[k], on[(k + 1) % on.len()]);
        let mut len = l.o.fwd(l.nodes[a].arc, l.nodes[b].arc);
        if on.len() == 1 {
            len = l.o.total;
        }
        let mut s = Seg::new(a, b);
        s.outline = true;
        s.len = len;
        let mid = (f(l.nodes[a].arc) + f(0.5f32) * f(len)) as f32;
        s.edge = l.o.edge_at(mid);
        s.label = label_at(l, mid);
        segs.push(s);
    }
    // cut segments between the nodes along each cut
    for (c, k) in l.cuts.iter().enumerate() {
        let mut pts: Vec<(f32, usize)> = vec![(0.0, k.a), (1.0, k.b)];
        for &m in &k.mids {
            pts.push((l.nodes[m].host_t, m));
        }
        pts.sort_by(|x, y| cmp(x.0, y.0));
        let lb = quant(l.nodes[k.b].p - l.nodes[k.a].p);
        for i in 0..pts.len() - 1 {
            let mut s = Seg::new(pts[i].1, pts[i + 1].1);
            s.ta = pts[i].0;
            s.tb = pts[i + 1].0;
            s.cut = c as i32;
            s.label = lb;
            s.len = dist2(l.nodes[pts[i].1].p, l.nodes[pts[i + 1].1].p);
            segs.push(s);
        }
    }
    // spokes at nodes: direction away from the node
    let o = &l.o;
    let mut spokes: Vec<Vec<(f32, usize, bool)>> = vec![vec![]; l.nodes.len()];
    for (si, s) in segs.iter().enumerate() {
        let (da, db);
        if s.outline {
            let e = 0.3f32.min(0.3 * s.len);
            da = o.at((f(l.nodes[s.a].arc) + f(e)) as f32) - l.nodes[s.a].p;
            db = o.at((f(l.nodes[s.a].arc) + f(s.len) - f(e)) as f32) - l.nodes[s.b].p;
        } else {
            da = l.nodes[s.b].p - l.nodes[s.a].p;
            db = -da;
        }
        spokes[s.a].push(((da.y as f64).atan2(da.x as f64) as f32, si, true));
        spokes[s.b].push(((db.y as f64).atan2(db.x as f64) as f32, si, false));
    }
    for sp in spokes.iter_mut() {
        sp.sort_by(|x, y| cmp(x.0, y.0));
    }
    // faces: interior on the left; at each node take the next spoke clockwise from the one we came in on
    let mut faces: Vec<Face> = Vec::new();
    let mut invalid = 0;
    let mut visited: HashSet<(usize, bool)> = HashSet::new();
    for si in 0..segs.len() {
        for fwd in [true, false] {
            if segs[si].outline && !fwd {
                continue;
            }
            if visited.contains(&(si, fwd)) {
                continue;
            }
            let mut hes: Vec<HalfEdge> = Vec::new();
            let mut cur = HalfEdge { seg: si, fwd };
            let mut ok = true;
            for _guard in 0..10000 {
                if visited.contains(&(cur.seg, cur.fwd)) {
                    ok = cur.seg == si && cur.fwd == fwd && !hes.is_empty();
                    break;
                }
                visited.insert((cur.seg, cur.fwd));
                hes.push(cur);
                let s = &segs[cur.seg];
                let v = if cur.fwd { s.b } else { s.a };
                let sp = &spokes[v];
                let Some(k) = sp.iter().position(|x| x.1 == cur.seg && x.2 == !cur.fwd) else {
                    ok = false;
                    break;
                };
                let nx = sp[(k + sp.len() - 1) % sp.len()];
                if segs[nx.1].outline && !nx.2 {
                    ok = false;
                    break;
                }
                cur = HalfEdge { seg: nx.1, fwd: nx.2 };
            }
            if ok && hes.len() >= 2 {
                faces.push(Face { hes, corners: None });
            } else {
                invalid += 1;
            }
        }
    }
    l.segs = segs;
    l.faces = faces;
    l.invalid_faces = invalid;
}

fn label_at(l: &Layout, arc: f32) -> i32 {
    let arc = l.o.wrap(arc);
    let runs = &l.runs;
    let mut best = runs.len() - 1;
    // the run whose start is the last one at or before arc (cyclic)
    let mut bd = f32::MAX;
    for r in 0..runs.len() {
        let d = l.o.fwd(runs[r].0, arc);
        if d < bd {
            bd = d;
            best = r;
        }
    }
    runs[best].1
}

fn he_label(l: &Layout, he: HalfEdge) -> i32 {
    let s = &l.segs[he.seg];
    if he.fwd {
        s.label
    } else {
        (s.label + 2) % 4
    }
}

/// Patch corners: the 4 left turns of the direction labels; else the 4 sharpest geometric turns with balanced
/// opposite sides. Returns (corners, used the fallback).
fn pick_face_corners(l: &Layout, fc: &Face) -> (Vec<usize>, bool) {
    let m = fc.hes.len();
    let mut turns: Vec<usize> = Vec::new();
    let mut clean = true;
    for i in 0..m {
        let d = (he_label(l, fc.hes[i]) - he_label(l, fc.hes[(i + m - 1) % m]) + 4) % 4;
        if d == 1 {
            turns.push(i);
        } else if d != 0 {
            clean = false;
        }
    }
    if clean && turns.len() == 4 {
        return (turns, false);
    }
    let mut turn = vec![0.0f32; m];
    let mut len_prefix = vec![0.0f32; m + 1];
    for i in 0..m {
        let tin = he_dir(l, fc.hes[(i + m - 1) % m], false);
        let tout = he_dir(l, fc.hes[i], true);
        turn[i] = ((cross(tin, tout) as f64).atan2(dot2(tin, tout) as f64) as f32) * RAD2DEG;
        len_prefix[i + 1] = len_prefix[i] + l.segs[fc.hes[i].seg].len;
    }
    let side_len = |a: usize, b: usize| -> f32 {
        if b > a {
            len_prefix[b] - len_prefix[a]
        } else {
            (f(len_prefix[m]) - f(len_prefix[a]) + f(len_prefix[b])) as f32
        }
    };
    let mut best = vec![0, 1 % m, 2 % m, 3 % m];
    let mut bs = f32::MIN;
    let lim = m.min(24);
    for a in 0..lim {
        for b in a + 1..lim {
            for c in b + 1..lim {
                for d in c + 1..lim {
                    let mut s = (f(turn[a].min(100.0)) + f(turn[b].min(100.0)) + f(turn[c].min(100.0)) + f(turn[d].min(100.0))) as f32;
                    let t1 = mlog(side_len(a, b) / side_len(c, d)).abs();
                    let t2 = mlog(side_len(b, c) / side_len(d, a)).abs();
                    s = (f(s) - f(35.0) * (f(t1) + f(t2))) as f32;
                    if s > bs {
                        bs = s;
                        best = vec![a, b, c, d];
                    }
                }
            }
        }
    }
    (best, true)
}

/// Unit tangent of a half-edge at its start (at_start) or end, in traversal direction.
fn he_dir(l: &Layout, he: HalfEdge, at_start: bool) -> Vec2 {
    let s = &l.segs[he.seg];
    let d = if s.outline {
        let e = 0.3f32.min(0.3 * s.len);
        let a0 = l.nodes[s.a].arc;
        if at_start {
            l.o.at((f(a0) + f(e)) as f32) - l.o.at(a0)
        } else {
            l.o.at((f(a0) + f(s.len)) as f32) - l.o.at((f(a0) + f(s.len) - f(e)) as f32)
        }
    } else if he.fwd {
        l.nodes[s.b].p - l.nodes[s.a].p
    } else {
        l.nodes[s.a].p - l.nodes[s.b].p
    };
    normalized2(d)
}

fn side_hes(fc: &Face, s: usize) -> Vec<HalfEdge> {
    let c = fc.corners.as_ref().unwrap();
    let m = fc.hes.len();
    let mut v = Vec::new();
    let mut k = c[s];
    let end = c[(s + 1) % 4];
    while k != end {
        v.push(fc.hes[k]);
        k = (k + 1) % m;
        if v.len() > m {
            break;
        }
    }
    v
}

/// The 4 sides of a patch as lists of segment indices (into `l.segs`).
fn sides_of(l: &Layout, fc: &Face) -> Vec<Vec<usize>> {
    let _ = l;
    (0..4).map(|s| side_hes(fc, s).iter().map(|h| h.seg).collect()).collect()
}

/// Outline segments of pattern edge `e` in order (indices into `l.segs`).
fn edge_segs(l: &Layout, e: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (0..l.segs.len()).filter(|&i| l.segs[i].outline && l.segs[i].edge == e as i32).collect();
    let a0 = l.o.edge_arc[e];
    v.sort_by(|&x, &y| cmp(l.o.fwd(a0, l.nodes[l.segs[x].a].arc), l.o.fwd(a0, l.nodes[l.segs[y].a].arc)));
    v
}

// ------------------------------------------------------------------ geometry
/// Nodes inside each pattern edge move to the uniform sample positions their counts give (sewn edges pair vertex to
/// vertex), the cut nodes follow.
fn snap_nodes(l: &mut Layout) {
    for e in 0..l.o.n_edges() {
        let segs = edge_segs(l, e);
        let n: i32 = segs.iter().map(|&i| l.segs[i].count).sum();
        let len = l.o.edge_arc[e + 1] - l.o.edge_arc[e];
        let mut acc = 0;
        for i in 0..segs.len().saturating_sub(1) {
            acc += l.segs[segs[i]].count;
            let nd = l.segs[segs[i]].b;
            let arc = l.o.wrap((f(l.o.edge_arc[e]) + f(len) * acc as f64 / n as f64) as f32);
            l.nodes[nd].arc = arc;
            l.nodes[nd].p = l.o.at(arc);
        }
    }
    for c in 0..l.cuts.len() {
        let (ca, cb) = (l.cuts[c].a, l.cuts[c].b);
        for mi in 0..l.cuts[c].mids.len() {
            let m = l.cuts[c].mids[mi];
            l.nodes[m].p = lerp_c(l.nodes[ca].p, l.nodes[cb].p, l.nodes[m].host_t);
        }
    }
    for si in 0..l.segs.len() {
        let (outline, a, b) = (l.segs[si].outline, l.segs[si].a, l.segs[si].b);
        l.segs[si].len = if outline {
            let d = l.o.fwd(l.nodes[a].arc, l.nodes[b].arc);
            if d > 0.0 {
                d
            } else {
                l.o.total
            }
        } else {
            dist2(l.nodes[a].p, l.nodes[b].p)
        };
    }
}

struct Sink<'a> {
    g: &'a mut QuadGarment,
    piece: u32,
}

impl Sink<'_> {
    fn vert(&mut self, p: Vec2) -> usize {
        self.g.pat.push(p);
        self.g.piece.push(self.piece);
        self.g.pat.len() - 1
    }
}

fn arc_of(g: &QuadGarment, side: &[usize], reversed: bool) -> Vec<f32> {
    let n = side.len();
    let mut c = vec![0.0f32; n];
    for k in 1..n {
        c[k] = c[k - 1] + dist2(g.pat[side[k - 1]], g.pat[side[k]]);
    }
    let tot = c[n - 1].max(1e-6);
    (0..n).map(|k| if reversed { (c[n - 1] - c[n - 1 - k]) / tot } else { c[k] / tot }).collect()
}

fn resampled(sink: &mut Sink<'_>, side: &[usize], segs: usize) -> Vec<usize> {
    let pts: Vec<Vec2> = side.iter().map(|&v| sink.g.pat[v]).collect();
    let cum = poly::cumulative(&pts);
    let len = cum[cum.len() - 1];
    let mut r = vec![side[0]];
    for k in 1..segs {
        let p = poly::sample_at(&pts, &cum, (f(len) * k as f64 / segs as f64) as f32);
        r.push(sink.vert(p));
    }
    r.push(side[side.len() - 1]);
    r
}

fn mesh_piece(l: &mut Layout, g: &mut QuadGarment, inverted: &mut usize, patch_counter: &mut u32) {
    let pi = l.piece;
    let mut sink = Sink { g, piece: pi as u32 };
    for si in 0..l.segs.len() {
        let pts = seg_pts(l, &l.segs[si]);
        let cum = poly::cumulative(&pts);
        let len = cum[cum.len() - 1];
        let (a, b, count) = (l.segs[si].a, l.segs[si].b, l.segs[si].count);
        let mut verts = vec![node_v(l, &mut sink, a)];
        for k in 1..count {
            verts.push(sink.vert(poly::sample_at(&pts, &cum, (f(len) * k as f64 / count as f64) as f32)));
        }
        verts.push(node_v(l, &mut sink, b));
        l.segs[si].verts = verts;
    }
    for fi in 0..l.faces.len() {
        let patch_id = *patch_counter;
        *patch_counter += 1;
        let mut side: Vec<Vec<usize>> = vec![vec![]; 4];
        for s in 0..4 {
            for he in side_hes(&l.faces[fi], s) {
                let v = &l.segs[he.seg].verts;
                let n = v.len();
                let k0 = if side[s].is_empty() { 0 } else { 1 };
                for k in k0..n {
                    side[s].push(if he.fwd { v[k] } else { v[n - 1 - k] });
                }
            }
        }
        if side.iter().any(|s| s.is_empty()) {
            continue;
        }
        let (nu, nv) = (side[0].len() - 1, side[1].len() - 1);
        // unsolved counts: the far side gets its own vertices (a crack, reported)
        if side[2].len() != nu + 1 {
            let s2 = side[2].clone();
            side[2] = resampled(&mut sink, &s2, nu);
        }
        if side[3].len() != nv + 1 {
            let s3 = side[3].clone();
            side[3] = resampled(&mut sink, &s3, nv);
        }
        let mut ids = vec![vec![0usize; nv + 1]; nu + 1];
        let mut pp = vec![vec![Vec2::ZERO; nv + 1]; nu + 1];
        for i in 0..=nu {
            ids[i][0] = side[0][i];
            ids[i][nv] = side[2][nu - i];
        }
        for j in 0..=nv {
            ids[nu][j] = side[1][j];
            ids[0][j] = side[3][nv - j];
        }
        let ub = arc_of(sink.g, &side[0], false);
        let ut = arc_of(sink.g, &side[2], true);
        let vr = arc_of(sink.g, &side[1], false);
        let vl = arc_of(sink.g, &side[3], true);
        let bp: Vec<Vec2> = (0..=nu).map(|i| sink.g.pat[side[0][i]]).collect();
        let rp: Vec<Vec2> = (0..=nv).map(|j| sink.g.pat[side[1][j]]).collect();
        let tp: Vec<Vec2> = (0..=nu).map(|i| sink.g.pat[side[2][nu - i]]).collect();
        let lp: Vec<Vec2> = (0..=nv).map(|j| sink.g.pat[side[3][nv - j]]).collect();
        let (p00, p10, p01, p11) = (bp[0], bp[nu], tp[0], tp[nu]);
        for i in 0..=nu {
            for j in 0..=nv {
                if i == 0 || i == nu || j == 0 || j == nv {
                    pp[i][j] = sink.g.pat[ids[i][j]];
                    continue;
                }
                let v0 = (f(0.5f32) * (f(vl[j]) + f(vr[j]))) as f32;
                let u0 = (f(0.5f32) * (f(ub[i]) + f(ut[i]))) as f32;
                let u = ((f(1.0) - f(v0)) * f(ub[i]) + f(v0) * f(ut[i])) as f32;
                let v = ((f(1.0) - f(u0)) * f(vl[j]) + f(u0) * f(vr[j])) as f32;
                let w1 = (f(1.0) - f(v)) as f32;
                let w2 = (f(1.0) - f(u)) as f32;
                let c00 = ((f(1.0) - f(u)) * (f(1.0) - f(v))) as f32;
                let c10 = (f(u) * (f(1.0) - f(v))) as f32;
                let c01 = ((f(1.0) - f(u)) * f(v)) as f32;
                let c11 = (f(u) * f(v)) as f32;
                pp[i][j] = bp[i] * w1 + tp[i] * v + lp[j] * w2 + rp[j] * u - (p00 * c00 + p10 * c10 + p01 * c01 + p11 * c11);
            }
        }
        for _ in 0..10 {
            for i in 1..nu {
                for j in 1..nv {
                    let avg = (pp[i - 1][j] + pp[i + 1][j] + pp[i][j - 1] + pp[i][j + 1]) * 0.25;
                    pp[i][j] = lerp_c(pp[i][j], avg, 0.5);
                }
            }
        }
        for i in 1..nu {
            for j in 1..nv {
                ids[i][j] = sink.vert(pp[i][j]);
            }
        }
        for i in 0..nu {
            for j in 0..nv {
                // faces run CCW (interior on the left): quad 00, 10, 11, 01 is CCW
                let area = cross(pp[i + 1][j] - pp[i][j], pp[i][j + 1] - pp[i][j]) + cross(pp[i][j + 1] - pp[i + 1][j + 1], pp[i + 1][j] - pp[i + 1][j + 1]);
                if area <= 0.0 {
                    *inverted += 1;
                }
                let (q00, q10, q11, q01) = (ids[i][j] as u32, ids[i + 1][j] as u32, ids[i + 1][j + 1] as u32, ids[i][j + 1] as u32);
                sink.g.quads.push([q00, q10, q11, q01]);
                sink.g.quad_patch.push(patch_id);
                if sqr_mag2(pp[i + 1][j + 1] - pp[i][j]) <= sqr_mag2(pp[i][j + 1] - pp[i + 1][j]) {
                    sink.g.tris.extend_from_slice(&[q00, q10, q11, q00, q11, q01]);
                } else {
                    sink.g.tris.extend_from_slice(&[q00, q10, q01, q10, q11, q01]);
                }
            }
        }
    }
}

fn node_v(l: &mut Layout, sink: &mut Sink<'_>, n: usize) -> usize {
    if l.nodes[n].vid < 0 {
        l.nodes[n].vid = sink.vert(l.nodes[n].p) as i64;
    }
    l.nodes[n].vid as usize
}

fn edge_verts(l: &Layout, e: usize) -> Vec<usize> {
    let mut v: Vec<usize> = Vec::new();
    for si in edge_segs(l, e) {
        let s = &l.segs[si];
        for k in (if v.is_empty() { 0 } else { 1 })..s.verts.len() {
            v.push(s.verts[k]);
        }
    }
    v
}
