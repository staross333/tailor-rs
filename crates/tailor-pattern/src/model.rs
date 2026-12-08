//! Pattern data model (port of Unity `StudioPattern.cs`).
//!
//! Pattern space is 2D centimetres: y = 0 at the natural waist (up is +), x = 0 on the piece's centre line
//! (front / back) or the sleeve centre. Outlines are **CCW** (positive signed area, y up) as seen from OUTSIDE the
//! garment. Edge `k` runs from corner `k` to corner `k+1` (through the smooth points between them, drawn as a
//! Catmull-Rom curve). A seam joins edge `ea` of piece `a` to edge `eb` of piece `b`; because both outlines are CCW
//! seen from outside, a seam always runs in opposite directions along the two edges (`reversed = true`).

use serde::{Deserialize, Serialize};
use tailor_geom::glam::Vec2;
use tailor_geom::poly2d;

/// Where a piece is arranged around the body before sewing (kept as data for M3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Placement {
    Front,
    Back,
    SleeveA,
    SleeveB,
    /// One piece wrapped all the way round the body, starting at centre back (pleated skirt, band).
    Around,
    /// Collar: wrapped round the neckline, the part beyond its roll (fold) line folded down outside.
    Collar,
    SockOutA,
    SockInA,
    SockOutB,
    SockInB,
    PantsFrontA,
    PantsBackA,
    PantsFrontB,
    PantsBackB,
}

/// Pressed fold line inside a piece (pleat crease, collar roll line).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SFold {
    pub pts: Vec<Vec2>,
    pub strength: f32,
    /// Only active once the seams have closed (collar roll).
    pub gated: bool,
}

impl SFold {
    pub fn new(strength: f32, gated: bool) -> Self {
        SFold { pts: Vec::new(), strength, gated }
    }
}

/// Outline control point. Corners split edges; smooth points bend the edge (Catmull-Rom).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SPoint {
    pub p: Vec2,
    pub corner: bool,
}

impl SPoint {
    pub fn c(x: f32, y: f32) -> Self {
        SPoint { p: Vec2::new(x, y), corner: true }
    }
    pub fn s(x: f32, y: f32) -> Self {
        SPoint { p: Vec2::new(x, y), corner: false }
    }
    pub fn new(x: f32, y: f32, corner: bool) -> Self {
        SPoint { p: Vec2::new(x, y), corner }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SPiece {
    pub id: String,
    pub name: String,
    pub place: Placement,
    /// Only moves the piece in the 2D view.
    pub layout: Vec2,
    pub pts: Vec<SPoint>,
    /// Live mirror (x -> -x) of the named piece.
    pub mirror_of: Option<String>,
    /// With `mirror_of`: copy the source as is instead of mirroring it.
    pub same_side: bool,
    /// Extra clearance (cm) between the body and the piece when arranged.
    pub clearance: f32,
    pub folds: Vec<SFold>,
    /// Collar sector geometry (Placement::Collar): neck edge radius, stand height, half neck edge length (cm).
    pub collar_r0: f32,
    pub collar_stand: f32,
    pub collar_half_neck: f32,
    /// Sleeve placements: distance (cm) down the arm where the piece's top edge starts.
    pub arm_offset: f32,
    /// Mesh resolution relative to the studio mesh size.
    pub mesh_scale: f32,
    /// RGBA, alpha 0 = the garment's colour.
    pub color: [f32; 4],
    /// Helper piece (clear strap holding a garment in place): simulated like any piece, drawn see-through in the
    /// editor, left out of the exports (the skinned game mesh holds without it).
    #[serde(default)]
    pub helper: bool,
}

impl SPiece {
    pub fn new(id: &str, name: &str, place: Placement, layout: (f32, f32), clearance: f32) -> Self {
        SPiece {
            id: id.into(),
            name: name.into(),
            place,
            layout: Vec2::new(layout.0, layout.1),
            pts: Vec::new(),
            mirror_of: None,
            same_side: false,
            clearance,
            folds: Vec::new(),
            collar_r0: 0.0,
            collar_stand: 0.0,
            collar_half_neck: 0.0,
            arm_offset: 0.0,
            mesh_scale: 1.0,
            color: [0.0; 4],
            helper: false,
        }
    }

    /// Bare piece with points only (used by the cap solvers).
    pub fn bare(pts: Vec<SPoint>) -> Self {
        let mut p = SPiece::new("", "", Placement::Front, (0.0, 0.0), 4.0);
        p.pts = pts;
        p
    }

    pub fn corners(&self) -> Vec<usize> {
        let mut c: Vec<usize> = (0..self.pts.len()).filter(|&i| self.pts[i].corner).collect();
        if c.is_empty() {
            c.push(0);
        }
        c
    }

    pub fn edge_count(&self) -> usize {
        self.corners().len()
    }

    /// Control points of edge k: corner k, the smooth points after it, corner k+1.
    pub fn edge_control(&self, k: usize) -> Vec<Vec2> {
        let c = self.corners();
        let (a, b) = (c[k], c[(k + 1) % c.len()]);
        let mut res = vec![self.pts[a].p];
        let mut i = a;
        loop {
            i = (i + 1) % self.pts.len();
            res.push(self.pts[i].p);
            if i == b {
                break;
            }
        }
        res
    }

    /// Dense polyline of edge k (curved through its smooth points, 10 samples per segment).
    pub fn edge_polyline(&self, k: usize) -> Vec<Vec2> {
        let ctrl = self.edge_control(k);
        if ctrl.len() <= 2 {
            ctrl
        } else {
            poly2d::catmull_rom(&ctrl, 10)
        }
    }

    pub fn edge_length(&self, k: usize) -> f32 {
        poly2d::length(&self.edge_polyline(k))
    }

    /// Full dense outline (CCW, implicitly closed).
    pub fn outline(&self) -> Vec<Vec2> {
        let mut o = Vec::new();
        for k in 0..self.edge_count() {
            let pl = self.edge_polyline(k);
            o.extend_from_slice(&pl[..pl.len() - 1]);
        }
        o
    }

    /// Becomes the mirror (x -> -x) of `src`, or a plain copy when `same_side`.
    /// Edge k of the mirror is the mirror of edge (n-1-k) of the source.
    pub fn copy_mirrored(&mut self, src: &SPiece) {
        self.pts.clear();
        self.folds.clear();
        self.mesh_scale = src.mesh_scale;
        if self.same_side {
            self.pts.extend(src.pts.iter().copied());
            self.folds.extend(src.folds.iter().cloned());
            return;
        }
        for f in &src.folds {
            let mut m = f.clone();
            for p in &mut m.pts {
                *p = Vec2::new(-p.x, p.y);
            }
            self.folds.push(m);
        }
        let n = src.pts.len();
        for k in 0..n {
            let s = src.pts[(n - k) % n];
            self.pts.push(SPoint::new(-s.p.x, s.p.y, s.corner));
        }
    }
}

/// A seam joins edge `ea` of piece `a` to edge `eb` of piece `b`. Unequal lengths gather (ease) the longer side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SSeam {
    pub a: String,
    pub ea: usize,
    pub b: String,
    pub eb: usize,
    /// Joins two layers lying on each other (pleat underlay): no bending across it.
    pub tack: bool,
    /// Edge b is traversed backwards relative to edge a (always true for CCW outlines).
    pub reversed: bool,
    /// The two edges are meant to differ in length (sleeve cap ease, cuff gather).
    pub gather: bool,
}

impl SSeam {
    pub fn new(a: &str, ea: usize, b: &str, eb: usize) -> Self {
        SSeam { a: a.into(), ea, b: b.into(), eb, tack: false, reversed: true, gather: false }
    }
    pub fn tack(a: &str, ea: usize, b: &str, eb: usize) -> Self {
        SSeam { tack: true, ..Self::new(a, ea, b, eb) }
    }
    /// Seam whose edges are intentionally unequal (ease / gather).
    pub fn eased(a: &str, ea: usize, b: &str, eb: usize) -> Self {
        SSeam { gather: true, ..Self::new(a, ea, b, eb) }
    }
    pub fn label(&self) -> String {
        format!("{}.{}-{}.{}", self.a, self.ea, self.b, self.eb)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SGarment {
    pub id: String,
    pub name: String,
    pub color: [f32; 3],
    pub pieces: Vec<SPiece>,
    pub seams: Vec<SSeam>,
}

impl SGarment {
    pub fn new(id: &str, name: &str, color: [f32; 3]) -> Self {
        SGarment { id: id.into(), name: name.into(), color, pieces: Vec::new(), seams: Vec::new() }
    }

    pub fn piece(&self, id: &str) -> Option<&SPiece> {
        self.pieces.iter().find(|p| p.id == id)
    }

    /// Re-copies every mirrored piece from its source.
    pub fn sync_mirrors(&mut self) {
        for i in 0..self.pieces.len() {
            if let Some(src_id) = self.pieces[i].mirror_of.clone() {
                if let Some(src) = self.pieces.iter().find(|p| p.id == src_id).cloned() {
                    self.pieces[i].copy_mirrored(&src);
                }
            }
        }
    }

    pub fn edge_length(&self, pid: &str, e: usize) -> Option<f32> {
        self.piece(pid).filter(|p| e < p.edge_count()).map(|p| p.edge_length(e))
    }
}
