//! Garment outlines for display / checks: dense per-piece polylines with edge ranges, resolved seams, folds,
//! plus validation (closed, CCW, simple, seam length mismatch).
//!
//! Convention (Unity): outlines are CCW (positive signed area, y up) as seen from outside the garment.

use crate::model::*;
use serde::Serialize;
use tailor_geom::glam::Vec2;
use tailor_geom::poly2d;

/// Seams flagged `gather` (ease / gather on purpose) may differ by up to this much (%); the rest must match within 1 %.
pub const GATHER_MAX_PCT: f32 = 12.0;
pub const SEAM_TOL_PCT: f32 = 1.0;

#[derive(Debug, Clone, Serialize)]
pub struct EdgeSpan {
    pub index: usize,
    /// first polygon vertex of the edge
    pub start: usize,
    /// one past the last polygon vertex owned by the edge (the edge polyline ends at `polygon[end % n]`)
    pub end: usize,
    pub length: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct FoldOut {
    pub pts: Vec<Vec2>,
    pub strength: f32,
    pub gated: bool,
    pub length: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct PieceOut {
    pub id: String,
    pub name: String,
    pub place: Placement,
    pub mirror_of: Option<String>,
    pub same_side: bool,
    pub layout: Vec2,
    pub clearance: f32,
    pub arm_offset: f32,
    pub mesh_scale: f32,
    pub collar_r0: f32,
    pub collar_stand: f32,
    pub collar_half_neck: f32,
    /// helper piece (see `SPiece::helper`)
    pub helper: bool,
    /// control points (smooth / corner) of the outline
    pub control: Vec<SPoint>,
    /// dense CCW outline, implicitly closed
    pub polygon: Vec<Vec2>,
    pub edges: Vec<EdgeSpan>,
    pub folds: Vec<FoldOut>,
    pub area: f32,
    /// [min_x, min_y, max_x, max_y]
    pub bbox: [f32; 4],
}

#[derive(Debug, Clone, Serialize)]
pub struct SeamOut {
    pub index: usize,
    pub a: String,
    pub ea: usize,
    pub b: String,
    pub eb: usize,
    pub tack: bool,
    pub reversed: bool,
    pub gather: bool,
    pub len_a: f32,
    pub len_b: f32,
    pub diff_cm: f32,
    pub diff_pct: f32,
    pub poly_a: Vec<Vec2>,
    /// edge b in the direction it is sewn (reversed already applied)
    pub poly_b: Vec<Vec2>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GarmentOut {
    pub id: String,
    pub name: String,
    pub color: [f32; 3],
    pub pieces: Vec<PieceOut>,
    pub seams: Vec<SeamOut>,
}

impl SGarment {
    /// Dense outlines of all pieces (mirrors expanded), seams resolved to polylines with lengths, folds.
    pub fn outlines(&self) -> GarmentOut {
        let mut g = self.clone();
        g.sync_mirrors();
        let pieces: Vec<PieceOut> = g.pieces.iter().map(piece_out).collect();
        let seams = g
            .seams
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let pa = g.piece(&s.a).filter(|p| s.ea < p.edge_count()).map(|p| p.edge_polyline(s.ea)).unwrap_or_default();
                let mut pb = g.piece(&s.b).filter(|p| s.eb < p.edge_count()).map(|p| p.edge_polyline(s.eb)).unwrap_or_default();
                let (la, lb) = (poly2d::length(&pa), poly2d::length(&pb));
                if s.reversed {
                    pb.reverse();
                }
                let diff = (la - lb).abs();
                let mx = la.max(lb);
                SeamOut {
                    index: i,
                    a: s.a.clone(),
                    ea: s.ea,
                    b: s.b.clone(),
                    eb: s.eb,
                    tack: s.tack,
                    reversed: s.reversed,
                    gather: s.gather,
                    len_a: la,
                    len_b: lb,
                    diff_cm: diff,
                    diff_pct: if mx > 1e-6 { diff / mx * 100.0 } else { 0.0 },
                    poly_a: pa,
                    poly_b: pb,
                }
            })
            .collect();
        GarmentOut { id: g.id.clone(), name: g.name.clone(), color: g.color, pieces, seams }
    }
}

fn piece_out(p: &SPiece) -> PieceOut {
    let mut polygon = Vec::new();
    let mut edges = Vec::new();
    for k in 0..p.edge_count() {
        let pl = p.edge_polyline(k);
        let start = polygon.len();
        polygon.extend_from_slice(&pl[..pl.len() - 1]);
        edges.push(EdgeSpan { index: k, start, end: polygon.len(), length: poly2d::length(&pl) });
    }
    let (mn, mx) = poly2d::bounds(&polygon);
    PieceOut {
        id: p.id.clone(),
        name: p.name.clone(),
        place: p.place,
        mirror_of: p.mirror_of.clone(),
        same_side: p.same_side,
        layout: p.layout,
        clearance: p.clearance,
        arm_offset: p.arm_offset,
        mesh_scale: p.mesh_scale,
        collar_r0: p.collar_r0,
        collar_stand: p.collar_stand,
        collar_half_neck: p.collar_half_neck,
        helper: p.helper,
        control: p.pts.clone(),
        area: poly2d::signed_area(&polygon),
        bbox: [mn.x, mn.y, mx.x, mx.y],
        polygon,
        edges,
        folds: p
            .folds
            .iter()
            .map(|f| FoldOut { pts: f.pts.clone(), strength: f.strength, gated: f.gated, length: poly2d::length(&f.pts) })
            .collect(),
    }
}

// ------------------------------------------------------------------------------------------------ validation
#[derive(Debug, Clone, Serialize)]
pub struct PieceCheck {
    pub id: String,
    pub closed: bool,
    pub ccw: bool,
    pub simple: bool,
    pub area: f32,
    pub crossings: usize,
    pub degenerate_segments: usize,
    pub ok: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SeamCheck {
    pub index: usize,
    pub label: String,
    pub len_a: f32,
    pub len_b: f32,
    pub diff_cm: f32,
    pub diff_pct: f32,
    pub gather: bool,
    pub refs_ok: bool,
    pub ok: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Validation {
    pub ok: bool,
    pub pieces: Vec<PieceCheck>,
    pub seams: Vec<SeamCheck>,
    /// largest mismatch of the seams that are not flagged as gathered / eased
    pub max_seam_diff_pct: f32,
    /// largest mismatch of the seams flagged `gather` (intentional ease)
    pub max_gather_diff_pct: f32,
    pub issues: Vec<String>,
}

/// Validate a garment: every piece closed, CCW and not self-intersecting; seams reference existing edges and have
/// matching lengths (within 1 %, or `GATHER_MAX_PCT` for seams flagged `gather`).
pub fn validate(g: &SGarment) -> Validation {
    let out = g.outlines();
    let mut issues = Vec::new();
    let mut pieces = Vec::new();
    for p in &out.pieces {
        let n = p.polygon.len();
        let finite = p.polygon.iter().all(|v| v.is_finite());
        let degenerate = (0..n).filter(|&i| p.polygon[i].distance(p.polygon[(i + 1) % n]) < 1e-5).count();
        let closed = n >= 3 && finite && degenerate == 0 && p.edges.len() >= 2;
        let ccw = p.area > 1e-3;
        let crossings = if closed { poly2d::self_intersections(&p.polygon) } else { 0 };
        let simple = closed && crossings == 0;
        let ok = closed && ccw && simple;
        if !closed {
            issues.push(format!("piece {}: not a closed outline ({} pts, {} degenerate segments)", p.id, n, degenerate));
        }
        if closed && !ccw {
            issues.push(format!("piece {}: outline is not CCW (area {:.2})", p.id, p.area));
        }
        if closed && !simple {
            issues.push(format!("piece {}: outline self-intersects ({} crossings)", p.id, crossings));
        }
        pieces.push(PieceCheck { id: p.id.clone(), closed, ccw, simple, area: p.area, crossings, degenerate_segments: degenerate, ok });
    }
    let mut seams = Vec::new();
    let (mut max_pct, mut max_gather) = (0.0f32, 0.0f32);
    for s in &out.seams {
        let refs_ok = !s.poly_a.is_empty() && !s.poly_b.is_empty();
        let tol = if s.gather { GATHER_MAX_PCT } else { SEAM_TOL_PCT };
        let ok = refs_ok && s.diff_pct < tol;
        if s.gather {
            max_gather = max_gather.max(s.diff_pct);
        } else {
            max_pct = max_pct.max(s.diff_pct);
        }
        let label = format!("{}.{}-{}.{}", s.a, s.ea, s.b, s.eb);
        if !refs_ok {
            issues.push(format!("seam {label}: references a missing piece / edge"));
        } else if !ok {
            issues.push(format!("seam {label}: lengths {:.2} / {:.2} cm differ by {:.2} % (> {tol} %)", s.len_a, s.len_b, s.diff_pct));
        }
        seams.push(SeamCheck {
            index: s.index,
            label,
            len_a: s.len_a,
            len_b: s.len_b,
            diff_cm: s.diff_cm,
            diff_pct: s.diff_pct,
            gather: s.gather,
            refs_ok,
            ok,
        });
    }
    let ok = pieces.iter().all(|p| p.ok) && seams.iter().all(|s| s.ok);
    Validation { ok, pieces, seams, max_seam_diff_pct: max_pct, max_gather_diff_pct: max_gather, issues }
}
