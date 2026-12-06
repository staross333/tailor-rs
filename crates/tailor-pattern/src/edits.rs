//! Manual shape edits on top of a generated pattern (the 2D view's edit mode).
//!
//! Edits are kept relative to the generator's control points, so the parameter sliders keep working on an edited
//! piece: a moved point is an offset from where the generator put it; an inserted smooth point sits at a fraction of
//! the way between two generated points (after their moves) plus an offset. Corners are never added or removed, so
//! edge numbers (and every seam) stay valid. Mirrored pieces are not edited themselves: they follow their source.

use crate::model::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use tailor_geom::glam::Vec2;

/// Smooth point inserted between generated points `after` and `after + 1` (cyclic).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointInsert {
    pub after: usize,
    /// 0..1 along the straight line between the two (moved) generated points
    pub u: f32,
    /// offset (cm) from that line point
    #[serde(default)]
    pub off: [f32; 2],
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PieceEdit {
    /// generated point index -> offset (cm)
    #[serde(default)]
    pub moves: BTreeMap<usize, [f32; 2]>,
    /// generated smooth points removed (corners are ignored)
    #[serde(default)]
    pub del: Vec<usize>,
    #[serde(default)]
    pub ins: Vec<PointInsert>,
}

/// piece id -> edits
pub type Edits = BTreeMap<String, PieceEdit>;

/// What the 2D editor needs to turn a drag into edits.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EditInfo {
    /// origin of each control point after the edits: `i >= 0` = generated point i, `-(j + 1)` = insert j
    pub src: Vec<i32>,
    /// the generated points after their moves (deleted ones included): the ends inserts are placed between
    pub base: Vec<[f32; 2]>,
}

/// piece id (non-mirror pieces) -> edit info
pub type CtrlSrc = BTreeMap<String, EditInfo>;

pub fn parse_edits(json: &str) -> Result<Edits, String> {
    if json.trim().is_empty() {
        return Ok(Edits::new());
    }
    serde_json::from_str(json).map_err(|e| format!("bad pattern edits: {e}"))
}

fn v(a: [f32; 2]) -> Vec2 {
    Vec2::new(a[0], a[1])
}

/// Applies `e` to the control points of `p`; returns the origin of every resulting control point.
pub fn apply_piece(p: &mut SPiece, e: &PieceEdit) -> EditInfo {
    let base = std::mem::take(&mut p.pts);
    let n = base.len();
    let moved: Vec<Vec2> = (0..n).map(|i| base[i].p + e.moves.get(&i).copied().map(v).unwrap_or(Vec2::ZERO)).collect();
    let mut src = Vec::with_capacity(n + e.ins.len());
    for i in 0..n {
        if base[i].corner || !e.del.contains(&i) {
            p.pts.push(SPoint { p: moved[i], corner: base[i].corner });
            src.push(i as i32);
        }
        let mut here: Vec<(usize, &PointInsert)> = e.ins.iter().enumerate().filter(|(_, s)| s.after == i).collect();
        here.sort_by(|a, b| a.1.u.total_cmp(&b.1.u));
        for (j, s) in here {
            let q = moved[i].lerp(moved[(i + 1) % n], s.u.clamp(0.0, 1.0)) + v(s.off);
            if q.is_finite() {
                p.pts.push(SPoint { p: q, corner: false });
                src.push(-(j as i32) - 1);
            }
        }
    }
    EditInfo { src, base: moved.iter().map(|q| [q.x, q.y]).collect() }
}

/// Applies the edits to every (non-mirror) piece, then re-syncs the mirrors. Edits of unknown or mirrored pieces
/// and out-of-range point numbers (the generator changed its point count) are ignored.
pub fn apply_edits(g: &mut SGarment, edits: &Edits) -> CtrlSrc {
    let mut out = CtrlSrc::new();
    for p in &mut g.pieces {
        if p.mirror_of.is_some() {
            continue;
        }
        let info = apply_piece(p, edits.get(&p.id).unwrap_or(&PieceEdit::default()));
        out.insert(p.id.clone(), info);
    }
    g.sync_mirrors();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> SPiece {
        SPiece::bare(vec![SPoint::c(0.0, 0.0), SPoint::s(5.0, -1.0), SPoint::c(10.0, 0.0), SPoint::c(10.0, 10.0), SPoint::c(0.0, 10.0)])
    }

    #[test]
    fn move_delete_insert() {
        let mut p = square();
        let e = PieceEdit {
            moves: [(2, [1.0, 0.0])].into_iter().collect(),
            del: vec![1, 0],
            ins: vec![PointInsert { after: 2, u: 0.5, off: [1.0, 0.0] }],
        };
        let info = apply_piece(&mut p, &e);
        assert_eq!(info.src, vec![0, 2, -1, 3, 4]);
        assert_eq!(info.base.len(), 5);
        assert_eq!(info.base[2], [11.0, 0.0]);
        assert_eq!(p.edge_count(), 4);
        assert_eq!(p.pts[1].p, Vec2::new(11.0, 0.0));
        // halfway between the moved corner (11, 0) and (10, 10), pushed out by 1
        assert!((p.pts[2].p - Vec2::new(11.5, 5.0)).length() < 1e-6 && !p.pts[2].corner);
    }

    #[test]
    fn empty_edits_keep_the_piece() {
        let mut p = square();
        let info = apply_piece(&mut p, &PieceEdit::default());
        assert_eq!(p, square());
        assert_eq!(info.src, vec![0, 1, 2, 3, 4]);
    }
}
