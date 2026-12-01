//! Comparison against the Unity fixtures (`tests/fixtures/patterns/<preset>.json`, dumped from the C# generators
//! with `StudioPatterns.Frame` set to the frame stored in the file; see README).

use crate::frame::BodyFrame;
use crate::model::SGarment;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const TOLERANCE_CM: f32 = 1e-3;

#[derive(Deserialize)]
struct FixFrame {
    #[serde(rename = "underarmY")]
    underarm_y: f32,
    #[serde(rename = "shoulderX")]
    shoulder_x: f32,
    #[serde(rename = "shoulderY")]
    shoulder_y: f32,
    #[serde(rename = "neckY")]
    neck_y: f32,
}

#[derive(Deserialize)]
struct FixFold {
    strength: f32,
    gated: bool,
    pts: Vec<[f32; 2]>,
}

#[derive(Deserialize)]
struct FixPiece {
    id: String,
    name: String,
    place: String,
    #[serde(rename = "mirrorOf")]
    mirror_of: String,
    #[serde(rename = "sameSide")]
    same_side: bool,
    clearance: f32,
    #[serde(rename = "armOffset")]
    arm_offset: f32,
    #[serde(rename = "meshScale")]
    mesh_scale: f32,
    #[serde(rename = "collarR0")]
    collar_r0: f32,
    #[serde(rename = "collarStand")]
    collar_stand: f32,
    #[serde(rename = "collarHalfNeck")]
    collar_half_neck: f32,
    layout: [f32; 2],
    pts: Vec<[f32; 3]>,
    folds: Vec<FixFold>,
    edge_lengths: Vec<f32>,
    outline_len: usize,
}

#[derive(Deserialize)]
struct FixSeam {
    a: String,
    ea: usize,
    b: String,
    eb: usize,
    tack: bool,
}

#[derive(Deserialize)]
struct FixVariant {
    name: String,
    frame: FixFrame,
    params: BTreeMap<String, f32>,
    pieces: Vec<FixPiece>,
    seams: Vec<FixSeam>,
}

#[derive(Deserialize)]
struct FixFile {
    preset: String,
    variants: Vec<FixVariant>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VariantReport {
    pub name: String,
    pub ok: bool,
    pub points: usize,
    pub max_point_dev: f32,
    pub max_fold_dev: f32,
    pub max_edge_len_dev: f32,
    pub max_scalar_dev: f32,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FixtureReport {
    pub preset: String,
    pub ok: bool,
    /// max over all variants of the point / fold / edge length / scalar deviations (cm)
    pub max_dev: f32,
    pub variants: Vec<VariantReport>,
}

fn place_name(p: crate::model::Placement) -> String {
    serde_json::to_value(p).ok().and_then(|v| v.as_str().map(String::from)).unwrap_or_default()
}

/// Generate the preset with the frame / parameters stored in the fixture and compare piece by piece.
pub fn compare(json: &str) -> Result<FixtureReport, String> {
    let file: FixFile = serde_json::from_str(json).map_err(|e| format!("fixture json: {e}"))?;
    let defaults = crate::presets::default_params(&file.preset).ok_or_else(|| format!("unknown preset {}", file.preset))?;
    let mut variants = Vec::new();
    for v in &file.variants {
        let frame = BodyFrame {
            underarm_y: v.frame.underarm_y,
            shoulder_x: v.frame.shoulder_x,
            shoulder_y: v.frame.shoulder_y,
            neck_y: v.frame.neck_y,
        };
        let mut r = VariantReport {
            name: v.name.clone(),
            ok: true,
            points: 0,
            max_point_dev: 0.0,
            max_fold_dev: 0.0,
            max_edge_len_dev: 0.0,
            max_scalar_dev: 0.0,
            errors: Vec::new(),
        };
        // the parameter defaults must be those of the C# objects
        for (k, c) in &v.params {
            match defaults.get(k) {
                Some(d) if (d - c).abs() < 1e-6 => {}
                other => r.errors.push(format!("param {k}: rust default {other:?}, unity {c}")),
            }
        }
        let g: SGarment = crate::presets::generate(&file.preset, &v.params, &frame)?;
        compare_garment(&g, v, &mut r);
        r.ok = r.errors.is_empty()
            && r.max_point_dev <= TOLERANCE_CM
            && r.max_fold_dev <= TOLERANCE_CM
            && r.max_edge_len_dev <= TOLERANCE_CM
            && r.max_scalar_dev <= TOLERANCE_CM;
        variants.push(r);
    }
    let max_dev = variants
        .iter()
        .flat_map(|v| [v.max_point_dev, v.max_fold_dev, v.max_edge_len_dev, v.max_scalar_dev])
        .fold(0.0, f32::max);
    Ok(FixtureReport { preset: file.preset, ok: variants.iter().all(|v| v.ok), max_dev, variants })
}

fn compare_garment(g: &SGarment, v: &FixVariant, r: &mut VariantReport) {
    if g.pieces.len() != v.pieces.len() {
        r.errors.push(format!("piece count {} != unity {}", g.pieces.len(), v.pieces.len()));
        return;
    }
    for (p, f) in g.pieces.iter().zip(&v.pieces) {
        if p.id != f.id || p.name != f.name {
            r.errors.push(format!("piece {} / {}: id or name differs from unity {} / {}", p.id, p.name, f.id, f.name));
            continue;
        }
        if place_name(p.place) != f.place {
            r.errors.push(format!("piece {}: placement {} != unity {}", p.id, place_name(p.place), f.place));
        }
        if p.mirror_of.clone().unwrap_or_default() != f.mirror_of || p.same_side != f.same_side {
            r.errors.push(format!("piece {}: mirror relation differs", p.id));
        }
        for (a, b) in [
            (p.clearance, f.clearance),
            (p.arm_offset, f.arm_offset),
            (p.mesh_scale, f.mesh_scale),
            (p.collar_r0, f.collar_r0),
            (p.collar_stand, f.collar_stand),
            (p.collar_half_neck, f.collar_half_neck),
            (p.layout.x, f.layout[0]),
            (p.layout.y, f.layout[1]),
        ] {
            r.max_scalar_dev = r.max_scalar_dev.max((a - b).abs());
        }
        if p.pts.len() != f.pts.len() {
            r.errors.push(format!("piece {}: {} points != unity {}", p.id, p.pts.len(), f.pts.len()));
            continue;
        }
        for (a, b) in p.pts.iter().zip(&f.pts) {
            r.points += 1;
            r.max_point_dev = r.max_point_dev.max((a.p.x - b[0]).abs()).max((a.p.y - b[1]).abs());
            if a.corner != (b[2] > 0.5) {
                r.errors.push(format!("piece {}: corner flag differs", p.id));
            }
        }
        if p.folds.len() != f.folds.len() {
            r.errors.push(format!("piece {}: {} folds != unity {}", p.id, p.folds.len(), f.folds.len()));
        } else {
            for (a, b) in p.folds.iter().zip(&f.folds) {
                r.max_scalar_dev = r.max_scalar_dev.max((a.strength - b.strength).abs());
                if a.gated != b.gated || a.pts.len() != b.pts.len() {
                    r.errors.push(format!("piece {}: fold differs", p.id));
                    continue;
                }
                for (x, y) in a.pts.iter().zip(&b.pts) {
                    r.max_fold_dev = r.max_fold_dev.max((x.x - y[0]).abs()).max((x.y - y[1]).abs());
                }
            }
        }
        if p.edge_count() != f.edge_lengths.len() {
            r.errors.push(format!("piece {}: {} edges != unity {}", p.id, p.edge_count(), f.edge_lengths.len()));
        } else {
            for (k, fl) in f.edge_lengths.iter().enumerate() {
                r.max_edge_len_dev = r.max_edge_len_dev.max((p.edge_length(k) - fl).abs());
            }
        }
        if p.outline().len() != f.outline_len {
            r.errors.push(format!("piece {}: outline has {} points != unity {}", p.id, p.outline().len(), f.outline_len));
        }
    }
    if g.seams.len() != v.seams.len() {
        r.errors.push(format!("seam count {} != unity {}", g.seams.len(), v.seams.len()));
        return;
    }
    for (s, f) in g.seams.iter().zip(&v.seams) {
        if s.a != f.a || s.ea != f.ea || s.b != f.b || s.eb != f.eb || s.tack != f.tack {
            r.errors.push(format!("seam {} differs from unity {}.{}-{}.{}", s.label(), f.a, f.ea, f.b, f.eb));
        }
    }
}
