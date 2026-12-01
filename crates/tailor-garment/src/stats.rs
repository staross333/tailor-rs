//! Numbers for the M3 checks: mesh statistics (counts, triangle angles) and the quality of the initial arrangement
//! (seam gaps, strain of the arranged pieces against their rest lengths, penetration of the body).

use crate::builder::{BendKind, GarmentData};
use serde::Serialize;
use tailor_body::SdfGrid;

#[derive(Debug, Clone, Serialize, Default)]
pub struct MeshStats {
    pub particles: usize,
    pub triangles: usize,
    pub edges: usize,
    pub membrane: usize,
    pub bend_total: usize,
    pub bend_regular: usize,
    pub bend_fold: usize,
    pub bend_seam: usize,
    /// negative compliance (seam hinges + gated folds)
    pub bend_gated: usize,
    pub seam_pairs: usize,
    pub seam_defs: usize,
    /// sum over the seams of the samples per side
    pub seam_samples: usize,
    pub seams_fully_paired: bool,
    /// samples (over all seams) that did not become a particle pair (same particle on both sides)
    pub seams_unpaired_samples: usize,
    pub near_seam: usize,
    pub crease: usize,
    pub mass_kg: f64,
    pub min_angle_deg: f64,
    pub mean_min_angle_deg: f64,
    /// triangles whose smallest angle is below 10 degrees
    pub tris_below_10deg: usize,
    pub pieces: Vec<(String, usize)>,
}

pub fn mesh_stats(g: &GarmentData) -> MeshStats {
    let mut min_ang = f64::MAX;
    let (mut sum_min, mut n, mut below10) = (0.0f64, 0usize, 0usize);
    for t in g.tris.chunks_exact(3) {
        let p = [g.uv[t[0] as usize], g.uv[t[1] as usize], g.uv[t[2] as usize]];
        let mut mn = f64::MAX;
        for k in 0..3 {
            let u = p[(k + 1) % 3] - p[k];
            let v = p[(k + 2) % 3] - p[k];
            let ang = ((u.x as f64 * v.y as f64 - u.y as f64 * v.x as f64).abs()).atan2(u.x as f64 * v.x as f64 + u.y as f64 * v.y as f64).to_degrees();
            mn = mn.min(ang);
        }
        min_ang = min_ang.min(mn);
        sum_min += mn;
        if mn < 10.0 {
            below10 += 1;
        }
        n += 1;
    }
    let count = |k: BendKind| g.bend_kind.iter().filter(|&&b| b == k).count();
    let mut per_piece = vec![0usize; g.piece_names.len()];
    for &p in &g.piece {
        per_piece[p as usize] += 1;
    }
    MeshStats {
        particles: g.pos.len(),
        triangles: g.tris.len() / 3,
        edges: g.stretch.len(),
        membrane: g.membrane.len(),
        bend_total: g.bend.len(),
        bend_regular: count(BendKind::Regular),
        bend_fold: count(BendKind::Fold),
        bend_seam: count(BendKind::Seam),
        bend_gated: g.bend_compliance.iter().filter(|&&c| c < 0.0).count(),
        seam_pairs: g.seams.len(),
        seam_defs: g.seam_info.len(),
        seam_samples: g.seam_info.iter().map(|s| s.samples).sum(),
        // tack seams (pleat underlays) legitimately lose the sample(s) where both layers share a particle
        seams_fully_paired: g.seam_info.iter().all(|s| s.pairs == s.samples || (g.pattern.seams[s.def as usize].tack && s.pairs + 1 >= s.samples)),
        seams_unpaired_samples: g.seam_info.iter().map(|s| s.samples - s.pairs).sum(),
        near_seam: g.near_seam.iter().filter(|&&b| b).count(),
        crease: g.crease.iter().filter(|&&b| b).count(),
        mass_kg: g.mass.iter().map(|&m| m as f64).sum(),
        min_angle_deg: if n > 0 { min_ang } else { 0.0 },
        mean_min_angle_deg: if n > 0 { sum_min / n as f64 } else { 0.0 },
        tris_below_10deg: below10,
        pieces: g.piece_names.iter().cloned().zip(per_piece).collect(),
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ArrangeStats {
    /// distance between the two particles of every seam pair (cm)
    pub seam_gap_max_cm: f64,
    pub seam_gap_mean_cm: f64,
    /// edge length of the arranged pieces against the rest length (percent): mean of |strain|, max |strain|, signed mean
    pub strain_mean_pct: f64,
    pub strain_max_pct: f64,
    pub strain_signed_mean_pct: f64,
    /// fraction of particles inside the body (SDF < 0); `None` without an SDF
    pub penetration_frac: Option<f64>,
    pub penetration_count: Option<usize>,
    pub sdf_min_m: Option<f64>,
}

pub fn arrange_stats(g: &GarmentData, sdf: Option<&SdfGrid>) -> ArrangeStats {
    let mut s = ArrangeStats::default();
    if !g.seams.is_empty() {
        let (mut mx, mut sum) = (0.0f64, 0.0f64);
        for p in &g.seams {
            let d = g.pos[p[0] as usize].distance(g.pos[p[1] as usize]) as f64 * 100.0;
            mx = mx.max(d);
            sum += d;
        }
        s.seam_gap_max_cm = mx;
        s.seam_gap_mean_cm = sum / g.seams.len() as f64;
    }
    if !g.stretch.is_empty() {
        let (mut mx, mut sum, mut signed) = (0.0f64, 0.0f64, 0.0f64);
        for (e, &rest) in g.stretch.iter().zip(&g.stretch_rest) {
            let l = g.pos[e[0] as usize].distance(g.pos[e[1] as usize]) as f64;
            let st = (l - rest as f64) / rest as f64 * 100.0;
            mx = mx.max(st.abs());
            sum += st.abs();
            signed += st;
        }
        let n = g.stretch.len() as f64;
        s.strain_mean_pct = sum / n;
        s.strain_max_pct = mx;
        s.strain_signed_mean_pct = signed / n;
    }
    if let Some(sdf) = sdf {
        let (mut inside, mut dmin) = (0usize, f64::MAX);
        for &p in &g.pos {
            let d = sdf.sample(p);
            if d < 0.0 {
                inside += 1;
            }
            dmin = dmin.min(d as f64);
        }
        s.penetration_count = Some(inside);
        s.penetration_frac = Some(inside as f64 / g.pos.len().max(1) as f64);
        s.sdf_min_m = Some(dmin);
    }
    s
}
