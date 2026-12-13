//! tailor-garment: garment meshing (cloth triangulator, GarmentBuilder, Bergou hinges, seams, folds) and the
//! arrangement of the flat pieces around the body (StudioArranger). Port of the Unity `Tailor.Cloth` / `Tailor.Studio`
//! runtime code; M4's solver consumes [`GarmentData`].

pub mod arranger;
pub mod bodyshape;
pub mod builder;
pub mod fabric;
pub mod locator;
pub mod poly;
pub mod quadplanes;
pub mod stats;
pub mod triangulator;
pub mod unity;

pub use arranger::StudioArranger;
pub use bodyshape::{ArmJoints, BodyShape, Figure, ShapeFrame, GRID_CELL};
pub use builder::{bend_weights, build_garment, build_garment_with, fold_weights, garment_from_quads, BendKind, BuildOptions, GarmentData, SeamInfo};
pub use fabric::Fabric;
pub use locator::{bind as bind_retopo, pose as pose_retopo, sim_placer, Binding, PatternLocator};
pub use quadplanes::{build_quadplanes, build_quadplanes_res, QuadGarment, QuadPieceInfo};
pub use stats::{arrange_stats, mesh_stats, ArrangeStats, MeshStats};
pub use triangulator::{build_cloth_mesh, ClothMesh, MeshSizing, MeshStyle};

use tailor_body::SdfGrid;
use tailor_geom::glam::Vec3;
use tailor_pattern::Slot;

/// Mesh several patterns (in parallel), keeping their order. `fabrics[i]` overrides the preset's default material.
pub fn build_garments(patterns: &[tailor_pattern::SGarment], spacing_cm: f32, style: MeshStyle, fabrics: &[Option<Fabric>]) -> Result<Vec<GarmentData>, String> {
    use rayon::prelude::*;
    patterns
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let mut o = BuildOptions::new(spacing_cm, style);
            o.fabric = fabrics.get(i).cloned().flatten();
            build_garment_with(p, &o)
        })
        .collect()
}

/// Place the garments around `body`: every vertex gets the position of its pattern point on the piece's arrangement
/// (metres, world space). With `layering`, a top is arranged outside the bottom garment where they overlap (the shirt
/// hangs over the skirt), as the Unity studio does. Garments are independent otherwise.
pub fn arrange(garments: &mut [GarmentData], body: &BodyShape, layering: bool) -> Result<(), String> {
    arrange_with(garments, body, layering, None)
}

/// Distance (m) from the body surface a particle is pushed to when the shell arrangement left it inside the body.
pub const PUSH_OUT_MARGIN: f32 = 0.004;

/// Move every particle that is inside the body (or closer than `margin` to its surface) out along the SDF gradient, a few
/// iterations. The shell arrangement is an ellipse per height: where the body is not elliptical (hips, shoulder blades,
/// legs that are not circles) the corners poke through it by up to a few centimetres; this removes the residue locally.
/// Returns the number of particles moved.
pub fn push_out_of_body(pos: &mut [Vec3], sdf: &SdfGrid, margin: f32) -> usize {
    let mut moved = 0;
    for p in pos.iter_mut() {
        let mut touched = false;
        for _ in 0..6 {
            let d = sdf.sample(*p);
            if d >= margin {
                break;
            }
            let g = sdf.gradient(*p).normalize_or_zero();
            if g == Vec3::ZERO {
                break;
            }
            *p += g * (margin - d);
            touched = true;
        }
        if touched {
            moved += 1;
        }
    }
    moved
}

/// Strain (fraction of the rest length) the start relaxation of [`arrange_with`] allows an edge to keep.
pub const RELAX_TOLERANCE: f32 = 0.08;

/// Relax a freshly arranged garment: edges stretched or compressed by more than `tol` are moved back to the tolerance (Jacobi
/// projection, each particle takes the mean of its corrections), then pushed out of the body again. The shell arrangement
/// maps flat pieces on ellipses that change quickly where the body does (crotch, hips, hem rows, the junctions of the
/// trousers' two zones): a few particles end up several centimetres off, 10x stretched against their neighbours (> 1000 %
/// strain at the crotch). Only the outliers move; everything within the tolerance stays where the arranger put it.
pub fn relax_arrangement(g: &mut GarmentData, sdf: Option<&SdfGrid>, tol: f32, iters: usize) {
    let n = g.pos.len();
    let mut acc = vec![Vec3::ZERO; n];
    let mut cnt = vec![0u32; n];
    for _ in 0..iters {
        acc.iter_mut().for_each(|a| *a = Vec3::ZERO);
        cnt.iter_mut().for_each(|c| *c = 0);
        let mut moved = false;
        for (e, &rest) in g.stretch.iter().zip(&g.stretch_rest) {
            let (i, j) = (e[0] as usize, e[1] as usize);
            let d = g.pos[j] - g.pos[i];
            let l = d.length();
            if l < 1e-9 || rest <= 0.0 {
                continue;
            }
            let target = l.clamp(rest * (1.0 - tol), rest * (1.0 + tol));
            if (target - l).abs() < 1e-6 {
                continue;
            }
            let c = d * ((l - target) / l * 0.5);
            acc[i] += c;
            acc[j] -= c;
            cnt[i] += 1;
            cnt[j] += 1;
            moved = true;
        }
        if !moved {
            break;
        }
        for v in 0..n {
            if cnt[v] > 0 {
                g.pos[v] += acc[v] / cnt[v] as f32;
            }
        }
        if let Some(sdf) = sdf {
            push_out_of_body(&mut g.pos, sdf, PUSH_OUT_MARGIN);
        }
    }
}

/// [`arrange`] followed (with an SDF of the rest pose) by [`push_out_of_body`] and [`relax_arrangement`].
pub fn arrange_with(garments: &mut [GarmentData], body: &BodyShape, layering: bool, sdf: Option<&SdfGrid>) -> Result<(), String> {
    let bottom: Option<usize> = garments.iter().position(|g| g.slot == Some(Slot::Bottom));
    let patterns: Vec<tailor_pattern::SGarment> = garments.iter().map(|g| g.pattern.clone()).collect();
    for (i, g) in garments.iter_mut().enumerate() {
        let inner = match bottom {
            Some(b) if layering && g.slot == Some(Slot::Top) => Some(StudioArranger::new(body, &patterns[b], None)),
            _ => None,
        };
        let mut arr = StudioArranger::new(body, &patterns[i], inner.as_ref());
        for v in 0..g.pos.len() {
            let s = arr.place(g.piece[v] as usize, g.pat[v]);
            let w: Vec3 = body.frame.to_world(s);
            if !w.is_finite() {
                return Err(format!("{}: non-finite arranged position at vertex {v}", g.id));
            }
            g.pos[v] = w;
        }
        if let Some(sdf) = sdf {
            push_out_of_body(&mut g.pos, sdf, PUSH_OUT_MARGIN);
            relax_arrangement(g, Some(sdf), RELAX_TOLERANCE, 200);
        }
    }
    Ok(())
}
