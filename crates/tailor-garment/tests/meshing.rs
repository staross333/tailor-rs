//! Meshing sanity over every preset: both styles, a few spacings, determinism, seams, hinges, normals.

use std::collections::BTreeMap;
use tailor_garment::*;
use tailor_geom::glam::Vec3;
use tailor_pattern::{BodyFrame, PRESETS};

fn make(id: &str, spacing: f32, style: MeshStyle) -> GarmentData {
    let p = tailor_pattern::generate(id, &BTreeMap::new(), &BodyFrame::default()).unwrap();
    build_garment(&p, spacing, style).unwrap()
}

#[test]
fn every_preset_meshes_at_1_2_cm_in_both_styles() {
    for style in [MeshStyle::Grid, MeshStyle::Irregular] {
        for p in PRESETS {
            let g = make(p.id, 1.2, style);
            let s = mesh_stats(&g);
            println!(
                "{:?} {:9} {:5} particles {:5} tris {:5} edges bends {:5} (seam {:4}, fold {:4}) seams {:4} min angle {:5.2} mean-min {:5.2}",
                style, p.id, s.particles, s.triangles, s.edges, s.bend_total, s.bend_seam, s.bend_fold, s.seam_pairs, s.min_angle_deg, s.mean_min_angle_deg
            );
            assert!(g.warnings.is_empty(), "{:?}", g.warnings);
            assert!(s.particles > 500 && s.triangles > 900);
            assert!(s.min_angle_deg > 3.0, "{} min angle {}", p.id, s.min_angle_deg);
            assert!(s.mean_min_angle_deg > 30.0);
            // every seam pairs all its samples (both sides have the same sample count)
            assert!(s.seams_fully_paired, "{} {:?}", p.id, g.seam_info);
            assert_eq!(s.seam_defs, g.pattern.seams.len());
            for si in &g.seam_info {
                assert!(si.samples >= 2);
            }
            // indices valid, no degenerate triangles, uv in pattern space == pat
            assert!(g.tris.iter().all(|&i| (i as usize) < g.pos.len()));
            assert!(g.stretch.iter().all(|e| e[0] < e[1]));
            assert!(g.bend.iter().all(|b| b.iter().all(|&i| (i as usize) < g.pos.len())));
            assert!(g.bend_k.iter().all(|k| k.iter().all(|v| v.is_finite()) && k.iter().sum::<f32>().abs() < 1e-3));
            assert_eq!(g.bend.len(), g.bend_compliance.len());
            assert_eq!(g.bend.len(), g.bend_kind.len());
            assert!(g.mass.iter().all(|&m| m > 0.0));
            // CCW in pattern space
            for t in g.tris.chunks_exact(3) {
                let (a, b, c) = (g.pat[t[0] as usize], g.pat[t[1] as usize], g.pat[t[2] as usize]);
                assert!((b - a).perp_dot(c - a) > 0.0);
            }
            // folded presets have fold hinges and crease vertices
            if p.id == "pleated" || p.id == "blouse" || p.id == "mshirt" {
                assert!(s.bend_fold > 0 && s.crease > 0, "{}", p.id);
            }
        }
    }
}

#[test]
fn spacing_range_meshes() {
    for sp in [0.6f32, 1.2, 2.0, 3.0] {
        for id in ["shirt", "skirt", "trousers"] {
            let g = make(id, sp, MeshStyle::Grid);
            let s = mesh_stats(&g);
            assert!(s.seams_fully_paired, "{id} @ {sp}");
            assert!(s.min_angle_deg > 2.0, "{id} @ {sp}: {}", s.min_angle_deg);
        }
    }
}

#[test]
fn meshing_is_deterministic() {
    for p in PRESETS {
        let a = make(p.id, 1.2, MeshStyle::Irregular);
        let b = make(p.id, 1.2, MeshStyle::Irregular);
        assert_eq!(a.tris, b.tris);
        assert_eq!(a.seams, b.seams);
        assert_eq!(a.uv, b.uv);
        assert_eq!(a.bend, b.bend);
    }
}

#[test]
fn hinge_weights_are_planar_null_vectors() {
    // two right triangles sharing the hinge (0,0)-(1,0)
    let k = bend_weights(
        tailor_geom::glam::Vec2::new(0.0, 0.0),
        tailor_geom::glam::Vec2::new(1.0, 0.0),
        tailor_geom::glam::Vec2::new(0.3, 1.0),
        tailor_geom::glam::Vec2::new(0.6, -1.0),
    )
    .unwrap();
    let pts = [(0.0f32, 0.0f32), (1.0, 0.0), (0.3, 1.0), (0.6, -1.0)];
    let sx: f32 = k.iter().zip(&pts).map(|(k, p)| k * p.0).sum();
    let sy: f32 = k.iter().zip(&pts).map(|(k, p)| k * p.1).sum();
    assert!(k.iter().sum::<f32>().abs() < 1e-5 && sx.abs() < 1e-5 && sy.abs() < 1e-5);
    // folded: the null vector of the reflected configuration
    let kf = fold_weights(
        tailor_geom::glam::Vec2::new(0.0, 0.0),
        tailor_geom::glam::Vec2::new(1.0, 0.0),
        tailor_geom::glam::Vec2::new(0.3, 1.0),
        tailor_geom::glam::Vec2::new(0.6, -1.0),
    )
    .unwrap();
    let pf = [(0.0f32, 0.0f32), (1.0, 0.0), (0.3, 1.0), (0.6, 1.0)];
    let fx: f32 = kf.iter().zip(&pf).map(|(k, p)| k * p.0).sum();
    let fy: f32 = kf.iter().zip(&pf).map(|(k, p)| k * p.1).sum();
    assert!(kf.iter().sum::<f32>().abs() < 1e-4 && fx.abs() < 1e-4 && fy.abs() < 1e-4, "{kf:?} {fx} {fy}");
}

#[test]
fn arranged_pieces_face_outwards_on_the_dress_form() {
    // right-handed outward normal = cross(b - a, c - a): front pieces of the shirt look towards +z
    let body = BodyShape::dress_form(Figure::Female);
    let mut gs = vec![make("shirt", 1.2, MeshStyle::Grid)];
    arrange(&mut gs, &body, true).unwrap();
    let g = &gs[0];
    let (mut out, mut total) = (0usize, 0usize);
    for t in g.tris.chunks_exact(3) {
        let (a, b, c) = (g.pos[t[0] as usize], g.pos[t[1] as usize], g.pos[t[2] as usize]);
        let n = (b - a).cross(c - a);
        let centre = (a + b + c) / 3.0;
        let radial = Vec3::new(centre.x, 0.0, centre.z);
        let pc = &g.pattern.pieces[g.piece[t[0] as usize] as usize];
        if pc.place != tailor_pattern::Placement::Front && pc.place != tailor_pattern::Placement::Back {
            continue;
        }
        total += 1;
        if n.dot(radial) > 0.0 {
            out += 1;
        }
    }
    println!("outward-facing torso triangles {out} / {total}");
    assert!(total > 1000 && out as f32 > 0.99 * total as f32, "{out}/{total}");
}
