//! Comparison with the Unity C# meshing / arranging (tests/fixtures/garments/*.json, dumped with a one-off
//! `execute_code`: default parameters, default dress-form frame, 1.2 cm, Grid style, studio fabrics, dress-form body).

use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use tailor_garment::*;
use tailor_pattern::{BodyFrame, SGarment, PRESETS};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/garments")
}

#[derive(Deserialize)]
struct FixPiece {
    id: String,
    particles: usize,
}

#[derive(Deserialize)]
struct Fixture {
    particles: usize,
    triangles: usize,
    edges: usize,
    membrane: usize,
    bend_total: usize,
    bend_gated: usize,
    bend_regular: usize,
    seam_pairs: usize,
    seam_defs: usize,
    near_seam: usize,
    crease: usize,
    min_angle_deg: f64,
    mean_min_angle_deg: f64,
    mass: f64,
    sum_abs_bend_compliance: f64,
    sum_stretch_compliance: f64,
    sum_stretch_rest: f64,
    hash_tris: String,
    hash_seams: String,
    hash_bends: String,
    pieces: Vec<FixPiece>,
    uv: Vec<f32>,
}

#[derive(Deserialize)]
struct PosFixture {
    pos: Vec<f32>,
}

fn fnv(xs: impl Iterator<Item = u32>) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for x in xs {
        h ^= x as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn pattern(id: &str) -> SGarment {
    let g = tailor_pattern::generate(id, &BTreeMap::new(), &BodyFrame::default()).unwrap();
    assert_eq!(g.id, id);
    g
}

fn fixture(id: &str) -> Fixture {
    let path = dir().join(format!("{id}.json"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

fn rel(a: f64, b: f64) -> f64 {
    if a == b {
        0.0
    } else {
        (a - b).abs() / a.abs().max(b.abs()).max(1e-30)
    }
}

#[test]
fn meshes_match_unity() {
    let mut worst_uv = 0.0f32;
    for p in PRESETS {
        let fx = fixture(p.id);
        let g = build_garment(&pattern(p.id), 1.2, MeshStyle::Grid).unwrap();
        let s = mesh_stats(&g);
        let uv_dev = if g.uv.len() == fx.uv.len() / 2 {
            g.uv.iter().enumerate().map(|(i, v)| (v.x - fx.uv[2 * i]).abs().max((v.y - fx.uv[2 * i + 1]).abs())).fold(0.0f32, f32::max)
        } else {
            f32::NAN
        };
        let h_tris = format!("{:x}", fnv(g.tris_unity_order().into_iter()));
        let h_seams = format!("{:x}", fnv(g.seams.iter().flat_map(|s| [s[0], s[1]])));
        let h_bends = format!("{:x}", fnv(g.bend.iter().flat_map(|b| [b[0], b[1], b[2], b[3]])));
        println!(
            "{:9} particles {:5}/{:5} tris {:5}/{:5} edges {:5}/{:5} membrane {:5}/{:5} bend {:5}/{:5} (gated {:4}/{:4}) seams {:4}/{:4} (defs {}/{}) uv dev {:.2e} min angle {:.2}/{:.2} mean-min {:.2}/{:.2} hashes {}{}{}",
            p.id, s.particles, fx.particles, s.triangles, fx.triangles, s.edges, fx.edges, s.membrane, fx.membrane, s.bend_total, fx.bend_total,
            s.bend_gated, fx.bend_gated, s.seam_pairs, fx.seam_pairs, s.seam_defs, fx.seam_defs, uv_dev, s.min_angle_deg, fx.min_angle_deg,
            s.mean_min_angle_deg, fx.mean_min_angle_deg,
            if h_tris == fx.hash_tris { "T" } else { "t" }, if h_seams == fx.hash_seams { "S" } else { "s" }, if h_bends == fx.hash_bends { "B" } else { "b" }
        );
        for (a, b) in s.pieces.iter().zip(&fx.pieces) {
            if a.1 != b.particles {
                println!("    piece {}: {} vs Unity {}", a.0, a.1, b.particles);
            }
        }
        // counts: exact (same float arithmetic as the C#)
        assert_eq!(s.particles, fx.particles, "{} particles", p.id);
        assert_eq!(s.triangles, fx.triangles, "{} triangles", p.id);
        assert_eq!(s.edges, fx.edges, "{} edges", p.id);
        assert_eq!(s.membrane, fx.membrane, "{} membrane", p.id);
        assert_eq!(s.bend_total, fx.bend_total, "{} bends", p.id);
        assert_eq!(s.bend_gated, fx.bend_gated, "{} gated bends", p.id);
        assert_eq!(s.bend_total - s.bend_gated, fx.bend_regular, "{} regular bends", p.id);
        assert_eq!(fx.bend_total - fx.bend_gated, fx.bend_regular);
        assert_eq!(s.seam_pairs, fx.seam_pairs, "{} seam pairs", p.id);
        assert_eq!(s.seam_defs, fx.seam_defs, "{} seam defs", p.id);
        assert_eq!(s.near_seam, fx.near_seam, "{} near seam", p.id);
        assert_eq!(s.crease, fx.crease, "{} crease", p.id);
        assert!((s.min_angle_deg - fx.min_angle_deg).abs() < 1e-3, "{} min angle", p.id);
        assert!((s.mean_min_angle_deg - fx.mean_min_angle_deg).abs() < 1e-3, "{} mean min angle", p.id);
        for (a, b) in s.pieces.iter().zip(&fx.pieces) {
            assert_eq!((a.0.as_str(), a.1), (b.id.as_str(), b.particles), "{} pieces", p.id);
        }
        assert!(uv_dev < 1e-4, "{} uv deviation {uv_dev}", p.id);
        assert_eq!((h_tris, h_seams, h_bends), (fx.hash_tris.clone(), fx.hash_seams.clone(), fx.hash_bends.clone()), "{} index hashes", p.id);
        // physical parameters (fabric port + build order)
        assert!(rel(s.mass_kg, fx.mass) < 1e-4, "{} mass {} / {}", p.id, s.mass_kg, fx.mass);
        let sum_bend: f64 = g.bend_compliance.iter().map(|&c| c.abs() as f64).sum();
        let sum_str: f64 = g.stretch_compliance.iter().map(|&c| c as f64).sum();
        let sum_rest: f64 = g.stretch_rest.iter().map(|&c| c as f64).sum();
        assert!(rel(sum_bend, fx.sum_abs_bend_compliance) < 1e-3, "{} bend compliance {} / {}", p.id, sum_bend, fx.sum_abs_bend_compliance);
        assert!(rel(sum_str, fx.sum_stretch_compliance) < 1e-3, "{} stretch compliance", p.id);
        assert!(rel(sum_rest, fx.sum_stretch_rest) < 1e-4, "{} stretch rest", p.id);
        worst_uv = worst_uv.max(uv_dev);
    }
    println!("worst uv deviation {worst_uv:.2e} cm");
}

#[test]
fn arrangement_matches_unity_dress_form() {
    let mut worst = 0.0f32;
    for (name, id, inner) in [
        ("shirt", "shirt", None),
        ("blouse", "blouse", None),
        ("mshirt", "mshirt", None),
        ("trousers", "trousers", None),
        ("skirt", "skirt", None),
        ("pleated", "pleated", None),
        ("socks", "socks", None),
        ("shirt_skirt", "shirt", Some("skirt")),
    ] {
        let male = id == "mshirt" || id == "trousers";
        let body = BodyShape::dress_form(if male { Figure::Male } else { Figure::Female });
        let mut gs = vec![build_garment(&pattern(id), 1.2, MeshStyle::Grid).unwrap()];
        if let Some(b) = inner {
            gs.push(build_garment(&pattern(b), 1.2, MeshStyle::Grid).unwrap());
        }
        arrange(&mut gs, &body, true).unwrap();
        let fx: PosFixture = serde_json::from_str(&std::fs::read_to_string(dir().join(format!("{name}_pos.json"))).unwrap()).unwrap();
        let g = &gs[0];
        assert_eq!(g.pos.len() * 3, fx.pos.len(), "{name}");
        let mut worst_here = 0.0f32;
        let mut at = 0;
        for (i, p) in g.pos.iter().enumerate() {
            // dress-form frame mirrors z: world = studio with z negated; Unity positions are studio
            let d = (p.x - fx.pos[3 * i]).abs().max((p.y - fx.pos[3 * i + 1]).abs()).max((-p.z - fx.pos[3 * i + 2]).abs());
            if d > worst_here {
                worst_here = d;
                at = i;
            }
        }
        println!("{name:12} max position deviation {worst_here:.2e} m at vertex {at} (piece {})", g.piece[at]);
        // 0.1 mm: the C# evaluates float expressions in double (Mono), the arranger's trig is `(float)Math.Sin(...)`
        assert!(worst_here < 1e-4, "{name}: arranged positions differ from Unity by {worst_here}");
        worst = worst.max(worst_here);
    }
    println!("worst position deviation {worst:.2e} m");
}
