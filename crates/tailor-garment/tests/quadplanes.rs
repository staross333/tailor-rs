//! Comparison with Unity `QuadPlanes.Build` (tests/fixtures/quadplanes/<preset>.json: default parameters, spacing 2.5 cm,
//! Unity dress form placer): vertices / quads / patches per piece, seam pairs and hashes of the triangle / seam lists.

use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use tailor_garment::*;
use tailor_pattern::{BodyFrame, SGarment, PRESETS};

#[derive(Deserialize)]
struct FixPiece {
    id: String,
    vertices: usize,
    quads: usize,
    patches: usize,
}

#[derive(Deserialize)]
struct Fixture {
    vertices: usize,
    quads: usize,
    seams: usize,
    hash_tris: String,
    hash_seams: String,
    log: String,
    pieces: Vec<FixPiece>,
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
    let mut g = tailor_pattern::generate(id, &BTreeMap::new(), &BodyFrame::default()).unwrap();
    g.sync_mirrors();
    g
}

#[test]
fn quadplanes_match_unity() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/quadplanes");
    for p in PRESETS {
        let fx: Fixture = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{}.json", p.id))).unwrap()).unwrap();
        let pat = pattern(p.id);
        let male = p.id == "mshirt" || p.id == "trousers";
        let body = BodyShape::dress_form(if male { Figure::Male } else { Figure::Female });
        let mut arr = StudioArranger::new(&body, &pat, None);
        let mut placer = |pc: usize, v: tailor_geom::glam::Vec2| arr.place(pc, v);
        let g = build_quadplanes(&pat, 2.5, Some(&mut placer)).unwrap();
        let h_tris = format!("{:x}", fnv(g.tris_unity_order().into_iter()));
        let h_seams = format!("{:x}", fnv(g.seams.iter().flat_map(|s| [s[0], s[1]])));
        println!(
            "{:9} vertices {:5}/{:5} quads {:5}/{:5} seams {:4}/{:4} hashes {}{} | {}",
            p.id, g.pat.len(), fx.vertices, g.quads.len(), fx.quads, g.seams.len(), fx.seams,
            if h_tris == fx.hash_tris { "T" } else { "t" }, if h_seams == fx.hash_seams { "S" } else { "s" }, g.log
        );
        for (a, b) in g.pieces.iter().zip(&fx.pieces) {
            if (a.vertices, a.quads, a.patches) != (b.vertices, b.quads, b.patches) {
                println!("    piece {}: v {} q {} p {} vs Unity v {} q {} p {}", a.id, a.vertices, a.quads, a.patches, b.vertices, b.quads, b.patches);
            }
        }
        assert_eq!(g.log, fx.log, "{} log", p.id);
        assert_eq!(g.pieces.len(), fx.pieces.len(), "{} pieces", p.id);
        for (a, b) in g.pieces.iter().zip(&fx.pieces) {
            assert_eq!((a.id.as_str(), a.vertices, a.quads, a.patches), (b.id.as_str(), b.vertices, b.quads, b.patches), "{} piece", p.id);
        }
        assert_eq!((g.pat.len(), g.quads.len(), g.seams.len()), (fx.vertices, fx.quads, fx.seams), "{} totals", p.id);
        assert_eq!(h_seams, fx.hash_seams, "{} seam hash", p.id);
        assert_eq!(h_tris, fx.hash_tris, "{} triangle hash", p.id);
        assert_eq!(g.tris.len(), g.quads.len() * 6);
    }
}
