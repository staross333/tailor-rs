//! GPU solver vs CPU solver: same garments (shirt + A-line skirt, 1.2 cm) on the Unity dress-form SDF, full studio
//! schedule (zip -> settle -> live). The GPU run is not bit-reproducible (atomics, hash list order), so it is compared
//! on drape statistics. Skipped (passes with a note) when no GPU adapter is available.
//!
//! `cargo test --release -p tailor-sim --test gpu_drape -- --nocapture`

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tailor_body::SdfGrid;
use tailor_garment::*;
use tailor_geom::glam::{UVec3, Vec3};
use tailor_pattern::BodyFrame;
use tailor_sim::{SimParams, Simulation};

fn load_sdf() -> SdfGrid {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/sim");
    let b = std::fs::read(dir.join("sdf_dressform.bin")).expect("sdf_dressform.bin");
    let mut o = 0usize;
    let mut i32_ = || {
        let v = i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        o += 4;
        v
    };
    let (nx, ny, nz) = (i32_() as usize, i32_() as usize, i32_() as usize);
    let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let origin = Vec3::new(f(12), f(16), f(20));
    let cell = f(24);
    let mut d = vec![0f32; nx * ny * nz];
    let mut k = 28;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                d[x + nx * (y + ny * (nz - 1 - z))] = f(k);
                k += 4;
            }
        }
    }
    let oz = -(origin.z + (nz - 1) as f32 * cell);
    SdfGrid { origin: Vec3::new(origin.x, origin.y, oz), cell, dims: UVec3::new(nx as u32, ny as u32, nz as u32), d }
}

fn garments(spacing: f32) -> Vec<GarmentData> {
    let mut gs: Vec<GarmentData> = ["shirt", "skirt"]
        .iter()
        .map(|id| {
            let p = tailor_pattern::generate(id, &BTreeMap::new(), &BodyFrame::default()).unwrap();
            build_garment(&p, spacing, MeshStyle::Grid).unwrap()
        })
        .collect();
    arrange(&mut gs, &BodyShape::dress_form(Figure::Female), true).unwrap();
    gs
}

fn run(gs: &[GarmentData], sdf: &Arc<SdfGrid>, spacing: f32, gpu: bool, frames: u64) -> Option<(tailor_sim::SimStats, f64)> {
    let p = SimParams { gpu, spacing_cm: spacing, ..Default::default() };
    let mut sim = Simulation::new(gs, sdf.clone(), p).unwrap();
    if gpu && !sim.using_gpu() {
        println!("no GPU: {}", sim.stats().gpu_info);
        return None;
    }
    let t = Instant::now();
    let mut s = sim.stats();
    while sim.frame < frames {
        sim.step(30);
        s = sim.stats();
        println!(
            "{} f{:4} {:8} avg {:.4} p95 {:.4} max {:.3} gap {:.2} cm inside {} contacts {} | {:.1} ms/frame",
            s.backend, s.frame, s.phase, s.avg_strain, s.p95_strain, s.max_strain, s.max_seam_gap_cm, s.penetration, s.contacts, s.ms_frame
        );
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    println!("{}: {} particles, {} substeps, {:.2} ms/frame ({})", s.backend, s.particles, s.substeps, ms, s.gpu_info);
    Some((s, ms))
}

#[test]
fn gpu_matches_cpu_drape() {
    let spacing = 1.2;
    let gs = garments(spacing);
    let sdf = Arc::new(load_sdf());
    let frames = 360; // zip 2 s + settle 2.5 s + 1.5 s live at 60 Hz
    let Some((g, gms)) = run(&gs, &sdf, spacing, true, frames) else { return };
    let (c, cms) = run(&gs, &sdf, spacing, false, frames).unwrap();
    println!("speed-up {:.1}x", cms / gms);
    assert_eq!(g.phase, "live");
    assert!(g.avg_strain < 0.03 && (g.avg_strain - c.avg_strain).abs() < 0.006, "avg strain gpu {} cpu {}", g.avg_strain, c.avg_strain);
    assert!(g.max_seam_gap_cm < 2.0, "gpu seam gap {}", g.max_seam_gap_cm);
    assert!(g.penetration_frac < 0.005, "gpu penetration {}", g.penetration);
    assert!(g.speed_max < 2.0, "gpu speed {}", g.speed_max);
}

/// Throughput at a fine mesh (where the GPU matters): a few frames each, no assertions on the drape.
#[test]
fn gpu_speed_fine_mesh() {
    let spacing = 0.6;
    let gs = garments(spacing);
    let sdf = Arc::new(load_sdf());
    let Some((_, gms)) = run(&gs, &sdf, spacing, true, 60) else { return };
    let (_, cms) = run(&gs, &sdf, spacing, false, 60).unwrap();
    println!("0.6 cm speed-up {:.1}x", cms / gms);
}
