//! Comparison with the Unity CPU solver (tests/fixtures/sim, dumped with a one-off `execute_code` in edit mode):
//! dress form (legs on), default shirt (poplin) + A-line skirt (twill), 1.2 cm Grid, studio ClothSimulation defaults
//! (30 substeps x 1 iteration, 60 Hz, zip 2 s / settle 2.5 s, start ease), solver normals fixed at (0,0,-1).
//!
//! Unity is left-handed: every position / SDF sample is mirrored in z (`z -> -z`) like `ShapeFrame` does.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use tailor_body::SdfGrid;
use tailor_garment::*;
use tailor_geom::glam::{UVec3, Vec3};
use tailor_pattern::BodyFrame;
use tailor_sim::{SimParams, Simulation};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/sim")
}

fn rd_i32(b: &[u8], o: &mut usize) -> i32 {
    let v = i32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
    *o += 4;
    v
}
fn rd_f32(b: &[u8], o: &mut usize) -> f32 {
    let v = f32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
    *o += 4;
    v
}

/// Unity's dress-form SDF grid mirrored in z (grid x-fastest, like `SdfGrid`).
fn load_sdf() -> SdfGrid {
    let b = std::fs::read(dir().join("sdf_dressform.bin")).expect("sdf_dressform.bin");
    let mut o = 0;
    let (nx, ny, nz) = (rd_i32(&b, &mut o) as usize, rd_i32(&b, &mut o) as usize, rd_i32(&b, &mut o) as usize);
    let origin = Vec3::new(rd_f32(&b, &mut o), rd_f32(&b, &mut o), rd_f32(&b, &mut o));
    let cell = rd_f32(&b, &mut o);
    let mut d = vec![0f32; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                // read in Unity order (x fastest), store at the mirrored z slice
                d[x + nx * (y + ny * (nz - 1 - z))] = rd_f32(&b, &mut o);
            }
        }
    }
    let oz = -(origin.z + (nz - 1) as f32 * cell);
    SdfGrid { origin: Vec3::new(origin.x, origin.y, oz), cell, dims: UVec3::new(nx as u32, ny as u32, nz as u32), d }
}

struct Frame {
    frame: i32,
    x: Vec<Vec3>,
    v: Vec<Vec3>,
}

fn load_traj(name: &str, n: usize) -> Vec<Frame> {
    let b = std::fs::read(dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut o = 0;
    let mut out = Vec::new();
    while o < b.len() {
        let frame = rd_i32(&b, &mut o);
        let rd3 = |o: &mut usize| -> Vec<Vec3> { (0..n).map(|_| Vec3::new(rd_f32(&b, o), rd_f32(&b, o), -rd_f32(&b, o))).collect() };
        let x = rd3(&mut o);
        let v = rd3(&mut o);
        out.push(Frame { frame, x, v });
    }
    out
}

fn garments() -> Vec<GarmentData> {
    let mut gs: Vec<GarmentData> = ["shirt", "skirt"]
        .iter()
        .map(|id| {
            let p = tailor_pattern::generate(id, &BTreeMap::new(), &BodyFrame::default()).unwrap();
            build_garment(&p, 1.2, MeshStyle::Grid).unwrap()
        })
        .collect();
    arrange(&mut gs, &BodyShape::dress_form(Figure::Female), true).unwrap();
    gs
}

fn dev(a: &[Vec3], b: &[Vec3]) -> (f32, f32, usize) {
    let mut mx = 0f32;
    let mut sum = 0f64;
    let mut at = 0;
    for (i, (p, q)) in a.iter().zip(b).enumerate() {
        let d = (*p - *q).length();
        sum += d as f64;
        if d > mx {
            mx = d;
            at = i;
        }
    }
    (mx, (sum / a.len() as f64) as f32, at)
}

/// Two identical runs (rayon, any thread interleaving) give bit-identical particles.
#[test]
fn deterministic() {
    let gs = garments();
    let sdf = Arc::new(load_sdf());
    let run = || {
        let mut s = Simulation::new(&gs, sdf.clone(), SimParams::unity_reference()).unwrap();
        s.step(25);
        s.positions().to_vec()
    };
    let (a, b) = (run(), run());
    assert!(a == b, "runs differ");
}

/// How much do 1-ulp perturbations of the start positions (what a different float evaluation order amounts to) move
/// the Rust solver itself? Gives the noise floor of the Unity comparison.
#[test]
fn float_noise_floor() {
    let gs = garments();
    let n: usize = gs.iter().map(|g| g.vertex_count()).sum();
    let start = load_traj("traj.bin", n).remove(0).x;
    let mk = |jit: f32| {
        let mut s = 12345u32;
        let pos: Vec<Vec3> = start
            .iter()
            .map(|p| {
                let mut r = || {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((s >> 8) as f32 / 8388608.0 - 1.0) * jit
                };
                *p + Vec3::new(r(), r(), r())
            })
            .collect();
        let mut sim = Simulation::with_positions(&gs, Some(&pos), Arc::new(load_sdf()), SimParams { fixed_normals: true, ..SimParams::unity_reference() }).unwrap();
        sim.arr.normals.iter_mut().for_each(|v| *v = Vec3::Z);
        sim
    };
    let (mut a, mut b) = (mk(0.0), mk(1e-7));
    for f in 1..=30 {
        a.step_frame();
        b.step_frame();
        if [1, 2, 5, 10, 30].contains(&f) {
            let (mx, mean, _) = dev(a.positions(), b.positions());
            println!("noise floor (1e-7 start jitter) frame {f}: max {mx:.2e} mean {mean:.2e}");
        }
    }
}

/// Settled statistics under 1e-7 start jitter: the hot spot at the skirt front / band junction is a chaotic outcome.
#[test]
fn settled_variability() {
    let gs = garments();
    let n: usize = gs.iter().map(|g| g.vertex_count()).sum();
    let start = load_traj("traj.bin", n).remove(0).x;
    let sdf = Arc::new(load_sdf());
    for (k, jit) in [0.0f32, 1e-7, 3e-7, 1e-6].iter().enumerate() {
        let mut s = 777u32 + k as u32;
        let pos: Vec<Vec3> = start
            .iter()
            .map(|p| {
                let mut r = || {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((s >> 8) as f32 / 8388608.0 - 1.0) * jit
                };
                *p + Vec3::new(r(), r(), r())
            })
            .collect();
        let mut sim = Simulation::with_positions(&gs, Some(&pos), sdf.clone(), SimParams { fixed_normals: true, ..SimParams::unity_reference() }).unwrap();
        sim.arr.normals.iter_mut().for_each(|v| *v = Vec3::Z);
        sim.step(300);
        let st = sim.stats();
        println!("jitter {jit:e}: avg {:.4} p95 {:.4} max {:.3} seam gap {:.3} cm", st.avg_strain, st.p95_strain, st.max_strain, st.max_seam_gap_cm);
    }
}

#[test]
fn trajectory_matches_unity() {
    let gs = garments();
    let n: usize = gs.iter().map(|g| g.vertex_count()).sum();
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir().join("traj_meta.json")).unwrap()).unwrap();
    assert_eq!(meta["n"].as_u64().unwrap() as usize, n, "particle count");
    let frames = load_traj("traj.bin", n);
    assert_eq!(frames[0].frame, 0);
    // arranged positions (Rust arranger) vs Unity's start positions
    let rust_start: Vec<Vec3> = gs.iter().flat_map(|g| g.pos.iter().copied()).collect();
    let (mx, mean, _) = dev(&rust_start, &frames[0].x);
    println!("start positions: arranger vs Unity max {mx:.2e} mean {mean:.2e}");
    assert!(mx < 2e-4);

    let params = SimParams { fixed_normals: true, ..SimParams::unity_reference() };
    assert_eq!(params.effective_substeps(), 30);
    let mut sim = Simulation::with_positions(&gs, Some(&frames[0].x), Arc::new(load_sdf()), params).unwrap();
    sim.arr.normals.iter_mut().for_each(|v| *v = Vec3::Z);
    println!(
        "blocks {} (Unity 108) interior {} (58) even {} (28) odd {} (22) leftover bend {} (664) tri_radius {} (0.01290053) welded {}",
        sim.arr.block_count(),
        sim.arr.n_interior,
        sim.arr.n_even,
        sim.arr.n_odd,
        sim.arr.leftover[3] - sim.arr.leftover[2],
        sim.arr.tri_radius,
        sim.arr.n_welded
    );
    assert_eq!((sim.arr.block_count(), sim.arr.n_interior, sim.arr.n_even, sim.arr.n_odd), (108, 58, 28, 22));
    assert_eq!(sim.arr.leftover[3] - sim.arr.leftover[2], 664);
    assert!((sim.arr.tri_radius - 0.01290053).abs() < 1e-6);

    let stats = meta["stats"].as_array().unwrap();
    println!("frame |  max dev x | mean dev x | max dev v | avg strain rust/unity | max strain | seam gap cm");
    let mut worst = Vec::new();
    let mut f = 0;
    for fr in frames.iter().skip(1) {
        while f < fr.frame {
            sim.step_frame();
            f += 1;
        }
        let (mx, mean, at) = dev(sim.positions(), &fr.x);
        let (mv, _, _) = dev(sim.velocities(), &fr.v);
        let st = sim.stats();
        let u = &stats[fr.frame as usize];
        println!(
            "{:5} | {:10.3e} | {:10.3e} | {:9.3e} | {:.5}/{:.5} | {:.3}/{:.3} | {:.3}/{:.3} (worst vertex {at})",
            fr.frame,
            mx,
            mean,
            mv,
            st.avg_strain,
            u["avgStrain"].as_f64().unwrap(),
            st.max_strain,
            u["maxStrain"].as_f64().unwrap(),
            st.max_seam_gap_cm,
            u["seamGapCm"].as_f64().unwrap()
        );
        if fr.frame <= 2 {
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| (sim.positions()[b] - fr.x[b]).length().partial_cmp(&(sim.positions()[a] - fr.x[a]).length()).unwrap());
            for &i in idx.iter().take(8) {
                let d = sim.positions()[i] - fr.x[i];
                println!(
                    "    v{i}: dev {:.2e} ({:+.1e},{:+.1e},{:+.1e}) piece {} welded {} contacts {} y {:.3} pos {:?}",
                    d.length(), d.x, d.y, d.z, sim.arr.piece[i], sim.arr.weld[i] as usize != i, sim.arr.contact_count[i], fr.x[i].y, fr.x[i]
                );
            }
        }
        worst.push((fr.frame, mx, mean));
    }
    // for the web page (/api/m4check)
    let rows: Vec<String> = worst.iter().map(|(f, mx, mean)| format!("{{\"frame\":{f},\"max_dev\":{mx:e},\"mean_dev\":{mean:e}}}")).collect();
    let _ = std::fs::write(
        dir().join("unity_check.json"),
        format!("{{\"particles\":{n},\"frames\":[{}]}}", rows.join(",")),
    );
    // frames 1-10 stay at the float noise floor (see `float_noise_floor`: 1e-7 start jitter gives the same numbers);
    // later the contacts / stiff hot spots amplify it chaotically (that is fine, the statistics still agree)
    for (frame, mx, mean) in worst {
        match frame {
            1 | 2 | 3 => assert!(mx < 5e-4 && mean < 5e-6, "frame {frame}: deviation max {mx} mean {mean}"),
            5 | 10 => assert!(mx < 1e-3 && mean < 3e-5, "frame {frame}: deviation max {mx} mean {mean}"),
            _ => {}
        }
    }
}

/// Settled drape statistics of the Unity reference run (traj2_meta.json) vs the Rust solver over 360 frames.
#[test]
fn drape_statistics_match_unity() {
    let gs = garments();
    let n: usize = gs.iter().map(|g| g.vertex_count()).sum();
    let start = load_traj("traj.bin", n).remove(0).x;
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir().join("traj2_meta.json")).unwrap()).unwrap();
    let unity = meta["stats"].as_array().unwrap();
    let mut sim = Simulation::with_positions(&gs, Some(&start), Arc::new(load_sdf()), SimParams { fixed_normals: true, ..SimParams::unity_reference() }).unwrap();
    sim.arr.normals.iter_mut().for_each(|v| *v = Vec3::Z);
    println!("frame | phase | avg strain rust/unity | p95 | max strain | seam gap cm | inside | ms");
    let mut last = None;
    for u in unity.iter().filter(|u| !u.is_null()) {
        let f = u["frame"].as_u64().unwrap();
        if f % 30 != 0 {
            continue;
        }
        while sim.frame < f {
            sim.step_frame();
        }
        let s = sim.stats();
        println!(
            "{:5} | {:8} | {:.4}/{:.4} | {:.4} | {:.3}/{:.3} | {:.3}/{:.3} | {}/{} | {:.1}",
            f, s.phase, s.avg_strain, u["avgStrain"].as_f64().unwrap(), s.p95_strain, s.max_strain, u["maxStrain"].as_f64().unwrap(),
            s.max_seam_gap_cm, u["seamGapCm"].as_f64().unwrap(), s.penetration, u["inside"], s.ms_frame
        );
        last = Some((s, u.clone()));
    }
    let strain = sim.vertex_strain();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| strain[b].partial_cmp(&strain[a]).unwrap());
    let locate = |i: usize| -> String {
        for (g, r) in gs.iter().zip(&sim.garments) {
            if i >= r.vertex_offset && i < r.vertex_offset + r.vertex_count {
                let l = i - r.vertex_offset;
                return format!("{}/{} pat({:.1},{:.1})", g.name, g.piece_names[g.piece[l] as usize], g.pat[l].x, g.pat[l].y);
            }
        }
        String::new()
    };
    for &i in idx.iter().take(6) {
        println!("  strain {:.3} at v{i} {}", strain[i], locate(i));
    }
    let mut gaps: Vec<(f32, usize)> = sim.seam_pairs().iter().enumerate().map(|(k, s)| (sim.positions()[s[0] as usize].distance(sim.positions()[s[1] as usize]), k)).collect();
    gaps.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for &(g, k) in gaps.iter().take(6) {
        let i = sim.seam_pairs()[k][0] as usize;
        println!("  seam gap {:.2} cm pair {k} {}", g * 100.0, locate(i));
    }
    let (s, u) = last.unwrap();
    let ua = u["avgStrain"].as_f64().unwrap() as f32;
    assert!(s.avg_strain < 0.03 && (s.avg_strain - ua).abs() < 0.006, "settled avg strain {} vs Unity {}", s.avg_strain, ua);
    // the front skirt / band junction at the hip is bistable (see `settled_variability`: gap 0.3 cm or 1.3 cm depending on
    // 1e-7 start noise; Unity's own run ends at 0.31 cm), so only a gross failure is asserted here
    assert!(s.max_seam_gap_cm < 2.0, "seam gap {}", s.max_seam_gap_cm);
    assert!(s.penetration_frac < 0.005, "penetration {}", s.penetration);
}
