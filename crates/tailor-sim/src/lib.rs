//! tailor-sim: CPU XPBD cloth solver (M4). Port of Unity `ClothSolver` / `ClothJobs` and the part of `ClothSimulation`
//! that drives a static drape: phases (sewing / zipping -> settle -> live) with their gravity / friction ramps, the seam
//! closing schedule, start ease-in, slow motion, strain statistics.
//!
//! The solver is deterministic: strips / blocks are solved in a fixed order, parallel jobs write disjoint data, and the
//! only atomics are `min` operations (order independent).

pub mod arrays;
pub mod solver;

use arrays::{SolverArrays, SolverInput};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Instant;
use tailor_body::SdfGrid;
use tailor_garment::GarmentData;
use tailor_geom::glam::{Vec2, Vec3};

pub use solver::StepParams;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    Idle,
    Zipping,
    Settling,
    Live,
}

impl Phase {
    pub fn name(&self) -> &'static str {
        match self {
            Phase::Idle => "idle",
            Phase::Zipping => "zipping",
            Phase::Settling => "settling",
            Phase::Live => "live",
        }
    }
}

/// Simulation parameters (defaults = the Unity studio: `ClothSimulation` fields + `PatternStudio` settings).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SimParams {
    pub frame_dt: f32,
    /// substeps per frame; 0 = `ceil(30 * max(1, 1.2 / spacing_cm))`
    pub substeps: usize,
    /// mesh spacing (cm), only used for the automatic substep count
    pub spacing_cm: f32,
    pub iterations: usize,
    /// simulated time per frame = frame_dt / slow_motion
    pub slow_motion: f32,
    pub gravity_scale: f32,
    /// multiplies the body friction of every phase (1 = the studio ramp)
    pub friction_scale: f32,
    pub zip_gravity: f32,
    pub zip_friction: f32,
    pub zip_duration: f32,
    pub settle_duration: f32,
    pub seam_compliance: f32,
    /// bending across seams relative to the fabric (0 = free hinges)
    pub seam_bend_stiffness: f32,
    pub collision_margin: f32,
    pub compression_stiffness: f32,
    pub self_collision: bool,
    pub cloth_thickness: f32,
    pub cloth_friction: f32,
    pub contact_margin: f32,
    pub contact_queries: usize,
    pub bound_ratio: f32,
    pub start_ease: f32,
    pub start_max_speed: f32,
    /// live multiplier of the bending stiffness of all garments (1 = as built; the studio's 0.1 is in the fabric)
    pub bend_scale: f32,
    /// per triangle weft / warp / shear (the Unity default); false = edge springs
    pub membrane: bool,
    pub wind: [f32; 3],
    pub floor_y: f32,
    /// keep the solver normals at (0, 0, -1) (reproduces a reference run that did not update them)
    pub fixed_normals: bool,
}

impl Default for SimParams {
    fn default() -> Self {
        SimParams {
            frame_dt: 1.0 / 60.0,
            substeps: 0,
            spacing_cm: 1.2,
            iterations: 1,
            slow_motion: 1.0,
            gravity_scale: 1.0,
            friction_scale: 1.0,
            zip_gravity: 0.02,
            zip_friction: 0.05,
            zip_duration: 2.0,
            settle_duration: 2.5,
            seam_compliance: 1e-7,
            seam_bend_stiffness: 1.0,
            collision_margin: 0.0015,
            compression_stiffness: 0.05,
            self_collision: true,
            cloth_thickness: 0.004,
            cloth_friction: 0.3,
            contact_margin: 0.01,
            contact_queries: 3,
            bound_ratio: 0.45,
            start_ease: 0.6,
            start_max_speed: 0.1,
            bend_scale: 1.0,
            membrane: true,
            wind: [0.0; 3],
            floor_y: 0.0,
            fixed_normals: false,
        }
    }
}

impl SimParams {
    /// PatternStudio.ApplySubsteps: finer meshes need proportionally more substeps (Gauss-Seidel convergence per substep).
    pub fn auto_substeps(spacing_cm: f32) -> usize {
        (30.0 * (1.2 / spacing_cm.max(0.1)).max(1.0)).ceil() as usize
    }
    pub fn effective_substeps(&self) -> usize {
        if self.substeps > 0 {
            self.substeps
        } else {
            Self::auto_substeps(self.spacing_cm)
        }
    }
    pub fn rest_exclusion(&self) -> f32 {
        (self.cloth_thickness + self.contact_margin) * 1.25
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SimStats {
    pub frame: u64,
    pub phase: String,
    pub particles: usize,
    pub triangles: usize,
    /// mean over vertices of the largest incident edge strain (>= 0), as Unity `Stats()`
    pub avg_strain: f32,
    pub p95_strain: f32,
    pub max_strain: f32,
    pub max_seam_gap_cm: f32,
    /// particles inside the body surface (SDF < 0)
    pub penetration: usize,
    pub penetration_frac: f32,
    pub ms_frame: f32,
    pub ms_avg: f32,
    pub speed_max: f32,
    pub speed_mean: f32,
    /// particles faster than 1 m/s
    pub fast: usize,
    pub contacts: usize,
    pub substeps: usize,
    pub blocks: usize,
}

#[derive(Debug, Clone)]
pub struct GarmentRange {
    pub name: String,
    pub vertex_offset: usize,
    pub vertex_count: usize,
    pub tri_offset: usize,
    pub tri_count: usize,
}

pub struct Simulation {
    pub arr: SolverArrays,
    pub params: SimParams,
    sdf: Arc<SdfGrid>,
    /// animated body: the field `sdf` blends into `sdf_next` over the next frame, blend `body_t` (start, end)
    sdf_next: Option<Arc<SdfGrid>>,
    body_t: (f32, f32),
    pub phase: Phase,
    phase_time: f32,
    since_build: f32,
    pub frame: u64,
    seam_rest0: Vec<f32>,
    /// inverse masses as built (`set_anchors` pins some to 0)
    w0: Vec<f32>,
    bend_compliance0: Vec<f32>,
    crease: Vec<bool>,
    pub garments: Vec<GarmentRange>,
    initial: Vec<Vec3>,
    last_ms: f32,
    sum_ms: f64,
    applied_bend_scale: f32,
}

impl Simulation {
    pub fn new(garments: &[GarmentData], sdf: Arc<SdfGrid>, params: SimParams) -> Result<Simulation, String> {
        Self::with_positions(garments, None, sdf, params)
    }

    /// `positions` (all garments concatenated) replace the arranged start positions (tests).
    pub fn with_positions(garments: &[GarmentData], positions: Option<&[Vec3]>, sdf: Arc<SdfGrid>, params: SimParams) -> Result<Simulation, String> {
        let n: usize = garments.iter().map(|g| g.vertex_count()).sum();
        if n == 0 {
            return Err("no garments".into());
        }
        if let Some(p) = positions {
            if p.len() != n {
                return Err(format!("positions: {} given, {} particles", p.len(), n));
            }
        }
        let mut inp = SolverInput { vertices_per_block: 192, seam_exclusion: params.rest_exclusion(), ..Default::default() };
        let membrane = params.membrane;
        let mut ranges = Vec::new();
        let mut crease = Vec::with_capacity(n);
        let (mut vo, mut to, mut po) = (0usize, 0usize, 0i32);
        for g in garments {
            let fab = &g.fabric;
            let drag = 0.6 * fab.air_drag / fab.density_kg_m2().max(0.02);
            let mut max_piece = 0i32;
            for i in 0..g.vertex_count() {
                inp.x.push(positions.map(|p| p[vo + i]).unwrap_or(g.pos[i]));
                inp.w.push(1.0 / g.mass[i]);
                inp.piece.push(po + g.piece[i] as i32);
                inp.pat.push(Vec2::new(g.pat[i].x, g.pat[i].y) * 0.01);
                max_piece = max_piece.max(g.piece[i] as i32);
                inp.friction.push(fab.friction);
                inp.thickness.push(fab.thickness);
                inp.damping.push(fab.damping);
                inp.drag.push(drag);
                inp.plane.push(g.plane.as_ref().and_then(|p| p.get(i).copied()).unwrap_or(0));
                crease.push(g.crease.get(i).copied().unwrap_or(false));
            }
            let off = vo as u32;
            inp.tris.extend(g.tris.iter().map(|&t| t + off));
            let has_mem = membrane && !g.membrane.is_empty();
            for i in 0..g.stretch.len() {
                inp.stretch.push([g.stretch[i][0] + off, g.stretch[i][1] + off]);
                inp.stretch_rest.push(g.stretch_rest[i]);
                inp.stretch_compliance.push(g.stretch_compliance[i]);
                inp.stretch_display_only.push(has_mem);
            }
            if membrane {
                for i in 0..g.membrane.len() {
                    inp.membrane.push([g.membrane[i][0] + off, g.membrane[i][1] + off, g.membrane[i][2] + off]);
                    inp.mem_inv_dm.push(g.mem_inv_dm[i]);
                    inp.mem_compliance.push(g.mem_compliance[i]);
                }
            }
            for i in 0..g.bend.len() {
                let b = g.bend[i];
                inp.bend.push([b[0] + off, b[1] + off, b[2] + off, b[3] + off]);
                inp.bend_k.push(g.bend_k.get(i).copied().unwrap_or([0.0; 4]));
                inp.bend_compliance.push(g.bend_compliance[i]);
            }
            for s in &g.seams {
                inp.seams.push([s[0] + off, s[1] + off]);
            }
            ranges.push(GarmentRange { name: g.name.clone(), vertex_offset: vo, vertex_count: g.vertex_count(), tri_offset: to, tri_count: g.tris.len() / 3 });
            vo += g.vertex_count();
            to += g.tris.len() / 3;
            po += max_piece + 1;
        }
        for s in &inp.seams {
            inp.seam_rest.push(inp.x[s[0] as usize].distance(inp.x[s[1] as usize]));
        }
        let arr = SolverArrays::build(&inp);
        let mut sim = Simulation {
            w0: arr.w.clone(),
            seam_rest0: inp.seam_rest.clone(),
            bend_compliance0: arr.bend_compliance.clone(),
            initial: inp.x.clone(),
            arr,
            params,
            sdf,
            sdf_next: None,
            body_t: (0.0, 0.0),
            phase: Phase::Zipping,
            phase_time: 0.0,
            since_build: 0.0,
            frame: 0,
            crease,
            garments: ranges,
            last_ms: 0.0,
            sum_ms: 0.0,
            applied_bend_scale: 1.0,
        };
        sim.apply_bend_scale();
        sim.refresh_normals();
        Ok(sim)
    }

    fn apply_bend_scale(&mut self) {
        let s = self.params.bend_scale.max(1e-3);
        for (c, c0) in self.arr.bend_compliance.iter_mut().zip(&self.bend_compliance0) {
            *c = *c0 / s;
        }
        self.applied_bend_scale = self.params.bend_scale;
    }

    fn refresh_normals(&mut self) {
        if !self.params.fixed_normals {
            solver::update_normals(&mut self.arr, &self.crease);
        }
    }

    /// Replace the parameters (live). Bending scale is applied to the constraints immediately.
    pub fn set_params(&mut self, p: SimParams) {
        let rescale = (p.bend_scale - self.applied_bend_scale).abs() > 1e-9;
        self.params = p;
        if rescale {
            self.apply_bend_scale();
        }
    }

    /// Back to the start positions: zip phase, no velocity.
    pub fn reset(&mut self) {
        self.arr.x.copy_from_slice(&self.initial);
        self.arr.x_prev.copy_from_slice(&self.initial);
        self.arr.xq.copy_from_slice(&self.initial);
        self.arr.v.iter_mut().for_each(|v| *v = Vec3::ZERO);
        self.arr.bound.iter_mut().for_each(|b| *b = 0.0);
        self.arr.seam_rest.copy_from_slice(&self.seam_rest0);
        self.phase = Phase::Zipping;
        self.phase_time = 0.0;
        self.since_build = 0.0;
        self.frame = 0;
        self.last_ms = 0.0;
        self.sum_ms = 0.0;
        self.refresh_normals();
    }

    /// Put the cloth at `x` at rest (no velocity), keeping the phase (e.g. back to the drape after a recording).
    pub fn set_positions(&mut self, x: &[Vec3]) -> Result<(), String> {
        if x.len() != self.arr.n {
            return Err(format!("{} positions for {} particles", x.len(), self.arr.n));
        }
        self.arr.x.copy_from_slice(x);
        self.arr.x_prev.copy_from_slice(x);
        self.arr.xq.copy_from_slice(x);
        self.arr.v.iter_mut().for_each(|v| *v = Vec3::ZERO);
        self.refresh_normals();
        Ok(())
    }

    pub fn positions(&self) -> &[Vec3] {
        &self.arr.x
    }
    pub fn velocities(&self) -> &[Vec3] {
        &self.arr.v
    }
    pub fn phase(&self) -> Phase {
        self.phase
    }
    pub fn n_particles(&self) -> usize {
        self.arr.n
    }
    pub fn sdf(&self) -> &Arc<SdfGrid> {
        &self.sdf
    }
    /// Animated body for the next frame(s): collide against `a` blended into `b` as the frame goes from blend `t0` to `t1`
    /// (fractions of the a -> b key interval). `b = None`: static body `a`.
    pub fn set_body(&mut self, a: Arc<SdfGrid>, b: Option<Arc<SdfGrid>>, t0: f32, t1: f32) {
        self.sdf = a;
        self.sdf_next = b;
        self.body_t = (t0, t1);
    }

    /// Velocity of the body surface under each particle (m/s), for friction relative to a moving body. Empty = static.
    pub fn set_body_velocity(&mut self, v: &[Vec3]) -> Result<(), String> {
        if !v.is_empty() && v.len() != self.arr.n {
            return Err(format!("{} body velocities for {} particles", v.len(), self.arr.n));
        }
        self.arr.body_vel.clear();
        self.arr.body_vel.extend_from_slice(v);
        Ok(())
    }

    /// Game cloth: skinned anchors for the next frame(s), moving from `a` to `b` with the body blend (`set_body` t0..t1),
    /// and per particle max distance from them (<= 0: pinned, follows the anchor exactly). Empty `a` = off (masses back).
    pub fn set_anchors(&mut self, a: &[Vec3], b: &[Vec3], max_dist: &[f32]) -> Result<(), String> {
        let n = self.arr.n;
        if a.is_empty() {
            self.arr.anchor_a.clear();
            self.arr.anchor_b.clear();
            self.arr.max_dist.clear();
            self.arr.w.copy_from_slice(&self.w0);
            return Ok(());
        }
        if a.len() != n || b.len() != n || max_dist.len() != n {
            return Err(format!("anchors: {} / {} / {} values for {} particles", a.len(), b.len(), max_dist.len(), n));
        }
        self.arr.anchor_a = a.to_vec();
        self.arr.anchor_b = b.to_vec();
        self.arr.max_dist = max_dist.to_vec();
        for i in 0..n {
            self.arr.w[i] = if max_dist[i] <= 0.0 { 0.0 } else { self.w0[i] };
        }
        Ok(())
    }

    /// Skip the sewing schedule (zip / settle): the cloth is already assembled (game cloth on a skinned mesh).
    pub fn go_live(&mut self) {
        self.phase = Phase::Live;
        self.phase_time = 0.0;
        self.since_build = self.params.start_ease.max(0.0) + 1.0;
    }

    pub fn seam_pairs(&self) -> &[[u32; 2]] {
        &self.arr.seam_idx
    }

    /// One frame of the studio schedule (`ClothSimulation.Update`).
    pub fn step_frame(&mut self) {
        let t0 = Instant::now();
        let prm = &self.params;
        let dt = prm.frame_dt / prm.slow_motion.max(1.0);
        self.phase_time += dt;
        self.since_build += dt;
        // ease-in: speed cap growing from start_max_speed to ~3 m/s (geometric), then off
        let ease = if prm.start_ease > 0.0 { (self.since_build / prm.start_ease).clamp(0.0, 1.0) } else { 1.0 };
        let sm = ease * ease * (3.0 - 2.0 * ease);
        let sms = prm.start_max_speed.max(0.01);
        let max_speed = if ease >= 1.0 { 0.0 } else { sms * (3.0 / sms).powf(sm) };
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t.clamp(0.0, 1.0);
        let (mut zip_t, mut g, mut extra_damp, mut fric) = (1.0f32, prm.gravity_scale, 0.0f32, 1.0f32);
        match self.phase {
            Phase::Zipping => {
                zip_t = (self.phase_time / prm.zip_duration).clamp(0.0, 1.0);
                g = prm.zip_gravity * prm.gravity_scale;
                extra_damp = 3.0;
                fric = prm.zip_friction;
                if self.phase_time >= prm.zip_duration {
                    self.phase = Phase::Settling;
                    self.phase_time = 0.0;
                }
            }
            Phase::Settling => {
                g = lerp(prm.zip_gravity, 1.0, self.phase_time / 0.8) * prm.gravity_scale;
                extra_damp = lerp(3.0, 0.3, self.phase_time / prm.settle_duration);
                fric = lerp(prm.zip_friction, 1.0, self.phase_time / prm.settle_duration);
                if self.phase_time >= prm.settle_duration {
                    self.phase = Phase::Live;
                    self.phase_time = 0.0;
                }
            }
            _ => {}
        }
        let shrink = 1.0 - {
            let t = zip_t;
            t * t * (3.0 - 2.0 * t)
        };
        for (r, r0) in self.arr.seam_rest.iter_mut().zip(&self.seam_rest0) {
            *r = r0 * shrink;
        }
        let p = StepParams {
            dt,
            substeps: prm.effective_substeps(),
            iterations: prm.iterations,
            gravity: Vec3::new(0.0, -9.81 * g, 0.0),
            wind: Vec3::from(prm.wind),
            extra_damping: extra_damp,
            friction_scale: fric * prm.friction_scale,
            collision_margin: prm.collision_margin,
            seam_compliance: prm.seam_compliance,
            compression_scale: prm.compression_stiffness,
            self_collision: prm.self_collision,
            cloth_thickness: prm.cloth_thickness,
            cloth_friction: prm.cloth_friction,
            contact_margin: prm.contact_margin,
            contact_queries: prm.contact_queries,
            bound_ratio: prm.bound_ratio,
            rest_exclusion: prm.rest_exclusion(),
            // hinges across seams only make sense once the two edges meet: fade them in at the end of the zip
            seam_bend_scale: prm.seam_bend_stiffness * if self.phase == Phase::Zipping { ((zip_t - 0.8) / 0.2).clamp(0.0, 1.0) } else { 1.0 },
            max_speed,
            floor_y: prm.floor_y,
            fixed_normals: prm.fixed_normals,
        };
        let body = match &self.sdf_next {
            Some(b) => solver::BodyField { a: &self.sdf, b, t0: self.body_t.0, t1: self.body_t.1 },
            None => solver::BodyField::fixed(&self.sdf),
        };
        solver::run_frame(&mut self.arr, &p, &body);
        self.refresh_normals();
        self.frame += 1;
        self.last_ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.sum_ms += self.last_ms as f64;
    }

    pub fn step(&mut self, frames: usize) {
        for _ in 0..frames {
            self.step_frame();
        }
    }

    /// Per vertex: the largest strain of its incident edges (>= 0), `length / rest - 1`.
    pub fn vertex_strain(&self) -> Vec<f32> {
        let a = &self.arr;
        let mut s = vec![0f32; a.n];
        for (c, e) in a.stretch_idx.iter().enumerate() {
            let st = a.x[e[0] as usize].distance(a.x[e[1] as usize]) / a.stretch_rest[c] - 1.0;
            for &i in e {
                if st > s[i as usize] {
                    s[i as usize] = st;
                }
            }
        }
        s
    }

    pub fn max_seam_gap(&self) -> f32 {
        self.arr.seam_idx.iter().map(|s| self.arr.x[s[0] as usize].distance(self.arr.x[s[1] as usize])).fold(0.0, f32::max)
    }

    pub fn stats(&self) -> SimStats {
        let a = &self.arr;
        let strain = self.vertex_strain();
        let n = a.n.max(1);
        let mut sorted = strain.clone();
        sorted.sort_by(|p, q| p.partial_cmp(q).unwrap());
        let p95 = sorted[((n as f32 * 0.95) as usize).min(n - 1)];
        let sdf = self.sdf_next.as_ref().unwrap_or(&self.sdf);
        let pen = a.x.par_iter().filter(|&&p| sdf.sample(p) < 0.0).count();
        let speeds: Vec<f32> = a.v.iter().map(|v| v.length()).collect();
        SimStats {
            frame: self.frame,
            phase: self.phase.name().into(),
            particles: a.n,
            triangles: a.tris.len() / 3,
            avg_strain: strain.iter().sum::<f32>() / n as f32,
            p95_strain: p95,
            max_strain: sorted[n - 1],
            max_seam_gap_cm: self.max_seam_gap() * 100.0,
            penetration: pen,
            penetration_frac: pen as f32 / n as f32,
            ms_frame: self.last_ms,
            ms_avg: if self.frame > 0 { (self.sum_ms / self.frame as f64) as f32 } else { 0.0 },
            speed_max: speeds.iter().cloned().fold(0.0, f32::max),
            speed_mean: speeds.iter().sum::<f32>() / n as f32,
            fast: speeds.iter().filter(|&&s| s > 1.0).count(),
            contacts: a.contact_count.iter().map(|&c| c as usize).sum(),
            substeps: self.params.effective_substeps(),
            blocks: a.block_count(),
        }
    }
}
