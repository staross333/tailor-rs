//! tailor-sim: CPU XPBD cloth solver (M4). Port of Unity `ClothSolver` / `ClothJobs` and the part of `ClothSimulation`
//! that drives a static drape: phases (sewing / zipping -> settle -> live) with their gravity / friction ramps, the seam
//! closing schedule, start ease-in, slow motion, strain statistics.
//!
//! The solver is deterministic: strips / blocks are solved in a fixed order, parallel jobs write disjoint data, and the
//! only atomics are `min` operations (order independent).

pub mod arrays;
pub mod gpu;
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
    /// run the solver on the GPU (wgpu); falls back to the CPU if no usable adapter. The CPU path is deterministic.
    pub gpu: bool,
    /// seam repair (animated body, live phase): a seam pair split by a limb (the line between the two particles goes
    /// through the body, or they are pinched on opposite sides of it) gets its region out of body collision and the
    /// seam pulls it back together at `seam_repair_speed`; released once closed and not deep in the body
    pub seam_repair: bool,
    /// m/s: how fast a trapped seam closes (capped seam correction)
    pub seam_repair_speed: f32,
    /// m: cloth around a trapped seam pair (geodesic, along the fabric) that ignores the body too
    pub seam_repair_radius: f32,
    /// collision layers (`Simulation::set_body_layers`): cloth on the arms (layer 3) and cloth of the other layers do not
    /// collide with each other. They are pushed by different body parts, so they would be pushed through each other
    /// where an arm presses its sleeve against the torso panel (a pinch) and the contacts would fight the body.
    pub layer_split: bool,
    /// tangle release (mesh integrity first): overstretched fabric leaves the cloth-cloth contacts (see
    /// `Simulation::update_tangle_release`), from `tangle_strain` until it relaxes under `tangle_relax`, with the cloth
    /// within `tangle_radius` (m, along the fabric)
    pub tangle_release: bool,
    pub tangle_strain: f32,
    pub tangle_relax: f32,
    pub tangle_radius: f32,
    /// strain limiting (Provot): no fabric edge longer than (1 + limit) x its rest length; 0 = off
    pub strain_limit: f32,
    /// the same for interfaced pieces (waistbands, collars, cuffs: piece names with band / collar / cuff), which hold
    /// the garment up and barely stretch
    pub band_strain_limit: f32,
    /// strain limiting passes per substep (Jacobi, averaged per particle: more passes = closer to the limit)
    pub strain_iters: usize,
    /// share of the body's root motion the air moves along with (air drag is relative to it), like Unity Cloth
    /// `worldVelocityScale` / Chaos inertia scale: without it walking forward lifts the back panel off the body (no wake)
    pub drag_root_follow: f32,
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
            gpu: false,
            seam_repair: true,
            seam_repair_speed: 1.0,
            seam_repair_radius: 0.03,
            layer_split: true,
            tangle_release: true,
            tangle_strain: 0.35,
            tangle_relax: 0.15,
            tangle_radius: 0.02,
            strain_limit: 0.15,
            band_strain_limit: 0.03,
            strain_iters: 2,
            drag_root_follow: 0.7,
        }
    }
}

impl SimParams {
    /// The Unity studio solver exactly (the reference tests): without the additions of tailor-rs (strain limiting,
    /// tangle release, seam repair).
    pub fn unity_reference() -> Self {
        SimParams { strain_limit: 0.0, band_strain_limit: 0.0, tangle_release: false, seam_repair: false, ..Default::default() }
    }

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
    /// "gpu" or "cpu"
    pub backend: String,
    /// GPU adapter, or why the GPU is not used ("" = not requested)
    pub gpu_info: String,
    /// seam pairs being repaired (split by a limb) / particles out of body collision for it
    pub seam_repair: usize,
    pub seam_repair_particles: usize,
    /// particles out of the cloth contacts (tangle release)
    pub tangle_released: usize,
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
    gpu: Option<gpu::GpuSolver>,
    gpu_error: Option<String>,
    /// the CPU state changed (reset, positions, anchors): push it before the next GPU frame
    gpu_dirty: bool,
    /// seam repair: per seam pair "split by a limb, being closed"; fabric adjacency (CSR start, (neighbour, rest));
    /// the per particle flags (`plane` BODY_OFF bit) changed -> upload
    repair: Vec<bool>,
    /// per seam gap when the animated body started (trigger / release are relative to it); empty = not animated
    repair_base: Vec<f32>,
    repair_adj: (Vec<u32>, Vec<(u32, f32)>),
    plane_dirty: bool,
    /// tangle release: per particle "overstretched, out of the cloth contacts" (with hysteresis)
    tangle: Vec<bool>,
    /// per particle: on an interfaced piece (band / collar / cuff), strain limit `band_strain_limit`
    stiff: Vec<bool>,
    /// (strain_limit, band_strain_limit) the strain limit arrays were built with
    applied_limits: (f32, f32),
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
        let mut stiff = Vec::with_capacity(n);
        let (mut vo, mut to, mut po) = (0usize, 0usize, 0i32);
        for g in garments {
            let stiff_piece: Vec<bool> = g
                .piece_names
                .iter()
                .map(|s| {
                    let s = s.to_lowercase();
                    s.contains("band") || s.contains("collar") || s.contains("cuff")
                })
                .collect();
            stiff.extend(g.piece.iter().map(|&p| stiff_piece.get(p as usize).copied().unwrap_or(false)));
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
            gpu: None,
            gpu_error: None,
            gpu_dirty: false,
            repair: vec![false; inp.seams.len()],
            repair_base: Vec::new(),
            repair_adj: (Vec::new(), Vec::new()),
            plane_dirty: false,
            tangle: Vec::new(),
            stiff,
            applied_limits: (-1.0, -1.0),
        };
        sim.apply_strain_limits();
        sim.apply_bend_scale();
        sim.refresh_normals();
        sim.ensure_gpu();
        Ok(sim)
    }

    /// Create the GPU solver if requested and not there yet (once: a failure is remembered, the CPU is used).
    fn ensure_gpu(&mut self) {
        if self.params.gpu && self.gpu.is_none() && self.gpu_error.is_none() {
            match gpu::GpuSolver::new(&self.arr) {
                Ok(mut g) => {
                    g.upload_strain(&self.arr);
                    self.gpu = Some(g);
                    self.gpu_dirty = true;
                }
                Err(e) => {
                    eprintln!("tailor-sim: GPU solver unavailable, using the CPU: {e}");
                    self.gpu_error = Some(e);
                }
            }
        }
    }

    /// The solver backend in use.
    pub fn using_gpu(&self) -> bool {
        self.params.gpu && self.gpu.is_some()
    }

    fn apply_bend_scale(&mut self) {
        let s = self.params.bend_scale.max(1e-3);
        for (c, c0) in self.arr.bend_compliance.iter_mut().zip(&self.bend_compliance0) {
            *c = *c0 / s;
        }
        self.applied_bend_scale = self.params.bend_scale;
        if let Some(g) = &self.gpu {
            g.upload_constraints(&self.arr);
        }
    }

    /// Build the strain limit lists (per particle, its fabric edges with their longest allowed length) from the params.
    fn apply_strain_limits(&mut self) {
        let (lim, band) = (self.params.strain_limit, self.params.band_strain_limit);
        self.applied_limits = (lim, band);
        let a = &mut self.arr;
        a.sl_start.clear();
        a.sl_list.clear();
        if lim > 0.0 || band > 0.0 {
            let n = a.n;
            let of = |i: usize| {
                let l = if self.stiff.get(i).copied().unwrap_or(false) { band } else { lim };
                if l > 0.0 { l } else { f32::MAX }
            };
            let mut deg = vec![0u32; n + 1];
            for e in &a.stretch_idx {
                deg[e[0] as usize] += 1;
                deg[e[1] as usize] += 1;
            }
            a.sl_start = vec![0u32; n + 1];
            for i in 0..n {
                a.sl_start[i + 1] = a.sl_start[i] + deg[i];
            }
            let mut fill = a.sl_start.clone();
            a.sl_list = vec![(0u32, 0f32); a.sl_start[n] as usize];
            for (c, e) in a.stretch_idx.iter().enumerate() {
                let (i, j) = (e[0] as usize, e[1] as usize);
                let l = of(i).min(of(j));
                let lmax = if l < f32::MAX { a.stretch_rest[c] * (1.0 + l) } else { f32::MAX };
                for (u, v) in [(i, j), (j, i)] {
                    a.sl_list[fill[u] as usize] = (v as u32, lmax);
                    fill[u] += 1;
                }
            }
        }
        if let Some(g) = self.gpu.as_mut() {
            g.upload_strain(&self.arr);
        }
    }

    fn refresh_normals(&mut self) {
        if !self.params.fixed_normals && !self.using_gpu() {
            solver::update_normals(&mut self.arr, &self.crease);
        }
    }

    /// Replace the parameters (live). Bending scale is applied to the constraints immediately; `gpu` switches the
    /// backend (the state carries over).
    pub fn set_params(&mut self, p: SimParams) {
        let rescale = (p.bend_scale - self.applied_bend_scale).abs() > 1e-9;
        let was_gpu = self.using_gpu();
        self.params = p;
        self.ensure_gpu();
        if rescale {
            self.apply_bend_scale();
        }
        if (self.params.strain_limit, self.params.band_strain_limit) != self.applied_limits {
            self.apply_strain_limits();
        }
        if was_gpu != self.using_gpu() {
            // the mirror is current after every step(): CPU -> GPU uploads it, GPU -> CPU needs normals
            self.gpu_dirty = true;
            self.refresh_normals();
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
        self.gpu_dirty = true;
        self.clear_repair();
        self.refresh_normals();
    }

    fn clear_repair(&mut self) {
        if self.tangle.iter().any(|&t| t) {
            self.tangle.iter_mut().for_each(|t| *t = false);
            self.flag_region(&[], 0.0, solver::NO_CONTACT);
        }
        self.repair_base.clear();
        if self.repair.iter().any(|&r| r) || self.arr.plane.iter().any(|&p| p & solver::BODY_OFF != 0) {
            self.repair.iter_mut().for_each(|r| *r = false);
            self.set_body_off(&[]);
        }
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
        self.gpu_dirty = true;
        self.clear_repair();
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
        self.arr.body_vel_mean = if v.is_empty() { Vec3::ZERO } else { v.iter().copied().sum::<Vec3>() / v.len() as f32 };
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
            self.gpu_dirty = true;
            return Ok(());
        }
        if a.len() != n || b.len() != n || max_dist.len() != n {
            return Err(format!("anchors: {} / {} / {} values for {} particles", a.len(), b.len(), max_dist.len(), n));
        }
        self.arr.anchor_a = a.to_vec();
        self.arr.anchor_b = b.to_vec();
        self.arr.max_dist = max_dist.to_vec();
        let mut changed = false;
        for i in 0..n {
            let w = if max_dist[i] <= 0.0 { 0.0 } else { self.w0[i] };
            changed |= w != self.arr.w[i];
            self.arr.w[i] = w;
        }
        // inverse masses live in the GPU positions (w): push the state only when they change (anchors move every frame)
        self.gpu_dirty |= changed;
        Ok(())
    }

    /// Body collision layer per particle (`tailor_body::layers`: 0 full body, 1 no arms, 2 skirt hull, 3 arms only),
    /// used with layered body grids (`Body::bake_layers`); a single-layer grid is layer 0 for everybody. Empty = all 0.
    pub fn set_body_layers(&mut self, layers: &[u8]) -> Result<(), String> {
        if !layers.is_empty() && layers.len() != self.arr.n {
            return Err(format!("{} layers for {} particles", layers.len(), self.arr.n));
        }
        for (i, p) in self.arr.plane.iter_mut().enumerate() {
            let l = layers.get(i).copied().unwrap_or(0).min(3);
            *p = (*p & !solver::LAYER_MASK) | (l << solver::LAYER_SHIFT);
        }
        self.plane_dirty = true;
        Ok(())
    }

    pub fn body_layers(&self) -> Vec<u8> {
        self.arr.plane.iter().map(|&p| solver::particle_layer(p) as u8).collect()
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
        self.step_frame_rb(true);
    }

    /// One frame; `readback` = bring the GPU state back to the CPU mirror (always true on the CPU).
    fn step_frame_rb(&mut self, readback: bool) {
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
        // seams under repair: rest < 0 = closing to 0 at a capped speed (solver::coupling_pass / cloth.wgsl)
        for (r, &rep) in self.arr.seam_rest.iter_mut().zip(&self.repair) {
            if rep {
                *r = -1.0;
            }
        }
        let substeps = prm.effective_substeps();
        let p = StepParams {
            dt,
            substeps,
            seam_repair_step: prm.seam_repair_speed.max(0.0) * dt / substeps as f32,
            layer_split: prm.layer_split,
            strain_iters: prm.strain_iters,
            iterations: prm.iterations,
            gravity: Vec3::new(0.0, -9.81 * g, 0.0),
            wind: Vec3::from(prm.wind) + self.arr.body_vel_mean * prm.drag_root_follow,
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
        if let Some(g) = self.gpu.as_mut().filter(|_| self.params.gpu) {
            if self.gpu_dirty {
                g.upload_state(&self.arr);
                self.gpu_dirty = false;
            }
            if self.plane_dirty {
                g.upload_plane(&self.arr);
                self.plane_dirty = false;
            }
            let body = (&self.sdf, self.sdf_next.as_ref(), self.body_t.0, self.body_t.1);
            g.run_frame(&mut self.arr, &p, body, self.params.fixed_normals, readback);
        } else {
            let body = match &self.sdf_next {
                Some(b) => solver::BodyField { a: &self.sdf, b, t0: self.body_t.0, t1: self.body_t.1 },
                None => solver::BodyField::fixed(&self.sdf),
            };
            solver::run_frame(&mut self.arr, &p, &body);
            self.refresh_normals();
        }
        self.frame += 1;
        self.last_ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.sum_ms += self.last_ms as f64;
    }

    /// Advance `frames` frames (GPU: the state comes back to the CPU after the last one only).
    pub fn step(&mut self, frames: usize) {
        self.update_seam_repair();
        self.update_tangle_release();
        let t0 = Instant::now();
        let sum0 = self.sum_ms;
        for k in 0..frames {
            self.step_frame_rb(k + 1 == frames);
        }
        if frames > 1 && self.using_gpu() {
            // GPU frames are queued and only the last one waits: spread the wall time over the batch
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.last_ms = (ms / frames as f64) as f32;
            self.sum_ms = sum0 + ms;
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
            backend: if self.using_gpu() { "gpu" } else { "cpu" }.into(),
            gpu_info: match (&self.gpu, &self.gpu_error) {
                (Some(g), _) => format!("{}, {} colours", g.adapter(), g.colors),
                (None, Some(e)) => e.clone(),
                _ => String::new(),
            },
            seam_repair: self.repair.iter().filter(|&&r| r).count(),
            seam_repair_particles: a.plane.iter().filter(|&&p| p & solver::BODY_OFF != 0).count(),
            tangle_released: a.plane.iter().filter(|&&p| p & solver::NO_CONTACT != 0).count(),
        }
    }

    // ---- seam repair
    /// Fabric adjacency (stretch edges, with rest lengths) for the repair region, built on first use.
    fn repair_adjacency(&mut self) {
        if !self.repair_adj.0.is_empty() {
            return;
        }
        let a = &self.arr;
        let mut deg = vec![0u32; a.n + 1];
        for e in &a.stretch_idx {
            deg[e[0] as usize] += 1;
            deg[e[1] as usize] += 1;
        }
        let mut start = vec![0u32; a.n + 1];
        for i in 0..a.n {
            start[i + 1] = start[i] + deg[i];
        }
        let mut fill = start.clone();
        let mut list = vec![(0u32, 0f32); start[a.n] as usize];
        for (c, e) in a.stretch_idx.iter().enumerate() {
            let r = a.stretch_rest[c];
            for (u, v) in [(e[0], e[1]), (e[1], e[0])] {
                list[fill[u as usize] as usize] = (v, r);
                fill[u as usize] += 1;
            }
        }
        self.repair_adj = (start, list);
    }

    /// Once per step() call, on the CPU mirror (current after every call): find the seam pairs a limb split, flag
    /// them (capped seam correction) and take the cloth around them out of body collision; release closed ones.
    fn update_seam_repair(&mut self) {
        let active = self.params.seam_repair && self.phase == Phase::Live && self.sdf_next.is_some() && !self.arr.seam_idx.is_empty();
        if !active {
            self.repair_base.clear();
            if self.repair.iter().any(|&r| r) {
                self.repair.iter_mut().for_each(|r| *r = false);
                self.set_body_off(&[]);
            }
            return;
        }
        if self.repair_base.is_empty() {
            // gaps when the motion starts: seams the drape left open (armpit overlap of the rig) are not "split"
            let a = &self.arr;
            self.repair_base = a.seam_idx.iter().map(|s| a.x[s[0] as usize].distance(a.x[s[1] as usize])).collect();
        }
        const TRIGGER: f32 = 0.005; // gap that counts as open (m)
        const RELEASE: f32 = 0.002; // closed again
        const PINCH: f32 = 0.012; // both this close to the body with opposed normals = pinched around a limb
        const DEEP: f32 = 0.005; // keep the region out of collision while the closed seam is this deep in the body
        let g: &SdfGrid = self.sdf_next.as_ref().unwrap();
        let a = &self.arr;
        let base = &self.repair_base;
        let flags: Vec<bool> = a
            .seam_idx
            .par_iter()
            .zip(self.repair.par_iter())
            .enumerate()
            .map(|(k, (s, &was))| {
                let (xi, xj) = (a.x[s[0] as usize], a.x[s[1] as usize]);
                let gap = xi.distance(xj);
                let (li, lj) = (solver::particle_layer(a.plane[s[0] as usize]), solver::particle_layer(a.plane[s[1] as usize]));
                let (di, ni) = solver::sample_grad_layer(g, xi, li);
                let (dj, nj) = solver::sample_grad_layer(g, xj, lj);
                if was {
                    return !(gap < base[k] + RELEASE && di.min(dj) > -DEEP);
                }
                if gap <= base[k] + TRIGGER {
                    return false;
                }
                let dm = solver::sample_grad_layer(g, (xi + xj) * 0.5, li).0;
                let crossed = dm < 0.0 && dm < di.min(dj) - 0.002;
                let pinched = di < PINCH && dj < PINCH && ni.dot(nj) < -0.3;
                crossed || pinched
            })
            .collect();
        if flags == self.repair {
            return;
        }
        self.repair = flags;
        let seeds: Vec<u32> = self.arr.seam_idx.iter().zip(&self.repair).filter(|(_, r)| **r).flat_map(|(s, _)| [s[0], s[1]]).collect();
        self.set_body_off(&seeds);
    }

    /// Particles within `seam_repair_radius` (along the fabric) of `seeds` ignore the body; everybody else collides.
    fn set_body_off(&mut self, seeds: &[u32]) {
        let r = self.params.seam_repair_radius.max(0.0);
        self.flag_region(seeds, r, solver::BODY_OFF);
    }

    /// Set `bit` of `plane` on the particles within `r` (geodesic, along the fabric) of `seeds`, clear it elsewhere.
    fn flag_region(&mut self, seeds: &[u32], r: f32, bit: u8) {
        let n = self.arr.n;
        let mut dist = vec![f32::MAX; n];
        if !seeds.is_empty() {
            self.repair_adjacency();
            let (start, list) = &self.repair_adj;
            let mut queue = std::collections::VecDeque::new();
            for &s in seeds {
                dist[s as usize] = 0.0;
                queue.push_back(s);
            }
            // label-correcting search: the regions are small
            while let Some(u) = queue.pop_front() {
                let du = dist[u as usize];
                for &(v, l) in &list[start[u as usize] as usize..start[u as usize + 1] as usize] {
                    let dv = du + l;
                    if dv <= r && dv < dist[v as usize] {
                        dist[v as usize] = dv;
                        queue.push_back(v);
                    }
                }
            }
        }
        for i in 0..n {
            let p = self.arr.plane[i] & !bit;
            self.arr.plane[i] = if dist[i] < f32::MAX { p | bit } else { p };
        }
        self.plane_dirty = true;
    }

    // ---- tangle release
    /// Once per step() call: particles whose fabric is overstretched (`tangle_strain`) and the cloth around them
    /// (`tangle_radius`) leave the cloth-cloth contacts until the strain is back under `tangle_relax`. A stretched patch
    /// means contacts are fighting the body or each other (cloth caught under a band, layers pinched): letting the layers
    /// pass through each other there keeps the mesh intact, the contacts come back once it has relaxed.
    fn update_tangle_release(&mut self) {
        let on = self.params.tangle_release && self.params.self_collision && self.phase != Phase::Zipping;
        if !on {
            if self.tangle.iter().any(|&t| t) {
                self.tangle.iter_mut().for_each(|t| *t = false);
                self.flag_region(&[], 0.0, solver::NO_CONTACT);
            }
            return;
        }
        let strain = self.vertex_strain();
        let (hi, lo) = (self.params.tangle_strain, self.params.tangle_relax);
        if self.tangle.len() != strain.len() {
            self.tangle = vec![false; strain.len()];
        }
        let next: Vec<bool> = strain.iter().zip(&self.tangle).map(|(&s, &was)| s > hi || (was && s > lo)).collect();
        if next == self.tangle {
            return;
        }
        self.tangle = next;
        let seeds: Vec<u32> = (0..self.tangle.len() as u32).filter(|&i| self.tangle[i as usize]).collect();
        self.flag_region(&seeds, self.params.tangle_radius.max(0.0), solver::NO_CONTACT);
    }
}
