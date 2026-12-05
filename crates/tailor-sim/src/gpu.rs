//! GPU backend of the solver (wgpu compute, `cloth.wgsl`): same model as `solver.rs` and the parallel decomposition of
//! the Unity GPU solver. Every strip block of a pass is one work-group running Gauss-Seidel over locally coloured
//! constraints; seams + leftovers are one coloured work-group; contacts are Jacobi with fixed-point atomics. A whole
//! frame (all substeps + contact queries) is one command buffer; per-dispatch values (body blend, finish / predict,
//! block offset, ...) come from a uniform array addressed with dynamic offsets.
//!
//! The device + pipelines are created once per process (`context()`). The CPU `SolverArrays` stay the mirror of the GPU
//! state: positions, velocities and contact counts are read back after a frame (`readback = true`); CPU-side edits
//! (reset, set_positions, anchors) are pushed with `upload_state`.

use crate::arrays::{SolverArrays, MAX_CONTACTS};
use crate::solver::StepParams;
use bytemuck::{Pod, Zeroable};
use std::sync::{Arc, OnceLock};
use tailor_body::SdfGrid;
use tailor_geom::glam::{Vec3, Vec4};

const PASS_STRIDE: u64 = 256;
const N_STORAGE: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct FrameU {
    gravity: [f32; 3],
    h: f32,
    wind: [f32; 3],
    extra_damping: f32,
    ga_origin: [f32; 3],
    ga_cell: f32,
    ga_dims: [i32; 4],
    gb_origin: [f32; 3],
    gb_cell: f32,
    gb_dims: [i32; 4],
    friction_scale: f32,
    collision_margin: f32,
    seam_alpha: f32,
    inv_comp: f32,
    inv_h2: f32,
    cloth_thickness: f32,
    cloth_friction: f32,
    radius: f32,
    bound_ratio: f32,
    rest_exclusion: f32,
    cell_size: f32,
    seam_bend: f32,
    max_speed: f32,
    floor_y: f32,
    n: u32,
    nt: u32,
    hash_mask: u32,
    use_bound: u32,
    has_body_vel: u32,
    anchored: u32,
    coupling_color0: u32,
    coupling_colors: u32,
    has_b: u32,
    seam_repair_step: f32,
    layer_split: u32,
    /// mean body velocity (root motion)
    body_vel_mean: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default, PartialEq)]
struct PassU {
    body_t: f32,
    f_now: f32,
    f_next: f32,
    finish: u32,
    predict: u32,
    block_offset: u32,
    reverse: u32,
    do_bend: u32,
    contact_pass: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct GpuCon {
    idx: [i32; 4],
    k: [f32; 4],
    c: [f32; 4],
}

// ------------------------------------------------------------------------------------------------ device context
struct Pipelines {
    normals: wgpu::ComputePipeline,
    vertex: wgpu::ComputePipeline,
    blocks: wgpu::ComputePipeline,
    coupling: wgpu::ComputePipeline,
    hash_clear: wgpu::ComputePipeline,
    tri_sphere: wgpu::ComputePipeline,
    query: wgpu::ComputePipeline,
    bound: wgpu::ComputePipeline,
    contact: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
    strain: wgpu::ComputePipeline,
}

pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl0: wgpu::BindGroupLayout,
    bgl1: wgpu::BindGroupLayout,
    bgl2: wgpu::BindGroupLayout,
    pipes: Pipelines,
    pub adapter: String,
}

static CONTEXT: OnceLock<Result<Arc<GpuContext>, String>> = OnceLock::new();

/// The process-wide GPU device + pipelines (created on first use; `Err` = no usable GPU, use the CPU solver).
pub fn context() -> Result<Arc<GpuContext>, String> {
    CONTEXT.get_or_init(|| create_context().map(Arc::new)).clone()
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn uniform_entry(binding: u32, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: dynamic, min_binding_size: None },
        count: None,
    }
}

/// read-only storage bindings of group 0 (the others are read-write)
const READ_ONLY0: &[u32] = &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 27, 28, 29, 30];

fn create_context() -> Result<GpuContext, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| format!("no GPU adapter: {e}"))?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err(format!("only a software adapter ({})", info.name));
    }
    let limits = adapter.limits();
    if limits.max_storage_buffers_per_shader_stage < N_STORAGE {
        return Err(format!("{}: {} storage buffers per stage, {} needed", info.name, limits.max_storage_buffers_per_shader_stage, N_STORAGE));
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("tailor-sim"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..Default::default()
    }))
    .map_err(|e| format!("GPU device: {e}"))?;

    let mut e0 = vec![uniform_entry(0, false)];
    for b in 1..=30u32 {
        e0.push(storage_entry(b, READ_ONLY0.contains(&b)));
    }
    let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cloth0"), entries: &e0 });
    let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cloth1"), entries: &[uniform_entry(0, true)] });
    let bgl2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cloth2"), entries: &[storage_entry(0, true), storage_entry(1, true)] });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("cloth"),
        bind_group_layouts: &[Some(&bgl0), Some(&bgl1), Some(&bgl2)],
        immediate_size: 0,
    });

    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("cloth.wgsl"), source: wgpu::ShaderSource::Wgsl(include_str!("cloth.wgsl").into()) });
    let pipe = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let pipes = Pipelines {
        normals: pipe("k_normals"),
        vertex: pipe("k_vertex"),
        blocks: pipe("k_blocks"),
        coupling: pipe("k_coupling"),
        hash_clear: pipe("k_hash_clear"),
        tri_sphere: pipe("k_tri_sphere"),
        query: pipe("k_query"),
        bound: pipe("k_bound"),
        contact: pipe("k_contact"),
        apply: pipe("k_apply"),
        strain: pipe("k_strain"),
    };
    if let Some(err) = pollster::block_on(scope.pop()) {
        return Err(format!("cloth shader: {err}"));
    }
    Ok(GpuContext { device, queue, bgl0, bgl1, bgl2, pipes, adapter: format!("{} ({:?})", info.name, info.backend) })
}

// ------------------------------------------------------------------------------------------------ constraint colouring
/// Constraints in per-block colour order + colour ranges + blocks (first colour, stretch colours, bend colours), then
/// the coupling set (leftovers, seam hinges, seams).
struct Colouring {
    cons: Vec<GpuCon>,
    colors: Vec<[u32; 2]>,
    blocks: Vec<[u32; 4]>,
    coupling_color0: u32,
    coupling_colors: u32,
}

fn verts_of(c: &GpuCon) -> ([u32; 4], usize) {
    let i = c.idx;
    if i[3] == -3 {
        ([i[0] as u32, i[1] as u32, i[2] as u32, 0], 3)
    } else if i[2] < 0 {
        ([i[0] as u32, i[1] as u32, 0, 0], 2)
    } else {
        ([i[0] as u32, i[1] as u32, i[2] as u32, i[3] as u32], 4)
    }
}

/// Greedy colouring (no two constraints of a colour share a particle), appended colour by colour. Returns the number
/// of colours added. `used` must be all zero on entry and is left all zero.
fn add_coloured(set: &[GpuCon], used: &mut [u64], out: &mut Colouring) -> u32 {
    if set.is_empty() {
        return 0;
    }
    let mut col = vec![0u32; set.len()];
    let mut max_c = 0u32;
    let mut overflow: Vec<usize> = Vec::new();
    for (c, con) in set.iter().enumerate() {
        let (v, nv) = verts_of(con);
        let mut m = 0u64;
        for &x in &v[..nv] {
            m |= used[x as usize];
        }
        let k = (!m).trailing_zeros();
        if k >= 64 {
            overflow.push(c);
            continue;
        }
        col[c] = k;
        max_c = max_c.max(k + 1);
        for &x in &v[..nv] {
            used[x as usize] |= 1u64 << k;
        }
    }
    for con in set {
        let (v, nv) = verts_of(con);
        for &x in &v[..nv] {
            used[x as usize] = 0;
        }
    }
    let mut added = 0;
    for k in 0..max_c {
        let start = out.cons.len() as u32;
        out.cons.extend(set.iter().enumerate().filter(|(c, _)| col[*c] == k && !overflow.contains(c)).map(|(_, c)| *c));
        let cnt = out.cons.len() as u32 - start;
        if cnt > 0 {
            out.colors.push([start, cnt]);
            added += 1;
        }
    }
    // > 64 colours (never seen): one colour each
    for &c in &overflow {
        out.colors.push([out.cons.len() as u32, 1]);
        out.cons.push(set[c]);
        added += 1;
    }
    added
}

fn colour(a: &SolverArrays) -> Colouring {
    let mut out = Colouring { cons: Vec::new(), colors: Vec::new(), blocks: Vec::new(), coupling_color0: 0, coupling_colors: 0 };
    let mut used = vec![0u64; a.n];
    let stretch = |c: usize| GpuCon {
        idx: [a.stretch_idx[c][0] as i32, a.stretch_idx[c][1] as i32, -1, -1],
        k: [0.0; 4],
        c: [a.stretch_compliance[c], a.stretch_rest[c], 0.0, 0.0],
    };
    let bend = |c: usize| GpuCon {
        idx: [a.bend_idx[c][0] as i32, a.bend_idx[c][1] as i32, a.bend_idx[c][2] as i32, a.bend_idx[c][3] as i32],
        k: a.bend_k[c],
        c: [a.bend_compliance[c], 0.0, 0.0, 0.0],
    };
    let mem = |c: usize| {
        let m = a.mem_idx[c];
        let cc = a.mem_compliance[c];
        GpuCon { idx: [m[0] as i32, m[1] as i32, m[2] as i32, -3], k: a.mem_inv_dm[c], c: [cc[0], cc[1], cc[2], 0.0] }
    };
    for b in 0..a.blocks.len() {
        let r = a.blocks[b];
        let mr = a.mem_blocks[b];
        let c0 = out.colors.len() as u32;
        // membrane, then edge stretch (as on the CPU), then bending
        let mut ns = add_coloured(&(mr[0]..mr[1]).map(|c| mem(c as usize)).collect::<Vec<_>>(), &mut used, &mut out);
        ns += add_coloured(&(r[0]..r[1]).map(|c| stretch(c as usize)).collect::<Vec<_>>(), &mut used, &mut out);
        let nb = add_coloured(&(r[2]..r[3]).map(|c| bend(c as usize)).collect::<Vec<_>>(), &mut used, &mut out);
        out.blocks.push([c0, ns, nb, 0]);
    }
    out.coupling_color0 = out.colors.len() as u32;
    let mut nc = add_coloured(&(a.mem_leftover[0]..a.mem_leftover[1]).map(|c| mem(c as usize)).collect::<Vec<_>>(), &mut used, &mut out);
    nc += add_coloured(&(a.leftover[0]..a.leftover[1]).map(|c| stretch(c as usize)).collect::<Vec<_>>(), &mut used, &mut out);
    nc += add_coloured(&(a.leftover[2]..a.leftover[3]).map(|c| bend(c as usize)).collect::<Vec<_>>(), &mut used, &mut out);
    let seams: Vec<GpuCon> = (0..a.seam_idx.len())
        .map(|s| GpuCon { idx: [a.seam_idx[s][0] as i32, a.seam_idx[s][1] as i32, -2, s as i32], k: [0.0; 4], c: [0.0; 4] })
        .collect();
    nc += add_coloured(&seams, &mut used, &mut out);
    out.coupling_colors = nc;
    out
}

// ------------------------------------------------------------------------------------------------ solver
struct GridBuf {
    key: usize,
    _keep: Arc<SdfGrid>,
    buf: wgpu::Buffer,
}

pub struct GpuSolver {
    ctx: Arc<GpuContext>,
    n: usize,
    nt: usize,
    hash_size: u32,
    coupling_color0: u32,
    coupling_colors: u32,
    pub colors: usize,
    x: wgpu::Buffer,
    v: wgpu::Buffer,
    x_prev: wgpu::Buffer,
    xq: wgpu::Buffer,
    normals: wgpu::Buffer,
    cons: wgpu::Buffer,
    plane: wgpu::Buffer,
    seam_rest: wgpu::Buffer,
    contact_count: wgpu::Buffer,
    accum: wgpu::Buffer,
    body_vel: wgpu::Buffer,
    anchor_a: wgpu::Buffer,
    anchor_b: wgpu::Buffer,
    /// strain limiting CSR (cloth.wgsl StrainAdj); `strain_on` = a limit is set
    strain_adj: wgpu::Buffer,
    strain_on: bool,
    frame_u: wgpu::Buffer,
    pass_u: wgpu::Buffer,
    pass_cap: usize,
    staging: wgpu::Buffer,
    bg0: wgpu::BindGroup,
    bg1: wgpu::BindGroup,
    bg2: Option<(usize, usize, wgpu::BindGroup)>,
    grids: Vec<GridBuf>,
    passes: Vec<PassU>,
}

fn v4(v: Vec3, w: f32) -> [f32; 4] {
    [v.x, v.y, v.z, w]
}

impl GpuSolver {
    pub fn new(a: &SolverArrays) -> Result<GpuSolver, String> {
        let ctx = context()?;
        let dev = &ctx.device;
        let n = a.n;
        let nt = a.tris.len() / 3;
        let k = MAX_CONTACTS;
        let scope = dev.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let mk = |label: &str, bytes: &[u8], extra: wgpu::BufferUsages| -> wgpu::Buffer {
            let size = (bytes.len() as u64).max(16).next_multiple_of(4);
            let b = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC | extra,
                mapped_at_creation: true,
            });
            {
                let mut view = b.slice(..).get_mapped_range_mut().expect("map new buffer");
                view.slice(..bytes.len()).copy_from_slice(bytes);
            }
            b.unmap();
            b
        };
        let zeros = |label: &str, bytes: usize| mk(label, &vec![0u8; bytes], wgpu::BufferUsages::empty());
        let st = |label: &str, bytes: &[u8]| mk(label, bytes, wgpu::BufferUsages::empty());

        let x4: Vec<[f32; 4]> = (0..n).map(|i| v4(a.x[i], a.w[i])).collect();
        let col = colour(a);
        let vp: Vec<[f32; 4]> = (0..n).map(|i| [a.friction[i], a.thickness[i], a.damping[i], a.drag[i]]).collect();
        let plane: Vec<u32> = a.plane.iter().map(|&p| p as u32).collect();
        let tri_pat: Vec<[f32; 4]> =
            (0..nt).map(|t| [a.tri_pat[t].x, a.tri_pat[t].y, a.tri_pat[t].z, f32::from_bits(a.piece[a.tris[t * 3] as usize] as u32)]).collect();
        let patp: Vec<[f32; 4]> = (0..n).map(|i| [a.pat[i].x, a.pat[i].y, f32::from_bits(a.piece[i] as u32), f32::from_bits(a.weld[i])]).collect();
        let hash_size = (nt.max(1) * 2).next_power_of_two().max(1024) as u32;
        let seam_rest: Vec<f32> = if a.seam_rest.is_empty() { vec![0.0] } else { a.seam_rest.clone() };

        let x = st("x", bytemuck::cast_slice(&x4));
        let v = zeros("v", n * 16);
        let x_prev = st("x_prev", bytemuck::cast_slice(&x4));
        let xq = st("xq", bytemuck::cast_slice(&x4));
        let normals = st("normals", bytemuck::cast_slice(&vec![[0.0f32, 0.0, -1.0, 0.0]; n]));
        let vp_b = st("vp", bytemuck::cast_slice(&vp));
        let plane_b = st("plane", bytemuck::cast_slice(&plane));
        let cons = st("cons", bytemuck::cast_slice(&col.cons));
        let colors_b = st("colors", bytemuck::cast_slice(&col.colors));
        let blocks_b = st("blocks", bytemuck::cast_slice(&col.blocks));
        let seam_rest_b = st("seam_rest", bytemuck::cast_slice(&seam_rest));
        let tris = st("tris", bytemuck::cast_slice(&a.tris));
        let tri_pat_b = st("tri_pat", bytemuck::cast_slice(&tri_pat));
        let patp_b = st("patp", bytemuck::cast_slice(&patp));
        let adj_start = st("adj_start", bytemuck::cast_slice(&a.adj_start));
        let adj_list = st("adj_list", bytemuck::cast_slice(&a.adj_list));
        let vt_start = st("vt_start", bytemuck::cast_slice(&a.vt_start));
        let vt_list = st("vt_list", bytemuck::cast_slice(&a.vt_list));
        let tri_sphere = zeros("tri_sphere", nt.max(1) * 16);
        let cell_head = zeros("cell_head", hash_size as usize * 4);
        let tri_next = zeros("tri_next", nt.max(1) * 4);
        let contact_tri = zeros("contact_tri", n * k * 4);
        let contact_count = zeros("contact_count", n * 4);
        let d_tri = zeros("d_tri", nt.max(1) * 4);
        let d_point = zeros("d_point", n * 4);
        let accum = zeros("accum", n * 16);
        let body_vel = zeros("body_vel", n * 16);
        let anchor_a = zeros("anchor_a", n * 16);
        let anchor_b = zeros("anchor_b", n * 16);
        // sized for every fabric edge in both directions: the limits can be switched on later (set_strain_limits)
        let strain_adj = zeros("strain_adj", (n + 1 + 2 * a.stretch_idx.len()) * 8);
        let frame_u = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: std::mem::size_of::<FrameU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pass_cap = 512;
        let pass_u = Self::pass_buffer(dev, pass_cap);
        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: (n * 36) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let all: [&wgpu::Buffer; 31] = [
            &frame_u, &x, &v, &x_prev, &xq, &normals, &vp_b, &plane_b, &cons, &colors_b, &blocks_b, &seam_rest_b, &tris, &tri_pat_b, &patp_b, &adj_start,
            &adj_list, &vt_start, &vt_list, &tri_sphere, &cell_head, &tri_next, &contact_tri, &contact_count, &d_tri, &d_point, &accum, &body_vel,
            &anchor_a, &anchor_b, &strain_adj,
        ];
        let entries: Vec<wgpu::BindGroupEntry> =
            all.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let bg0 = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("cloth0"), layout: &ctx.bgl0, entries: &entries });
        let bg1 = Self::pass_group(&ctx, &pass_u);
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(format!("GPU buffers: {err}"));
        }
        Ok(GpuSolver {
            n,
            nt,
            hash_size,
            coupling_color0: col.coupling_color0,
            coupling_colors: col.coupling_colors,
            colors: col.colors.len(),
            x,
            v,
            x_prev,
            xq,
            normals,
            cons,
            plane: plane_b,
            seam_rest: seam_rest_b,
            contact_count,
            accum,
            body_vel,
            anchor_a,
            anchor_b,
            strain_adj,
            strain_on: false,
            frame_u,
            pass_u,
            pass_cap,
            staging,
            bg0,
            bg1,
            bg2: None,
            grids: Vec::new(),
            passes: Vec::new(),
            ctx,
        })
    }

    pub fn adapter(&self) -> &str {
        &self.ctx.adapter
    }

    fn pass_buffer(dev: &wgpu::Device, cap: usize) -> wgpu::Buffer {
        dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("passes"),
            size: cap as u64 * PASS_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn pass_group(ctx: &GpuContext, buf: &wgpu::Buffer) -> wgpu::BindGroup {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloth1"),
            layout: &ctx.bgl1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<PassU>() as u64),
                }),
            }],
        })
    }

    /// Push the CPU state (positions + inverse masses, velocities, displacement bounds) to the GPU; contacts restart.
    pub fn upload_state(&self, a: &SolverArrays) {
        let q = &self.ctx.queue;
        let x4: Vec<[f32; 4]> = (0..self.n).map(|i| v4(a.x[i], a.w[i])).collect();
        let xp4: Vec<[f32; 4]> = (0..self.n).map(|i| v4(a.x_prev[i], a.w[i])).collect();
        let xq4: Vec<[f32; 4]> = (0..self.n).map(|i| v4(a.xq[i], a.bound[i])).collect();
        let v4s: Vec<[f32; 4]> = a.v.iter().map(|v| v4(*v, 0.0)).collect();
        q.write_buffer(&self.x, 0, bytemuck::cast_slice(&x4));
        q.write_buffer(&self.x_prev, 0, bytemuck::cast_slice(&xp4));
        q.write_buffer(&self.xq, 0, bytemuck::cast_slice(&xq4));
        q.write_buffer(&self.v, 0, bytemuck::cast_slice(&v4s));
        q.write_buffer(&self.contact_count, 0, &vec![0u8; self.n * 4]);
        q.write_buffer(&self.accum, 0, &vec![0u8; self.n * 16]);
    }

    /// Upload the strain limits (`SolverArrays::sl_start / sl_list`; empty = off).
    pub fn upload_strain(&mut self, a: &SolverArrays) {
        self.strain_on = !a.sl_start.is_empty();
        if !self.strain_on {
            return;
        }
        let base = a.sl_start.len() as u32;
        let mut data: Vec<[u32; 2]> = a.sl_start.iter().map(|&s| [s + base, 0]).collect();
        data.extend(a.sl_list.iter().map(|&(j, l)| [j, l.to_bits()]));
        self.ctx.queue.write_buffer(&self.strain_adj, 0, bytemuck::cast_slice(&data));
    }

    /// Re-upload the per particle flags (symmetry plane mode + seam repair BODY_OFF bit).
    pub fn upload_plane(&self, a: &SolverArrays) {
        let plane: Vec<u32> = a.plane.iter().map(|&p| p as u32).collect();
        self.ctx.queue.write_buffer(&self.plane, 0, bytemuck::cast_slice(&plane));
    }

    /// Re-upload the constraint parameters (bending scale changed). Same topology -> same colouring.
    pub fn upload_constraints(&self, a: &SolverArrays) {
        let col = colour(a);
        self.ctx.queue.write_buffer(&self.cons, 0, bytemuck::cast_slice(&col.cons));
    }

    fn grid_buffer(&mut self, g: &Arc<SdfGrid>) -> usize {
        let key = Arc::as_ptr(g) as usize;
        if let Some(i) = self.grids.iter().position(|b| b.key == key) {
            return i;
        }
        let data: &[f32] = if g.d.is_empty() { &[1e3] } else { &g.d };
        let buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sdf"),
            size: (data.len() * 4).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.ctx.queue.write_buffer(&buf, 0, bytemuck::cast_slice(data));
        // keep a few keys: an animated body moves a -> b, then b -> c (b is reused)
        if self.grids.len() >= 4 {
            self.grids.remove(0);
            self.bg2 = None;
        }
        self.grids.push(GridBuf { key, _keep: g.clone(), buf });
        self.grids.len() - 1
    }

    fn body_group(&mut self, a: &Arc<SdfGrid>, b: &Arc<SdfGrid>) {
        let (ka, kb) = (Arc::as_ptr(a) as usize, Arc::as_ptr(b) as usize);
        if let Some((x, y, _)) = &self.bg2 {
            if *x == ka && *y == kb && self.grids.iter().any(|g| g.key == ka) && self.grids.iter().any(|g| g.key == kb) {
                return;
            }
        }
        let ia = self.grid_buffer(a);
        let ib = self.grid_buffer(b);
        // grid_buffer may have evicted ia while adding ib
        let ia = if self.grids.get(ia).map(|g| g.key) == Some(ka) { ia } else { self.grid_buffer(a) };
        let ib = if self.grids.get(ib).map(|g| g.key) == Some(kb) { ib } else { self.grid_buffer(b) };
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloth2"),
            layout: &self.ctx.bgl2,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.grids[ia].buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.grids[ib].buf.as_entire_binding() },
            ],
        });
        self.bg2 = Some((ka, kb, bg));
    }

    fn pass(&mut self, p: PassU) -> u32 {
        // consecutive identical entries are shared
        if let Some(i) = self.passes.iter().rposition(|q| *q == p) {
            return (i as u64 * PASS_STRIDE) as u32;
        }
        self.passes.push(p);
        ((self.passes.len() - 1) as u64 * PASS_STRIDE) as u32
    }

    /// One frame on the GPU (same schedule as `solver::run_frame`). `body` = (start key, end key or None, t0, t1).
    /// `readback`: copy positions / velocities / contact counts into `a` (blocking).
    pub fn run_frame(&mut self, a: &mut SolverArrays, p: &StepParams, body: (&Arc<SdfGrid>, Option<&Arc<SdfGrid>>, f32, f32), fixed_normals: bool, readback: bool) {
        let (ga, gb, t0, t1) = body;
        let has_b = gb.is_some_and(|b| !Arc::ptr_eq(ga, b));
        let gb = if has_b { gb.unwrap() } else { ga };
        self.body_group(ga, gb);
        let n = self.n;
        let h = p.dt / p.substeps as f32;
        let inv_h2 = 1.0 / (h * h);
        let sc = p.self_collision && self.nt > 0;
        let r = p.contact_radius();
        let anchored = !a.anchor_a.is_empty();
        let has_vel = !a.body_vel.is_empty();
        let q = &self.ctx.queue;
        if !a.seam_rest.is_empty() {
            q.write_buffer(&self.seam_rest, 0, bytemuck::cast_slice(&a.seam_rest));
        }
        if has_vel {
            let bv: Vec<[f32; 4]> = a.body_vel.iter().map(|v| v4(*v, 0.0)).collect();
            q.write_buffer(&self.body_vel, 0, bytemuck::cast_slice(&bv));
        }
        if anchored {
            let aa: Vec<[f32; 4]> = (0..n).map(|i| v4(a.anchor_a[i], a.max_dist[i])).collect();
            let ab: Vec<[f32; 4]> = a.anchor_b.iter().map(|v| v4(*v, 0.0)).collect();
            q.write_buffer(&self.anchor_a, 0, bytemuck::cast_slice(&aa));
            q.write_buffer(&self.anchor_b, 0, bytemuck::cast_slice(&ab));
        }
        // w = number of collision layers stacked in the grid buffer
        let dims = |g: &SdfGrid| [g.dims.x as i32, g.dims.y as i32, g.dims.z as i32, g.layers() as i32];
        let fu = FrameU {
            gravity: p.gravity.into(),
            h,
            wind: p.wind.into(),
            extra_damping: p.extra_damping,
            ga_origin: ga.origin.into(),
            ga_cell: ga.cell,
            ga_dims: dims(ga),
            gb_origin: gb.origin.into(),
            gb_cell: gb.cell,
            gb_dims: dims(gb),
            friction_scale: p.friction_scale,
            collision_margin: p.collision_margin,
            seam_alpha: p.seam_compliance * inv_h2,
            inv_comp: 1.0 / (if p.compression_scale <= 0.0 { 1.0 } else { p.compression_scale }).clamp(1e-4, 1.0),
            inv_h2,
            cloth_thickness: p.cloth_thickness,
            cloth_friction: p.cloth_friction,
            radius: r,
            bound_ratio: p.bound_ratio.clamp(0.05, 0.49),
            rest_exclusion: p.rest_exclusion,
            cell_size: r + a.tri_radius * 1.5,
            seam_bend: p.seam_bend_scale,
            max_speed: p.max_speed,
            floor_y: p.floor_y,
            n: n as u32,
            nt: self.nt as u32,
            hash_mask: self.hash_size - 1,
            use_bound: sc as u32,
            has_body_vel: has_vel as u32,
            anchored: anchored as u32,
            coupling_color0: self.coupling_color0,
            coupling_colors: self.coupling_colors,
            has_b: has_b as u32,
            seam_repair_step: p.seam_repair_step,
            layer_split: p.layer_split as u32,
            body_vel_mean: a.body_vel_mean.into(),
        };
        q.write_buffer(&self.frame_u, 0, bytemuck::bytes_of(&fu));

        // ---- record the frame: the dynamic offsets are collected first, then the pass array is uploaded
        enum Cmd {
            Normals,
            Vertex(u32),
            Blocks(u32, u32),
            Coupling,
            Query,
            Contact(u32, u32),
            Strain,
        }
        self.passes.clear();
        let mut cmds: Vec<Cmd> = Vec::new();
        let span = t1 - t0;
        let frac = |t: f32| if span.abs() > 1e-9 { ((t - t0) / span).clamp(0.0, 1.0) } else { 1.0 };
        let bt = |s: usize| t0 + span * (s as f32 / p.substeps as f32);
        let every = ((p.substeps as f32 / p.contact_queries.max(1) as f32).ceil() as usize).max(1);
        let iters = p.iterations.max(1);
        let (ni, ne, no) = (a.n_interior as u32, a.n_even as u32, a.n_odd as u32);
        let vertex = |this: &mut Self, s: usize, finish: bool, predict: bool| {
            let b = bt(s);
            this.pass(PassU {
                body_t: b,
                f_now: frac(b),
                f_next: frac(b + span / p.substeps as f32),
                finish: finish as u32,
                predict: predict as u32,
                ..Default::default()
            })
        };
        if !fixed_normals {
            cmds.push(Cmd::Normals);
        }
        let zero = self.pass(PassU::default());
        let _ = zero;
        for s in 0..p.substeps {
            let qy = sc && s % every == 0;
            if s > 0 || !qy {
                cmds.push(Cmd::Vertex(vertex(self, s, s > 0, !qy)));
            }
            if qy {
                cmds.push(Cmd::Query);
                cmds.push(Cmd::Vertex(vertex(self, s, false, true)));
            }
            for it in 0..iters {
                let rev = (it & 1) as u32;
                let do_bend = (it == iters - 1) as u32;
                for (off, cnt) in [(0, ni), (ni, ne), (ni + ne, no)] {
                    if cnt > 0 {
                        let o = self.pass(PassU { block_offset: off, reverse: rev, do_bend, ..Default::default() });
                        cmds.push(Cmd::Blocks(o, cnt));
                    }
                }
            }
            cmds.push(Cmd::Coupling);
            if self.strain_on {
                for _ in 0..p.strain_iters {
                    cmds.push(Cmd::Strain);
                }
            }
            if sc {
                let c0 = self.pass(PassU { contact_pass: 0, ..Default::default() });
                let c1 = self.pass(PassU { contact_pass: 1, ..Default::default() });
                cmds.push(Cmd::Contact(c0, c1));
            }
        }
        cmds.push(Cmd::Vertex(vertex(self, p.substeps, true, false)));

        if self.passes.len() > self.pass_cap {
            self.pass_cap = self.passes.len().next_power_of_two();
            self.pass_u = Self::pass_buffer(&self.ctx.device, self.pass_cap);
            self.bg1 = Self::pass_group(&self.ctx, &self.pass_u);
        }
        let mut bytes = vec![0u8; self.passes.len() * PASS_STRIDE as usize];
        for (i, pu) in self.passes.iter().enumerate() {
            let o = i * PASS_STRIDE as usize;
            bytes[o..o + std::mem::size_of::<PassU>()].copy_from_slice(bytemuck::bytes_of(pu));
        }
        let q = &self.ctx.queue;
        q.write_buffer(&self.pass_u, 0, &bytes);

        let dev = &self.ctx.device;
        let pp = &self.ctx.pipes;
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cloth frame") });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cloth"), timestamp_writes: None });
            let g64 = |c: usize| (c as u32).div_ceil(64).max(1);
            cp.set_bind_group(0, &self.bg0, &[]);
            cp.set_bind_group(2, &self.bg2.as_ref().unwrap().2, &[]);
            let zero = 0u32;
            for c in &cmds {
                match *c {
                    Cmd::Normals => {
                        cp.set_bind_group(1, &self.bg1, &[zero]);
                        cp.set_pipeline(&pp.normals);
                        cp.dispatch_workgroups(g64(n), 1, 1);
                    }
                    Cmd::Vertex(o) => {
                        cp.set_bind_group(1, &self.bg1, &[o]);
                        cp.set_pipeline(&pp.vertex);
                        cp.dispatch_workgroups(g64(n), 1, 1);
                    }
                    Cmd::Blocks(o, cnt) => {
                        cp.set_bind_group(1, &self.bg1, &[o]);
                        cp.set_pipeline(&pp.blocks);
                        cp.dispatch_workgroups(cnt, 1, 1);
                    }
                    Cmd::Coupling => {
                        if self.coupling_colors > 0 {
                            cp.set_bind_group(1, &self.bg1, &[zero]);
                            cp.set_pipeline(&pp.coupling);
                            cp.dispatch_workgroups(1, 1, 1);
                        }
                    }
                    Cmd::Query => {
                        cp.set_bind_group(1, &self.bg1, &[zero]);
                        cp.set_pipeline(&pp.hash_clear);
                        cp.dispatch_workgroups(self.hash_size.div_ceil(256), 1, 1);
                        cp.set_pipeline(&pp.tri_sphere);
                        cp.dispatch_workgroups(g64(self.nt), 1, 1);
                        cp.set_pipeline(&pp.query);
                        cp.dispatch_workgroups(g64(n), 1, 1);
                        cp.set_pipeline(&pp.bound);
                        cp.dispatch_workgroups(g64(n), 1, 1);
                    }
                    Cmd::Strain => {
                        cp.set_bind_group(1, &self.bg1, &[zero]);
                        cp.set_pipeline(&pp.strain);
                        cp.dispatch_workgroups(g64(n), 1, 1);
                        cp.set_pipeline(&pp.apply);
                        cp.dispatch_workgroups(g64(n), 1, 1);
                    }
                    Cmd::Contact(c0, c1) => {
                        cp.set_pipeline(&pp.contact);
                        cp.set_bind_group(1, &self.bg1, &[c0]);
                        cp.dispatch_workgroups(g64(n), 1, 1);
                        cp.set_bind_group(1, &self.bg1, &[c1]);
                        cp.dispatch_workgroups(g64(n), 1, 1);
                        cp.set_pipeline(&pp.apply);
                        cp.dispatch_workgroups(g64(n), 1, 1);
                    }
                }
            }
        }
        if readback {
            enc.copy_buffer_to_buffer(&self.x, 0, &self.staging, 0, (n * 16) as u64);
            enc.copy_buffer_to_buffer(&self.v, 0, &self.staging, (n * 16) as u64, (n * 16) as u64);
            enc.copy_buffer_to_buffer(&self.contact_count, 0, &self.staging, (n * 32) as u64, (n * 4) as u64);
        }
        q.submit(Some(enc.finish()));
        if readback {
            self.read_back(a);
        }
    }

    /// Blocking copy of the staging buffer (filled by the last frame) into the CPU mirror.
    fn read_back(&self, a: &mut SolverArrays) {
        let n = self.n;
        let slice = self.staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        {
            let data = slice.get_mapped_range().expect("map staging");
            let f: &[[f32; 4]] = bytemuck::cast_slice(&data[..n * 32]);
            for i in 0..n {
                a.x[i] = Vec3::new(f[i][0], f[i][1], f[i][2]);
                a.v[i] = Vec3::new(f[n + i][0], f[n + i][1], f[n + i][2]);
            }
            let c: &[u32] = bytemuck::cast_slice(&data[n * 32..n * 36]);
            a.contact_count.copy_from_slice(c);
        }
        self.staging.unmap();
    }

    /// Blocking read of the GPU normals (diagnostics).
    pub fn normals(&self) -> Vec<Vec4> {
        let n = self.n;
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.normals, 0, &self.staging, 0, (n * 16) as u64);
        self.ctx.queue.submit(Some(enc.finish()));
        let slice = self.staging.slice(..(n * 16) as u64);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        let out = {
            let data = slice.get_mapped_range().expect("map staging");
            bytemuck::cast_slice::<u8, [f32; 4]>(&data).iter().map(|v| Vec4::from_array(*v)).collect()
        };
        self.staging.unmap();
        out
    }
}
