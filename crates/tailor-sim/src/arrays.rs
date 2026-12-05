//! Solver state + `SolverArrays::build` (port of Unity `SolverInput` / `SolverArrays.Build`).
//!
//! Constraints are partitioned for the parallel Gauss-Seidel: every pattern piece is cut into strips (along its longer
//! pattern axis) wider than any constraint, so a constraint touches at most two neighbouring strips. Strip interiors are
//! independent; boundaries (k, k+1) with even k are independent of each other, and so are the odd ones: three parallel
//! passes per iteration. Everything else (seam hinges, constraints that fit no block) is solved serially.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::AtomicU32;
use tailor_geom::glam::{Vec2, Vec3, Vec4};

pub const MAX_CONTACTS: usize = 4;

/// Managed description of a cloth system (all garments together).
#[derive(Default, Clone)]
pub struct SolverInput {
    pub x: Vec<Vec3>,
    pub w: Vec<f32>,
    pub friction: Vec<f32>,
    pub thickness: Vec<f32>,
    pub damping: Vec<f32>,
    pub drag: Vec<f32>,
    pub plane: Vec<u8>,
    /// globally unique pattern-piece id per vertex
    pub piece: Vec<i32>,
    /// rest (pattern) position per vertex, metres
    pub pat: Vec<Vec2>,
    /// rest position used only by the self-contact exclusion
    pub contact_pat: Vec<Vec2>,
    pub tris: Vec<u32>,
    pub stretch: Vec<[u32; 2]>,
    pub stretch_rest: Vec<f32>,
    pub stretch_compliance: Vec<f32>,
    /// per edge: not solved, only for strain display / stats (the membrane carries stretch)
    pub stretch_display_only: Vec<bool>,
    pub membrane: Vec<[u32; 3]>,
    pub mem_inv_dm: Vec<[f32; 4]>,
    pub mem_compliance: Vec<[f32; 4]>,
    pub bend: Vec<[u32; 4]>,
    pub bend_k: Vec<[f32; 4]>,
    pub bend_compliance: Vec<f32>,
    pub seams: Vec<[u32; 2]>,
    pub seam_rest: Vec<f32>,
    /// target vertex count of a parallel block (strip of a pattern piece)
    pub vertices_per_block: usize,
    /// contact exclusion distance across seams (m, geodesic through the sewn mesh); 0 = weld 1-ring only
    pub seam_exclusion: f32,
}

pub struct SolverArrays {
    pub n: usize,
    pub x: Vec<Vec3>,
    pub v: Vec<Vec3>,
    pub x_prev: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub w: Vec<f32>,
    pub friction: Vec<f32>,
    pub thickness: Vec<f32>,
    pub damping: Vec<f32>,
    pub drag: Vec<f32>,
    pub plane: Vec<u8>,

    // constraints sorted by block: [interior strips][even boundaries][odd boundaries][leftover]; display-only edges last
    pub stretch_idx: Vec<[u32; 2]>,
    pub stretch_rest: Vec<f32>,
    pub stretch_compliance: Vec<f32>,
    pub bend_idx: Vec<[u32; 4]>,
    pub bend_k: Vec<[f32; 4]>,
    pub bend_compliance: Vec<f32>,
    pub seam_idx: Vec<[u32; 2]>,
    pub seam_rest: Vec<f32>,
    /// per block: stretch range (0,1), bend range (2,3)
    pub blocks: Vec<[u32; 4]>,
    pub n_interior: usize,
    pub n_even: usize,
    pub n_odd: usize,
    pub leftover: [u32; 4],
    pub mem_idx: Vec<[u32; 3]>,
    pub mem_inv_dm: Vec<[f32; 4]>,
    pub mem_compliance: Vec<[f32; 4]>,
    pub mem_blocks: Vec<[u32; 2]>,
    pub mem_leftover: [u32; 2],

    // cloth-cloth contact
    pub tris: Vec<u32>,
    pub piece: Vec<i32>,
    pub pat: Vec<Vec2>,
    pub tri_pat: Vec<Vec3>,
    pub weld: Vec<u32>,
    pub adj_start: Vec<u32>,
    pub adj_list: Vec<u32>,
    pub vt_start: Vec<u32>,
    pub vt_list: Vec<u32>,
    pub tri_radius: f32,
    pub tri_cell_start: Vec<u32>,
    pub tri_cell_entries: Vec<u32>,
    pub tri_sphere: Vec<Vec4>,
    pub contact_tri: Vec<u32>,
    pub contact_count: Vec<u32>,
    pub contact_side: Vec<i8>,
    pub d_point: Vec<f32>,
    /// distance (float bits, positive floats order like their bits) to the nearest foreign point, per triangle
    pub d_tri: Vec<AtomicU32>,
    pub xq: Vec<Vec3>,
    /// velocity of the body surface under each particle (animated body; empty = static body): friction acts relative
    /// to it, so a moving body carries the cloth resting on it
    pub body_vel: Vec<Vec3>,
    /// game cloth (engine style): kinematic anchor per particle blended from `anchor_a` to `anchor_b` with the body
    /// blend; particles with w = 0 follow it exactly, the others stay within `max_dist` of it. Empty = off.
    pub anchor_a: Vec<Vec3>,
    pub anchor_b: Vec<Vec3>,
    pub max_dist: Vec<f32>,
    /// strain limiting (`Simulation::set_strain_limits`): per particle CSR over its fabric edges, (other particle, longest
    /// allowed length). `sl_start` empty = off. `sl_delta` = scratch of the Jacobi pass.
    pub sl_start: Vec<u32>,
    pub sl_list: Vec<(u32, f32)>,
    pub sl_delta: Vec<Vec3>,
    /// per particle 0..1: on the body (within 2 cm, fading out at 5 cm) at the last collision; the displacement bound
    /// follows the body motion that much (`vertex_pass`)
    pub on_body: Vec<f32>,
    /// mean of `body_vel`: the motion of the whole body (root motion), which all the cloth follows
    pub body_vel_mean: Vec3,
    pub bound: Vec<f32>,
    pub impulse: Vec<Vec3>,
    pub corner_w: Vec<Vec4>,
    pub gather_start: Vec<u32>,
    pub gather_list: Vec<u32>,
    pub active_count: Vec<u32>,
    /// seam / junction / weld statistics (diagnostics)
    pub n_welded: usize,
}

fn next_pow2(v: usize) -> usize {
    let mut p = 1;
    while p < v {
        p <<= 1;
    }
    p
}

impl SolverArrays {
    pub fn build(inp: &SolverInput) -> SolverArrays {
        let n = inp.x.len();
        let piece: Vec<i32> = if inp.piece.len() == n { inp.piece.clone() } else { vec![0; n] };
        let pat: Vec<Vec2> = if inp.pat.len() == n { inp.pat.clone() } else { inp.x.iter().map(|p| Vec2::new(p.x, p.z)).collect() };
        let cpat: Vec<Vec2> = if inp.contact_pat.len() == n { inp.contact_pat.clone() } else { pat.clone() };
        let ns = inp.stretch.len();
        let nb = inp.bend.len();
        let vpb = if inp.vertices_per_block == 0 { 192 } else { inp.vertices_per_block };

        // ---------------------------------------------------------------- strips
        let np = piece.iter().copied().max().unwrap_or(0) as usize + 1;
        let mut lo = vec![Vec2::splat(f32::MAX); np];
        let mut hi = vec![Vec2::splat(f32::MIN); np];
        let mut cnt = vec![0usize; np];
        for i in 0..n {
            let p = piece[i] as usize;
            lo[p] = lo[p].min(pat[i]);
            hi[p] = hi[p].max(pat[i]);
            cnt[p] += 1;
        }
        let axis_y: Vec<bool> = (0..np).map(|p| cnt[p] > 0 && hi[p].y - lo[p].y > hi[p].x - lo[p].x).collect();
        let proj = |i: usize| if axis_y[piece[i] as usize] { pat[i].y } else { pat[i].x };
        let mut span = vec![0f32; np];
        for e in &inp.stretch {
            let (a, b) = (e[0] as usize, e[1] as usize);
            if piece[a] == piece[b] {
                let p = piece[a] as usize;
                span[p] = span[p].max((proj(a) - proj(b)).abs());
            }
        }
        for c in 0..nb {
            let q = inp.bend[c];
            if inp.bend_compliance[c] < 0.0 {
                continue;
            }
            let (a, b, c2, d) = (q[0] as usize, q[1] as usize, q[2] as usize, q[3] as usize);
            if piece[a] != piece[b] || piece[a] != piece[c2] || piece[a] != piece[d] {
                continue;
            }
            let a0 = proj(a).min(proj(b)).min(proj(c2).min(proj(d)));
            let a1 = proj(a).max(proj(b)).max(proj(c2).max(proj(d)));
            let p = piece[a] as usize;
            span[p] = span[p].max(a1 - a0);
        }
        let mut strips = vec![0usize; np];
        let mut strip_base = vec![0usize; np];
        let mut width = vec![0f32; np];
        let mut origin = vec![0f32; np];
        let mut total_strips = 0usize;
        for p in 0..np {
            strip_base[p] = total_strips;
            if cnt[p] == 0 {
                strips[p] = 0;
                continue;
            }
            let ext = if axis_y[p] { hi[p].y - lo[p].y } else { hi[p].x - lo[p].x };
            origin[p] = if axis_y[p] { lo[p].y } else { lo[p].x };
            let want = ((cnt[p] as f32 / vpb.max(16) as f32).round_ties_even() as i64).max(1) as usize;
            let fit = if span[p] > 0.0 { ((ext / (span[p] * 1.05)).floor() as i64).max(1) as usize } else { 1 };
            strips[p] = want.min(fit).max(1);
            width[p] = (ext / strips[p] as f32).max(1e-6);
            total_strips += strips[p];
        }
        let strip_of: Vec<i32> = (0..n)
            .map(|i| {
                let p = piece[i] as usize;
                let s = ((proj(i) - origin[p]) / width[p]).floor() as i64;
                (strips[p] as i64 - 1).min(s.max(0)) as i32
            })
            .collect();
        let key = |a: usize, b: usize, c: usize, d: usize| -> i64 {
            let p = piece[a];
            if piece[b] != p || piece[c] != p || piece[d] != p {
                return -1;
            }
            let s0 = strip_of[a].min(strip_of[b]).min(strip_of[c].min(strip_of[d]));
            let s1 = strip_of[a].max(strip_of[b]).max(strip_of[c].max(strip_of[d]));
            let base = strip_base[p as usize] as i64;
            if s0 == s1 {
                return base + s0 as i64;
            }
            if s1 == s0 + 1 {
                return total_strips as i64 + base + s0 as i64;
            }
            -1
        };
        let mut order: Vec<i64> = (0..total_strips as i64).collect();
        let (mut n_even, mut n_odd) = (0usize, 0usize);
        for par in 0..2usize {
            for p in 0..np {
                let mut k = par;
                while k + 1 < strips[p] {
                    order.push((total_strips + strip_base[p] + k) as i64);
                    if par == 0 {
                        n_even += 1;
                    } else {
                        n_odd += 1;
                    }
                    k += 2;
                }
            }
        }
        let slot_of_key: HashMap<i64, usize> = order.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let n_blocks = order.len();
        let slot = |k: i64| -> usize {
            if k >= 0 {
                slot_of_key.get(&k).copied().unwrap_or(n_blocks)
            } else {
                n_blocks
            }
        };

        // lists per block + leftover (n_blocks); display-only edges after
        let mut s_lists: Vec<Vec<usize>> = vec![Vec::new(); n_blocks + 2];
        let mut b_lists: Vec<Vec<usize>> = vec![Vec::new(); n_blocks + 1];
        let mut m_lists: Vec<Vec<usize>> = vec![Vec::new(); n_blocks + 1];
        for c in 0..ns {
            let e = inp.stretch[c];
            if inp.stretch_display_only.get(c).copied().unwrap_or(false) {
                s_lists[n_blocks + 1].push(c);
                continue;
            }
            let k = key(e[0] as usize, e[1] as usize, e[0] as usize, e[1] as usize);
            s_lists[slot(k)].push(c);
        }
        let nmem = inp.membrane.len();
        for c in 0..nmem {
            let t = inp.membrane[c];
            let k = key(t[0] as usize, t[1] as usize, t[2] as usize, t[2] as usize);
            m_lists[slot(k)].push(c);
        }
        let mut mem_idx = Vec::with_capacity(nmem);
        let mut mem_inv_dm = Vec::with_capacity(nmem);
        let mut mem_compliance = Vec::with_capacity(nmem);
        let mut mem_blocks = vec![[0u32; 2]; n_blocks];
        let mut mem_leftover = [0u32; 2];
        for i in 0..=n_blocks {
            let m0 = mem_idx.len() as u32;
            for &c in &m_lists[i] {
                mem_idx.push(inp.membrane[c]);
                mem_inv_dm.push(inp.mem_inv_dm[c]);
                mem_compliance.push(inp.mem_compliance[c]);
            }
            let m1 = mem_idx.len() as u32;
            if i < n_blocks {
                mem_blocks[i] = [m0, m1];
            } else {
                mem_leftover = [m0, m1];
            }
        }
        for c in 0..nb {
            let q = inp.bend[c];
            // seam hinges (negative compliance) are gated per frame: always solved in the coupling pass
            let k = if inp.bend_compliance[c] < 0.0 { -1 } else { key(q[0] as usize, q[1] as usize, q[2] as usize, q[3] as usize) };
            b_lists[slot(k)].push(c);
        }
        let mut stretch_idx = Vec::with_capacity(ns);
        let mut stretch_rest = Vec::with_capacity(ns);
        let mut stretch_compliance = Vec::with_capacity(ns);
        let mut bend_idx = Vec::with_capacity(nb);
        let mut bend_k = Vec::with_capacity(nb);
        let mut bend_compliance = Vec::with_capacity(nb);
        let mut blocks = vec![[0u32; 4]; n_blocks];
        let mut leftover = [0u32; 4];
        for i in 0..=n_blocks {
            let (s0, b0) = (stretch_idx.len() as u32, bend_idx.len() as u32);
            for &c in &s_lists[i] {
                stretch_idx.push(inp.stretch[c]);
                stretch_rest.push(inp.stretch_rest[c]);
                stretch_compliance.push(inp.stretch_compliance[c]);
            }
            for &c in &b_lists[i] {
                bend_idx.push(inp.bend[c]);
                bend_k.push(inp.bend_k.get(c).copied().unwrap_or([0.0; 4]));
                bend_compliance.push(inp.bend_compliance[c]);
            }
            let (s1, b1) = (stretch_idx.len() as u32, bend_idx.len() as u32);
            if i < n_blocks {
                blocks[i] = [s0, s1, b0, b1];
            } else {
                leftover = [s0, s1, b0, b1];
            }
        }
        for &c in &s_lists[n_blocks + 1] {
            stretch_idx.push(inp.stretch[c]);
            stretch_rest.push(inp.stretch_rest[c]);
            stretch_compliance.push(inp.stretch_compliance[c]);
        }

        // ---------------------------------------------------------------- contact topology
        let tris = inp.tris.clone();
        let nt = tris.len() / 3;
        let mut tri_pat = vec![Vec3::ZERO; nt.max(1)];
        let mut tri_r = 0.005f32;
        for t in 0..nt {
            let (a, b, c) = (cpat[tris[t * 3] as usize], cpat[tris[t * 3 + 1] as usize], cpat[tris[t * 3 + 2] as usize]);
            let cen = (a + b + c) / 3.0;
            let r = a.distance(cen).max(b.distance(cen).max(c.distance(cen)));
            tri_pat[t] = Vec3::new(cen.x, cen.y, r);
            tri_r = tri_r.max(r);
        }

        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for s in &inp.seams {
            let a = find(&mut parent, s[0] as usize);
            let b = find(&mut parent, s[1] as usize);
            if a != b {
                parent[a] = b;
            }
        }
        let weld: Vec<u32> = (0..n).map(|i| find(&mut parent, i) as u32).collect();
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
        let add = |adj: &mut Vec<Vec<u32>>, a: u32, b: u32| {
            if a == b {
                return;
            }
            let l = &mut adj[a as usize];
            if !l.contains(&b) {
                l.push(b);
            }
        };
        for t in tris.chunks_exact(3) {
            for k in 0..3 {
                let a = weld[t[k] as usize];
                let b = weld[t[(k + 1) % 3] as usize];
                add(&mut adj, a, b);
                add(&mut adj, b, a);
            }
        }
        if inp.seam_exclusion > 0.0 && !inp.seams.is_empty() {
            add_seam_exclusion(&weld, &tris, &pat, &piece, inp.seam_exclusion, &mut adj);
        }
        let mut adj_start = vec![0u32; n + 1];
        let mut adj_list = Vec::new();
        for i in 0..n {
            adj_start[i] = adj_list.len() as u32;
            adj_list.extend_from_slice(&adj[i]);
        }
        adj_start[n] = adj_list.len() as u32;
        if adj_list.is_empty() {
            adj_list.push(0);
        }

        let mut vt_start = vec![0u32; n + 1];
        for &i in &tris {
            vt_start[i as usize + 1] += 1;
        }
        for i in 0..n {
            vt_start[i + 1] += vt_start[i];
        }
        let mut vt_list = vec![0u32; tris.len().max(1)];
        let mut fill = vec![0u32; n];
        for (t, &i) in tris.iter().enumerate() {
            vt_list[(vt_start[i as usize] + fill[i as usize]) as usize] = (t / 3) as u32;
            fill[i as usize] += 1;
        }

        let k = MAX_CONTACTS;
        let n_welded = (0..n).filter(|&i| weld[i] as usize != i).count();
        SolverArrays {
            n,
            x: inp.x.clone(),
            v: vec![Vec3::ZERO; n],
            x_prev: inp.x.clone(),
            normals: vec![Vec3::new(0.0, 0.0, -1.0); n],
            w: inp.w.clone(),
            friction: inp.friction.clone(),
            thickness: inp.thickness.clone(),
            damping: inp.damping.clone(),
            drag: inp.drag.clone(),
            plane: if inp.plane.len() == n { inp.plane.clone() } else { vec![0; n] },
            stretch_idx,
            stretch_rest,
            stretch_compliance,
            bend_idx,
            bend_k,
            bend_compliance,
            seam_idx: inp.seams.clone(),
            seam_rest: inp.seam_rest.clone(),
            blocks,
            n_interior: total_strips,
            n_even,
            n_odd,
            leftover,
            mem_idx,
            mem_inv_dm,
            mem_compliance,
            mem_blocks,
            mem_leftover,
            tris,
            piece,
            pat: cpat,
            tri_pat,
            weld,
            adj_start,
            adj_list,
            vt_start,
            vt_list,
            tri_radius: tri_r,
            tri_cell_start: vec![0; next_pow2(nt.max(1) * 2) + 1],
            tri_cell_entries: vec![0; nt.max(1)],
            tri_sphere: vec![Vec4::ZERO; nt.max(1)],
            contact_tri: vec![0; n * k],
            contact_count: vec![0; n],
            contact_side: vec![0; n * k],
            d_point: vec![0.0; n],
            d_tri: (0..nt.max(1)).map(|_| AtomicU32::new(0)).collect(),
            xq: inp.x.clone(),
            body_vel: Vec::new(),
            anchor_a: Vec::new(),
            anchor_b: Vec::new(),
            max_dist: Vec::new(),
            sl_start: Vec::new(),
            sl_list: Vec::new(),
            sl_delta: Vec::new(),
            on_body: vec![0.0; n],
            body_vel_mean: Vec3::ZERO,
            bound: vec![0.0; n],
            impulse: vec![Vec3::ZERO; n * k],
            corner_w: vec![Vec4::ZERO; n * k],
            gather_start: vec![0; n + 1],
            gather_list: vec![0; (n * k * 4).max(1)],
            active_count: vec![0; n],
            n_welded,
        }
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
}

#[derive(PartialEq)]
struct HeapItem(f32, u32);
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for HeapItem {
    // min-heap on the distance (BinaryHeap is a max-heap)
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.partial_cmp(&self.0).unwrap_or(Ordering::Equal).then(o.1.cmp(&self.1))
    }
}

/// Metric contact exclusion across seams (port of `SolverArrays.AddSeamExclusion`): every weld id within `r` of a seam
/// (geodesic, through the sewn mesh) gets all weld ids within `r` added to its exclusion list, except those the in-piece
/// pattern test already covers.
fn add_seam_exclusion(weld: &[u32], tris: &[u32], pat: &[Vec2], piece: &[i32], r: f32, adj: &mut [Vec<u32>]) {
    let n = weld.len();
    let mut gsize = vec![0u32; n];
    for i in 0..n {
        gsize[weld[i] as usize] += 1;
    }
    let mut eadj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    let mut e = |i: u32, j: u32| {
        let (a, b) = (weld[i as usize], weld[j as usize]);
        if a == b {
            return;
        }
        let l = pat[i as usize].distance(pat[j as usize]);
        eadj[a as usize].push((b, l));
        eadj[b as usize].push((a, l));
    };
    for t in tris.chunks_exact(3) {
        e(t[0], t[1]);
        e(t[1], t[2]);
        e(t[2], t[0]);
    }
    // distance to the nearest seam (multi-source Dijkstra, cut off at r)
    let mut d_seam = vec![f32::MAX; n];
    let mut heap = BinaryHeap::new();
    for i in 0..n {
        if weld[i] as usize == i && gsize[i] > 1 {
            d_seam[i] = 0.0;
            heap.push(HeapItem(0.0, i as u32));
        }
    }
    while let Some(HeapItem(du, u)) = heap.pop() {
        if du > d_seam[u as usize] {
            continue;
        }
        for &(v, l) in &eadj[u as usize] {
            let dv = du + l;
            if dv < r && dv < d_seam[v as usize] {
                d_seam[v as usize] = dv;
                heap.push(HeapItem(dv, v));
            }
        }
    }
    // local geodesic disks around near-seam weld ids
    let mut dl = vec![f32::MAX; n];
    let mut touched: Vec<u32> = Vec::with_capacity(256);
    for u in 0..n {
        if weld[u] as usize != u || d_seam[u] >= r {
            continue;
        }
        heap.clear();
        touched.clear();
        dl[u] = 0.0;
        touched.push(u as u32);
        heap.push(HeapItem(0.0, u as u32));
        while let Some(HeapItem(da, a)) = heap.pop() {
            if da > dl[a as usize] {
                continue;
            }
            for &(v, l) in &eadj[a as usize] {
                let dv = da + l;
                if dv >= r || dv >= dl[v as usize] {
                    continue;
                }
                if dl[v as usize] == f32::MAX {
                    touched.push(v);
                }
                dl[v as usize] = dv;
                heap.push(HeapItem(dv, v));
            }
        }
        let u_seam = gsize[u] > 1;
        for &v in &touched {
            if v as usize != u {
                let covered = !u_seam && gsize[v as usize] == 1 && piece[u] == piece[v as usize] && pat[u].distance(pat[v as usize]) < r;
                if !covered {
                    let l = &mut adj[u];
                    if !l.contains(&v) {
                        l.push(v);
                    }
                }
            }
            dl[v as usize] = f32::MAX;
        }
    }
}
