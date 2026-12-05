// GPU XPBD cloth solver (wgpu / WGSL): the same model as `solver.rs` (the CPU path) and the same parallel decomposition
// as the Unity GPU solver (TailorClothSolver.compute):
//
//  - every pattern piece is cut into strips (`SolverArrays::build`); strips of one pass share no particle. Each strip is
//    ONE work-group running Gauss-Seidel over locally coloured constraints, with group barriers between colours. A
//    substep is k_vertex -> k_blocks x3 (interior, even, odd boundaries) -> k_coupling (seams + leftovers, one group,
//    coloured) -> k_contact x2 + k_apply (cloth-cloth, Jacobi with equal-and-opposite scaling, fixed-point atomics).
//  - body: SDF grid(s), trilinear distance + analytic gradient, Coulomb friction relative to the body surface.
//  - cloth-cloth: spatial hash of triangle centroids (linked lists per cell), point-triangle contacts with side,
//    conservative per-vertex displacement bounds (OGC) refreshed at each query.

const K_CONTACTS: u32 = 4u;
const FIXED_SCALE: f32 = 67108864.0;   // 2^26 per metre: 1.5e-8 m resolution, +-32 m range
const NONE: u32 = 0xffffffffu;
const BLOCK_THREADS: u32 = 64u;
const COUPLING_THREADS: u32 = 256u;

struct Frame {
    gravity: vec3f, h: f32,
    wind: vec3f, extra_damping: f32,
    ga_origin: vec3f, ga_cell: f32,
    ga_dims: vec4i,
    gb_origin: vec3f, gb_cell: f32,
    gb_dims: vec4i,
    friction_scale: f32, collision_margin: f32, seam_alpha: f32, inv_comp: f32,
    inv_h2: f32, cloth_thickness: f32, cloth_friction: f32, radius: f32,
    bound_ratio: f32, rest_exclusion: f32, cell_size: f32, seam_bend: f32,
    max_speed: f32, floor_y: f32, n: u32, nt: u32,
    hash_mask: u32, use_bound: u32, has_body_vel: u32, anchored: u32,
    coupling_color0: u32, coupling_colors: u32, has_b: u32, seam_repair_step: f32,
    layer_split: u32, bvm_x: f32, bvm_y: f32, bvm_z: f32,   // bvm = mean body velocity (root motion)
}

// cloth resting on the arms (layer 3) and cloth of the other layers do not collide with each other (layer_split): they
// collide with different body parts, so where an arm presses its sleeve against the torso panel the two would be pushed
// through each other by the body anyway (a pinch); the contacts would fight the body every substep and blow up.
fn layers_split(a: u32, b: u32) -> bool {
    if (F.layer_split == 0u) { return false; }
    return (((a >> 3u) & 3u) == 3u) != (((b >> 3u) & 3u) == 3u);
}

const BODY_OFF: u32 = 4u;   // Plane flag: seam repair, the particle ignores the body (low 2 bits = symmetry plane mode)
                            // bits 3-4: body collision layer (solver.rs LAYER_SHIFT)
const NO_CONTACT: u32 = 32u; // Plane flag: tangle release, no cloth-cloth contacts for this particle / its triangles

struct Pass {
    body_t: f32, f_now: f32, f_next: f32, finish: u32,
    predict: u32, block_offset: u32, reverse: u32, do_bend: u32,
    contact_pass: u32, pad0: u32, pad1: u32, pad2: u32,
}

// stretch: idx (a, b, -1, -1), c = (compliance, rest) | seam: (a, b, -2, seam) | membrane: (a, b, c, -3), k = inverse
// rest matrix, c = (weft, warp, shear) compliance | bending: (a, b, c, d), k = weights, c.x = compliance (< 0: seam hinge)
struct Con { idx: vec4i, k: vec4f, c: vec4f, }

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read_write> X: array<vec4f>;        // xyz, inverse mass
@group(0) @binding(2) var<storage, read_write> V: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> XPrev: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> XQ: array<vec4f>;       // position at the last query, bound
@group(0) @binding(5) var<storage, read_write> Normals: array<vec4f>;
@group(0) @binding(6) var<storage, read> VP: array<vec4f>;             // friction, thickness, damping, drag
@group(0) @binding(7) var<storage, read> Plane: array<u32>;
@group(0) @binding(8) var<storage, read> Cons: array<Con>;
@group(0) @binding(9) var<storage, read> Colors: array<vec2u>;         // first constraint, count
@group(0) @binding(10) var<storage, read> Blocks: array<vec4u>;        // first colour, stretch colours, bend colours
@group(0) @binding(11) var<storage, read> SeamRest: array<f32>;
@group(0) @binding(12) var<storage, read> Tris: array<u32>;
@group(0) @binding(13) var<storage, read> TriPat: array<vec4f>;        // rest centroid xy, rest radius, piece (bits)
@group(0) @binding(14) var<storage, read> PatP: array<vec4f>;          // rest xy, piece (bits), weld (bits)
@group(0) @binding(15) var<storage, read> AdjStart: array<u32>;
@group(0) @binding(16) var<storage, read> AdjList: array<u32>;
@group(0) @binding(17) var<storage, read> VtStart: array<u32>;
@group(0) @binding(18) var<storage, read> VtList: array<u32>;
@group(0) @binding(19) var<storage, read_write> TriSphere: array<vec4f>;
@group(0) @binding(20) var<storage, read_write> CellHead: array<atomic<u32>>;
@group(0) @binding(21) var<storage, read_write> TriNext: array<u32>;
@group(0) @binding(22) var<storage, read_write> ContactTri: array<i32>; // (triangle + 1) * side
@group(0) @binding(23) var<storage, read_write> ContactCount: array<u32>;
@group(0) @binding(24) var<storage, read_write> DTri: array<atomic<u32>>;
@group(0) @binding(25) var<storage, read_write> DPoint: array<f32>;
@group(0) @binding(26) var<storage, read_write> Accum: array<atomic<i32>>; // per vertex: correction xyz, count
@group(0) @binding(27) var<storage, read> BodyVel: array<vec4f>;
@group(0) @binding(28) var<storage, read> AnchorA: array<vec4f>;      // xyz, max distance
@group(0) @binding(29) var<storage, read> AnchorB: array<vec4f>;
@group(0) @binding(30) var<storage, read> StrainAdj: array<vec2u>;  // [0..=n]: (first entry, 0); entries (other, max length bits)
@group(1) @binding(0) var<uniform> P: Pass;
@group(2) @binding(0) var<storage, read> GridA: array<f32>;
@group(2) @binding(1) var<storage, read> GridB: array<f32>;

// ------------------------------------------------------------------------------------------------ body SDF
fn grid_at(which: u32, i: i32) -> f32 {
    if (which == 0u) { return GridA[i]; }
    return GridB[i];
}

// Trilinear sample; outside the grid the value of the nearest border cell plus the distance to the box (SdfGrid::sample).
fn grid_sample(which: u32, p: vec3f) -> f32 {
    var origin = F.ga_origin; var cell = F.ga_cell; var dims = F.ga_dims.xyz;
    if (which != 0u) { origin = F.gb_origin; cell = F.gb_cell; dims = F.gb_dims.xyz; }
    let q = (p - origin) / cell;
    let maxq = max(vec3f(dims - vec3i(1)), vec3f(0.0));
    let qc = clamp(q, vec3f(0.0), maxq);
    let outside = length(q - qc) * cell;
    let i = min(vec3i(floor(qc)), max(dims - vec3i(2), vec3i(0)));
    let f = qc - vec3f(i);
    let j = min(i + vec3i(1), dims - vec3i(1));
    let sy = dims.x;
    let sz = dims.x * dims.y;
    let c000 = grid_at(which, i.x + i.y * sy + i.z * sz);
    let c100 = grid_at(which, j.x + i.y * sy + i.z * sz);
    let c010 = grid_at(which, i.x + j.y * sy + i.z * sz);
    let c110 = grid_at(which, j.x + j.y * sy + i.z * sz);
    let c001 = grid_at(which, i.x + i.y * sy + j.z * sz);
    let c101 = grid_at(which, j.x + i.y * sy + j.z * sz);
    let c011 = grid_at(which, i.x + j.y * sy + j.z * sz);
    let c111 = grid_at(which, j.x + j.y * sy + j.z * sz);
    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z) + outside;
}

// Distance + unit gradient (solver.rs sample_grad): inside the grid the analytic gradient of the trilinear interpolant,
// outside the extended sample and a central-difference normal.
// `layer`: collision layer stacked in the grid (dims.w layers; a missing layer reads layer 0). Outside the grid: layer 0.
fn grid_grad(which: u32, p: vec3f, layer: i32) -> vec4f {
    var origin = F.ga_origin; var cell = F.ga_cell; var dims4 = F.ga_dims;
    if (which != 0u) { origin = F.gb_origin; cell = F.gb_cell; dims4 = F.gb_dims; }
    let dims = dims4.xyz;
    if (dims.x >= 2) {
        let u = (p - origin) / cell;
        let hi = vec3f(dims - vec3i(1));
        if (all(u >= vec3f(0.0)) && all(u < hi)) {
            let i = vec3i(u);
            let f = u - vec3f(i);
            let sy = dims.x;
            let sz = dims.x * dims.y;
            var lo = 0;
            if (layer < dims4.w) { lo = layer * sz * dims.z; }
            let b = i.x + i.y * sy + i.z * sz + lo;
            let c000 = grid_at(which, b);
            let c100 = grid_at(which, b + 1);
            let c010 = grid_at(which, b + sy);
            let c110 = grid_at(which, b + 1 + sy);
            let c001 = grid_at(which, b + sz);
            let c101 = grid_at(which, b + 1 + sz);
            let c011 = grid_at(which, b + sy + sz);
            let c111 = grid_at(which, b + 1 + sy + sz);
            let c00 = mix(c000, c100, f.x);
            let c10 = mix(c010, c110, f.x);
            let c01 = mix(c001, c101, f.x);
            let c11 = mix(c011, c111, f.x);
            let c0 = mix(c00, c10, f.y);
            let c1 = mix(c01, c11, f.y);
            let d = mix(c0, c1, f.z);
            let dx0 = mix(c100 - c000, c110 - c010, f.y);
            let dx1 = mix(c101 - c001, c111 - c011, f.y);
            let dy0 = mix(c010 - c000, c110 - c100, f.x);
            let dy1 = mix(c011 - c001, c111 - c101, f.x);
            let gr = vec3f(mix(dx0, dx1, f.z), mix(dy0, dy1, f.z), c1 - c0);
            let l = length(gr);
            if (l > 1e-9) { return vec4f(d, gr / l); }
            return vec4f(d, 0.0, 1.0, 0.0);
        }
    }
    let d = grid_sample(which, p);
    let gr = vec3f(
        grid_sample(which, p + vec3f(cell, 0.0, 0.0)) - grid_sample(which, p - vec3f(cell, 0.0, 0.0)),
        grid_sample(which, p + vec3f(0.0, cell, 0.0)) - grid_sample(which, p - vec3f(0.0, cell, 0.0)),
        grid_sample(which, p + vec3f(0.0, 0.0, cell)) - grid_sample(which, p - vec3f(0.0, 0.0, cell)));
    let l = length(gr);
    if (l > 1e-9) { return vec4f(d, gr / l); }
    return vec4f(d, 0.0, 1.0, 0.0);
}

// body field at blend t: A, B, or both blended (BodyField::sample)
fn body_sample(p: vec3f, t: f32, layer: i32) -> vec4f {
    if (F.has_b == 0u || t <= 0.0) { return grid_grad(0u, p, layer); }
    if (t >= 1.0) { return grid_grad(1u, p, layer); }
    let a = grid_grad(0u, p, layer);
    let b = grid_grad(1u, p, layer);
    let n = a.yzw * (1.0 - t) + b.yzw * t;
    let l = length(n);
    var nn = b.yzw;
    if (l > 1e-9) { nn = n / l; }
    return vec4f(a.x + (b.x - a.x) * t, nn);
}

// ------------------------------------------------------------------------------------------------ vertices
@compute @workgroup_size(64)
fn k_normals(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= F.n) { return; }
    var n = vec3f(0.0);
    for (var k = VtStart[i]; k < VtStart[i + 1u]; k++) {
        let t = VtList[k] * 3u;
        let a = X[Tris[t]].xyz;
        n += cross(X[Tris[t + 1u]].xyz - a, X[Tris[t + 2u]].xyz - a);
    }
    let l = length(n);
    var nn = vec3f(0.0, 0.0, -1.0);
    if (l > 1e-12) { nn = n / l; }
    Normals[i] = vec4f(nn, 0.0);
}

// finish the previous substep (anchor max distance, displacement bound, body + floor collision with friction, velocity)
// and/or predict the next one
@compute @workgroup_size(64)
fn k_vertex(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= F.n) { return; }
    var xi = X[i];
    let wi = xi.w;
    let vp = VP[i];
    let anchored = F.anchored != 0u;
    if (P.finish != 0u) {
        if (anchored && wi > 0.0) {
            let a = AnchorA[i];
            let t = mix(a.xyz, AnchorB[i].xyz, P.f_now);
            let d = xi.xyz - t;
            let l = length(d);
            if (l > a.w) { xi = vec4f(t + d * (a.w / max(l, 1e-9)), wi); }
        }
        if (wi <= 0.0) {
            V[i] = vec4f(0.0);
        } else {
            var pos = xi.xyz;
            let xprev = XPrev[i].xyz;
            if (F.use_bound != 0u) {
                let q = XQ[i];
                let d = pos - q.xyz;
                let l = length(d);
                if (l > q.w) { pos = q.xyz + d * (q.w / l); }
            }
            let flags = Plane[i];
            var s = vec4f(1e9, 0.0, 1.0, 0.0);
            if ((flags & BODY_OFF) == 0u) { s = body_sample(pos, P.body_t, i32((flags >> 3u) & 3u)); }
            let sd = s.x - vp.y - F.collision_margin;
            if (sd < 0.0) {
                let nrm = s.yzw;
                pos -= nrm * sd;
                var carry = vec3f(0.0);
                if (F.has_body_vel != 0u) { carry = BodyVel[i].xyz * F.h; }
                let dx = pos - xprev - carry;
                let dxt = dx - nrm * dot(dx, nrm);
                let lt = length(dxt);
                let pen = -sd;
                let mu = vp.x * F.friction_scale;
                if (lt < mu * pen) { pos -= dxt; } else if (lt > 1e-9) { pos -= dxt * (mu * pen / lt); }
            }
            let fy = F.floor_y + vp.y;
            if (pos.y < fy) {
                pos.y = fy;
                let dx = pos - xprev;
                pos.x -= dx.x * 0.8;
                pos.z -= dx.z * 0.8;
            }
            let pm = flags & 3u;
            if (pm == 2u || (pm == 1u && pos.x < 0.0)) { pos.x = 0.0; }
            xi = vec4f(pos, wi);
            // w = on-body weight (solver.rs on_body_weight): how much the displacement bound follows the body
            V[i] = vec4f((pos - xprev) / F.h, clamp((0.05 - s.x) / 0.03, 0.0, 1.0));
        }
        X[i] = xi;
    }
    if (P.predict != 0u) {
        XPrev[i] = xi;
        // displacement bound relative to the body under the particle (solver.rs vertex_pass): cloth carried by a walking
        // body must not be held back by the bound
        if (F.use_bound != 0u && F.has_body_vel != 0u) {
            let q = XQ[i];
            let m = vec3f(F.bvm_x, F.bvm_y, F.bvm_z);
            XQ[i] = vec4f(q.xyz + (m + (BodyVel[i].xyz - m) * V[i].w) * F.h, q.w);
        }
        if (wi <= 0.0) {
            if (anchored) { X[i] = vec4f(mix(AnchorA[i].xyz, AnchorB[i].xyz, P.f_next), wi); }
            return;
        }
        var vel = V[i].xyz + F.gravity * F.h;
        // quadratic air drag along the surface normal (relative to the wind)
        let nrm = Normals[i].xyz;
        let vn = dot(vel - F.wind, nrm);
        vel -= nrm * sign(vn) * min(abs(vn), vp.w * vn * vn * F.h);
        vel *= max(1.0 - (vp.z + F.extra_damping) * F.h, 0.0);
        if (F.max_speed > 0.0) {
            let sp = length(vel);
            if (sp > F.max_speed) { vel *= F.max_speed / sp; }
        }
        V[i] = vec4f(vel, 0.0);
        X[i] = vec4f(xi.xyz + vel * F.h, wi);
    }
}

// ------------------------------------------------------------------------------------------------ constraints
fn solve_membrane(c: Con) {
    let i0 = u32(c.idx.x); let i1 = u32(c.idx.y); let i2 = u32(c.idx.z);
    let p0 = X[i0]; let p1 = X[i1]; let p2 = X[i2];
    let w0 = p0.w; let w1 = p1.w; let w2 = p2.w;
    if (w0 + w1 + w2 <= 0.0) { return; }
    let m = c.k;
    let cu = vec3f(-(m.x + m.z), m.x, m.z);
    let cv = vec3f(-(m.y + m.w), m.y, m.w);
    var x0 = p0.xyz; var x1 = p1.xyz; var x2 = p2.xyz;
    // weft
    var fu = x0 * cu.x + x1 * cu.y + x2 * cu.z;
    var lu = length(fu);
    if (lu > 1e-9) {
        let C = lu - 1.0;
        var a = c.c.x * F.inv_h2;
        if (C < 0.0) { a *= F.inv_comp; }
        let den = w0 * cu.x * cu.x + w1 * cu.y * cu.y + w2 * cu.z * cu.z + a;
        let d = fu / lu * (-C / den);
        x0 += d * (w0 * cu.x); x1 += d * (w1 * cu.y); x2 += d * (w2 * cu.z);
    }
    // warp
    var fv = x0 * cv.x + x1 * cv.y + x2 * cv.z;
    var lv = length(fv);
    if (lv > 1e-9) {
        let C = lv - 1.0;
        var a = c.c.y * F.inv_h2;
        if (C < 0.0) { a *= F.inv_comp; }
        let den = w0 * cv.x * cv.x + w1 * cv.y * cv.y + w2 * cv.z * cv.z + a;
        let d = fv / lv * (-C / den);
        x0 += d * (w0 * cv.x); x1 += d * (w1 * cv.y); x2 += d * (w2 * cv.z);
    }
    // shear: cos of the angle between the deformed threads
    fu = x0 * cu.x + x1 * cu.y + x2 * cu.z;
    fv = x0 * cv.x + x1 * cv.y + x2 * cv.z;
    lu = length(fu);
    lv = length(fv);
    if (lu > 1e-9 && lv > 1e-9) {
        let nu = fu / lu; let nv = fv / lv;
        let C = dot(nu, nv);
        let gu = (nv - nu * C) / lu;
        let gv = (nu - nv * C) / lv;
        let g0 = gu * cu.x + gv * cv.x;
        let g1 = gu * cu.y + gv * cv.y;
        let g2 = gu * cu.z + gv * cv.z;
        let den = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + c.c.z * F.inv_h2;
        if (den > 1e-12) {
            let dl = -C / den;
            x0 += g0 * (w0 * dl); x1 += g1 * (w1 * dl); x2 += g2 * (w2 * dl);
        }
    }
    X[i0] = vec4f(x0, w0); X[i1] = vec4f(x1, w1); X[i2] = vec4f(x2, w2);
}

fn solve_con(ci: u32) {
    let c = Cons[ci];
    if (c.idx.w == -3) { solve_membrane(c); return; }
    if (c.idx.z < 0) {
        // stretch (soft in compression) or seam (idx.z = -2, rest per frame)
        let ia = u32(c.idx.x); let ib = u32(c.idx.y);
        var a = X[ia]; var b = X[ib];
        let ws = a.w + b.w;
        if (ws <= 0.0) { return; }
        let d = a.xyz - b.xyz;
        let len = length(d);
        if (len < 1e-9) { return; }
        var C: f32;
        var alpha: f32;
        var cap = 1e9;
        if (c.idx.z == -2) {
            let rest = SeamRest[u32(c.idx.w)];
            C = len - max(rest, 0.0);
            alpha = F.seam_alpha;
            // rest < 0: seam under repair (split by a limb), closes at a capped speed
            if (rest < 0.0) { cap = F.seam_repair_step / ws; }
        } else {
            C = len - c.c.y;
            alpha = c.c.x * F.inv_h2;
            if (C < 0.0) { alpha *= F.inv_comp; }
        }
        let dl = clamp(-C / (ws + alpha), -cap, cap);
        let n = d / len;
        X[ia] = vec4f(a.xyz + n * (dl * a.w), a.w);
        X[ib] = vec4f(b.xyz - n * (dl * b.w), b.w);
        return;
    }
    // isometric bending (Bergou et al. 2006): C = sum K_i x_i; negative compliance = hinge across a seam (gated)
    var compliance = c.c.x;
    if (compliance < 0.0) {
        if (F.seam_bend <= 0.0) { return; }
        compliance = -compliance / F.seam_bend;
    }
    let i0 = u32(c.idx.x); let i1 = u32(c.idx.y); let i2 = u32(c.idx.z); let i3 = u32(c.idx.w);
    let x0 = X[i0]; let x1 = X[i1]; let x2 = X[i2]; let x3 = X[i3];
    let K = c.k;
    let C = x0.xyz * K.x + x1.xyz * K.y + x2.xyz * K.z + x3.xyz * K.w;
    let den = x0.w * K.x * K.x + x1.w * K.y * K.y + x2.w * K.z * K.z + x3.w * K.w * K.w + compliance * F.inv_h2;
    if (den < 1e-12) { return; }
    let dl = -C / den;
    X[i0] = vec4f(x0.xyz + dl * (x0.w * K.x), x0.w);
    X[i1] = vec4f(x1.xyz + dl * (x1.w * K.y), x1.w);
    X[i2] = vec4f(x2.xyz + dl * (x2.w * K.z), x2.w);
    X[i3] = vec4f(x3.xyz + dl * (x3.w * K.w), x3.w);
}

// One work-group per block (strip of a pattern piece); blocks of one pass share no particle. Inside the block the
// constraints are coloured: each colour in parallel, colours in sequence (Gauss-Seidel).
@compute @workgroup_size(64)
fn k_blocks(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3u) {
    let b = Blocks[P.block_offset + wg.x];
    let ns = b.y;
    var nb = 0u;
    if (P.do_bend != 0u) { nb = b.z; }
    for (var k = 0u; k < ns + nb; k++) {
        var ci = k;
        if (P.reverse != 0u && k < ns) { ci = ns - 1u - k; }
        let r = Colors[b.x + ci];
        for (var j = lid; j < r.y; j += BLOCK_THREADS) { solve_con(r.x + j); }
        storageBarrier();
    }
}

// leftovers + seam hinges + seams, coloured, one group
@compute @workgroup_size(256)
fn k_coupling(@builtin(local_invocation_index) lid: u32) {
    for (var c = 0u; c < F.coupling_colors; c++) {
        let r = Colors[F.coupling_color0 + c];
        for (var j = lid; j < r.y; j += COUPLING_THREADS) { solve_con(r.x + j); }
        storageBarrier();
    }
}

// ------------------------------------------------------------------------------------------------ spatial hash
fn hash_cell(c: vec3i) -> u32 {
    let h = (c.x * 92837111) ^ (c.y * 689287499) ^ (c.z * 283923481);
    return u32(h & 0x7fffffff) & F.hash_mask;
}

@compute @workgroup_size(256)
fn k_hash_clear(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x > F.hash_mask) { return; }
    atomicStore(&CellHead[gid.x], NONE);
}

@compute @workgroup_size(64)
fn k_tri_sphere(@builtin(global_invocation_id) gid: vec3u) {
    let t = gid.x;
    if (t >= F.nt) { return; }
    let a = X[Tris[t * 3u]].xyz;
    let b = X[Tris[t * 3u + 1u]].xyz;
    let c = X[Tris[t * 3u + 2u]].xyz;
    let cen = (a + b + c) / 3.0;
    let r = sqrt(max(dot(a - cen, a - cen), max(dot(b - cen, b - cen), dot(c - cen, c - cen))));
    TriSphere[t] = vec4f(cen, r);
    atomicStore(&DTri[t], bitcast<u32>(F.radius));
    let h = hash_cell(vec3i(floor(cen / F.cell_size)));
    TriNext[t] = atomicExchange(&CellHead[h], t);
}

// ------------------------------------------------------------------------------------------------ contacts
fn closest_bary(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec3f {
    let ab = b - a; let ac = c - a; let ap = p - a;
    let d1 = dot(ab, ap); let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return vec3f(1.0, 0.0, 0.0); }
    let bp = p - b;
    let d3 = dot(ab, bp); let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return vec3f(0.0, 1.0, 0.0); }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { let t = d1 / (d1 - d3); return vec3f(1.0 - t, t, 0.0); }
    let cp = p - c;
    let d5 = dot(ab, cp); let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return vec3f(0.0, 0.0, 1.0); }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { let t = d2 / (d2 - d6); return vec3f(1.0 - t, 0.0, t); }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return vec3f(0.0, 1.0 - t, t);
    }
    let denom = 1.0 / (va + vb + vc);
    let vv = vb * denom; let ww = vc * denom;
    return vec3f(1.0 - vv - ww, vv, ww);
}

fn near(a: u32, b: u32) -> bool {
    if (a == b) { return true; }
    for (var k = AdjStart[a]; k < AdjStart[a + 1u]; k++) {
        if (AdjList[k] == b) { return true; }
    }
    return false;
}

// Per particle: the nearest foreign triangles within the contact radius (+ side), the distance to the nearest foreign
// triangle and (atomically) each triangle's distance to its nearest foreign particle.
@compute @workgroup_size(64)
fn k_query(@builtin(global_invocation_id) gid: vec3u) {
    let p = gid.x;
    if (p >= F.n) { return; }
    let xp4 = X[p];
    let xp = xp4.xyz;
    let pp = PatP[p];
    let my_piece = bitcast<i32>(pp.z);
    let my_weld = bitcast<u32>(pp.w);
    let movable = xp4.w > 0.0;
    let c0 = vec3i(floor(xp / F.cell_size));
    let r = F.radius;
    var dmin = r;
    var cnt = 0u;
    var best = array<f32, 4>(3.4e38, 3.4e38, 3.4e38, 3.4e38);
    let base = p * K_CONTACTS;
    if ((Plane[p] & NO_CONTACT) != 0u) {
        ContactCount[p] = 0u;
        DPoint[p] = dmin;
        return;
    }
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                var t = atomicLoad(&CellHead[hash_cell(c0 + vec3i(dx, dy, dz))]);
                loop {
                    if (t == NONE) { break; }
                    let cur = t;
                    t = TriNext[cur];
                    let sph = TriSphere[cur];
                    let dc = xp - sph.xyz;
                    let rr = r + sph.w;
                    if (dot(dc, dc) >= rr * rr) { continue; }
                    let ia = Tris[cur * 3u]; let ib = Tris[cur * 3u + 1u]; let ic = Tris[cur * 3u + 2u];
                    if (layers_split(Plane[p], Plane[ia])) { continue; }
                    if (((Plane[ia] | Plane[ib] | Plane[ic]) & NO_CONTACT) != 0u) { continue; }
                    let tp = TriPat[cur];
                    if (bitcast<i32>(tp.w) == my_piece && distance(pp.xy, tp.xy) < F.rest_exclusion + tp.z) { continue; }
                    if (near(my_weld, bitcast<u32>(PatP[ia].w)) || near(my_weld, bitcast<u32>(PatP[ib].w)) ||
                        near(my_weld, bitcast<u32>(PatP[ic].w))) { continue; }
                    let a4 = X[ia]; let b4 = X[ib]; let c4 = X[ic];
                    if (!movable && a4.w <= 0.0 && b4.w <= 0.0 && c4.w <= 0.0) { continue; }
                    let bc = closest_bary(xp, a4.xyz, b4.xyz, c4.xyz);
                    let q = a4.xyz * bc.x + b4.xyz * bc.y + c4.xyz * bc.z;
                    let diff = xp - q;
                    let d2 = dot(diff, diff);
                    if (d2 >= r * r) { continue; }
                    let d = sqrt(d2);
                    dmin = min(dmin, d);
                    atomicMin(&DTri[cur], bitcast<u32>(d));
                    // keep the nearest K_CONTACTS
                    var slot = cnt;
                    if (cnt < K_CONTACTS) {
                        cnt += 1u;
                    } else {
                        var worst = 0u;
                        for (var s = 1u; s < K_CONTACTS; s++) { if (best[s] > best[worst]) { worst = s; } }
                        if (d2 >= best[worst]) { continue; }
                        slot = worst;
                    }
                    best[slot] = d2;
                    let nrm = cross(b4.xyz - a4.xyz, c4.xyz - a4.xyz);
                    var side = 1;
                    if (dot(diff, nrm) < 0.0) { side = -1; }
                    ContactTri[base + slot] = (i32(cur) + 1) * side;
                }
            }
        }
    }
    ContactCount[p] = cnt;
    DPoint[p] = dmin;
}

// conservative displacement bound: ratio * distance to the nearest foreign primitive (as point and as triangle corner)
@compute @workgroup_size(64)
fn k_bound(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= F.n) { return; }
    var d = DPoint[i];
    for (var k = VtStart[i]; k < VtStart[i + 1u]; k++) { d = min(d, bitcast<f32>(atomicLoad(&DTri[VtList[k]]))); }
    XQ[i] = vec4f(X[i].xyz, F.bound_ratio * d);
}

fn acc_add(v: u32, d: vec3f) {
    let q = vec3i(round(d * FIXED_SCALE));
    let o = v * 4u;
    if (q.x != 0) { atomicAdd(&Accum[o], q.x); }
    if (q.y != 0) { atomicAdd(&Accum[o + 1u], q.y); }
    if (q.z != 0) { atomicAdd(&Accum[o + 2u], q.z); }
}

// Point-triangle proximity as XPBD inequality constraints with Coulomb friction, Jacobi. Pass 0 counts the active
// contacts of every particle; pass 1 adds each contact's correction scaled by 1 / (largest count among its four
// particles) on both sides (equal and opposite).
@compute @workgroup_size(64)
fn k_contact(@builtin(global_invocation_id) gid: vec3u) {
    let p = gid.x;
    if (p >= F.n) { return; }
    let cnt = ContactCount[p];
    if (cnt == 0u) { return; }
    let xp4 = X[p];
    let xp = xp4.xyz;
    let wp = xp4.w;
    let xpp = XPrev[p].xyz;
    for (var k = 0u; k < cnt; k++) {
        let code = ContactTri[p * K_CONTACTS + k];
        var side = 1.0;
        if (code < 0) { side = -1.0; }
        let t = u32(abs(code) - 1);
        let ia = Tris[t * 3u]; let ib = Tris[t * 3u + 1u]; let ic = Tris[t * 3u + 2u];
        let a4 = X[ia]; let b4 = X[ib]; let c4 = X[ic];
        let pa = a4.xyz; let pb = b4.xyz; let pc = c4.xyz;
        let bc = closest_bary(xp, pa, pb, pc);
        let q = pa * bc.x + pb * bc.y + pc * bc.z;
        let diff = xp - q;
        var dir: vec3f;
        var dist: f32;
        if (min(bc.x, min(bc.y, bc.z)) > 1e-4) {
            let nrm = cross(pb - pa, pc - pa);
            let nl = length(nrm);
            if (nl < 1e-12) { continue; }
            dir = nrm / nl * side;
            dist = dot(diff, dir);
        } else {
            dist = length(diff);
            if (dist < 1e-9) { continue; }
            dir = diff / dist;
        }
        let C = dist - F.cloth_thickness;
        if (C >= 0.0) { continue; }
        let denom = wp + a4.w * bc.x * bc.x + b4.w * bc.y * bc.y + c4.w * bc.z * bc.z;
        if (denom <= 0.0) { continue; }
        if (P.contact_pass == 0u) {
            atomicAdd(&Accum[p * 4u + 3u], 1);
            atomicAdd(&Accum[ia * 4u + 3u], 1);
            atomicAdd(&Accum[ib * 4u + 3u], 1);
            atomicAdd(&Accum[ic * 4u + 3u], 1);
            continue;
        }
        let nmax = max(max(atomicLoad(&Accum[p * 4u + 3u]), atomicLoad(&Accum[ia * 4u + 3u])),
                       max(atomicLoad(&Accum[ib * 4u + 3u]), atomicLoad(&Accum[ic * 4u + 3u])));
        let inv_n = 1.0 / f32(max(nmax, 1));
        let dl = -C / denom;
        // friction: relative tangential motion this substep, clamped by mu * normal correction
        let rel = (xp - xpp) - ((pa - XPrev[ia].xyz) * bc.x + (pb - XPrev[ib].xyz) * bc.y + (pc - XPrev[ic].xyz) * bc.z);
        let tng = rel - dir * dot(rel, dir);
        let lt = length(tng);
        let lim = F.cloth_friction * (-C);
        var fr = vec3f(0.0);
        if (lt <= lim) { fr = tng; } else if (lt > 1e-9) { fr = tng * (lim / lt); }
        let imp = (dir * dl - fr / denom) * inv_n;
        if (wp > 0.0) { acc_add(p, imp * wp); }
        if (a4.w > 0.0) { acc_add(ia, -imp * (a4.w * bc.x)); }
        if (b4.w > 0.0) { acc_add(ib, -imp * (b4.w * bc.y)); }
        if (c4.w > 0.0) { acc_add(ic, -imp * (c4.w * bc.z)); }
    }
}

// strain limiting (solver.rs strain_limit_pass): every particle averages the corrections of its overstretched fabric
// edges and leaves them in its own accumulator (k_apply adds them)
@compute @workgroup_size(64)
fn k_strain(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= F.n) { return; }
    let xi4 = X[i];
    let wi = xi4.w;
    if (wi <= 0.0) { return; }
    var sum = vec3f(0.0);
    var c = 0u;
    for (var k = StrainAdj[i].x; k < StrainAdj[i + 1u].x; k++) {
        let e = StrainAdj[k];
        let xj = X[e.x];
        let d = xj.xyz - xi4.xyz;
        let l = length(d);
        let lmax = bitcast<f32>(e.y);
        if (l > lmax) {
            sum += d * ((l - lmax) / l * wi / (wi + xj.w));
            c += 1u;
        }
    }
    if (c == 0u) { return; }
    let q = vec3i(round(sum / f32(c) * FIXED_SCALE));
    let o = i * 4u;
    atomicStore(&Accum[o], q.x);
    atomicStore(&Accum[o + 1u], q.y);
    atomicStore(&Accum[o + 2u], q.z);
    atomicStore(&Accum[o + 3u], 1);
}

// apply the summed (already scaled) contact corrections and clear the accumulators
@compute @workgroup_size(64)
fn k_apply(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= F.n) { return; }
    let o = i * 4u;
    if (atomicLoad(&Accum[o + 3u]) == 0) { return; }
    let d = vec3f(f32(atomicLoad(&Accum[o])), f32(atomicLoad(&Accum[o + 1u])), f32(atomicLoad(&Accum[o + 2u]))) / FIXED_SCALE;
    atomicStore(&Accum[o], 0);
    atomicStore(&Accum[o + 1u], 0);
    atomicStore(&Accum[o + 2u], 0);
    atomicStore(&Accum[o + 3u], 0);
    let xi = X[i];
    X[i] = vec4f(xi.xyz + d, xi.w);
}
