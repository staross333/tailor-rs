//! The XPBD frame (port of Unity `ClothSolver.ScheduleFrame` + jobs).
//!
//! Per substep: (1) vertices (parallel): finish the previous substep (displacement bound, body collision + friction,
//! velocity), predict; (2) membrane + edge stretch and Bergou bending, Gauss-Seidel in parallel strip blocks (3 passes);
//! (3) seams, seam hinges and leftovers (serial); (4) cloth-cloth point-triangle contacts with friction (Jacobi with
//! equal-and-opposite scaling). A few times per frame the contacts are re-gathered and every vertex gets an OGC
//! displacement bound (`bound_ratio` x distance to the nearest foreign primitive).

use crate::arrays::{SolverArrays, MAX_CONTACTS};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};
use tailor_body::SdfGrid;
use tailor_geom::glam::{IVec3, Vec3, Vec4};

#[derive(Debug, Clone)]
pub struct StepParams {
    pub dt: f32,
    pub substeps: usize,
    pub iterations: usize,
    pub gravity: Vec3,
    pub wind: Vec3,
    pub extra_damping: f32,
    pub friction_scale: f32,
    pub collision_margin: f32,
    pub seam_compliance: f32,
    /// compressive / tensile stiffness ratio of the fabric (0 or 1 = symmetric)
    pub compression_scale: f32,
    pub self_collision: bool,
    /// cloth-cloth separation (two layers never get closer than this)
    pub cloth_thickness: f32,
    pub cloth_friction: f32,
    /// contact candidates are gathered within thickness + margin
    pub contact_margin: f32,
    pub contact_queries: usize,
    pub bound_ratio: f32,
    /// primitives of one piece closer than this in the flat pattern never collide (m)
    pub rest_exclusion: f32,
    /// stiffness multiplier of the hinges across seams (negative compliance); 0 while seams are open
    pub seam_bend_scale: f32,
    /// speed limit (m/s, 0 = none)
    pub max_speed: f32,
    /// height of the floor (y)
    pub floor_y: f32,
    /// keep the normals at (0,0,-1) instead of the surface normals (reproduces a Unity reference that did not update them)
    pub fixed_normals: bool,
}

impl StepParams {
    pub fn contact_radius(&self) -> f32 {
        self.cloth_thickness + self.contact_margin
    }
}

// ------------------------------------------------------------------------------------------------ shared access
#[derive(Clone, Copy)]
struct XView(*mut Vec3);
unsafe impl Send for XView {}
unsafe impl Sync for XView {}
impl XView {
    #[inline(always)]
    unsafe fn get(&self, i: u32) -> Vec3 {
        *self.0.add(i as usize)
    }
    #[inline(always)]
    unsafe fn set(&self, i: u32, v: Vec3) {
        *self.0.add(i as usize) = v;
    }
}

// ------------------------------------------------------------------------------------------------ body SDF
/// Distance + unit gradient of the body field. Inside the grid: trilinear value and the analytic gradient of the
/// interpolant (Unity `SampleGrad`); outside: the extended sample and a central-difference normal.
#[inline]
pub fn sample_grad(g: &SdfGrid, p: Vec3) -> (f32, Vec3) {
    let dims = g.dims;
    if dims.x >= 2 {
        let u = (p - g.origin) / g.cell;
        let hi = Vec3::new((dims.x - 1) as f32, (dims.y - 1) as f32, (dims.z - 1) as f32);
        if u.x >= 0.0 && u.y >= 0.0 && u.z >= 0.0 && u.x < hi.x && u.y < hi.y && u.z < hi.z {
            let (ix, iy, iz) = (u.x as usize, u.y as usize, u.z as usize);
            let f = u - Vec3::new(ix as f32, iy as f32, iz as f32);
            let sy = dims.x as usize;
            let sz = sy * dims.y as usize;
            let b = ix + iy * sy + iz * sz;
            let d = &g.d;
            let (c000, c100, c010, c110) = (d[b], d[b + 1], d[b + sy], d[b + 1 + sy]);
            let (c001, c101, c011, c111) = (d[b + sz], d[b + 1 + sz], d[b + sy + sz], d[b + 1 + sy + sz]);
            let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
            let (c00, c10, c01, c11) = (lerp(c000, c100, f.x), lerp(c010, c110, f.x), lerp(c001, c101, f.x), lerp(c011, c111, f.x));
            let (c0, c1) = (lerp(c00, c10, f.y), lerp(c01, c11, f.y));
            let dist = lerp(c0, c1, f.z);
            let dx0 = lerp(c100 - c000, c110 - c010, f.y);
            let dx1 = lerp(c101 - c001, c111 - c011, f.y);
            let dy0 = lerp(c010 - c000, c110 - c100, f.x);
            let dy1 = lerp(c011 - c001, c111 - c101, f.x);
            let gr = Vec3::new(lerp(dx0, dx1, f.z), lerp(dy0, dy1, f.z), c1 - c0);
            let l = gr.length();
            return (dist, if l > 1e-9 { gr / l } else { Vec3::Y });
        }
    }
    let d = g.sample(p);
    let gr = g.gradient(p);
    let l = gr.length();
    (d, if l > 1e-9 { gr / l } else { Vec3::Y })
}

/// The body collider over one frame: field `a` (start) blended into `b` (end) as the frame advances from `t0` to `t1`
/// (fractions of the a -> b key interval). Static body: `b` = `a`.
#[derive(Clone, Copy)]
pub struct BodyField<'a> {
    pub a: &'a SdfGrid,
    pub b: &'a SdfGrid,
    pub t0: f32,
    pub t1: f32,
}

impl<'a> BodyField<'a> {
    pub fn fixed(g: &'a SdfGrid) -> Self {
        BodyField { a: g, b: g, t0: 0.0, t1: 0.0 }
    }
    #[inline]
    fn sample(&self, p: Vec3, t: f32) -> (f32, Vec3) {
        if std::ptr::eq(self.a, self.b) || t <= 0.0 {
            return sample_grad(self.a, p);
        }
        if t >= 1.0 {
            return sample_grad(self.b, p);
        }
        let (da, na) = sample_grad(self.a, p);
        let (db, nb) = sample_grad(self.b, p);
        let n = na * (1.0 - t) + nb * t;
        let l = n.length();
        (da + (db - da) * t, if l > 1e-9 { n / l } else { nb })
    }
}

// ------------------------------------------------------------------------------------------------ constraints
#[inline(always)]
unsafe fn solve_distance(x: XView, w: &[f32], i: u32, j: u32, rest: f32, mut alpha: f32, inv_comp: f32) {
    let (wi, wj) = (w[i as usize], w[j as usize]);
    let ws = wi + wj;
    if ws <= 0.0 {
        return;
    }
    let d = x.get(i) - x.get(j);
    let len = d.length();
    if len < 1e-9 {
        return;
    }
    let c = len - rest;
    if c < 0.0 {
        alpha *= inv_comp;
    }
    let dl = -c / (ws + alpha);
    let nrm = d / len;
    x.set(i, x.get(i) + nrm * (dl * wi));
    x.set(j, x.get(j) - nrm * (dl * wj));
}

/// Membrane stretch of one triangle in the fabric frame: weft, warp, shear (strain based dynamics).
#[inline(always)]
unsafe fn solve_membrane(x: XView, w: &[f32], t: [u32; 3], m: [f32; 4], alpha: Vec3, inv_comp: f32) {
    let (w0, w1, w2) = (w[t[0] as usize], w[t[1] as usize], w[t[2] as usize]);
    if w0 + w1 + w2 <= 0.0 {
        return;
    }
    let cu = Vec3::new(-(m[0] + m[2]), m[0], m[2]);
    let cv = Vec3::new(-(m[1] + m[3]), m[1], m[3]);
    let (mut x0, mut x1, mut x2) = (x.get(t[0]), x.get(t[1]), x.get(t[2]));
    // weft
    let mut fu = x0 * cu.x + x1 * cu.y + x2 * cu.z;
    let mut lu = fu.length();
    if lu > 1e-9 {
        let c = lu - 1.0;
        let a = if c < 0.0 { alpha.x * inv_comp } else { alpha.x };
        let den = w0 * cu.x * cu.x + w1 * cu.y * cu.y + w2 * cu.z * cu.z + a;
        let d = fu / lu * (-c / den);
        x0 += d * (w0 * cu.x);
        x1 += d * (w1 * cu.y);
        x2 += d * (w2 * cu.z);
    }
    // warp
    let mut fv = x0 * cv.x + x1 * cv.y + x2 * cv.z;
    let mut lv = fv.length();
    if lv > 1e-9 {
        let c = lv - 1.0;
        let a = if c < 0.0 { alpha.y * inv_comp } else { alpha.y };
        let den = w0 * cv.x * cv.x + w1 * cv.y * cv.y + w2 * cv.z * cv.z + a;
        let d = fv / lv * (-c / den);
        x0 += d * (w0 * cv.x);
        x1 += d * (w1 * cv.y);
        x2 += d * (w2 * cv.z);
    }
    // shear: cos of the angle between the deformed threads
    fu = x0 * cu.x + x1 * cu.y + x2 * cu.z;
    fv = x0 * cv.x + x1 * cv.y + x2 * cv.z;
    lu = fu.length();
    lv = fv.length();
    if lu > 1e-9 && lv > 1e-9 {
        let (nu, nv) = (fu / lu, fv / lv);
        let c = nu.dot(nv);
        let gu = (nv - nu * c) / lu;
        let gv = (nu - nv * c) / lv;
        let g0 = gu * cu.x + gv * cv.x;
        let g1 = gu * cu.y + gv * cv.y;
        let g2 = gu * cu.z + gv * cv.z;
        let den = w0 * g0.length_squared() + w1 * g1.length_squared() + w2 * g2.length_squared() + alpha.z;
        if den > 1e-12 {
            let dl = -c / den;
            x0 += g0 * (w0 * dl);
            x1 += g1 * (w1 * dl);
            x2 += g2 * (w2 * dl);
        }
    }
    x.set(t[0], x0);
    x.set(t[1], x1);
    x.set(t[2], x2);
}

/// Isometric bending (Bergou et al. 2006): C = sum K_i x_i.
#[inline(always)]
unsafe fn solve_bend(x: XView, w: &[f32], q: [u32; 4], k: [f32; 4], alpha: f32) {
    let (w0, w1, w2, w3) = (w[q[0] as usize], w[q[1] as usize], w[q[2] as usize], w[q[3] as usize]);
    let c = x.get(q[0]) * k[0] + x.get(q[1]) * k[1] + x.get(q[2]) * k[2] + x.get(q[3]) * k[3];
    let denom = w0 * k[0] * k[0] + w1 * k[1] * k[1] + w2 * k[2] * k[2] + w3 * k[3] * k[3] + alpha;
    if denom < 1e-12 {
        return;
    }
    let dl = -c / denom;
    x.set(q[0], x.get(q[0]) + dl * (w0 * k[0]));
    x.set(q[1], x.get(q[1]) + dl * (w1 * k[1]));
    x.set(q[2], x.get(q[2]) + dl * (w2 * k[2]));
    x.set(q[3], x.get(q[3]) + dl * (w3 * k[3]));
}

/// Closest point on a triangle as barycentric weights (Ericson 5.1.5).
#[inline]
pub fn closest_bary(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return Vec3::new(1.0, 0.0, 0.0);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return Vec3::new(0.0, 1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let t = d1 / (d1 - d3);
        return Vec3::new(1.0 - t, t, 0.0);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return Vec3::new(0.0, 0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let t = d2 / (d2 - d6);
        return Vec3::new(1.0 - t, 0.0, t);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return Vec3::new(0.0, 1.0 - t, t);
    }
    let denom = 1.0 / (va + vb + vc);
    let (vv, ww) = (vb * denom, vc * denom);
    Vec3::new(1.0 - vv - ww, vv, ww)
}

#[inline]
fn hash_cell(c: IVec3, size: usize) -> usize {
    let h = c.x.wrapping_mul(92837111) ^ c.y.wrapping_mul(689287499) ^ c.z.wrapping_mul(283923481);
    ((h & 0x7fffffff) as usize) % size
}

#[inline]
fn floor3(v: Vec3) -> IVec3 {
    IVec3::new(v.x.floor() as i32, v.y.floor() as i32, v.z.floor() as i32)
}

#[inline]
fn sign0(v: f32) -> f32 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

// ------------------------------------------------------------------------------------------------ vertex job
fn vertex_pass(a: &mut SolverArrays, p: &StepParams, body: &BodyField, bt: f32, h: f32, finish: bool, predict: bool, use_bound: bool) {
    let SolverArrays { x, v, x_prev, normals, w, friction, thickness, damping, drag, plane, xq, bound, body_vel, anchor_a, anchor_b, max_dist, .. } = a;
    let (normals, w, friction, thickness, damping, drag, plane, xq, bound, body_vel, anchor_a, anchor_b, max_dist) =
        (&*normals, &*w, &*friction, &*thickness, &*damping, &*drag, &*plane, &*xq, &*bound, &*body_vel, &*anchor_a, &*anchor_b, &*max_dist);
    let anchored = !anchor_a.is_empty();
    // anchors move with the body blend: (bt - t0) / (t1 - t0) of the way from a to b; at the end of the coming substep
    // for the prediction (pinned particles are placed there)
    let span = body.t1 - body.t0;
    let frac = |t: f32| if span.abs() > 1e-9 { ((t - body.t0) / span).clamp(0.0, 1.0) } else { 1.0 };
    let (f_now, f_next) = (frac(bt), frac(bt + span / p.substeps as f32));
    x.par_iter_mut().zip(v.par_iter_mut()).zip(x_prev.par_iter_mut()).enumerate().for_each(|(i, ((xi_ref, vi_ref), xpi_ref))| {
        let wi = w[i];
        if anchored && finish && wi > 0.0 {
            // max distance from the skinned position (engine "max distance" / Unity Cloth constraint sphere)
            let t = anchor_a[i].lerp(anchor_b[i], f_now);
            let d = *xi_ref - t;
            let l = d.length();
            if l > max_dist[i] {
                *xi_ref = t + d * (max_dist[i] / l.max(1e-9));
            }
        }
        if finish {
            if wi <= 0.0 {
                *vi_ref = Vec3::ZERO;
            } else {
                let mut pos = *xi_ref;
                if use_bound {
                    // displacement bound since the last query
                    let bas = xq[i];
                    let d = pos - bas;
                    let l = d.length();
                    let b = bound[i];
                    if l > b {
                        pos = bas + d * (b / l);
                    }
                }
                // body collision with Coulomb friction relative to the body surface
                let (sd0, nrm) = body.sample(pos, bt);
                let sd = sd0 - thickness[i] - p.collision_margin;
                if sd < 0.0 {
                    pos -= nrm * sd;
                    // slip relative to the body surface (a moving body carries the cloth by friction)
                    let carry = if body_vel.is_empty() { Vec3::ZERO } else { body_vel[i] * h };
                    let dx = pos - *xpi_ref - carry;
                    let dxt = dx - nrm * dx.dot(nrm);
                    let lt = dxt.length();
                    let pen = -sd;
                    let mu = friction[i] * p.friction_scale;
                    if lt < mu * pen {
                        pos -= dxt;
                    } else if lt > 1e-9 {
                        pos -= dxt * (mu * pen / lt);
                    }
                }
                let fy = p.floor_y + thickness[i];
                if pos.y < fy {
                    pos.y = fy;
                    let dx = pos - *xpi_ref;
                    pos.x -= dx.x * 0.8;
                    pos.z -= dx.z * 0.8;
                }
                let pm = plane[i];
                if pm == 2 || (pm == 1 && pos.x < 0.0) {
                    pos.x = 0.0;
                }
                *xi_ref = pos;
                *vi_ref = (pos - *xpi_ref) / h;
            }
        }
        if predict {
            let xi = *xi_ref;
            *xpi_ref = xi;
            if wi <= 0.0 {
                if anchored {
                    *xi_ref = anchor_a[i].lerp(anchor_b[i], f_next);   // skinned: follows the bones
                }
                return;
            }
            let mut vel = *vi_ref + p.gravity * h;
            // quadratic air drag along the surface normal (relative to the wind)
            let nrm = normals[i];
            let vn = (vel - p.wind).dot(nrm);
            vel -= nrm * sign0(vn) * vn.abs().min(drag[i] * vn * vn * h);
            vel *= (1.0 - (damping[i] + p.extra_damping) * h).max(0.0);
            if p.max_speed > 0.0 {
                let sp = vel.length();
                if sp > p.max_speed {
                    vel *= p.max_speed / sp;
                }
            }
            *vi_ref = vel;
            *xi_ref = xi + vel * h;
        }
    });
}

// ------------------------------------------------------------------------------------------------ blocks / coupling
fn block_pass(a: &mut SolverArrays, offset: usize, count: usize, inv_h2: f32, inv_comp: f32, reverse: bool, do_bend: bool) {
    if count == 0 {
        return;
    }
    let xv = XView(a.x.as_mut_ptr());
    let a: &SolverArrays = a;
    (0..count).into_par_iter().for_each(|b| unsafe {
        let r = a.blocks[offset + b];
        let mr = a.mem_blocks[offset + b];
        let w = &a.w[..];
        let mem = |c: usize| {
            let ca = a.mem_compliance[c];
            solve_membrane(xv, w, a.mem_idx[c], a.mem_inv_dm[c], Vec3::new(ca[0], ca[1], ca[2]) * inv_h2, inv_comp)
        };
        let edge = |c: usize| {
            let e = a.stretch_idx[c];
            solve_distance(xv, w, e[0], e[1], a.stretch_rest[c], a.stretch_compliance[c] * inv_h2, inv_comp)
        };
        if !reverse {
            for c in mr[0]..mr[1] {
                mem(c as usize);
            }
            for c in r[0]..r[1] {
                edge(c as usize);
            }
        } else {
            for c in (mr[0]..mr[1]).rev() {
                mem(c as usize);
            }
            for c in (r[0]..r[1]).rev() {
                edge(c as usize);
            }
        }
        if do_bend {
            for c in r[2]..r[3] {
                let c = c as usize;
                solve_bend(xv, w, a.bend_idx[c], a.bend_k[c], a.bend_compliance[c] * inv_h2);
            }
        }
    });
}

/// Seams, seam hinges and the few constraints that fit no block (serial).
fn coupling_pass(a: &mut SolverArrays, p: &StepParams, inv_h2: f32, inv_comp: f32) {
    let xv = XView(a.x.as_mut_ptr());
    let a: &SolverArrays = a;
    let w = &a.w[..];
    unsafe {
        for c in a.mem_leftover[0]..a.mem_leftover[1] {
            let c = c as usize;
            let ca = a.mem_compliance[c];
            solve_membrane(xv, w, a.mem_idx[c], a.mem_inv_dm[c], Vec3::new(ca[0], ca[1], ca[2]) * inv_h2, inv_comp);
        }
        for c in a.leftover[0]..a.leftover[1] {
            let c = c as usize;
            let e = a.stretch_idx[c];
            solve_distance(xv, w, e[0], e[1], a.stretch_rest[c], a.stretch_compliance[c] * inv_h2, inv_comp);
        }
        for c in a.leftover[2]..a.leftover[3] {
            let c = c as usize;
            let mut comp = a.bend_compliance[c];
            if comp < 0.0 {
                // hinge across a seam: faded in once the seam has closed
                if p.seam_bend_scale <= 0.0 {
                    continue;
                }
                comp = -comp / p.seam_bend_scale;
            }
            solve_bend(xv, w, a.bend_idx[c], a.bend_k[c], comp * inv_h2);
        }
        let seam_alpha = p.seam_compliance * inv_h2;
        for c in 0..a.seam_idx.len() {
            let (i, j) = (a.seam_idx[c][0], a.seam_idx[c][1]);
            let (wi, wj) = (w[i as usize], w[j as usize]);
            let ws = wi + wj;
            if ws <= 0.0 {
                continue;
            }
            let d = xv.get(i) - xv.get(j);
            let len = d.length();
            if len < 1e-9 {
                continue;
            }
            let dl = -(len - a.seam_rest[c]) / (ws + seam_alpha);
            let nrm = d / len;
            xv.set(i, xv.get(i) + nrm * (dl * wi));
            xv.set(j, xv.get(j) - nrm * (dl * wj));
        }
    }
}

// ------------------------------------------------------------------------------------------------ contacts
fn tri_hash(a: &mut SolverArrays, cell_size: f32, init_d: u32) {
    let nt = a.tris.len() / 3;
    let size = a.tri_cell_start.len() - 1;
    let inv = 1.0 / cell_size;
    a.tri_cell_start.iter_mut().for_each(|c| *c = 0);
    for t in 0..nt {
        let (pa, pb, pc) = (a.x[a.tris[t * 3] as usize], a.x[a.tris[t * 3 + 1] as usize], a.x[a.tris[t * 3 + 2] as usize]);
        let cen = (pa + pb + pc) / 3.0;
        let r = (pa - cen).length_squared().max((pb - cen).length_squared().max((pc - cen).length_squared())).sqrt();
        a.tri_sphere[t] = Vec4::new(cen.x, cen.y, cen.z, r);
        a.d_tri[t].store(init_d, Ordering::Relaxed);
        a.tri_cell_start[hash_cell(floor3(cen * inv), size)] += 1;
    }
    let mut acc = 0u32;
    for i in 0..size {
        acc += a.tri_cell_start[i];
        a.tri_cell_start[i] = acc;
    }
    a.tri_cell_start[size] = acc;
    for t in 0..nt {
        let s = a.tri_sphere[t];
        let h = hash_cell(floor3(Vec3::new(s.x, s.y, s.z) * inv), size);
        a.tri_cell_start[h] -= 1;
        let at = a.tri_cell_start[h] as usize;
        a.tri_cell_entries[at] = t as u32;
    }
}

/// Per particle: the nearest foreign triangles within the contact radius (+ side), the distance to the nearest foreign
/// triangle and (atomically) each triangle's distance to its nearest foreign particle.
fn contact_query(a: &mut SolverArrays, cell_size: f32, radius: f32, rest_exclusion: f32) {
    let SolverArrays { x, w, tris, weld, adj_start, adj_list, piece, pat, tri_pat, tri_cell_start, tri_cell_entries, tri_sphere, contact_tri, contact_side, contact_count, d_point, d_tri, .. } =
        a;
    let (x, w, tris, weld, adj_start, adj_list, piece, pat, tri_pat, tri_cell_start, tri_cell_entries, tri_sphere, d_tri) = (
        &*x, &*w, &*tris, &*weld, &*adj_start, &*adj_list, &*piece, &*pat, &*tri_pat, &*tri_cell_start, &*tri_cell_entries, &*tri_sphere, &*d_tri,
    );
    let size = tri_cell_start.len() - 1;
    contact_tri
        .par_chunks_mut(MAX_CONTACTS)
        .zip(contact_side.par_chunks_mut(MAX_CONTACTS))
        .zip(contact_count.par_iter_mut())
        .zip(d_point.par_iter_mut())
        .enumerate()
        .for_each(|(p, (((ct, cs), cc), dp))| {
            let xp = x[p];
            let wp = weld[p];
            let pp = piece[p];
            let pr = pat[p];
            let movable = w[p] > 0.0;
            let c0 = floor3(xp / cell_size);
            let mut cnt = 0usize;
            let mut best_d = [f32::MAX; MAX_CONTACTS];
            let mut dmin = radius;
            let near = |a: u32, b: u32| -> bool {
                if a == b {
                    return true;
                }
                let (s, e) = (adj_start[a as usize] as usize, adj_start[a as usize + 1] as usize);
                adj_list[s..e].contains(&b)
            };
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let hsh = hash_cell(c0 + IVec3::new(dx, dy, dz), size);
                        for k in tri_cell_start[hsh] as usize..tri_cell_start[hsh + 1] as usize {
                            let t = tri_cell_entries[k] as usize;
                            let sph = tri_sphere[t];
                            let sc = Vec3::new(sph.x, sph.y, sph.z);
                            if (xp - sc).length_squared() >= (radius + sph.w) * (radius + sph.w) {
                                continue;
                            }
                            let (ia, ib, ic) = (tris[t * 3] as usize, tris[t * 3 + 1] as usize, tris[t * 3 + 2] as usize);
                            if piece[ia] == pp {
                                let tp = tri_pat[t];
                                if pr.distance(tp.truncate()) < rest_exclusion + tp.z {
                                    continue;
                                }
                            }
                            if near(wp, weld[ia]) || near(wp, weld[ib]) || near(wp, weld[ic]) {
                                continue;
                            }
                            if !movable && w[ia] <= 0.0 && w[ib] <= 0.0 && w[ic] <= 0.0 {
                                continue;
                            }
                            let (pa, pb, pc) = (x[ia], x[ib], x[ic]);
                            let bc = closest_bary(xp, pa, pb, pc);
                            let q = pa * bc.x + pb * bc.y + pc * bc.z;
                            let d2 = (xp - q).length_squared();
                            if d2 >= radius * radius {
                                continue;
                            }
                            let d = d2.sqrt();
                            dmin = dmin.min(d);
                            d_tri[t].fetch_min(d.to_bits(), Ordering::Relaxed);
                            // keep the nearest MAX_CONTACTS
                            let slot = if cnt < MAX_CONTACTS {
                                cnt += 1;
                                cnt - 1
                            } else {
                                let mut worst = 0;
                                for s in 1..MAX_CONTACTS {
                                    if best_d[s] > best_d[worst] {
                                        worst = s;
                                    }
                                }
                                if d2 >= best_d[worst] {
                                    continue;
                                }
                                worst
                            };
                            best_d[slot] = d2;
                            let nrm = (pb - pa).cross(pc - pa);
                            ct[slot] = t as u32;
                            cs[slot] = if (xp - q).dot(nrm) >= 0.0 { 1 } else { -1 };
                        }
                    }
                }
            }
            *cc = cnt as u32;
            *dp = dmin;
        });
}

fn bound_pass(a: &mut SolverArrays, ratio: f32) {
    let SolverArrays { x, d_point, d_tri, vt_start, vt_list, xq, bound, .. } = a;
    let (x, d_point, d_tri, vt_start, vt_list) = (&*x, &*d_point, &*d_tri, &*vt_start, &*vt_list);
    xq.par_iter_mut().zip(bound.par_iter_mut()).enumerate().for_each(|(i, (xq, bound))| {
        let mut d = d_point[i];
        for k in vt_start[i] as usize..vt_start[i + 1] as usize {
            d = d.min(f32::from_bits(d_tri[vt_list[k] as usize].load(Ordering::Relaxed)));
        }
        *bound = ratio * d;
        *xq = x[i];
    });
}

/// Per vertex list of (contact slot * 4 + corner) it takes part in, for the parallel gather.
fn gather_build(a: &mut SolverArrays) {
    let n = a.n;
    let k = MAX_CONTACTS;
    let SolverArrays { tris, contact_tri, contact_count, gather_start, gather_list, .. } = a;
    gather_start.iter_mut().for_each(|g| *g = 0);
    for p in 0..n {
        let cnt = contact_count[p] as usize;
        if cnt == 0 {
            continue;
        }
        gather_start[p + 1] += cnt as u32;
        for s in 0..cnt {
            let t = contact_tri[p * k + s] as usize * 3;
            gather_start[tris[t] as usize + 1] += 1;
            gather_start[tris[t + 1] as usize + 1] += 1;
            gather_start[tris[t + 2] as usize + 1] += 1;
        }
    }
    for i in 0..n {
        gather_start[i + 1] += gather_start[i];
    }
    // fill using gather_start[i] as a cursor, then shift back
    for p in 0..n {
        let cnt = contact_count[p] as usize;
        for s in 0..cnt {
            let slot = (p * k + s) as u32;
            let t = contact_tri[slot as usize] as usize * 3;
            let mut put = |v: usize, code: u32| {
                gather_list[gather_start[v] as usize] = code;
                gather_start[v] += 1;
            };
            put(p, slot * 4);
            put(tris[t] as usize, slot * 4 + 1);
            put(tris[t + 1] as usize, slot * 4 + 2);
            put(tris[t + 2] as usize, slot * 4 + 3);
        }
    }
    for i in (1..=n).rev() {
        gather_start[i] = gather_start[i - 1];
    }
    gather_start[0] = 0;
}

/// Point-triangle proximity as XPBD inequality constraints, evaluated in parallel (Jacobi): each contact stores its
/// correction. Coulomb friction from the normal correction.
fn contact_solve(a: &mut SolverArrays, thickness: f32, friction: f32) {
    let SolverArrays { x, x_prev, w, tris, contact_tri, contact_side, contact_count, impulse, corner_w, .. } = a;
    let (x, x_prev, w, tris, contact_tri, contact_side, contact_count) = (&*x, &*x_prev, &*w, &*tris, &*contact_tri, &*contact_side, &*contact_count);
    impulse.par_chunks_mut(MAX_CONTACTS).zip(corner_w.par_chunks_mut(MAX_CONTACTS)).enumerate().for_each(|(p, (imp, cw))| {
        let cnt = contact_count[p] as usize;
        let wp = w[p];
        for k in 0..cnt {
            imp[k] = Vec3::ZERO;
            let slot = p * MAX_CONTACTS + k;
            let t = contact_tri[slot] as usize * 3;
            let (ia, ib, ic) = (tris[t] as usize, tris[t + 1] as usize, tris[t + 2] as usize);
            let (wa, wb, wc) = (w[ia], w[ib], w[ic]);
            let (xp, pa, pb, pc) = (x[p], x[ia], x[ib], x[ic]);
            let bc = closest_bary(xp, pa, pb, pc);
            let q = pa * bc.x + pb * bc.y + pc * bc.z;
            let diff = xp - q;
            let (dir, dist);
            if bc.min_element() > 1e-4 {
                let nrm = (pb - pa).cross(pc - pa);
                let nl = nrm.length();
                if nl < 1e-12 {
                    continue;
                }
                dir = nrm / nl * contact_side[slot] as f32;
                dist = diff.dot(dir);
            } else {
                dist = diff.length();
                if dist < 1e-9 {
                    continue;
                }
                dir = diff / dist;
            }
            let c = dist - thickness;
            if c >= 0.0 {
                continue;
            }
            let denom = wp + wa * bc.x * bc.x + wb * bc.y * bc.y + wc * bc.z * bc.z;
            if denom <= 0.0 {
                continue;
            }
            let dl = -c / denom;
            // friction: relative tangential motion this substep, clamped by mu * normal correction
            let rel = (xp - x_prev[p]) - ((pa - x_prev[ia]) * bc.x + (pb - x_prev[ib]) * bc.y + (pc - x_prev[ic]) * bc.z);
            let tng = rel - dir * rel.dot(dir);
            let lt = tng.length();
            let lim = friction * (-c);
            let fr = if lt <= lim {
                tng
            } else if lt > 1e-9 {
                tng * (lim / lt)
            } else {
                Vec3::ZERO
            };
            imp[k] = dir * dl - fr / denom;
            cw[k] = Vec4::new(1.0, -bc.x, -bc.y, -bc.z);
        }
    });
}

fn contact_apply(a: &mut SolverArrays) {
    let SolverArrays { x, w, tris, contact_tri, impulse, corner_w, gather_start, gather_list, active_count, .. } = a;
    let (w, tris, contact_tri, impulse, corner_w, gather_start, gather_list) = (&*w, &*tris, &*contact_tri, &*impulse, &*corner_w, &*gather_start, &*gather_list);
    // number of active (non-zero) contacts each particle takes part in
    active_count.par_iter_mut().enumerate().for_each(|(i, ac)| {
        let mut c = 0;
        for g in gather_start[i] as usize..gather_start[i + 1] as usize {
            let imp = impulse[(gather_list[g] >> 2) as usize];
            if imp.x != 0.0 || imp.y != 0.0 || imp.z != 0.0 {
                c += 1;
            }
        }
        *ac = c;
    });
    let active_count = &*active_count;
    // each contact is scaled by 1 / (largest active count among its four particles): equal and opposite
    x.par_iter_mut().enumerate().for_each(|(i, xi)| {
        let (g0, g1) = (gather_start[i] as usize, gather_start[i + 1] as usize);
        if g0 == g1 {
            return;
        }
        let wi = w[i];
        if wi <= 0.0 {
            return;
        }
        let mut dx = Vec3::ZERO;
        for g in g0..g1 {
            let e = gather_list[g];
            let (slot, corner) = ((e >> 2) as usize, (e & 3) as usize);
            let imp = impulse[slot];
            if imp.x == 0.0 && imp.y == 0.0 && imp.z == 0.0 {
                continue;
            }
            let t = contact_tri[slot] as usize * 3;
            let nmax = active_count[slot / MAX_CONTACTS]
                .max(active_count[tris[t] as usize])
                .max(active_count[tris[t + 1] as usize].max(active_count[tris[t + 2] as usize]));
            dx += imp * (corner_w[slot][corner] / nmax.max(1) as f32);
        }
        *xi += dx * wi;
    });
}

// ------------------------------------------------------------------------------------------------ frame
/// Advance one frame (`substeps` XPBD steps of `dt / substeps`).
pub fn run_frame(a: &mut SolverArrays, p: &StepParams, body: &BodyField) {
    // body blend at the end of substep s
    let bt = |s: usize| body.t0 + (body.t1 - body.t0) * (s as f32 / p.substeps as f32);
    let h = p.dt / p.substeps as f32;
    let sc = p.self_collision && !a.tris.is_empty();
    let every = ((p.substeps as f32 / p.contact_queries.max(1) as f32).ceil() as usize).max(1);
    let r = p.contact_radius();
    let inv_h2 = 1.0 / (h * h);
    let inv_comp = 1.0 / (if p.compression_scale <= 0.0 { 1.0 } else { p.compression_scale }).clamp(1e-4, 1.0);
    let cell = r + a.tri_radius * 1.5;
    let ratio = p.bound_ratio.clamp(0.05, 0.49);
    let iters = p.iterations.max(1);
    let (n_int, n_even, n_odd) = (a.n_interior, a.n_even, a.n_odd);
    for s in 0..p.substeps {
        let q = sc && s % every == 0;
        vertex_pass(a, p, body, bt(s), h, s > 0, !q, sc);
        if q {
            tri_hash(a, cell, r.to_bits());
            contact_query(a, cell, r, p.rest_exclusion);
            bound_pass(a, ratio);
            gather_build(a);
            vertex_pass(a, p, body, bt(s), h, false, true, sc);
        }
        for it in 0..iters {
            let reverse = (it & 1) == 1;
            let do_bend = it == iters - 1;
            block_pass(a, 0, n_int, inv_h2, inv_comp, reverse, do_bend);
            block_pass(a, n_int, n_even, inv_h2, inv_comp, reverse, do_bend);
            block_pass(a, n_int + n_even, n_odd, inv_h2, inv_comp, reverse, do_bend);
        }
        coupling_pass(a, p, inv_h2, inv_comp);
        if sc {
            contact_solve(a, p.cloth_thickness, p.cloth_friction);
            contact_apply(a);
        }
    }
    vertex_pass(a, p, body, bt(p.substeps), h, true, false, sc);
}

/// Surface normals (port of the normal part of `MeshDataJob`): area weighted vertex normals; where the faces of a vertex
/// cancel (folds, flagged creases) all incident faces are oriented away from the vertical axis instead; closed seams
/// share one normal.
pub fn update_normals(a: &mut SolverArrays, crease: &[bool]) {
    let n = a.n;
    let mut nrm = vec![Vec3::ZERO; n];
    let mut sum_len = vec![0f32; n];
    for t in a.tris.chunks_exact(3) {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let fnrm = (a.x[i1] - a.x[i0]).cross(a.x[i2] - a.x[i0]);
        nrm[i0] += fnrm;
        nrm[i1] += fnrm;
        nrm[i2] += fnrm;
        let fl = fnrm.length();
        sum_len[i0] += fl;
        sum_len[i1] += fl;
        sum_len[i2] += fl;
    }
    let mut coh = vec![1f32; n];
    for i in 0..n {
        coh[i] = if sum_len[i] > 1e-12 { nrm[i].length() / sum_len[i] } else { 1.0 };
        if crease.len() == n && crease[i] {
            coh[i] = 0.0;
        }
    }
    let mut alt = vec![Vec3::ZERO; n];
    for t in a.tris.chunks_exact(3) {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if coh[i0] >= 0.5 && coh[i1] >= 0.5 && coh[i2] >= 0.5 {
            continue;
        }
        let fnrm = (a.x[i1] - a.x[i0]).cross(a.x[i2] - a.x[i0]);
        let cen = (a.x[i0] + a.x[i1] + a.x[i2]) / 3.0;
        let s = if fnrm.dot(Vec3::new(cen.x, 0.0, cen.z)) < 0.0 { -1.0 } else { 1.0 };
        for &i in &[i0, i1, i2] {
            if coh[i] < 0.5 {
                alt[i] += fnrm * s;
            }
        }
    }
    for i in 0..n {
        let mut nn = nrm[i];
        if coh[i] < 0.5 {
            nn = alt[i];
        }
        let l = nn.length();
        a.normals[i] = if l > 1e-12 { nn / l } else { Vec3::new(0.0, 0.0, -1.0) };
    }
    for s in 0..a.seam_idx.len() {
        let (ia, ib) = (a.seam_idx[s][0] as usize, a.seam_idx[s][1] as usize);
        if (a.x[ia] - a.x[ib]).length_squared() > 0.006 * 0.006 {
            continue;
        }
        let nn = a.normals[ia] + a.normals[ib];
        let l = nn.length();
        let nn = if l > 1e-6 { nn / l } else { a.normals[ia] };
        a.normals[ia] = nn;
        a.normals[ib] = nn;
    }
}

#[allow(dead_code)]
fn _unused(_: AtomicU32) {}
