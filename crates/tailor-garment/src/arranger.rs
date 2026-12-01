//! Arrangement of flat pieces around the body (port of Unity `StudioArranger`, garment-CAD "arrangement points"):
//! front / back pieces are wrapped on a shell around the torso whose girth at every height is a bit larger than the
//! pieces themselves, so they start with open gaps at the side seams. Sleeves are wrapped on a cylinder around each
//! arm. Pieces with pressed fold lines (pleats, collar roll, cuffs) are placed already folded. The solver then pulls
//! the seams closed.
//!
//! The arranger works in **studio space** (see `bodyshape`): front = -Z, side A = +X, exactly as in Unity. `place`
//! returns studio positions; [`crate::arrange`] converts them to world space with `BodyShape::frame`.

use crate::bodyshape::{BodyShape, SOLE_Y};
use crate::poly::{self, Rect};
use crate::unity::*;
use std::collections::HashMap;
use std::f32::consts::PI;
use tailor_geom::glam::{Vec2, Vec3};
use tailor_pattern::{Placement, SGarment, SPiece};

const TABLE: usize = 256;
/// Radial distance between stacked layers of a pre-folded piece (cm).
const LAYER_CM: f32 = 1.0 * 0.35;
/// Radial gap kept between this garment's shell and the inner garment's (cm).
const LAYER_GAP_CM: f32 = 1.0;

fn ellipse(a: f32, b: f32) -> f32 {
    PI * (3.0 * (a + b) - ((3.0 * a + b) * (a + 3.0 * b)).sqrt())
}

/// x range of a polygon along the horizontal line at height y (cm).
fn range_at(poly: &[Vec2], y: f32) -> Option<(f32, f32)> {
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        if (a.y - y) * (b.y - y) > 0.0 || approximately(a.y, b.y) && !approximately(a.y, y) {
            continue;
        }
        let t = if (b.y - a.y).abs() < 1e-6 { 0.0 } else { (y - a.y) / (b.y - a.y) };
        let x = lerp(a.x, b.x, clamp01(t));
        lo = lo.min(x);
        hi = hi.max(x);
    }
    (hi > lo).then_some((lo, hi))
}

/// x where the polyline crosses height y (fold lines run top to bottom).
fn cross_at(pl: &[Vec2], y: f32) -> f32 {
    for i in 0..pl.len().saturating_sub(1) {
        let (a, b) = (pl[i], pl[i + 1]);
        if (a.y - y) * (b.y - y) > 0.0 {
            continue;
        }
        let t = if (b.y - a.y).abs() < 1e-6 { 0.0 } else { (y - a.y) / (b.y - a.y) };
        return lerp(a.x, b.x, clamp01(t));
    }
    // outside the line's height range: extend its nearest end vertically
    let e = if (pl[0].y - y).abs() < (pl[pl.len() - 1].y - y).abs() { pl[0] } else { pl[pl.len() - 1] };
    e.x
}

/// x range of an outline at height y, clamped into the outline's height range.
fn span_at(o: &[Vec2], y: f32) -> (f32, f32) {
    let (mut ymin, mut ymax) = (f32::MAX, f32::MIN);
    for v in o {
        ymin = ymin.min(v.y);
        ymax = ymax.max(v.y);
    }
    let y = clamp(y, ymin + 0.05, ymax - 0.05);
    range_at(o, y).unwrap_or((0.0, 0.0))
}

pub struct StudioArranger<'a> {
    body: &'a BodyShape,
    pieces: Vec<&'a SPiece>,
    index: HashMap<&'a str, usize>,
    bounds: Vec<Rect>,
    y_min: f32,
    y_max: f32,
    girth: Vec<f32>,
    // collar ring (neckline) data, cm
    neck_y: f32,
    neck_front_y: f32,
    neck_back_y: f32,
    ring_a: f32,
    ring_bf: f32,
    ring_bb: f32,
    pants_front: Option<Vec<Vec2>>,
    pants_back: Option<Vec<Vec2>>,
    arc_tables: HashMap<i32, Vec<f32>>,
}

impl<'a> StudioArranger<'a> {
    /// `inner`: the garment worn under this one (e.g. the skirt under a shirt): where both are at the same height this
    /// garment's shell stays outside the inner one's, so the layers start in the right order.
    pub fn new(body: &'a BodyShape, g: &'a SGarment, inner: Option<&StudioArranger<'_>>) -> StudioArranger<'a> {
        let mut a = Self::base(body, g);
        if let Some(inner) = inner {
            let mut changed = false;
            for r in 0..a.girth.len() {
                let y = a.y_min + r as f32;
                if y < inner.y_min || y > inner.y_max {
                    continue;
                }
                let need = inner.girth_at(y) + 2.0 * PI * LAYER_GAP_CM;
                if need > a.girth[r] {
                    a.girth[r] = need;
                    changed = true;
                }
            }
            if changed {
                a.smooth(4);
            }
        }
        a
    }

    fn smooth(&mut self, passes: usize) {
        let rows = self.girth.len();
        for _ in 0..passes {
            for r in 1..rows.saturating_sub(1) {
                self.girth[r] = self.girth[r].max(0.5 * (self.girth[r - 1] + self.girth[r + 1]));
            }
        }
    }

    fn base(body: &'a BodyShape, g: &'a SGarment) -> StudioArranger<'a> {
        let mut pieces = Vec::new();
        let mut index = HashMap::new();
        let mut bounds = Vec::new();
        let mut outlines: Vec<Vec<Vec2>> = Vec::new();
        let (mut y_min, mut y_max) = (f32::MAX, f32::MIN);
        let (mut pants_front, mut pants_back) = (None, None);
        for p in &g.pieces {
            index.insert(p.id.as_str(), pieces.len());
            pieces.push(p);
            let o = p.outline();
            let b = poly::bounds(&o);
            bounds.push(b);
            if p.place == Placement::PantsFrontA {
                pants_front = Some(o.clone());
            }
            if p.place == Placement::PantsBackA {
                pants_back = Some(o.clone());
            }
            if p.place == Placement::Front || p.place == Placement::Back {
                y_min = y_min.min(b.y_min);
                y_max = y_max.max(b.y_max());
            }
            outlines.push(o);
        }
        if y_min > y_max {
            y_min = 0.0;
            y_max = 1.0;
        }
        let rows = ceil_to_int(y_max - y_min) as usize + 1;
        let mut girth = vec![0.0f32; rows];
        let mut clear = 0.0f32;
        for p in &pieces {
            if p.place == Placement::Front || p.place == Placement::Back {
                clear = clear.max(p.clearance);
            }
        }
        for r in 0..rows {
            let y = y_min + r as f32;
            // per placement: union of the pieces' x ranges (two front halves add up; band + panel overlap)
            let (mut f_lo, mut f_hi, mut b_lo, mut b_hi) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
            for (pi, p) in pieces.iter().enumerate() {
                if p.place != Placement::Front && p.place != Placement::Back {
                    continue;
                }
                // widest extent within +-8 cm: curved hems / necklines must not pinch the shell
                let mut dy = -8.0f32;
                while dy <= 8.0 {
                    if let Some((lo, hi)) = range_at(&outlines[pi], y + dy) {
                        if p.place == Placement::Front {
                            f_lo = f_lo.min(lo);
                            f_hi = f_hi.max(hi);
                        } else {
                            b_lo = b_lo.min(lo);
                            b_hi = b_hi.max(hi);
                        }
                    }
                    dy += 1.0;
                }
            }
            let front = if f_hi > f_lo { f_hi - f_lo } else { 0.0 };
            let back = if b_hi > b_lo { b_hi - b_lo } else { 0.0 };
            let rad = body.torso_radii_at(y);
            let body_g = ellipse(rad.x * 100.0 + clear, rad.y * 100.0 + clear);
            // small side gaps: a garment that starts nearly closed cannot slide off while its seams zip
            girth[r] = body_g.max(1.06 * (front + back) + 3.0);
        }
        let mut a = StudioArranger {
            body,
            pieces,
            index,
            bounds,
            y_min,
            y_max,
            girth,
            neck_y: 0.0,
            neck_front_y: 0.0,
            neck_back_y: 0.0,
            ring_a: 0.0,
            ring_bf: 0.0,
            ring_bb: 0.0,
            pants_front,
            pants_back,
            arc_tables: HashMap::new(),
        };
        // smooth the girth so the shell has no steps
        a.smooth(4);

        // neckline ring for collars: through the shoulder-neck points, the front neck and the back neck
        let (mut nw, mut front_depth, back_depth) = (7.5f32, 7.0f32, 1.8f32);
        for p in &a.pieces {
            if p.place == Placement::Front && !p.pts.is_empty() {
                // the front neckline's top corner and lowest point (blouse halves / full fronts)
                let (mut top, mut low) = (f32::MIN, f32::MAX);
                for q in &p.pts {
                    if q.p.y > top {
                        top = q.p.y;
                        nw = q.p.x.abs();
                    }
                }
                for q in &p.pts {
                    if q.p.x.abs() < 0.01 && q.p.y > 20.0 {
                        low = low.min(q.p.y);
                    }
                }
                if low < top {
                    front_depth = top - low;
                }
            }
        }
        a.neck_y = body.neck_cm;
        a.neck_front_y = a.neck_y - front_depth;
        a.neck_back_y = a.neck_y - back_depth;
        a.ring_a = nw + 0.8;
        a.ring_bf = body.torso_radii_at(a.neck_front_y).y * 100.0 + 0.8;
        a.ring_bb = body.torso_radii_at(a.neck_back_y).y * 100.0 + 1.2;
        a
    }

    /// Highest torso level the shell wrap follows (above it the shoulders narrow): underarm + 8 cm.
    fn shell_top(&self) -> f32 {
        (self.body.joint_a().y - self.body.waist_y) * 100.0 - 1.0
    }
    fn shell_bottom(&self) -> f32 {
        if self.body.separate_legs {
            -110.0
        } else {
            -58.0
        }
    }

    pub fn girth_at(&self, y: f32) -> f32 {
        let f = clamp(y - self.y_min, 0.0, self.girth.len() as f32 - 1.001);
        let i = f as usize;
        lerp(self.girth[i], self.girth[(i + 1).min(self.girth.len() - 1)], f - i as f32)
    }

    pub fn y_range(&self) -> (f32, f32) {
        (self.y_min, self.y_max)
    }

    /// Point on an ellipse with the body's aspect ratio at height y, scaled to girth `p` (cm), by arc from centre front
    /// (increasing towards side A), pushed out by `extra_cm`.
    fn wrap_g(&mut self, arc_cm: f32, y_cm: f32, p: f32, extra_cm: f32) -> Vec3 {
        let yc = clamp(y_cm, self.shell_bottom(), self.shell_top());
        let rad = self.body.torso_radii_at(yc);
        let cz = self.body.torso_cz_at(yc); // the measured depth centre (Unity: a constant 8 mm), so the back of a body
                                            // whose torso sits behind the axis is not cut
        let (mut a, mut b) = (rad.x, rad.y);
        let s = p * 0.01 / ellipse(a, b);
        a *= s;
        b *= s;
        let th = self.angle_at_arc(a, b, repeat(arc_cm * 0.01, p * 0.01));
        let e = extra_cm * 0.01;
        Vec3::new((a + e) * th.sin(), self.body.waist_y + y_cm * 0.01, -(b + e) * th.cos() + cz)
    }

    // cumulative polyline arc of the ellipse (1, b/a) per aspect ratio: arcs scale with a, so one table serves every size
    fn angle_at_arc(&mut self, a: f32, b: f32, arc: f32) -> f32 {
        if a < 1e-7 {
            return 0.0;
        }
        let key = round_to_int(b / a * 10000.0);
        let cum = self.arc_tables.entry(key).or_insert_with(|| {
            let rb = key as f32 / 10000.0;
            let mut cum = vec![0.0f32; TABLE + 1];
            let mut prev = Vec2::new(0.0, -rb);
            for i in 1..=TABLE {
                let t = 2.0 * PI * i as f32 / TABLE as f32;
                let q = Vec2::new(t.sin(), -rb * t.cos());
                cum[i] = cum[i - 1] + dist2(prev, q);
                prev = q;
            }
            cum
        });
        let u = arc / a;
        if u >= cum[TABLE] {
            return 2.0 * PI;
        }
        let (mut lo, mut hi) = (0usize, TABLE); // cum[lo] <= u < cum[hi]
        while hi - lo > 1 {
            let m = (lo + hi) >> 1;
            if cum[m] <= u {
                lo = m;
            } else {
                hi = m;
            }
        }
        let d = cum[hi] - cum[lo];
        2.0 * PI * (lo as f32 + (u - cum[lo]) / d.max(1e-7)) / TABLE as f32
    }

    fn wrap(&mut self, arc_cm: f32, y_cm: f32) -> Vec3 {
        let g = self.girth_at(y_cm);
        self.wrap_g(arc_cm, y_cm, g, 0.0)
    }

    /// Studio position of pattern point `p` (cm) of piece number `piece` (index into the garment's pieces).
    pub fn place(&mut self, piece: usize, p: Vec2) -> Vec3 {
        let sp = self.pieces[piece];
        match sp.place {
            Placement::Front => self.wrap(p.x, p.y),
            Placement::Back => {
                let half = self.girth_at(p.y) * 0.5;
                self.wrap(half + p.x, p.y)
            }
            Placement::Around => self.place_around(piece, p),
            Placement::Collar => self.place_collar(piece, p),
            Placement::SockOutA | Placement::SockInA | Placement::SockOutB | Placement::SockInB => self.place_sock(sp, p),
            Placement::PantsFrontA | Placement::PantsBackA | Placement::PantsFrontB | Placement::PantsBackB => self.place_pants(sp, p),
            Placement::SleeveA | Placement::SleeveB => self.place_sleeve(piece, p),
        }
    }

    pub fn piece_index(&self, id: &str) -> Option<usize> {
        self.index.get(id).copied()
    }

    // ------------------------------------------------------------------------------------ pre-folded pieces
    /// Accordion map across the vertical fold lines at height y: the direction flips at every fold. Returns the folded
    /// coordinate of x and its layer (0 = outside, 1 = turned back, 2 = underneath again), and the total folded length
    /// of the piece at that height.
    fn accordion(&self, piece: usize, x: f32, y: f32) -> (f32, f32, f32) {
        let sp = self.pieces[piece];
        let b = self.bounds[piece];
        let mut xs: Vec<f32> = sp.folds.iter().filter(|f| f.pts.len() >= 2).map(|f| cross_at(&f.pts, y)).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (mut pos, mut dir, mut max_reached, mut prev) = (0.0f32, 1.0f32, 0.0f32, b.x_min);
        let (mut folded, mut layer) = (f32::NAN, 0.0f32);
        let mut any = false;
        // a forward layer that comes out from under a turned-back one stays underneath until it is past the crease,
        // then rises smoothly (a step would cut across triangles: a zigzag the contacts lock in)
        let layer_of = |fd: f32, d: f32, mr: f32, a: bool| -> f32 {
            if d < 0.0 {
                return 1.0;
            }
            if !a {
                return 0.0;
            }
            const RISE: f32 = 1.2;
            2.0 * clamp01(1.0 - (fd - mr) / RISE)
        };
        for &f in &xs {
            if folded.is_nan() && x <= f {
                folded = pos + dir * (x - prev);
                layer = layer_of(folded, dir, max_reached, any);
            }
            pos += dir * (f - prev);
            max_reached = max_reached.max(pos);
            prev = f;
            dir = -dir;
            any = true;
        }
        if folded.is_nan() {
            folded = pos + dir * (x - prev);
            layer = layer_of(folded, dir, max_reached, any);
        }
        let total = pos + dir * (b.x_max() - prev);
        (folded, layer, total)
    }

    /// Whole-round piece starting at centre back (pleated skirt, waistband); layers stack outwards.
    fn place_around(&mut self, piece: usize, p: Vec2) -> Vec3 {
        let sp = self.pieces[piece];
        // vertices on a crease belong to both layers it joins: put them halfway
        const EPS: f32 = 0.02;
        let (f0, l0, total) = self.accordion(piece, p.x - EPS, p.y);
        let (f1, l1, _) = self.accordion(piece, p.x + EPS, p.y);
        let folded = 0.5 * (f0 + f1);
        let layer = 0.5 * (l0 + l1);
        let rad = self.body.torso_radii_at(clamp(p.y, self.shell_bottom(), self.shell_top()));
        let body_g = ellipse(rad.x * 100.0 + sp.clearance, rad.y * 100.0 + sp.clearance);
        // true arc lengths on the outermost layer (any extra girth is left as a gap at the centre-back seam); the piece
        // is centred on centre front so the gap is symmetric about centre back
        let p_out = total.max(body_g) + 2.0 * PI * 2.0 * LAYER_CM;
        self.wrap_g(folded - 0.5 * total, p.y, p_out, -layer * LAYER_CM)
    }

    /// Collar: x = arc along the neck edge from centre back (side A at x < 0), y = up. The pattern is a sector around
    /// (0, -R0); its neck edge goes round the neckline ring, the part beyond the roll line is folded down.
    fn place_collar(&self, piece: usize, p: Vec2) -> Vec3 {
        let sp = self.pieces[piece];
        let (r0, stand) = (sp.collar_r0, sp.collar_stand);
        let c = Vec2::new(0.0, -r0);
        let d = p - c;
        let (r, phi) = (mag2(d), d.x.atan2(d.y));
        let l = 2.0 * sp.collar_half_neck;
        // the collar points reach past centre front: squeeze the whole collar round so they don't overlap
        let mut phi_max = 0.0f32;
        for q in &sp.pts {
            phi_max = phi_max.max(q.p.x.atan2(q.p.y + r0).abs());
        }
        let u_max = phi_max * r0 / l.max(1e-3);
        let u = phi * r0 / l.max(1e-3) * (1.0f32).min(0.46 / u_max.max(1e-3));
        // ring arc from the front (towards side A), the back at u = 0
        let t = PI + u * 2.0 * PI;
        let ct = t.cos();
        let base_y = if ct > 0.0 { lerp(self.neck_y, self.neck_front_y, ct * ct) } else { lerp(self.neck_y, self.neck_back_y, ct * ct) };
        let h = r - r0;
        let (mut out, mut y) = (0.0f32, base_y + h);
        if h > stand {
            // the fall starts turned out and up at 45 degrees: the bodice zips in underneath it, then the roll crease
            // (gated: active once the seams are closed) turns it down over the finished neckline
            let over = h - stand;
            y = base_y + stand + over * 0.7;
            out = 0.3 + over * 0.7;
        }
        let bz = if ct > 0.0 { self.ring_bf } else { self.ring_bb };
        let n = Vec2::new(self.ring_a * t.sin(), -bz * ct);
        let dir_n = normalized2(Vec2::new(t.sin() / self.ring_a, -ct / bz));
        let xz = n + dir_n * out;
        let cz = self.body.torso_cz_at(self.neck_y) - 0.008 + 0.006;
        Vec3::new(xz.x * 0.01, self.body.waist_y + y * 0.01, xz.y * 0.01 + cz)
    }

    /// Sock halves: pattern x runs along the foot (outer side of A: +x = towards the heel), y = height above the floor.
    /// Each half stands beside the leg / foot; below the sole it bends in under the foot.
    fn place_sock(&self, sp: &SPiece, p: Vec2) -> Vec3 {
        let side_a = sp.place == Placement::SockOutA || sp.place == Placement::SockInA;
        let outer = sp.place == Placement::SockOutA || sp.place == Placement::SockOutB;
        let sgn_leg = if side_a { 1.0f32 } else { -1.0 }; // leg A at +x
        let sgn_out = if outer { sgn_leg } else { -sgn_leg }; // which way this half faces
        let ankle = self.body.ankle_a();
        let y = p.y;
        const UNDER: f32 = 0.6; // height of the fabric passing under the sole (sole at 1.5 cm)
        let wy = y.max(UNDER);
        // leg axis and radius at this height: the dress form's constants, or the measured leg (thigh -> knee -> ankle)
        let (leg_x, leg_z, r_body) = if self.body.measured {
            let (ax, rl) = self.body.leg_at(wy * 0.01);
            (ax.x, ax.z, rl * 100.0)
        } else {
            (ankle.x, ankle.z, 0.0)
        };
        // seen from outside the half: +x pattern = +z world when facing +x, -z when facing -x
        let z = leg_z + (if sgn_out > 0.0 { p.x } else { -p.x }) * 0.01;
        let _sole = SOLE_Y * 100.0;
        // half width of the leg / foot at this height + clearance
        let r_leg = lerp(3.3, 4.8, inverse_lerp(12.0, 44.0, y)).max(r_body);
        let r = lerp(r_leg, 5.2, inverse_lerp(15.0, 8.0, y)).max(r_body) + sp.clearance; // foot is wider than the ankle
        let mut side = r;
        if y < UNDER {
            side = (r - (UNDER - y)).max(0.3); // under the sole, towards the middle
        }
        let x = sgn_leg * leg_x + sgn_out * side * 0.01;
        Vec3::new(x, wy * 0.01, z)
    }

    // ------------------------------------------------------------------------------------ trousers
    /// Trouser halves: each leg's front and back panel lie on one cylinder per height. Above the crotch the cylinder
    /// covers half the torso (the crotch edge just off the centre line, so the halves don't cross); below it, it narrows
    /// to a tube round the leg with the inseam on the inner side. The two blend through the crotch.
    fn place_pants(&mut self, sp: &SPiece, p: Vec2) -> Vec3 {
        let front = sp.place == Placement::PantsFrontA || sp.place == Placement::PantsFrontB;
        let side_b = sp.place == Placement::PantsFrontB || sp.place == Placement::PantsBackB;
        let (x, y) = (if side_b { -p.x } else { p.x }, p.y); // side-A pattern coordinate
        let (lo_f, hi_f, lo_b, hi_b);
        {
            let fo = self.pants_front.as_ref().or(self.pants_back.as_ref()).expect("trousers need a front or back panel");
            let bo = self.pants_back.as_ref().or(self.pants_front.as_ref()).unwrap();
            let (a, b) = span_at(fo, y);
            let (c, d) = span_at(bo, y);
            lo_f = a;
            hi_f = b;
            lo_b = c;
            hi_b = d;
        }
        let _ = lo_b;
        let need = 1.06 * ((hi_f - lo_f) + (hi_b - lo_b)) * 0.01; // girth the two panels need at this height
        let c = sp.clearance * 0.01;
        let rise = self.body.rise_cm();
        let (y_top, y_bot) = (-rise + 8.0, -rise - 4.0);
        let cz0 = self.body.torso_cz_at(clamp(y, self.shell_bottom(), self.shell_top()));

        let yw = self.body.waist_y + y * 0.01;
        // torso zone: close shell round the body (as the skirt), girth = both legs' panels + small side gaps, so
        // trousers start under a shirt. Front from just past centre front towards side A, back from centre back.
        let rad = self.body.torso_radii_at(y.max(y_top));
        let body_g = ellipse(rad.x * 100.0 + sp.clearance, rad.y * 100.0 + sp.clearance);
        let pg = body_g.max(2.0 * need * 100.0 + 3.0);
        const CENTRE_GAP: f32 = 0.8;
        let arc = if front { (x - lo_f) + CENTRE_GAP } else { pg * 0.5 - ((hi_b - x) + CENTRE_GAP) };
        let mut w_t = self.wrap_g(arc, y.max(y_top - 4.0), pg, 0.0);
        w_t.y = yw;

        // leg zone: tube round the leg, front and back meet on the inner side (gap 2 x 10 deg)
        let g = 10.0f32.to_radians();
        let (axis, rl) = self.body.leg_at(self.body.waist_y + y.min(y_bot) * 0.01);
        let r = (rl + c).max(need / (2.0 * PI - 2.0 * g));
        let ph_in = -(0.5 * PI - g);
        let cx = axis.x.max(-r * ph_in.sin() + 0.008); // inner edge on this side of the centre plane
        let cz = axis.z;
        let phi = if front { ph_in + (x - lo_f) * 0.01 / r } else { (PI - ph_in) - (hi_b - x) * 0.01 / r };
        let w_l = Vec3::new(cx + r * phi.sin(), yw, cz - r * phi.cos());

        let t = smooth_step(0.0, 1.0, inverse_lerp(y_top, y_bot, y));
        let mut w = lerp3(w_t, w_l, t);
        // never across the centre plane (the other leg's panels are there)
        w.x = w.x.max(0.006);

        // the blend can cut into the body near the crotch: push such points out
        const SKIN: f32 = 0.005;
        if y > -rise {
            let tr = self.body.torso_radii_at(y);
            let (a, b, dz) = (tr.x + SKIN, tr.y + SKIN, w.z - cz0);
            let k = (w.x / a) * (w.x / a) + (dz / b) * (dz / b);
            if k < 1.0 {
                let s = 1.0 / k.max(1e-6).sqrt();
                w.x *= s;
                w.z = cz0 + dz * s;
            }
        } else {
            let (ax, rr) = self.body.leg_at(yw);
            let mut d = Vec2::new(w.x - ax.x, w.z - ax.z);
            if mag2(d) < rr + SKIN {
                d = normalized2(d) * (rr + SKIN);
                w.x = ax.x + d.x;
                w.z = ax.z + d.y;
            }
        }
        if side_b {
            w.x = -w.x;
        }
        w
    }

    // ------------------------------------------------------------------------------------ sleeves
    fn place_sleeve(&self, piece: usize, p: Vec2) -> Vec3 {
        let sp = self.pieces[piece];
        let side_a = sp.place == Placement::SleeveA;
        let b = self.bounds[piece];
        let width = b.width * 0.01;
        let body = self.body;
        let j = if side_a { body.joint_a() } else { body.joint_b() };
        let d = if side_a { body.arm_dir_a() } else { body.arm_dir_b() };
        let ang = body.arm_angle_deg.to_radians();
        let o = if side_a { Vec3::new(ang.cos(), ang.sin(), 0.0) } else { Vec3::new(-ang.cos(), ang.sin(), 0.0) };
        // seen from outside the arm, pattern +x points to the back on side A and to the front on side B
        let side = if side_a { Vec3::Z } else { -Vec3::Z };
        let bent = body.arm_bend.is_some();
        let (mut py, mut extra) = (p.y, 0.0f32);
        // a horizontal fold (turned-up cuff): below it the fabric is turned back up outside
        for f in &sp.folds {
            if f.pts.len() < 2 {
                continue;
            }
            let mut fy = 0.0f32;
            for q in &f.pts {
                fy += q.y;
            }
            fy /= f.pts.len() as f32;
            // well clear of the sleeve: close layers get tight collision displacement bounds
            if py < fy {
                py = 2.0 * fy - py;
                extra = 1.5;
            }
        }
        let along = (b.y_max() - py + sp.arm_offset) * 0.01 + 0.03;
        let r = (body.r_deltoid + sp.clearance * 0.01).max(width / (2.0 * PI) * 1.2) + extra * 0.01;
        let phi = (p.x - b.center().x) * 0.01 / (2.0 * PI * r) * 2.0 * PI;
        if bent {
            // the arm's axis bends at the elbow: the cross section's frame follows the local direction (up-outward vector
            // `o` = world up minus its component along the axis, `side` = axis x o: Z on side A, -Z on side B when straight)
            let (c, dir) = body.arm_axis_at(side_a, along);
            let o = (Vec3::Y - dir * dir.dot(Vec3::Y)).normalize_or_zero();
            let side = dir.cross(o);
            return c + (o * phi.cos() + side * phi.sin()) * r;
        }
        let radial = o * phi.cos() + side * phi.sin();
        j + d * along + radial * r
    }
}
