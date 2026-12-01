//! Parametric garment generators (ports of Unity `StudioPatterns`, `StudioPatternsMen`, `StudioPatternsMore`).
//! All numbers are the ones of the C# source (cm, f32). Edge numbering comments are the C# ones.

use crate::frame::BodyFrame;
use crate::model::*;
use crate::params::*;
use tailor_geom::glam::Vec2;
use tailor_geom::poly2d::{lerp, lerp2};

fn v2(x: f32, y: f32) -> Vec2 {
    Vec2::new(x, y)
}

// =============================================================================================== skirt
pub fn skirt(q: &SkirtParams) -> SGarment {
    let mut g = SGarment::new("skirt", "Skirt", [0.42, 0.37, 0.22]);
    let w = q.waist / 4.0;
    let h = (q.hem / 4.0).max(w + 1.0);
    let l = q.length;

    let panel = |id: &str, name: &str, pl: Placement, layout: (f32, f32)| {
        let mut p = SPiece::new(id, name, pl, layout, 1.5);
        // A-line panel = slice of a circular sector: the hem is an arc around the apex where the sides meet.
        let apex_y = l * w / (h - w);
        let apex = v2(0.0, apex_y);
        let r = apex_y + l;
        let arc = |t: f32| {
            let th = h.atan2(r) * t;
            apex + v2(th.sin(), -th.cos()) * r
        };
        let (hl, hr) = (arc(-1.0), arc(1.0));
        p.pts.push(SPoint::c(hl.x, hl.y));
        for t in [-0.5f32, 0.0, 0.5] {
            let a = arc(t);
            p.pts.push(SPoint::s(a.x, a.y));
        }
        // side seams curve out over the high hip
        let hip_y = -q.hip_depth;
        let hip_x = (q.hip / 4.0).max(w + (h - w) * q.hip_depth / l);
        let high_x = w + (hip_x - w) * 0.72;
        p.pts.push(SPoint::c(hr.x, hr.y)); // e1 right side
        p.pts.push(SPoint::s(hip_x, hip_y));
        p.pts.push(SPoint::s(high_x, hip_y * 0.45));
        p.pts.push(SPoint::c(w, 0.0)); // e2 waist
        p.pts.push(SPoint::c(-w, 0.0)); // e3 left side
        p.pts.push(SPoint::s(-high_x, hip_y * 0.45));
        p.pts.push(SPoint::s(-hip_x, hip_y));
        p
    };
    let band = |id: &str, name: &str, pl: Placement, layout: (f32, f32)| {
        let mut p = SPiece::new(id, name, pl, layout, 1.5);
        p.pts.push(SPoint::c(-w, 0.0));
        p.pts.push(SPoint::c(w, 0.0)); // e0 bottom
        p.pts.push(SPoint::c(w, q.band));
        p.pts.push(SPoint::c(-w, q.band)); // e1 right, e2 top, e3 left
        p
    };

    let row = -22.0;
    g.pieces.push(panel("skirtF", "Skirt front", Placement::Front, (0.0, row)));
    g.pieces.push(panel("skirtB", "Skirt back", Placement::Back, (h * 2.0 + 8.0, row)));
    g.pieces.push(band("bandF", "Band front", Placement::Front, (0.0, row + 3.0)));
    g.pieces.push(band("bandB", "Band back", Placement::Back, (h * 2.0 + 8.0, row + 3.0)));

    // front pattern +x = body side A (+x); back pattern -x = body side A (seen from behind)
    g.seams.push(SSeam::new("skirtF", 1, "skirtB", 3));
    g.seams.push(SSeam::new("skirtF", 3, "skirtB", 1));
    g.seams.push(SSeam::new("bandF", 0, "skirtF", 2));
    g.seams.push(SSeam::new("bandB", 0, "skirtB", 2));
    g.seams.push(SSeam::new("bandF", 1, "bandB", 3));
    g.seams.push(SSeam::new("bandF", 3, "bandB", 1));
    g
}

// =============================================================================================== shared bodice pieces
/// Smooth armhole points of a bodice (side A), from just above the underarm corner (bw, underarm) up to just below
/// the shoulder point. scoop: front 1.2 (deeper), back 0.8.
pub fn armhole_curve(f: &BodyFrame, bw: f32, scoop: f32) -> [Vec2; 3] {
    let d = (bw - f.shoulder_x).max(1.0);
    let h = (f.shoulder_y - f.underarm_y).max(4.0);
    [
        v2(bw - 0.55 * d * scoop, f.underarm_y + 0.5),
        v2(f.shoulder_x + 0.15 * d, f.underarm_y + 0.25 * h),
        v2(f.shoulder_x + 0.05 * d, f.underarm_y + 0.55 * h),
    ]
}

fn add_armhole_up(f: &BodyFrame, p: &mut Vec<SPoint>, bw: f32, scoop: f32) {
    for v in armhole_curve(f, bw, scoop) {
        p.push(SPoint::s(v.x, v.y));
    }
}

fn add_armhole_down(f: &BodyFrame, p: &mut Vec<SPoint>, bw: f32, scoop: f32) {
    let c = armhole_curve(f, bw, scoop);
    for v in c.iter().rev() {
        p.push(SPoint::s(-v.x, v.y));
    }
}

/// The cap leaves the underarm seam almost horizontally too (see `armhole_curve`).
pub fn cap_points(sw: f32, hw: f32, cap_h: f32, len: f32) -> Vec<SPoint> {
    vec![
        SPoint::c(-hw, -len),                          // e0 hem
        SPoint::c(hw, -len),                           // e1 right underarm seam
        SPoint::c(sw, -cap_h),                         // e2 right cap
        SPoint::s(sw * 0.8, -cap_h * 0.94),
        SPoint::s(sw * 0.58, -cap_h * 0.62),
        SPoint::s(sw * 0.27, -cap_h * 0.12),
        SPoint::c(0.0, 0.0),                           // e3 left cap
        SPoint::s(-sw * 0.27, -cap_h * 0.12),
        SPoint::s(-sw * 0.58, -cap_h * 0.62),
        SPoint::s(-sw * 0.8, -cap_h * 0.94),
        SPoint::c(-sw, -cap_h),                        // e4 left underarm seam
    ]
}

pub(crate) fn solve_cap(sw: f32, target: f32) -> f32 {
    let (mut lo, mut hi) = (1.0f32, 30.0f32);
    for _ in 0..40 {
        let mid = (lo + hi) * 0.5;
        let p = SPiece::bare(cap_points(sw, sw * 0.92, mid, mid + 10.0));
        if p.edge_length(2) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) * 0.5
}

/// Half bicep width for a given cap height so that a cap half has the target length.
pub fn solve_width(cap_h: f32, target: f32) -> f32 {
    let (mut lo, mut hi) = (2.0f32, 40.0f32);
    for _ in 0..40 {
        let mid = (lo + hi) * 0.5;
        let p = SPiece::bare(cap_points(mid, mid * 0.92, cap_h, cap_h + 10.0));
        if p.edge_length(2) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) * 0.5
}

fn mirrored(id: &str, name: &str, place: Placement, layout: (f32, f32), src: &SPiece, clearance: f32) -> SPiece {
    let mut p = SPiece::new(id, name, place, layout, clearance);
    p.mirror_of = Some(src.id.clone());
    p.copy_mirrored(src);
    p
}

// =============================================================================================== T-shirt
pub fn shirt(q: &ShirtParams, f: &BodyFrame) -> SGarment {
    let mut g = SGarment::new("shirt", "Shirt", [0.78, 0.69, 0.62]);
    let bw = q.bust / 4.0;
    let hb = if q.hem > 0.0 { q.hem / 4.0 } else { bw + 1.5 };
    let len = q.length;
    // shaped side seam: a smooth point at the waist (y = 0), only if the hem is below it (edge numbers unchanged)
    let shaped = q.waist > 0.0 && len > 2.0;
    let ww = q.waist / 4.0;

    let body = |id: &str, name: &str, pl: Placement, layout: (f32, f32), neck_depth: f32, scoop: f32| {
        let mut p = SPiece::new(id, name, pl, layout, 5.0);
        let nw = q.neck_width;
        p.pts.push(SPoint::c(-hb, -len)); // e0 hem
        p.pts.push(SPoint::c(hb, -len)); // e1 right side
        if shaped {
            p.pts.push(SPoint::s(ww, 0.0));
        }
        p.pts.push(SPoint::c(bw, f.underarm_y)); // e2 right armhole
        add_armhole_up(f, &mut p.pts, bw, scoop);
        p.pts.push(SPoint::c(f.shoulder_x, f.shoulder_y)); // e3 right shoulder
        p.pts.push(SPoint::c(nw, f.neck_y)); // e4 neckline
        p.pts.push(SPoint::s(nw * 0.8, f.neck_y - neck_depth * 0.55));
        p.pts.push(SPoint::s(0.0, f.neck_y - neck_depth));
        p.pts.push(SPoint::s(-nw * 0.8, f.neck_y - neck_depth * 0.55));
        p.pts.push(SPoint::c(-nw, f.neck_y)); // e5 left shoulder
        p.pts.push(SPoint::c(-f.shoulder_x, f.shoulder_y)); // e6 left armhole
        add_armhole_down(f, &mut p.pts, bw, scoop);
        p.pts.push(SPoint::c(-bw, f.underarm_y)); // e7 left side
        if shaped {
            p.pts.push(SPoint::s(-ww, 0.0));
        }
        p
    };

    let front = body("shirtF", "Front", Placement::Front, (0.0, 20.0), q.neck_depth, 1.2);
    let back = body("shirtB", "Back", Placement::Back, (110.0, 20.0), 1.8, 0.8);
    let armhole = front.edge_length(2).max(back.edge_length(2));

    // sleeve: the cap height is solved so that each cap half is the armhole plus ~1.5 cm of ease
    let sw: f32;
    let cap_h: f32;
    if q.cap_height > 0.0 {
        cap_h = q.cap_height;
        sw = solve_width(cap_h, armhole + 1.5);
    } else {
        sw = q.sleeve_width * 0.5;
        cap_h = solve_cap(sw, armhole + 1.5);
    }
    let hw = sw * 0.92;
    let mut sleeve_a = SPiece::new("sleeveA", "Sleeve L", Placement::SleeveA, (55.0, 62.0), 2.5);
    let sl = q.sleeve_length.max(cap_h + 3.0);
    sleeve_a.pts = cap_points(sw, hw, cap_h, sl);
    let sleeve_b = mirrored("sleeveB", "Sleeve R", Placement::SleeveB, (-50.0, 62.0), &sleeve_a, 2.5);

    g.pieces.extend([front, back, sleeve_a, sleeve_b]);

    g.seams.push(SSeam::new("shirtF", 1, "shirtB", 7)); // side A
    g.seams.push(SSeam::new("shirtF", 7, "shirtB", 1)); // side B
    g.seams.push(SSeam::new("shirtF", 3, "shirtB", 5)); // shoulder A
    g.seams.push(SSeam::new("shirtF", 5, "shirtB", 3)); // shoulder B
    // sleeve A (arm +x): edges 0 hem, 1 right underarm, 2 right cap (back), 3 left cap (front), 4 left underarm
    g.seams.push(SSeam::eased("sleeveA", 3, "shirtF", 2));
    g.seams.push(SSeam::eased("sleeveA", 2, "shirtB", 6));
    g.seams.push(SSeam::new("sleeveA", 1, "sleeveA", 4));
    // sleeve B mirrors A: edge k of B = mirror of edge 4-k of A -> 1 front cap, 2 back cap, 0/3 underarm
    g.seams.push(SSeam::eased("sleeveB", 1, "shirtF", 6));
    g.seams.push(SSeam::eased("sleeveB", 2, "shirtB", 2));
    g.seams.push(SSeam::new("sleeveB", 0, "sleeveB", 3));
    g
}

// =============================================================================================== trousers
pub fn trousers(q: &TrouserParams) -> SGarment {
    let mut g = SGarment::new("trousers", "Trousers", [0.25, 0.28, 0.36]);
    let s = q.seat;
    let rise = q.rise.max(18.0);
    let len = (rise + 20.0).max(q.length);
    let seat_y = -(rise - 8.0); // seat line
    let knee_y = -(rise + (len - rise) * 0.5 - 5.0);
    let wq = q.waist / 4.0;

    // ---- front, leg A. x: 0 = centre front, +x = side seam. edges: 0 hem, 1 side, 2 waist, 3 front crotch, 4 inseam
    let fw = s / 4.0 - 1.0;
    let ef = s / 16.0 - 1.0;
    let xc_f = (fw - ef) * 0.5; // crease line
    let kf = q.knee * 0.5;
    let hf = q.hem * 0.5;
    let mut fa = SPiece::new("trFrontA", "Front L", Placement::PantsFrontA, (195.0, 15.0), 1.5);
    {
        let p = &mut fa.pts;
        p.push(SPoint::c(xc_f - hf, -len)); // e0 hem
        p.push(SPoint::c(xc_f + hf, -len)); // e1 side seam
        p.push(SPoint::s(xc_f + kf, knee_y));
        p.push(SPoint::s(fw - 0.3, -rise));
        p.push(SPoint::s(fw, seat_y));
        p.push(SPoint::s(fw - 0.8, seat_y * 0.45));
        p.push(SPoint::c(1.0 + wq, 0.0)); // e2 waist
        p.push(SPoint::c(1.0, 0.0)); // e3 front crotch
        p.push(SPoint::s(0.2, seat_y - 1.0));
        p.push(SPoint::s(-ef * 0.45, -rise + 1.6));
        p.push(SPoint::c(-ef, -rise)); // e4 inseam
        p.push(SPoint::s(xc_f - kf, knee_y));
    }
    // edges: 0 inseam, 1 front crotch, 2 waist, 3 side, 4 hem
    let fb = mirrored("trFrontB", "Front R", Placement::PantsFrontB, (160.0, 15.0), &fa, 1.5);

    // ---- back, leg A. x: 0 = centre back at the seat line, -x = side seam.
    // edges: 0 hem, 1 inseam, 2 back crotch, 3 waist, 4 side
    let bw = s / 4.0 + 1.0;
    let eb = s / 8.0 - 1.0;
    let xc_b = (-bw + eb) * 0.5;
    let kb = kf + 2.0;
    let hb = hf + 2.0;
    const CB_RAISE: f32 = 2.5;
    const CB_IN: f32 = 3.5; // raised, angled centre back
    let mut ba = SPiece::new("trBackA", "Back L", Placement::PantsBackA, (255.0, 15.0), 1.5);
    {
        let p = &mut ba.pts;
        p.push(SPoint::c(xc_b - hb, -len)); // e0 hem
        p.push(SPoint::c(xc_b + hb, -len)); // e1 inseam
        p.push(SPoint::s(xc_b + kb, knee_y));
        p.push(SPoint::c(eb, -rise - 0.5)); // e2 back crotch
        p.push(SPoint::s(eb * 0.45, -rise + 2.4));
        p.push(SPoint::s(0.9, -rise + 7.0));
        p.push(SPoint::s(0.0, seat_y));
        p.push(SPoint::c(-CB_IN, CB_RAISE)); // e3 waist
        p.push(SPoint::c(-CB_IN - wq + 0.5, 0.0)); // e4 side seam
        p.push(SPoint::s(-bw + 0.6, seat_y * 0.45));
        p.push(SPoint::s(-bw, seat_y));
        p.push(SPoint::s(-bw + 0.4, -rise));
        p.push(SPoint::s(xc_b - kb, knee_y));
    }
    // edges: 0 side, 1 waist, 2 back crotch, 3 inseam, 4 hem
    let bb = mirrored("trBackB", "Back R", Placement::PantsBackB, (305.0, 15.0), &ba, 1.5);

    g.pieces.extend([fa, fb, ba, bb]);
    g.seams.push(SSeam::new("trFrontA", 1, "trBackA", 4)); // side A
    g.seams.push(SSeam::new("trFrontA", 4, "trBackA", 1)); // inseam A
    g.seams.push(SSeam::new("trFrontB", 3, "trBackB", 0)); // side B
    g.seams.push(SSeam::new("trFrontB", 0, "trBackB", 3)); // inseam B
    g.seams.push(SSeam::new("trFrontA", 3, "trFrontB", 1)); // front crotch (fly sewn shut)
    g.seams.push(SSeam::new("trBackA", 2, "trBackB", 2)); // back crotch
    g
}

// =============================================================================================== collar (shared)
/// Two-part collar as one sector piece: stand below the roll line, fall folded down over it.
/// `lf` = front neckline edge length, `lb` = back neckline edge length.
/// edges: 0 neck (A front), 1 neck (back), 2 neck (B front), 3 right stand, 4 right fall, 5 outer, 6 left fall, 7 left stand
fn collar(id: &str, lf: f32, lb: f32, stand: f32, fall: f32, point: f32) -> SPiece {
    let st = stand.max(1.0);
    let fl = fall.max(1.0);
    let r0 = ((st + fl) / 0.28).max(12.0);
    let ro = r0 + st + fl;
    let half = lb * 0.5 + lf;
    let th = half / r0;
    let phs = lb * 0.5 / r0;
    let tho = th + point.max(0.0) / ro;
    let c = v2(0.0, -r0);
    let neck = |a: f32| c + r0 * v2(a.sin(), a.cos());
    let outer = |a: f32| c + ro * v2(a.sin(), a.cos());
    let tr = st / (st + fl);
    let roll_r = lerp2(neck(th), outer(tho), tr);
    let roll_l = lerp2(neck(-th), outer(-tho), tr);
    let mut col = SPiece::new(id, "Collar", Placement::Collar, (55.0, 92.0), 1.0);
    col.collar_r0 = r0;
    col.collar_stand = st;
    col.collar_half_neck = half;
    col.mesh_scale = 0.7;
    let mut pt = |v: Vec2, corner: bool| col.pts.push(SPoint { p: v, corner });
    pt(neck(-th), true);
    pt(neck(-(th + phs) * 0.5), false);
    pt(neck(-phs), true);
    pt(neck(-phs * 0.5), false);
    pt(neck(0.0), false);
    pt(neck(phs * 0.5), false);
    pt(neck(phs), true);
    pt(neck((th + phs) * 0.5), false);
    pt(neck(th), true);
    pt(roll_r, true);
    pt(outer(tho), true);
    pt(outer(tho * 0.5), false);
    pt(outer(0.0), false);
    pt(outer(-tho * 0.5), false);
    pt(outer(-tho), true);
    pt(roll_l, true);
    let mut roll = SFold::new(3.0, true);
    let rr = (roll_r - c).length();
    let ar = (roll_r.x - c.x).atan2(roll_r.y - c.y);
    roll.pts.push(roll_l);
    for i in 1..16 {
        let a = lerp(-ar, ar, i as f32 / 16.0);
        roll.pts.push(c + rr * v2(a.sin(), a.cos()));
    }
    roll.pts.push(roll_r);
    col.folds.push(roll);
    col
}

// =============================================================================================== men's shirt
pub fn mens_shirt(q: &MensShirtParams, f: &BodyFrame) -> SGarment {
    let mut g = SGarment::new("mshirt", "Shirt", [0.9, 0.92, 0.95]);
    let bw = q.chest / 4.0;
    let hb = bw + 0.5;
    let len = q.length;
    let nw = q.neck_width;
    let d = q.neck_depth;
    let scoop = 1.2;

    // front half of side A; edges: 0 hem, 1 side, 2 armhole, 3 shoulder, 4 neckline, 5 centre front
    let mut fa = SPiece::new("msFrontA", "Front L", Placement::Front, (6.0, 20.0), 4.0);
    fa.pts.push(SPoint::c(0.0, -len));
    fa.pts.push(SPoint::c(hb, -len + 3.0));
    fa.pts.push(SPoint::c(bw, f.underarm_y));
    add_armhole_up(f, &mut fa.pts, bw, scoop);
    fa.pts.push(SPoint::c(f.shoulder_x, f.shoulder_y));
    fa.pts.push(SPoint::c(nw, f.neck_y));
    fa.pts.push(SPoint::s(nw * 0.8, f.neck_y - d * 0.55));
    fa.pts.push(SPoint::s(nw * 0.35, f.neck_y - d * 0.95));
    fa.pts.push(SPoint::c(0.0, f.neck_y - d));
    // shirt-tail hem curving down to centre front
    fa.pts.insert(1, SPoint::s(hb * 0.55, -len - 0.5));
    // mirror: edges 0 centre front, 1 neckline, 2 shoulder, 3 armhole, 4 side, 5 hem
    let fb = mirrored("msFrontB", "Front R", Placement::Front, (-6.0, 20.0), &fa, 4.0);

    // back with a curved shirt-tail hem: 0 hem, 1 side (B), 2 armhole (B), 3 shoulder (B), 4 neckline, 5 shoulder (A), 6 armhole (A), 7 side (A)
    let mut back = SPiece::new("msBack", "Back", Placement::Back, (110.0, 20.0), 4.0);
    {
        let (s, bd) = (0.8f32, 1.8f32);
        let p = &mut back.pts;
        p.push(SPoint::c(-hb, -len + 3.0));
        p.push(SPoint::s(-hb * 0.5, -len - 1.0));
        p.push(SPoint::s(0.0, -len - 1.5));
        p.push(SPoint::s(hb * 0.5, -len - 1.0));
        p.push(SPoint::c(hb, -len + 3.0));
        p.push(SPoint::c(bw, f.underarm_y));
        add_armhole_up(f, p, bw, s);
        p.push(SPoint::c(f.shoulder_x, f.shoulder_y));
        p.push(SPoint::c(nw, f.neck_y));
        p.push(SPoint::s(nw * 0.8, f.neck_y - bd * 0.55));
        p.push(SPoint::s(0.0, f.neck_y - bd));
        p.push(SPoint::s(-nw * 0.8, f.neck_y - bd * 0.55));
        p.push(SPoint::c(-nw, f.neck_y));
        p.push(SPoint::c(-f.shoulder_x, f.shoulder_y));
        add_armhole_down(f, p, bw, s);
        p.push(SPoint::c(-bw, f.underarm_y));
    }

    // long sleeve tapering to the cuff (a little wider than the cuff: the extra is pleated / gathered in)
    let armhole = fa.edge_length(2).max(back.edge_length(2));
    let cap_h = q.cap_height.max(4.0);
    let sw = solve_width(cap_h, armhole + 1.5);
    let c = q.cuff.max(1.0);
    let cl = q.cuff_length.max(16.0) * 0.5;
    let hw = sw.min(cl + 1.5);
    let sl = (cap_h + 8.0).max(q.sleeve_length - c);
    let mut sa = SPiece::new("msSleeveA", "Sleeve L", Placement::SleeveA, (55.0, 62.0), 2.5);
    sa.pts = cap_points(sw, hw, cap_h, sl); // edges: 0 hem, 1 right underarm, 2 right cap (back), 3 left cap (front), 4 left underarm
    let sb = mirrored("msSleeveB", "Sleeve R", Placement::SleeveB, (-50.0, 62.0), &sa, 2.5);
    let mut ca = SPiece::new("msCuffA", "Cuff L", Placement::SleeveA, (55.0, 20.0), 2.5);
    ca.arm_offset = sl + 0.5;
    ca.mesh_scale = 0.7;
    ca.pts.push(SPoint::c(-cl, -c));
    ca.pts.push(SPoint::c(cl, -c));
    ca.pts.push(SPoint::c(cl, 0.0));
    ca.pts.push(SPoint::c(-cl, 0.0));
    let mut cb = SPiece::new("msCuffB", "Cuff R", Placement::SleeveB, (-50.0, 20.0), 2.5);
    cb.mirror_of = Some("msCuffA".into());
    cb.arm_offset = sl + 0.5;
    cb.mesh_scale = 0.7;
    cb.copy_mirrored(&ca);

    let lf = fa.edge_length(4);
    let lb = back.edge_length(4);
    let col = collar("msCollar", lf, lb, q.collar_stand, q.collar_fall, q.collar_point);

    g.pieces.extend([fa, fb, back, sa, sb, ca, cb, col]);
    g.seams.push(SSeam::new("msFrontA", 1, "msBack", 7)); // side A
    g.seams.push(SSeam::new("msFrontB", 4, "msBack", 1)); // side B
    g.seams.push(SSeam::new("msFrontA", 3, "msBack", 5)); // shoulder A
    g.seams.push(SSeam::new("msFrontB", 2, "msBack", 3)); // shoulder B
    g.seams.push(SSeam::new("msFrontA", 5, "msFrontB", 0)); // centre front (buttoned, sewn shut)
    g.seams.push(SSeam::eased("msSleeveA", 3, "msFrontA", 2));
    g.seams.push(SSeam::eased("msSleeveA", 2, "msBack", 6));
    g.seams.push(SSeam::new("msSleeveA", 1, "msSleeveA", 4));
    g.seams.push(SSeam::eased("msSleeveB", 1, "msFrontB", 3));
    g.seams.push(SSeam::eased("msSleeveB", 2, "msBack", 2));
    g.seams.push(SSeam::new("msSleeveB", 0, "msSleeveB", 3));
    g.seams.push(SSeam::eased("msCuffA", 2, "msSleeveA", 0));
    g.seams.push(SSeam::new("msCuffA", 1, "msCuffA", 3));
    g.seams.push(SSeam::eased("msCuffB", 1, "msSleeveB", 4));
    g.seams.push(SSeam::new("msCuffB", 0, "msCuffB", 2));
    g.seams.push(SSeam::new("msCollar", 0, "msFrontA", 4));
    g.seams.push(SSeam::new("msCollar", 1, "msBack", 4));
    g.seams.push(SSeam::new("msCollar", 2, "msFrontB", 1));
    g
}

// =============================================================================================== blouse
pub fn blouse(q: &BlouseParams, f: &BodyFrame) -> SGarment {
    let mut g = SGarment::new("blouse", "Blouse", [0.62, 0.78, 0.92]);
    let bw = q.bust / 4.0;
    let hb = bw + 1.5;
    let len = q.length;
    let nw = q.neck_width;
    let d = q.neck_depth;

    // front half of side A (x >= 0); edges: 0 hem, 1 side, 2 armhole, 3 shoulder, 4 neckline, 5 centre front
    let mut fa = SPiece::new("frontA", "Front L", Placement::Front, (6.0, 20.0), 5.0);
    let scoop = 1.2;
    fa.pts.push(SPoint::c(0.0, -len));
    fa.pts.push(SPoint::c(hb, -len));
    fa.pts.push(SPoint::c(bw, f.underarm_y));
    add_armhole_up(f, &mut fa.pts, bw, scoop);
    fa.pts.push(SPoint::c(f.shoulder_x, f.shoulder_y));
    fa.pts.push(SPoint::c(nw, f.neck_y));
    fa.pts.push(SPoint::s(nw * 0.8, f.neck_y - d * 0.55));
    fa.pts.push(SPoint::s(nw * 0.35, f.neck_y - d * 0.95));
    fa.pts.push(SPoint::c(0.0, f.neck_y - d));
    // mirror: edges 0 centre front, 1 neckline, 2 shoulder, 3 armhole, 4 side, 5 hem
    let fb = mirrored("frontB", "Front R", Placement::Front, (-6.0, 20.0), &fa, 5.0);

    // back: 0 hem, 1 side (B), 2 armhole (B), 3 shoulder (B), 4 neckline, 5 shoulder (A), 6 armhole (A), 7 side (A)
    let mut back = SPiece::new("back", "Back", Placement::Back, (110.0, 20.0), 5.0);
    {
        let (s, bd) = (0.8f32, 1.8f32);
        let p = &mut back.pts;
        p.push(SPoint::c(-hb, -len));
        p.push(SPoint::c(hb, -len));
        p.push(SPoint::c(bw, f.underarm_y));
        add_armhole_up(f, p, bw, s);
        p.push(SPoint::c(f.shoulder_x, f.shoulder_y));
        p.push(SPoint::c(nw, f.neck_y));
        p.push(SPoint::s(nw * 0.8, f.neck_y - bd * 0.55));
        p.push(SPoint::s(0.0, f.neck_y - bd));
        p.push(SPoint::s(-nw * 0.8, f.neck_y - bd * 0.55));
        p.push(SPoint::c(-nw, f.neck_y));
        p.push(SPoint::c(-f.shoulder_x, f.shoulder_y));
        add_armhole_down(f, p, bw, s);
        p.push(SPoint::c(-bw, f.underarm_y));
    }

    // sleeves with a turned-up cuff
    let armhole = fa.edge_length(2).max(back.edge_length(2));
    let cap_h = q.cap_height.max(4.0);
    // a short blouse sleeve hangs straight (no taper): a cuffed hem must clear the arm comfortably
    let sw = solve_width(cap_h, armhole + 1.5);
    let hw = sw;
    let sl = q.sleeve_length.max(cap_h + 3.0);
    let c = q.cuff.max(0.0);
    let mut sa = SPiece::new("sleeveA", "Sleeve L", Placement::SleeveA, (55.0, 62.0), 2.5);
    sa.pts = cap_points(sw, hw, cap_h, sl);
    let sb = mirrored("sleeveB", "Sleeve R", Placement::SleeveB, (-50.0, 62.0), &sa, 2.5);
    // cuff band sewn to the sleeve hem: edges 0 bottom, 1 right, 2 top, 3 left
    let mut cuffs: Option<(SPiece, SPiece)> = None;
    if c > 0.3 {
        let mut ca = SPiece::new("cuffA", "Cuff L", Placement::SleeveA, (55.0, 34.0), 2.5);
        ca.arm_offset = sl + 0.5;
        ca.mesh_scale = 0.7;
        ca.pts.push(SPoint::c(-hw, -c));
        ca.pts.push(SPoint::c(hw, -c));
        ca.pts.push(SPoint::c(hw, 0.0));
        ca.pts.push(SPoint::c(-hw, 0.0));
        // mirror: edges 0 left, 1 top, 2 right, 3 bottom
        let mut cb = SPiece::new("cuffB", "Cuff R", Placement::SleeveB, (-50.0, 34.0), 2.5);
        cb.mirror_of = Some("cuffA".into());
        cb.arm_offset = sl + 0.5;
        cb.copy_mirrored(&ca);
        cuffs = Some((ca, cb));
    }

    let col = collar("collar", fa.edge_length(4), back.edge_length(4), q.collar_stand, q.collar_fall, q.collar_point);

    g.pieces.extend([fa, fb, back, sa, sb, col]);
    g.seams.push(SSeam::new("frontA", 1, "back", 7)); // side A
    g.seams.push(SSeam::new("frontB", 4, "back", 1)); // side B
    g.seams.push(SSeam::new("frontA", 3, "back", 5)); // shoulder A
    g.seams.push(SSeam::new("frontB", 2, "back", 3)); // shoulder B
    g.seams.push(SSeam::new("frontA", 5, "frontB", 0)); // centre front (buttoned placket, sewn shut)
    g.seams.push(SSeam::eased("sleeveA", 3, "frontA", 2));
    g.seams.push(SSeam::eased("sleeveA", 2, "back", 6));
    g.seams.push(SSeam::new("sleeveA", 1, "sleeveA", 4));
    g.seams.push(SSeam::eased("sleeveB", 1, "frontB", 3));
    g.seams.push(SSeam::eased("sleeveB", 2, "back", 2));
    g.seams.push(SSeam::new("sleeveB", 0, "sleeveB", 3));
    if let Some((ca, cb)) = cuffs {
        g.pieces.push(ca);
        g.pieces.push(cb);
        g.seams.push(SSeam::new("cuffA", 2, "sleeveA", 0));
        g.seams.push(SSeam::new("cuffA", 1, "cuffA", 3));
        g.seams.push(SSeam::new("cuffB", 1, "sleeveB", 4));
        g.seams.push(SSeam::new("cuffB", 0, "cuffB", 2));
    }
    g.seams.push(SSeam::new("collar", 0, "frontA", 4));
    g.seams.push(SSeam::new("collar", 1, "back", 4));
    g.seams.push(SSeam::new("collar", 2, "frontB", 1));
    g
}

// =============================================================================================== knife-pleated skirt
pub fn pleated(q: &PleatedParams) -> SGarment {
    let mut g = SGarment::new("pleated", "Pleated skirt", [0.55, 0.72, 0.88]);
    let n = (q.pleats.round_ties_even() as i32).clamp(4, 40) as usize;
    let nf = n as f32;
    let l = q.length.max(15.0);
    let hd = q.hip_depth.clamp(5.0, l - 2.0);
    let d0 = q.depth.max(0.8);
    // the band must grip: its length is the waist as given. Over the hips the three layers need room.
    let layer_ease = 2.0 * std::f32::consts::PI * 0.8;
    let v0 = q.waist / nf;
    let f = v0 + 2.0 * d0;
    // the pleats open over the hips: the visible panel widens to hip / n, the underlay narrows
    let vh = ((q.hip + layer_ease) / nf).min(f - 0.8);
    let dh = (f - vh) * 0.5;
    let w = nf * f;
    let x0 = -w * 0.5;
    let s = |k: usize| x0 + k as f32 * f;

    let mut sk = SPiece::new("pleatSkirt", "Pleated skirt", Placement::Around, (0.0, -26.0), 1.0);
    // The piece starts and ends in the middle of visible panel 0 (the closing seam is a plain flat seam).
    sk.pts.push(SPoint::c(s(0) + vh * 0.5, -l));
    for k in 0..n {
        sk.pts.push(SPoint::c(s(k) + vh, -l));
        sk.pts.push(SPoint::c(s(k) + vh + dh, -l));
    }
    sk.pts.push(SPoint::c(s(n) + vh * 0.5, -l));
    sk.pts.push(SPoint::s(s(n) + vh * 0.5, -hd));
    sk.pts.push(SPoint::c(s(n) + v0 * 0.5, 0.0));
    sk.pts.push(SPoint::c(s(n), 0.0));
    for k in (0..n).rev() {
        sk.pts.push(SPoint::c(s(k) + v0 + d0, 0.0));
        sk.pts.push(SPoint::c(s(k) + v0, 0.0));
        if k > 0 {
            sk.pts.push(SPoint::c(s(k), 0.0));
        }
    }
    sk.pts.push(SPoint::c(s(0) + v0 * 0.5, 0.0));
    sk.pts.push(SPoint::s(s(0) + vh * 0.5, -hd));
    for k in 0..n {
        let press = q.press.max(0.1);
        let mut f1 = SFold::new(press, false);
        f1.pts = vec![v2(s(k) + v0, 0.0), v2(s(k) + vh, -hd), v2(s(k) + vh, -l)];
        sk.folds.push(f1);
        let mut f2 = SFold::new(press, false);
        f2.pts = vec![v2(s(k) + v0 + d0, 0.0), v2(s(k) + vh + dh, -hd), v2(s(k) + vh + dh, -l)];
        sk.folds.push(f2);
    }
    // edge indices: hem 0..2n, right side 2n+1, top from the right: 2n+2 = first half of panel 0, then per
    // pleat k (j = n-1-k): inner, underlay, visible (k = 0: its second half); left side 5n+3
    let half_a = 2 * n + 2;
    let top = 2 * n + 3;
    let inner = |k: usize| top + 3 * (n - 1 - k);
    let under = |k: usize| top + 3 * (n - 1 - k) + 1;
    let visible = |k: usize| top + 3 * (n - 1 - k) + 2;

    // band bottom split to match: [half of panel 0][panel 1] ... [panel n-1][other half of panel 0]
    let wa = nf * v0;
    let mut band = SPiece::new("pleatBand", "Waistband", Placement::Around, (0.0, -18.0), 1.0);
    band.pts.push(SPoint::c(-wa * 0.5, 0.0));
    for k in 0..n {
        band.pts.push(SPoint::c(-wa * 0.5 + (k as f32 + 0.5) * v0, 0.0));
    }
    band.pts.push(SPoint::c(wa * 0.5, 0.0));
    band.pts.push(SPoint::c(wa * 0.5, q.band));
    band.pts.push(SPoint::c(-wa * 0.5, q.band));
    // band edges: 0..n bottom segments, n+1 right end, n+2 top, n+3 left end

    g.pieces.push(sk);
    g.pieces.push(band);
    for k in 0..n {
        g.seams.push(SSeam::new("pleatBand", k, "pleatSkirt", visible(k)));
        // the turned-back underlay and the inner layer lie on each other at the top: tack them
        g.seams.push(SSeam::tack("pleatSkirt", under(k), "pleatSkirt", inner(k)));
    }
    g.seams.push(SSeam::new("pleatBand", n, "pleatSkirt", half_a));
    g.seams.push(SSeam::new("pleatSkirt", 2 * n + 1, "pleatSkirt", 5 * n + 3)); // closing seam, mid panel
    g.seams.push(SSeam::new("pleatBand", n + 1, "pleatBand", n + 3));
    g
}

// =============================================================================================== socks
pub fn socks(q: &SockParams) -> SGarment {
    let mut g = SGarment::new("socks", "Socks", [0.95, 0.95, 0.93]);
    let h = q.height.clamp(8.0, 44.0);
    let le = 1.0 + q.leg_ease / 100.0;
    let fe = 1.0 + q.foot_ease / 100.0;
    let r = |y: f32| 3.2 + (y - 8.0).clamp(0.0, 36.0) * (1.6 / 36.0);
    let wd = |y: f32| std::f32::consts::PI * r(y) * le; // each half covers half the leg's girth
    const SOLE: f32 = 1.5;
    let ft = |x: f32, y: f32| v2(x * fe, SOLE + (y - SOLE) * fe);

    // outer half of leg A, seen from outside: +x = towards the heel. edges: 0 top, 1 front (shin, instep, toe), 2 sole, 3 back (heel)
    let mut ao = SPiece::new("sockAo", "Sock L out", Placement::SockOutA, (-95.0, -120.0), 1.0);
    {
        let mut p = |v: Vec2, corner: bool| ao.pts.push(SPoint { p: v, corner });
        let wt = wd(h) * 0.5;
        p(v2(wt, h), true);
        p(v2(-wt, h), true);
        if h > 16.0 {
            p(v2(-wd(14.0) * 0.5, 14.0), false);
        }
        p(ft(-5.5, 10.5), false);
        p(ft(-10.0, 9.5), false);
        p(ft(-16.0, 7.5), false);
        p(ft(-21.0, 5.0), false);
        p(ft(-23.2, 1.0), false);
        p(ft(-21.0, -3.5), true);
        p(ft(3.0, -3.5), true);
        p(ft(6.3, 0.5), false);
        p(ft(6.4, 5.0), false);
        p(v2((wd(11.0) * 0.5).max(5.0), 11.0), false);
        if h > 16.0 {
            p(v2(wd(14.0) * 0.5, 14.0), false);
        }
    }

    let copy = |id: &str, name: &str, pl: Placement, lx: f32, same: bool| {
        let mut p = SPiece::new(id, name, pl, (lx, -120.0), 1.0);
        p.mirror_of = Some("sockAo".into());
        p.same_side = same;
        p.copy_mirrored(&ao);
        p
    };
    // inner half of A and outer half of B are mirror images; the inner half of B is the same as the outer of A
    let ai = copy("sockAi", "Sock L in", Placement::SockInA, -58.0, false); // edges: 0 back, 1 sole, 2 front, 3 top
    let bo = copy("sockBo", "Sock R out", Placement::SockOutB, 60.0, false);
    let bi = copy("sockBi", "Sock R in", Placement::SockInB, 25.0, true); // edges as the outer half of A
    g.pieces.extend([ao, ai, bi, bo]);
    g.seams.push(SSeam::new("sockAo", 1, "sockAi", 2));
    g.seams.push(SSeam::new("sockAo", 2, "sockAi", 1));
    g.seams.push(SSeam::new("sockAo", 3, "sockAi", 0));
    g.seams.push(SSeam::new("sockBi", 1, "sockBo", 2));
    g.seams.push(SSeam::new("sockBi", 2, "sockBo", 1));
    g.seams.push(SSeam::new("sockBi", 3, "sockBo", 0));
    g
}
