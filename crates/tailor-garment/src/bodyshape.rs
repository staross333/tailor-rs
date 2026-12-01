//! The figure the arranger dresses: torso cross sections, legs, arm joint / direction (port of Unity `MannequinBody`),
//! and its measurement from a real body (port of `BodyFitter.Measure`, reading the rest-pose SDF of tailor-body).
//!
//! **Studio space.** Unity's arranger works in the studio space of `BodyFitter`: Y up, the torso centred on the Y axis,
//! feet on the floor, **front = -Z** (left-handed), side A (the character's left) = +X. tailor-rs bodies are
//! right-handed, front = +Z, left = +X, floor wherever the mesh stands. `ShapeFrame` maps between the two:
//!
//! ```text
//! studio = ( x - cx,  y - floor_y,  cz - z )        world = ( xs + cx,  ys + floor_y,  cz - zs )
//! ```
//!
//! so only the z axis is mirrored and the ported arranger code runs unchanged; positions are converted once at the end.
//!
//! **Substitutions** (Unity measured an imported model's SDF; here the same measurement runs on the SOMA body):
//! - no model normalisation: no rescaling to 1.70 / 1.80 m (the body keeps its metres; `s = 1`, `H` = mesh height),
//!   no rotation to face -Z (the frame mirror above does that), centring = the same median / depth-centre rule;
//! - the SDF is the rest-pose `SdfGrid` (negative inside) sampled on the studio lattice (cell 8 mm like Unity);
//! - arm direction: Unity searched the vertices beyond x = 0.5 m for the fingertip; we take the farthest vertex above
//!   the crotch whatever its distance (identical when an arm reaches past 0.5 m).

use std::collections::HashSet;
use tailor_body::SdfGrid;
use tailor_geom::glam::{Vec2, Vec3};

pub const GRID_CELL: f32 = 0.008;
pub const SOLE_Y: f32 = 0.015;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Figure {
    /// dress form, size M (bust 88, waist 70, hip 96)
    Female,
    /// basic male figure (chest ~98, waist 85, seat 96): torso ends at the crotch, separate legs
    Male,
}

impl Figure {
    pub fn parse(s: &str) -> Option<Figure> {
        match s.to_ascii_lowercase().as_str() {
            "female" => Some(Figure::Female),
            "male" => Some(Figure::Male),
            _ => None,
        }
    }
}

/// studio <-> world mapping (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapeFrame {
    pub cx: f32,
    pub cz: f32,
    pub floor_y: f32,
}

impl ShapeFrame {
    pub const IDENTITY_MIRRORED: ShapeFrame = ShapeFrame { cx: 0.0, cz: 0.0, floor_y: 0.0 };
    pub fn to_world(&self, s: Vec3) -> Vec3 {
        Vec3::new(s.x + self.cx, s.y + self.floor_y, self.cz - s.z)
    }
    pub fn to_studio(&self, w: Vec3) -> Vec3 {
        Vec3::new(w.x - self.cx, w.y - self.floor_y, self.cz - w.z)
    }
}

// Torso levels relative to the waist, cm: (dy, half width a, half depth b, z offset (+ = towards the back))
const FEMALE_LEVELS: [[f32; 4]; 15] = [
    [-58.0, 12.0, 9.6, 0.6],
    [-45.0, 14.2, 10.6, 0.7],
    [-32.0, 16.6, 11.8, 0.9],
    [-20.0, 18.0, 12.5, 1.0],
    [-10.0, 16.4, 11.4, 0.6],
    [0.0, 12.8, 9.3, 0.0],
    [8.0, 13.8, 9.6, 0.0],
    [15.0, 14.7, 9.7, 0.2],
    [22.0, 15.3, 10.0, 0.3],
    [28.0, 16.0, 9.8, 0.6],
    [33.0, 16.4, 8.6, 0.9],
    [37.0, 13.2, 7.0, 0.9],
    [40.0, 7.8, 5.9, 0.8],
    [42.5, 5.7, 5.1, 0.6],
    [50.0, 5.3, 5.0, 0.5],
];
const MALE_LEVELS: [[f32; 4]; 14] = [
    [-26.0, 15.0, 10.2, 1.4],
    [-20.0, 17.8, 12.0, 1.4],
    [-12.0, 17.4, 11.8, 1.0],
    [-5.0, 16.2, 11.3, 0.5],
    [0.0, 15.8, 11.2, 0.3],
    [8.0, 16.0, 11.4, 0.2],
    [16.0, 16.8, 11.8, 0.2],
    [24.0, 17.8, 12.2, 0.4],
    [30.0, 18.4, 11.8, 0.7],
    [35.0, 18.0, 10.2, 1.0],
    [39.0, 15.2, 8.2, 1.2],
    [42.0, 9.5, 7.2, 1.2],
    [44.5, 6.8, 6.4, 1.0],
    [52.0, 6.3, 6.1, 0.8],
];

#[derive(Debug, Clone)]
pub struct BodyShape {
    pub kind: Figure,
    pub waist_y: f32,
    /// from vertical (A-pose)
    pub arm_angle_deg: f32,
    pub upper_arm_len: f32,
    pub forearm_len: f32,
    pub r_deltoid: f32,
    pub r_upper: f32,
    pub r_elbow: f32,
    pub r_wrist: f32,
    /// shoulder joint (side A) relative to the waist, metres
    joint: Vec3,
    /// waist to neck base (cm)
    pub neck_cm: f32,
    pub r_thigh: f32,
    pub r_knee: f32,
    pub r_ankle: f32,
    hip_joint: Vec3,
    knee: Vec3,
    ankle: Vec3,
    pub has_bust: bool,
    /// dy from the waist, half width a, half depth b, z offset (cm)
    table: Vec<[f32; 4]>,
    /// the torso stops at the crotch and the legs are separate (male figure, measured bodies)
    pub separate_legs: bool,
    pub legs: bool,
    pub measured: bool,
    pub model_top_y: f32,
    pub frame: ShapeFrame,
    pub report: String,
    /// body height / the figure's standard height (Unity rescaled every model to 1.70 / 1.80 m, this keeps the metres and
    /// scales the fixed offsets of the measurement and of the frame instead); 1 on the dress form
    pub scale: f32,
    /// underarm height relative to the waist (cm)
    pub underarm_cm: f32,
    /// elbow and wrist of side A (studio, absolute, metres) when the arm axis bends (rig); `None` = one straight axis
    pub arm_bend: Option<(Vec3, Vec3)>,
}

/// Skeleton joints of side A (the character's left, +x) of the rig in its bind pose, world space (metres). More reliable
/// than the SDF heuristics for the arm axis (which the sleeves are wrapped on).
#[derive(Debug, Clone, Copy)]
pub struct ArmJoints {
    pub shoulder: Vec3,
    pub elbow: Vec3,
    /// the hand / wrist joint: with it the sleeve axis bends at the elbow (the A-pose forearm does not continue the upper arm)
    pub wrist: Option<Vec3>,
}

impl BodyShape {
    /// The standard dress form (`new MannequinBody(kind)`), in studio space (frame = identity + z mirror).
    pub fn dress_form(kind: Figure) -> BodyShape {
        let mut b = BodyShape {
            kind,
            waist_y: 1.05,
            arm_angle_deg: 48.0,
            upper_arm_len: 0.27,
            forearm_len: 0.25,
            r_deltoid: 0.05,
            r_upper: 0.045,
            r_elbow: 0.036,
            r_wrist: 0.026,
            joint: Vec3::new(0.152, 0.31, 0.008),
            neck_cm: 42.5,
            r_thigh: 0.068,
            r_knee: 0.048,
            r_ankle: 0.032,
            hip_joint: Vec3::ZERO,
            knee: Vec3::ZERO,
            ankle: Vec3::ZERO,
            has_bust: true,
            table: FEMALE_LEVELS.to_vec(),
            separate_legs: false,
            legs: false,
            measured: false,
            model_top_y: 0.0,
            frame: ShapeFrame::IDENTITY_MIRRORED,
            report: String::new(),
            scale: 1.0,
            underarm_cm: 22.0,
            arm_bend: None,
        };
        if kind == Figure::Male {
            b.table = MALE_LEVELS.to_vec();
            b.waist_y = 1.10;
            b.upper_arm_len = 0.30;
            b.forearm_len = 0.27;
            b.r_deltoid = 0.058;
            b.r_upper = 0.05;
            b.r_elbow = 0.04;
            b.r_wrist = 0.03;
            b.joint = Vec3::new(0.178, 0.34, 0.01);
            b.neck_cm = 44.5;
            b.underarm_cm = 25.0;
            b.has_bust = false;
            b.legs = true;
            b.separate_legs = true;
            b.r_thigh = 0.08;
            b.r_knee = 0.05;
            b.r_ankle = 0.033;
            b.hip_joint = Vec3::new(0.088, b.bottom_y() + 0.07, 0.012);
            b.knee = Vec3::new(0.095, 0.50, 0.006);
            b.ankle = Vec3::new(0.10, 0.085, 0.03);
        } else {
            b.hip_joint = Vec3::new(0.07, b.bottom_y() + 0.11, 0.008);
            b.knee = Vec3::new(0.075, b.bottom_y() - 0.03, 0.012);
            b.ankle = Vec3::new(0.072, 0.08, 0.03);
        }
        b
    }

    pub fn levels(&self) -> &[[f32; 4]] {
        &self.table
    }
    pub fn bottom_y(&self) -> f32 {
        self.waist_y + self.table[0][0] * 0.01
    }
    pub fn top_y(&self) -> f32 {
        if self.measured {
            self.model_top_y
        } else {
            self.waist_y + self.table[self.table.len() - 1][0] * 0.01
        }
    }
    pub fn neck_base_y(&self) -> f32 {
        self.waist_y + self.neck_cm * 0.01
    }
    /// waist to the bottom of the torso (cm): the crotch on the male figure
    pub fn rise_cm(&self) -> f32 {
        -self.table[0][0]
    }
    pub fn mesh_bottom_y(&self) -> f32 {
        if self.legs {
            0.0
        } else {
            self.bottom_y()
        }
    }
    pub fn joint_a(&self) -> Vec3 {
        Vec3::new(self.joint.x, self.waist_y + self.joint.y, self.joint.z)
    }
    pub fn joint_b(&self) -> Vec3 {
        Vec3::new(-self.joint.x, self.waist_y + self.joint.y, self.joint.z)
    }
    pub fn arm_dir_a(&self) -> Vec3 {
        let a = self.arm_angle_deg.to_radians();
        Vec3::new(a.sin(), -a.cos(), 0.0)
    }
    pub fn arm_dir_b(&self) -> Vec3 {
        let a = self.arm_angle_deg.to_radians();
        Vec3::new(-a.sin(), -a.cos(), 0.0)
    }
    /// Point and unit direction of the arm axis at distance `along` (m) from the shoulder joint, side A or its mirror. A
    /// straight axis (dress form, no rig): the joint along `arm_dir`. A bent one: shoulder -> elbow -> wrist, the direction
    /// (it orients the sleeve's cross sections) blended across the elbow over +-3 cm.
    pub fn arm_axis_at(&self, side_a: bool, along: f32) -> (Vec3, Vec3) {
        let (p, d) = match self.arm_bend {
            None => {
                let d = self.arm_dir_a();
                (self.joint_a() + d * along, d)
            }
            Some((el, wr)) => {
                let j = self.joint_a();
                let l1 = (el - j).length();
                let (d1, d2) = ((el - j) / l1.max(1e-6), (wr - el).normalize_or_zero());
                let p = if along <= l1 { j + d1 * along } else { el + d2 * (along - l1) };
                let t = crate::unity::smooth_step(0.0, 1.0, crate::unity::inverse_lerp(l1 - 0.03, l1 + 0.03, along));
                (p, d1.lerp(d2, t).normalize_or_zero())
            }
        };
        if side_a {
            (p, d)
        } else {
            (Vec3::new(-p.x, p.y, p.z), Vec3::new(-d.x, d.y, d.z))
        }
    }
    pub fn elbow_a(&self) -> Vec3 {
        self.joint_a() + self.arm_dir_a() * self.upper_arm_len
    }
    pub fn wrist_a(&self) -> Vec3 {
        self.elbow_a() + self.arm_dir_a() * self.forearm_len
    }
    /// The body landmarks the pattern generators draft from, derived from this figure exactly as Unity does
    /// (`StudioPatterns.BodyFrame(MannequinBody)`): underarm = the measured one, `shoulderY` = underarm + 16, `shoulderX` =
    /// shoulder joint + deltoid radius - 0.7 (the shoulder line reaches over the deltoid), `neckY` = neck base. Fixed
    /// offsets scale with the body height (`scale`). On the dress form: 22 / 19.5 / 38 / 42.5.
    ///
    /// **Armhole ease** (measured bodies only, the dress form keeps Unity's numbers): the garment's underarm is put
    /// `3 s + (deltoid radius - the figure's default)` cm *below* the anatomical underarm. A real armscye is deeper than the
    /// body's (ease), and the seam loop of the sleeve must be longer than the girth of the arm that goes through it: with the
    /// anatomical depth, a body with a thicker arm than the dress form (SOMA bicep 31.9 - 33.8 cm vs ~28) closes the
    /// armhole round a loop that is too short and the drape ends 5 - 7 % strained (sleeves 10 - 16 %); with the ease the
    /// same bodies settle at 1.3 - 2 % (the sleeve fit then needs no flatter cap).
    pub fn body_frame(&self) -> tailor_pattern::BodyFrame {
        let s = self.scale;
        let r0 = if self.kind == Figure::Male { 5.8 } else { 5.0 };
        let ease = if self.measured { 3.0 * s + (self.r_deltoid * 100.0 - r0).max(0.0) } else { 0.0 };
        tailor_pattern::BodyFrame {
            underarm_y: self.underarm_cm - ease,
            shoulder_x: self.joint.x * 100.0 + self.r_deltoid * 100.0 - 0.7 * s,
            shoulder_y: self.underarm_cm + 16.0 * s,
            neck_y: self.neck_cm,
        }
    }

    /// Depth centre of the torso (studio z, + = towards the back, metres) at a height (cm from the waist): the measured
    /// section centre plus Unity's 8 mm offset. The dress form is centred (only the 8 mm).
    pub fn torso_cz_at(&self, dy_cm: f32) -> f32 {
        if !self.measured {
            return 0.008;
        }
        let t = &self.table;
        let n = t.len();
        let cz = if dy_cm <= t[0][0] {
            t[0][3]
        } else if dy_cm >= t[n - 1][0] {
            t[n - 1][3]
        } else {
            let mut v = t[n - 1][3];
            for i in 0..n - 1 {
                if dy_cm <= t[i + 1][0] {
                    let f = (dy_cm - t[i][0]) / (t[i + 1][0] - t[i][0]).max(1e-4);
                    v = lerp(t[i][3], t[i + 1][3], f);
                    break;
                }
            }
            v
        };
        cz * 0.01 + 0.008
    }

    pub fn hip_joint_a(&self) -> Vec3 {
        self.hip_joint
    }
    pub fn knee_a(&self) -> Vec3 {
        self.knee
    }
    pub fn ankle_a(&self) -> Vec3 {
        self.ankle
    }

    /// Leg A axis point and radius at a (studio) height: thigh -> knee -> ankle.
    pub fn leg_at(&self, y_world: f32) -> (Vec3, f32) {
        if y_world >= self.knee.y {
            let t = ((self.hip_joint.y - y_world) / (self.hip_joint.y - self.knee.y).max(1e-4)).clamp(0.0, 1.0);
            (self.hip_joint.lerp(self.knee, t), lerp(self.r_thigh, self.r_knee, t))
        } else {
            let t = ((self.knee.y - y_world) / (self.knee.y - self.ankle.y).max(1e-4)).clamp(0.0, 1.0);
            (self.knee.lerp(self.ankle, t), lerp(self.r_knee, self.r_ankle, t))
        }
    }

    /// Approximate half axes (m) of what a garment has to go round at a height (cm from the waist). Below the torso
    /// of a separate-legs figure this is the envelope of both legs.
    pub fn torso_radii_at(&self, dy_cm: f32) -> Vec2 {
        let mut r = self.table_radii_at(dy_cm);
        if self.separate_legs && dy_cm < self.table[0][0] + 4.0 {
            let (ax, rl) = self.leg_at(self.waist_y + dy_cm * 0.01);
            r = r.max(Vec2::new(ax.x + rl, rl + 0.01));
        }
        r
    }

    fn table_radii_at(&self, dy: f32) -> Vec2 {
        let t = &self.table;
        let n = t.len();
        if dy <= t[0][0] {
            return Vec2::new(t[0][1], t[0][2]) * 0.01;
        }
        for i in 0..n - 1 {
            if dy <= t[i + 1][0] {
                let f = (dy - t[i][0]) / (t[i + 1][0] - t[i][0]);
                return Vec2::new(lerp(t[i][1], t[i + 1][1], f), lerp(t[i][2], t[i + 1][2], f)) * 0.01;
            }
        }
        Vec2::new(t[n - 1][1], t[n - 1][2]) * 0.01
    }

    // ------------------------------------------------------------------ measurement (BodyFitter.Measure)
    /// Measure the figure from the rest pose: `rest` = body vertices (world), `sdf` = rest-pose SDF of the same body
    /// (negative inside; bake it with cell `GRID_CELL`), `kind` = the figure the garments are drafted for (its
    /// defaults seed arm lengths and the deltoid radius that is then scaled by the chest width).
    pub fn measure(rest: &[Vec3], sdf: &SdfGrid, kind: Figure) -> Result<BodyShape, String> {
        Self::measure_with(rest, sdf, kind, None)
    }

    /// As [`measure`](Self::measure); `arm` (rig joints of side A) replaces the SDF estimate of the shoulder joint and of the
    /// arm direction.
    pub fn measure_with(rest: &[Vec3], sdf: &SdfGrid, kind: Figure, arm: Option<ArmJoints>) -> Result<BodyShape, String> {
        if rest.is_empty() {
            return Err("empty body".into());
        }
        let (mut ymin, mut ymax) = (f32::MAX, f32::MIN);
        for v in rest {
            ymin = ymin.min(v.y);
            ymax = ymax.max(v.y);
        }
        let h = ymax - ymin;
        // centre the torso (waist band, arms excluded by staying near the median x) on the Y axis
        let mut xs: Vec<f32> = rest.iter().filter(|p| p.y - ymin > 0.58 * h && p.y - ymin < 0.64 * h).map(|p| p.x).collect();
        let (mut cx, mut cz) = (0.0f32, 0.0f32);
        if !xs.is_empty() {
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            cx = xs[xs.len() / 2];
            let (mut zmin, mut zmax) = (f32::MAX, f32::MIN);
            for p in rest {
                if p.y - ymin > 0.58 * h && p.y - ymin < 0.64 * h && (p.x - cx).abs() < 0.08 {
                    zmin = zmin.min(p.z);
                    zmax = zmax.max(p.z);
                }
            }
            cz = if zmin < zmax { (zmin + zmax) * 0.5 } else { 0.0 };
        }
        let frame = ShapeFrame { cx, cz, floor_y: ymin };
        let f = Field { sdf, frame };
        let mut body = BodyShape::dress_form(kind);
        // Unity rescaled the model to the figure's standard height, so its fixed offsets (9 cm joint above the underarm,
        // 11.5 cm neck, 3.5 cm table step, ...) are proportions of that height: here they scale with the body instead
        let s = h / if kind == Figure::Male { 1.80 } else { 1.70 };
        let step = GRID_CELL;
        let mut log = String::new();

        // crotch: lowest height where the body axis (x = 0) is inside, scanning up from mid thigh
        let mut crotch = 0.47 * h;
        let mut y = 0.30 * h;
        while y < 0.62 * h {
            if f.torso_slice(y, 0.0).ok {
                crotch = y;
                break;
            }
            y += step;
        }
        // underarm: scanning up the chest, the slice suddenly widens where the arms join it
        let mut underarm = 0.73 * h;
        let mut prev = f.torso_slice(0.62 * h, 0.0);
        let mut y = 0.62 * h + step;
        while y < 0.86 * h {
            let sl = f.torso_slice(y, 0.0);
            if sl.ok && prev.ok && sl.a_raw > prev.a_raw + 0.025 * s {
                underarm = y - step;
                break;
            }
            if sl.ok {
                prev = sl;
            }
            y += step;
        }
        let chest = f.torso_slice(underarm, 0.0);
        let chest_a = if chest.ok { chest.a_raw } else { 0.15 * s };
        let clamp_a = chest_a * 1.06;

        // waist: narrowest section between the hips and the ribs
        let mut waist = 0.62 * h;
        let mut min_a = f32::MAX;
        let mut y = crotch + 0.07 * h;
        while y < underarm - 0.07 * h {
            let sl = f.torso_slice(y, clamp_a);
            if sl.ok && sl.a < min_a {
                min_a = sl.a;
                waist = y;
            }
            y += step;
        }

        // shoulder joint: ~9 cm above the underarm, at the chest's half width
        let joint_y = underarm + 0.09 * s;
        let js = f.torso_slice(joint_y, clamp_a);
        let joint = Vec3::new(chest_a, joint_y - waist, (if js.ok { js.cz } else { 0.0 }) + 0.008 * s);

        // neck base: above the shoulder joint where the section is under 45% of the chest width
        let mut neck = joint_y + 0.115 * s;
        let mut y = joint_y;
        while y < joint_y + 0.2 * s {
            let sl = f.torso_slice(y, 0.0);
            if sl.ok && sl.a_raw < 0.45 * chest_a {
                neck = y;
                break;
            }
            y += step;
        }

        // torso table: crotch -> neck + 7.5 cm (head above is not dressed)
        let mut rows: Vec<[f32; 4]> = Vec::new();
        let top = neck + 0.075 * s;
        let mut y = crotch + 0.005;
        loop {
            if y > top {
                y = top;
            }
            // below the underarm the cap only has to stop hands resting on the hips; hips may be wider than the chest
            let sl = f.torso_slice(y, if y > underarm { clamp_a } else { clamp_a * 1.4 });
            if sl.ok {
                rows.push([(y - waist) * 100.0, sl.a * 100.0, sl.b * 100.0, sl.cz * 100.0]);
            }
            if y >= top {
                break;
            }
            y += 0.035 * s;
        }
        // the neck level itself (collars draft from it)
        let ns = f.torso_slice(neck, clamp_a);
        if ns.ok {
            rows.push([(neck - waist) * 100.0, ns.a * 100.0, ns.b * 100.0, ns.cz * 100.0]);
            rows.sort_by(|p, q| p[0].partial_cmp(&q[0]).unwrap());
            for i in (1..rows.len()).rev() {
                if rows[i][0] - rows[i - 1][0] < 0.5 {
                    rows.remove(i);
                }
            }
        }
        if rows.len() < 4 {
            return Err("could not measure the torso (is this the standard SOMA rest pose?)".into());
        }

        // legs: thigh just under the crotch, knee, ankle
        let (thigh, r_thigh) = f.leg_slice(crotch - 0.04 * s);
        let (knee, r_knee) = f.leg_slice(0.28 * h);
        let (ankle, r_ankle) = f.leg_slice(0.05 * h);
        let hip = Vec3::new(thigh.x, crotch + 0.07 * s, thigh.z);
        body.waist_y = waist;
        body.table = rows;
        body.joint = joint;
        body.hip_joint = hip;
        body.knee = knee;
        body.ankle = ankle;
        body.neck_cm = (neck - waist) * 100.0;
        body.separate_legs = true;
        body.legs = true;
        body.has_bust = false;
        body.measured = true;
        body.r_thigh = r_thigh.clamp(0.04, 0.12);
        body.r_knee = r_knee.clamp(0.03, 0.08);
        body.r_ankle = r_ankle.clamp(0.02, 0.06);
        body.frame = frame;
        body.model_top_y = ymax - ymin;
        body.scale = s;
        body.underarm_cm = (underarm - waist) * 100.0;

        // arm A (+x): the farthest point out (fingertips) gives the arm's direction
        let mut tip = Vec3::new(f32::MIN, joint_y, 0.0);
        for p in rest {
            let ps = frame.to_studio(*p);
            if ps.y > crotch && ps.x > tip.x {
                tip = ps;
            }
        }
        let j = body.joint_a();
        let mut dir = tip - j;
        dir.z = 0.0;
        let l = dir.length();
        if l > 0.2 * s {
            body.arm_angle_deg = dir.x.atan2(-dir.y).to_degrees();
            // dress form: upper arm 27 + forearm 25 + hand ~18 cm
            body.upper_arm_len = l * 0.385;
            body.forearm_len = l * 0.357;
        }
        // the rig knows where the arm really is: the shoulder joint and the upper arm axis (shoulder -> elbow) replace the
        // estimates (the fingertips lie off the axis when the hand bends, the joint is not at "chest half width, underarm + 9")
        let mut from_rig = false;
        if let Some(a) = arm {
            let (sh, el) = (frame.to_studio(a.shoulder), frame.to_studio(a.elbow));
            let d = el - sh;
            let plausible = d.y < -0.1 * s && d.x > 0.0 && (sh.y - joint_y).abs() < 0.12 * s && (sh.x - chest_a).abs() < 0.08 * s;
            if plausible {
                body.joint = Vec3::new(sh.x, sh.y - waist, sh.z);
                body.arm_angle_deg = d.x.atan2(-d.y).to_degrees();
                body.upper_arm_len = d.length();
                from_rig = true;
                if let Some(w) = a.wrist {
                    let wr = frame.to_studio(w);
                    if wr.y < el.y - 0.05 * s && wr.x > el.x - 0.02 * s {
                        body.arm_bend = Some((el, wr));
                        body.forearm_len = (wr - el).length();
                    }
                }
            }
        }
        let rs = chest_a / 0.153; // arm thickness follows the chest
        body.r_deltoid *= rs;
        body.r_upper *= rs;
        body.r_elbow *= rs;
        body.r_wrist *= rs;

        use std::fmt::Write;
        let _ = write!(
            log,
            "crotch {:.0} cm, waist {:.0}, underarm {:.0}, neck {:.0}; waist half width {:.1}, chest half width {:.1}; arm angle {:.0} deg{}.",
            crotch * 100.0,
            waist * 100.0,
            underarm * 100.0,
            neck * 100.0,
            min_a * 100.0,
            chest_a * 100.0,
            body.arm_angle_deg,
            if body.arm_angle_deg < 40.0 { " (arms close to the body: sleeves may start inside the arms)" } else { "" }
        );
        if from_rig {
            let _ = write!(log, " Arm axis from the rig (shoulder {:.0}, {:.0} cm).", body.joint.x * 100.0, (body.joint.y + waist) * 100.0);
        }
        body.report = log;
        Ok(body)
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    crate::unity::lerp(a, b, t)
}

#[derive(Clone, Copy, Default)]
struct Slice {
    ok: bool,
    /// half width, half depth, depth centre (m); a_raw = half width before the arm clamp
    a: f32,
    b: f32,
    cz: f32,
    a_raw: f32,
}

/// The SDF read on the studio lattice (`X(i) = i * cell`, `Z(i) = i * cell`, `Y(i) = i * cell`, origin = studio origin).
struct Field<'a> {
    sdf: &'a SdfGrid,
    frame: ShapeFrame,
}

impl Field<'_> {
    fn inside(&self, ix: i32, iy: i32, iz: i32) -> bool {
        let s = Vec3::new(ix as f32 * GRID_CELL, iy as f32 * GRID_CELL, iz as f32 * GRID_CELL);
        self.sdf.sample(self.frame.to_world(s)) < 0.0
    }
    fn iy(&self, y: f32) -> i32 {
        crate::unity::round_to_int(y / GRID_CELL)
    }
    fn iz(&self, z: f32) -> i32 {
        crate::unity::round_to_int(z / GRID_CELL)
    }

    /// Torso cross section at a height: the connected inside region of the slice around the body axis (x = 0). Cells
    /// beyond |x| = clamp_a are left out of the depth (arms in front / behind).
    fn torso_slice(&self, y: f32, clamp_a: f32) -> Slice {
        let iy = self.iy(y);
        let ix0 = 0;
        let (zlo, zhi) = (self.iz(-0.2), self.iz(0.2));
        // seed: the middle of the longest inside run along z at x = 0
        let (mut best_len, mut run, mut seed) = (0, 0, i32::MIN);
        for z in zlo..=zhi {
            if self.inside(ix0, iy, z) {
                run += 1;
                if run > best_len {
                    best_len = run;
                    seed = z - run / 2;
                }
            } else {
                run = 0;
            }
        }
        if seed == i32::MIN {
            return Slice::default();
        }
        let mut seen: HashSet<(i32, i32)> = HashSet::new();
        let mut stack: Vec<(i32, i32)> = vec![(ix0, seed)];
        seen.insert((ix0, seed));
        let (mut xmin, mut xmax) = (ix0, ix0);
        let (mut zmin, mut zmax) = (f32::MAX, f32::MIN);
        let mut limit = 200000;
        let cl = if clamp_a > 0.0 { (clamp_a / GRID_CELL).ceil() as i32 } else { i32::MAX };
        while let Some((x, z)) = stack.pop() {
            if limit == 0 {
                break;
            }
            limit -= 1;
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            if (x - ix0).abs() <= cl {
                let zf = z as f32 * GRID_CELL;
                zmin = zmin.min(zf);
                zmax = zmax.max(zf);
            }
            for (nx, nz) in [(x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)] {
                if seen.contains(&(nx, nz)) || !self.inside(nx, iy, nz) {
                    continue;
                }
                seen.insert((nx, nz));
                stack.push((nx, nz));
            }
        }
        // samples are cell centres: the surface lies about half a cell further out
        let half = GRID_CELL * 0.5;
        let a_raw = (xmax - xmin) as f32 * GRID_CELL * 0.5 + half;
        Slice {
            ok: true,
            a_raw,
            a: if clamp_a > 0.0 { a_raw.min(clamp_a) } else { a_raw },
            b: (zmax - zmin) * 0.5 + half,
            cz: (zmin + zmax) * 0.5,
        }
    }

    /// Leg (side A, x > 0) cross section: centroid and equal-area radius.
    fn leg_slice(&self, y: f32) -> (Vec3, f32) {
        let iy = self.iy(y);
        let (mut sx, mut sz, mut n) = (0.0f32, 0.0f32, 0usize);
        let xmax = (0.3 / GRID_CELL).ceil() as i32;
        for z in self.iz(-0.5)..=self.iz(0.5) {
            for x in 1..xmax {
                if self.inside(x, iy, z) {
                    sx += x as f32 * GRID_CELL;
                    sz += z as f32 * GRID_CELL;
                    n += 1;
                }
            }
        }
        let c = if n > 0 { Vec3::new(sx / n as f32, y, sz / n as f32) } else { Vec3::new(0.08, y, 0.0) };
        (c, (n as f32 * GRID_CELL * GRID_CELL / std::f32::consts::PI).sqrt())
    }
}
