//! Tailoring landmarks and girths on the SOMA canonical topology (mid LOD, 18,056 vertices).
//!
//! Port of the *evaluation* half of Unity `SomaLandmarks` (Measure / GirthPoints / HullPerimeter).
//! The definitions are reused as data: `data/soma_landmarks.json` is the file Unity defined on a
//! reference body (girths = mesh edge crossings `(v0, v1, t)`, points = canonical vertices). The canonical
//! vertex order is the same in somax-char `package.npz` (`mid_*`), and so is the handedness of the sides
//! (left = +x, front = +z in the package; Unity's studio space only differs in the sign of z, which matters
//! for the stored plane normals only: those are recomputed here from the joints).
//!
//! Girth = perimeter of the 2D convex hull of the crossing points in the measuring plane (a tape measure
//! bridges hollows, e.g. between the breasts). The hull points are returned as the display loop.

use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

pub const SOMA_MID_VERTEX_COUNT: usize = 18056;
const SOMA_JSON: &str = include_str!("../data/soma_landmarks.json");

#[derive(Debug, Clone, Deserialize)]
struct V3 {
    x: f32,
    y: f32,
    z: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Girth {
    pub name: String,
    pub v0: Vec<u32>,
    pub v1: Vec<u32>,
    pub t: Vec<f32>,
    normal: V3,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Point {
    pub name: String,
    pub vertex: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Landmarks {
    pub girths: Vec<Girth>,
    pub points: Vec<Point>,
}

/// Measurements of one posed body. Girths / levels / lengths in cm, points and loops in metres.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Measurements {
    pub girth_cm: BTreeMap<String, f32>,
    /// height (y) of the centre of each girth loop
    pub level_cm: BTreeMap<String, f32>,
    pub length_cm: BTreeMap<String, f32>,
    pub points: BTreeMap<String, [f32; 3]>,
    /// convex hull of each girth (the tape-measure path), for display
    pub loops: BTreeMap<String, Vec<[f32; 3]>>,
}

impl Landmarks {
    /// The Unity-defined SOMA landmarks (embedded JSON).
    pub fn soma_default() -> Landmarks {
        serde_json::from_str(SOMA_JSON).expect("embedded soma_landmarks.json")
    }

    /// Largest vertex index referenced (to validate against a mesh).
    pub fn max_vertex(&self) -> u32 {
        let mut m = 0;
        for g in &self.girths {
            m = m.max(g.v0.iter().copied().max().unwrap_or(0)).max(g.v1.iter().copied().max().unwrap_or(0));
        }
        for p in &self.points {
            m = m.max(p.vertex);
        }
        m
    }

    pub fn girth_points(g: &Girth, v: &[Vec3]) -> Vec<Vec3> {
        (0..g.t.len())
            .map(|i| v[g.v0[i] as usize].lerp(v[g.v1[i] as usize], g.t[i]))
            .collect()
    }

    /// Measure a posed body. `joints` = joint positions by SOMA name (posed). `posed` selects bone-aligned
    /// planes for the legs too (at rest the stored vertical planes are used, as in Unity).
    pub fn measure(&self, v: &[Vec3], joints: &HashMap<String, Vec3>, posed: bool) -> Measurements {
        let mut m = Measurements::default();
        let j = |n: &str| joints.get(n).copied().unwrap_or(Vec3::ZERO);
        for g in &self.girths {
            let pts = Self::girth_points(g, v);
            let n = self.plane_normal(g, joints, posed);
            let (per, hull) = hull_perimeter(&pts, n);
            let c = pts.iter().fold(Vec3::ZERO, |a, &p| a + p) / pts.len().max(1) as f32;
            m.girth_cm.insert(g.name.clone(), per * 100.0);
            m.level_cm.insert(g.name.clone(), c.y * 100.0);
            m.loops.insert(g.name.clone(), hull.iter().map(|p| p.to_array()).collect());
        }
        for p in &self.points {
            m.points.insert(p.name.clone(), v[p.vertex as usize].to_array());
        }
        let lvl = |n: &str| m.level_cm.get(n).copied().unwrap_or(0.0);
        let pt = |n: &str| m.points.get(n).map(|a| Vec3::from(*a)).unwrap_or(Vec3::ZERO);
        let mut l: BTreeMap<String, f32> = BTreeMap::new();
        l.insert("waist_to_hip".into(), lvl("waist") - lvl("hip"));
        l.insert("waist_to_crotch".into(), lvl("waist") - pt("crotch").y * 100.0);
        l.insert("waist_height".into(), lvl("waist"));
        l.insert("waist_to_knee".into(), lvl("waist") - j("LeftShin").y * 100.0);
        l.insert("waist_to_ankle".into(), lvl("waist") - j("LeftFoot").y * 100.0);
        l.insert(
            "arm_length".into(),
            ((pt("shoulder_L") - j("LeftForeArm")).length() + (j("LeftForeArm") - j("LeftHand")).length()) * 100.0,
        );
        l.insert("upper_arm_length".into(), (pt("shoulder_L") - j("LeftForeArm")).length() * 100.0);
        l.insert("shoulder_width".into(), (pt("shoulder_L") - pt("shoulder_R")).length() * 100.0);
        l.insert("back_neck_to_waist".into(), pt("neck_back").y * 100.0 - lvl("waist"));
        l.insert("front_neck_to_waist".into(), pt("neck_front").y * 100.0 - lvl("waist"));
        l.insert("armhole_depth".into(), (pt("shoulder_L").y - pt("armpit_L").y) * 100.0);
        l.insert("bust_point_distance".into(), (pt("bust_L") - pt("bust_R")).length() * 100.0);
        l.insert("neck_to_shoulder".into(), (pt("neck_side_L") - pt("shoulder_L")).length() * 100.0);
        l.insert("neck_to_bust_point".into(), (pt("neck_side_L") - pt("bust_L")).length() * 100.0);
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for p in v {
            lo = lo.min(p.y);
            hi = hi.max(p.y);
        }
        l.insert("stature".into(), (hi - lo) * 100.0);
        m.length_cm = l;
        m
    }

    /// Plane normal of a girth: vertical for the torso; across the bone for arms (and legs when posed).
    fn plane_normal(&self, g: &Girth, joints: &HashMap<String, Vec3>, posed: bool) -> Vec3 {
        let bone = |a: &str, b: &str| -> Option<Vec3> {
            let (pa, pb) = (joints.get(a)?, joints.get(b)?);
            (*pb - *pa).try_normalize()
        };
        let (base, side) = match g.name.rsplit_once('_') {
            Some((b, "L")) => (b, "Left"),
            Some((b, "R")) => (b, "Right"),
            _ => return Vec3::Y,
        };
        let n = match base {
            "bicep" | "elbow" => bone(&format!("{side}Arm"), &format!("{side}ForeArm")),
            "wrist" => bone(&format!("{side}ForeArm"), &format!("{side}Hand")),
            "thigh" | "knee" if posed => bone(&format!("{side}Leg"), &format!("{side}Shin")),
            "calf" if posed => bone(&format!("{side}Shin"), &format!("{side}Foot")),
            _ => None,
        };
        n.unwrap_or_else(|| {
            let s = Vec3::new(g.normal.x, g.normal.y, g.normal.z);
            s.try_normalize().unwrap_or(Vec3::Y)
        })
    }
}

/// Tape-measure length: perimeter of the 2D convex hull of `pts` projected on the plane with normal `n`.
/// Returns (perimeter, hull points in 3D, counter-clockwise in the plane basis).
pub fn hull_perimeter(pts: &[Vec3], n: Vec3) -> (f32, Vec<Vec3>) {
    if pts.len() < 3 {
        return (0.0, Vec::new());
    }
    let n = n.normalize();
    let u = n.cross(if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }).normalize();
    let w = n.cross(u);
    let mut p2: Vec<(f32, f32, usize)> = pts.iter().enumerate().map(|(i, p)| (p.dot(u), p.dot(w), i)).collect();
    p2.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.partial_cmp(&b.1).unwrap()));
    let cross = |o: &(f32, f32, usize), a: &(f32, f32, usize), b: &(f32, f32, usize)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut h: Vec<(f32, f32, usize)> = Vec::new();
    for k in 0..2 {
        let start = h.len();
        for j in 0..p2.len() {
            let p = if k == 0 { p2[j] } else { p2[p2.len() - 1 - j] };
            while h.len() >= start + 2 && cross(&h[h.len() - 2], &h[h.len() - 1], &p) <= 0.0 {
                h.pop();
            }
            h.push(p);
        }
        h.pop();
    }
    let mut per = 0.0;
    let mut hull = Vec::with_capacity(h.len());
    for k in 0..h.len() {
        let (a, b) = (h[k], h[(k + 1) % h.len()]);
        per += ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
        hull.push(pts[a.2]);
    }
    (per, hull)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_json_parses() {
        let l = Landmarks::soma_default();
        assert_eq!(l.girths.len(), 19);
        assert_eq!(l.points.len(), 17);
        assert!(l.max_vertex() < SOMA_MID_VERTEX_COUNT as u32);
        for g in &l.girths {
            assert!(!g.t.is_empty() && g.t.len() == g.v0.len() && g.t.len() == g.v1.len(), "{}", g.name);
        }
        assert!(l.girths.iter().any(|g| g.name == "waist") && l.points.iter().any(|p| p.name == "crotch"));
    }

    #[test]
    fn hull_of_square_with_interior_points() {
        let pts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.5, 0.0, 0.5),
            Vec3::new(0.2, 0.0, 0.7),
        ];
        let (per, hull) = hull_perimeter(&pts, Vec3::Y);
        assert!((per - 4.0).abs() < 1e-5, "{per}");
        assert_eq!(hull.len(), 4);
    }

    #[test]
    fn hull_of_circle_approximates_circumference() {
        let r = 0.15;
        let pts: Vec<Vec3> = (0..200)
            .map(|i| {
                let a = i as f32 / 200.0 * std::f32::consts::TAU;
                Vec3::new(r * a.cos(), 1.2, r * a.sin())
            })
            .collect();
        let (per, _) = hull_perimeter(&pts, Vec3::Y);
        assert!((per - std::f32::consts::TAU * r).abs() < 2e-3, "{per}");
    }
}
