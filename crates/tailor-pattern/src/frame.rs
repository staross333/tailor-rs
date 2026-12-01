//! Body landmarks the generators draft from (Unity `StudioPatterns.BodyFrame`) and the measurement record
//! produced by `Body.measure` (girths / levels / lengths in cm, landmark points in metres).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// cm, pattern space: y up from the natural waist. Dress form: underarm 22, shoulder (19.5, 38), neck 42.5.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BodyFrame {
    pub underarm_y: f32,
    pub shoulder_x: f32,
    pub shoulder_y: f32,
    pub neck_y: f32,
}

impl Default for BodyFrame {
    fn default() -> Self {
        BodyFrame { underarm_y: 22.0, shoulder_x: 19.5, shoulder_y: 38.0, neck_y: 42.5 }
    }
}

/// The JSON of `Body.measure` (extra keys such as `loops` are ignored).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Measure {
    pub girth_cm: BTreeMap<String, f32>,
    pub level_cm: BTreeMap<String, f32>,
    pub length_cm: BTreeMap<String, f32>,
    /// landmark points, metres (x left = +, y up, z front = +)
    pub points: BTreeMap<String, [f32; 3]>,
}

impl Measure {
    pub fn from_json(s: &str) -> Result<Measure, String> {
        serde_json::from_str(s).map_err(|e| format!("measurements json: {e}"))
    }
    pub fn g(&self, n: &str) -> f32 {
        self.girth_cm.get(n).copied().unwrap_or(0.0)
    }
    pub fn len(&self, n: &str) -> f32 {
        self.length_cm.get(n).copied().unwrap_or(0.0)
    }
    pub fn level(&self, n: &str) -> Option<f32> {
        self.level_cm.get(n).copied()
    }
    pub fn point(&self, n: &str) -> Option<[f32; 3]> {
        self.points.get(n).copied()
    }
}

impl BodyFrame {
    /// Frame from a measured SOMA body.
    ///
    /// Unity derives it from the signed-distance field (`BodyFitter.Measure` -> `BodyFrame(MannequinBody)`):
    /// underarm = the height where the torso section widens (arms join), shoulder joint 9 cm above it,
    /// `shoulderY = joint + 7` (= underarm + 16), `shoulderX = chest half width + deltoid radius - 0.7`,
    /// `neckY` = the neck base height. Here the same quantities come from the SOMA landmarks / girths:
    /// - `underarm_y` = mean height of the armpit landmarks minus the waist girth height,
    /// - `shoulder_y` = underarm + 16 (Unity's fixed rule),
    /// - `shoulder_x` = half the distance between the shoulder landmarks (x extent of the shoulder points),
    /// - `neck_y` = height of the neck-base girth minus the waist height.
    /// Missing landmarks fall back to the dress form values.
    pub fn from_measure(m: &Measure) -> BodyFrame {
        let d = BodyFrame::default();
        let waist = match m.level("waist") {
            Some(w) => w,
            None => return d,
        };
        let mut f = d;
        let ys: Vec<f32> = ["armpit_L", "armpit_R"].iter().filter_map(|n| m.point(n)).map(|p| p[1] * 100.0).collect();
        if !ys.is_empty() {
            f.underarm_y = ys.iter().sum::<f32>() / ys.len() as f32 - waist;
        }
        f.shoulder_y = f.underarm_y + 16.0;
        if let (Some(l), Some(r)) = (m.point("shoulder_L"), m.point("shoulder_R")) {
            f.shoulder_x = (l[0] - r[0]).abs() * 50.0;
        }
        if let Some(n) = m.level("neck_base") {
            f.neck_y = n - waist;
        }
        f
    }

    pub fn is_sane(&self) -> bool {
        self.underarm_y > 5.0
            && self.shoulder_y > self.underarm_y + 4.0
            && self.neck_y > self.shoulder_y
            && self.shoulder_x > 8.0
    }
}
