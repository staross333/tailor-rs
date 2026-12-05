//! tailor-body: the SOMA body for tailor-rs. LBS posing, body parts, SDF bake, landmarks / girths.

pub mod landmarks;
pub mod layers;
pub mod parts;
pub mod sdf;
pub mod skin;

pub use glam;
pub use landmarks::{hull_perimeter, Landmarks, Measurements};
pub use parts::{joint_parts, part_of_joint, vertex_parts, PART_COUNT, PART_NAMES};
pub use sdf::{bake, bake_with, SdfGrid};
pub use skin::{skin, skin_into, Skin};

use glam::{Mat4, Vec3};
use std::collections::HashMap;

/// A rigged body: rest mesh + skin + joint bind poses + part labels (+ SOMA landmarks when the mesh is the
/// 18,056-vertex mid topology).
pub struct Body {
    pub rest: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub joint_names: Vec<String>,
    pub skin: Skin,
    /// joint bind world transforms (column-vector convention)
    pub bind_world: Vec<Mat4>,
    pub parts: Vec<u8>,
    pub landmarks: Option<Landmarks>,
}

impl Body {
    /// `weights` dense row-major (V x J).
    pub fn new(
        rest: Vec<Vec3>,
        indices: Vec<u32>,
        joint_names: Vec<String>,
        weights: &[f32],
        bind_world: Vec<Mat4>,
    ) -> Result<Body, String> {
        let (v, j) = (rest.len(), joint_names.len());
        if weights.len() != v * j {
            return Err(format!("weights have {} values, expected {} x {} = {}", weights.len(), v, j, v * j));
        }
        if bind_world.len() != j {
            return Err(format!("bind_world has {} joints, expected {}", bind_world.len(), j));
        }
        if indices.len() % 3 != 0 || indices.iter().any(|&i| i as usize >= v) {
            return Err("bad index buffer".into());
        }
        let skin = Skin::from_dense(weights, v, j);
        let parts = vertex_parts(&skin, &joint_parts(&joint_names));
        let landmarks = if v == landmarks::SOMA_MID_VERTEX_COUNT {
            let l = Landmarks::soma_default();
            if (l.max_vertex() as usize) < v { Some(l) } else { None }
        } else {
            None
        };
        Ok(Body { rest, indices, joint_names, skin, bind_world, parts, landmarks })
    }

    pub fn vertex_count(&self) -> usize {
        self.rest.len()
    }

    /// LBS with skinning matrices (joint world * inverse bind).
    pub fn pose(&self, mats: &[Mat4]) -> Result<Vec<Vec3>, String> {
        if mats.len() != self.joint_names.len() {
            return Err(format!("expected {} joint matrices, got {}", self.joint_names.len(), mats.len()));
        }
        Ok(skin(&self.rest, &self.skin, mats))
    }

    pub fn normals(&self, pos: &[Vec3]) -> Vec<Vec3> {
        skin::normals(pos, &self.indices)
    }

    pub fn bake_sdf(&self, pos: &[Vec3], cell: f32, pad: f32) -> SdfGrid {
        bake(pos, &self.indices, cell, pad)
    }

    /// The collision layers of a posed body (`layers::bake_layers`): full body, no arms, skirt hull, arms only.
    pub fn bake_layers(&self, pos: &[Vec3], cell: f32, pad: f32) -> SdfGrid {
        layers::bake_layers(pos, &self.indices, &self.parts, cell, pad)
    }

    /// Joint world positions by name for the given skinning matrices (None = bind pose).
    pub fn joint_positions(&self, mats: Option<&[Mat4]>) -> HashMap<String, Vec3> {
        let mut m = HashMap::new();
        for (j, name) in self.joint_names.iter().enumerate() {
            let w = match mats {
                Some(s) => s[j] * self.bind_world[j],
                None => self.bind_world[j],
            };
            m.insert(name.clone(), w.w_axis.truncate());
        }
        m
    }

    /// Girths / landmark points / lengths of a posed mesh. `mats` = the skinning matrices of that pose (None = rest).
    pub fn measure(&self, pos: &[Vec3], mats: Option<&[Mat4]>) -> Result<Measurements, String> {
        let l = self.landmarks.as_ref().ok_or("no landmarks: not the 18,056-vertex SOMA mid mesh")?;
        if pos.len() != self.rest.len() {
            return Err("pos has the wrong vertex count".into());
        }
        let joints = self.joint_positions(mats);
        Ok(l.measure(pos, &joints, mats.is_some()))
    }
}
