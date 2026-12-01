//! Linear blend skinning with sparse top-8 weights.

use glam::{Mat4, Vec3};
use rayon::prelude::*;

pub const MAX_INFLUENCES: usize = 8;

/// Per-vertex sparse skin weights: up to 8 influences, sorted by descending weight, renormalised to sum 1.
/// Unused slots have weight 0 (and joint 0).
#[derive(Debug, Clone)]
pub struct Skin {
    pub joints: Vec<[u16; MAX_INFLUENCES]>,
    pub weights: Vec<[f32; MAX_INFLUENCES]>,
    pub joint_count: usize,
}

impl Skin {
    /// Build from a dense row-major (vcount x jcount) weight matrix, keeping the 8 largest per vertex.
    pub fn from_dense(dense: &[f32], vcount: usize, jcount: usize) -> Skin {
        assert_eq!(dense.len(), vcount * jcount, "dense weights size mismatch");
        let rows: Vec<([u16; MAX_INFLUENCES], [f32; MAX_INFLUENCES])> = (0..vcount)
            .into_par_iter()
            .map(|v| {
                let row = &dense[v * jcount..(v + 1) * jcount];
                // insertion-sorted top-8 (descending)
                let mut best = [(0.0f32, 0u16); MAX_INFLUENCES];
                for (j, &w) in row.iter().enumerate() {
                    if w <= best[MAX_INFLUENCES - 1].0 {
                        continue;
                    }
                    let mut k = MAX_INFLUENCES - 1;
                    while k > 0 && best[k - 1].0 < w {
                        best[k] = best[k - 1];
                        k -= 1;
                    }
                    best[k] = (w, j as u16);
                }
                let sum: f32 = best.iter().map(|b| b.0).sum();
                let mut ji = [0u16; MAX_INFLUENCES];
                let mut wi = [0f32; MAX_INFLUENCES];
                if sum > 0.0 {
                    for k in 0..MAX_INFLUENCES {
                        ji[k] = best[k].1;
                        wi[k] = best[k].0 / sum;
                    }
                } else {
                    wi[0] = 1.0; // unweighted vertex: follows joint 0
                }
                (ji, wi)
            })
            .collect();
        let (joints, weights) = rows.into_iter().unzip();
        Skin { joints, weights, joint_count: jcount }
    }

    pub fn vertex_count(&self) -> usize {
        self.joints.len()
    }
}

/// LBS: out[v] = sum_k w[v][k] * (mats[joint[v][k]] * rest[v]). `mats` are skinning matrices
/// (joint world * inverse bind, column-vector convention). Rayon-parallel.
pub fn skin_into(rest: &[Vec3], skin: &Skin, mats: &[Mat4], out: &mut [Vec3]) {
    assert_eq!(rest.len(), skin.vertex_count());
    assert_eq!(rest.len(), out.len());
    const CHUNK: usize = 1024;
    out.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
        for (k, o) in chunk.iter_mut().enumerate() {
            let v = ci * CHUNK + k;
            let p = rest[v];
            let (js, ws) = (&skin.joints[v], &skin.weights[v]);
            let mut acc = Vec3::ZERO;
            for s in 0..MAX_INFLUENCES {
                let w = ws[s];
                if w == 0.0 {
                    break;
                }
                acc += mats[js[s] as usize].transform_point3(p) * w;
            }
            *o = acc;
        }
    });
}

pub fn skin(rest: &[Vec3], skin: &Skin, mats: &[Mat4]) -> Vec<Vec3> {
    let mut out = vec![Vec3::ZERO; rest.len()];
    skin_into(rest, skin, mats, &mut out);
    out
}

/// Vertex normals of a posed mesh (area-weighted, right-handed outward = cross(b-a, c-a)).
pub fn normals(pos: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    tailor_geom::vertex_normals_raw(pos, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top8_keeps_largest_and_renormalises() {
        // 1 vertex, 10 joints, weights with a tail below the top 8
        let dense = [0.30, 0.25, 0.15, 0.10, 0.08, 0.05, 0.03, 0.02, 0.015, 0.005];
        let s = Skin::from_dense(&dense, 1, 10);
        assert_eq!(&s.joints[0][..3], &[0, 1, 2]);
        assert_eq!(s.joints[0][7], 7);
        let sum: f32 = s.weights[0].iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(s.weights[0].windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn identity_and_translation() {
        let rest = vec![Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 1.0, 0.0)];
        // vertex 0: joint 0 only; vertex 1: half joint 0 (identity), half joint 1 (translate +x 2)
        let dense = [1.0, 0.0, 0.5, 0.5];
        let s = Skin::from_dense(&dense, 2, 2);
        let mats = [Mat4::IDENTITY, Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0))];
        let out = skin(&rest, &s, &mats);
        assert!((out[0] - rest[0]).length() < 1e-6);
        assert!((out[1] - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-6);
    }
}
