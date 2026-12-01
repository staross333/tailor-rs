//! Triangle mesh basics. Right-handed, face normal = cross(b - a, c - a).

use glam::Vec3;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TriMesh {
    pub positions: Vec<Vec3>,
    pub indices: Vec<u32>,
}

impl TriMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Regular grid in the XY plane, centred on x = 0, spanning y in [0, height_m].
/// `nx`/`ny` are the number of cells (vertices = (nx+1)*(ny+1)). Normals face +Z.
pub fn grid(width_m: f32, height_m: f32, nx: usize, ny: usize) -> TriMesh {
    let nx = nx.max(1);
    let ny = ny.max(1);
    let mut positions = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            let x = (i as f32 / nx as f32 - 0.5) * width_m;
            let y = j as f32 / ny as f32 * height_m;
            positions.push(Vec3::new(x, y, 0.0));
        }
    }
    let stride = (nx + 1) as u32;
    let mut indices = Vec::with_capacity(nx * ny * 6);
    for j in 0..ny as u32 {
        for i in 0..nx as u32 {
            let a = j * stride + i;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            // CCW seen from +Z.
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    TriMesh { positions, indices }
}

/// Area-weighted vertex normals (unnormalised face cross products summed, then normalised).
pub fn vertex_normals(mesh: &TriMesh) -> Vec<Vec3> {
    vertex_normals_raw(&mesh.positions, &mesh.indices)
}

/// Same as [`vertex_normals`] on borrowed buffers (no copy of the positions).
pub fn vertex_normals_raw(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; positions.len()];
    for t in indices.chunks_exact(3) {
        let (ia, ib, ic) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let (a, b, c) = (positions[ia], positions[ib], positions[ic]);
        let f = (b - a).cross(c - a); // magnitude = 2 * area
        n[ia] += f;
        n[ib] += f;
        n[ic] += f;
    }
    for v in &mut n {
        *v = v.try_normalize().unwrap_or(Vec3::Y);
    }
    n
}

/// Fan-triangulate polygons. `fvi` is the flat vertex index list, `fvc` the vertex count per face.
/// A face (v0, v1, ..., vk) becomes (v0, v1, v2), (v0, v2, v3), ...; faces with < 3 vertices are skipped.
pub fn triangulate_polys(fvi: &[u32], fvc: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(fvc.len() * 6);
    let mut off = 0usize;
    for &c in fvc {
        let c = c as usize;
        if c >= 3 && off + c <= fvi.len() {
            let v0 = fvi[off];
            for k in 1..c - 1 {
                out.extend_from_slice(&[v0, fvi[off + k], fvi[off + k + 1]]);
            }
        }
        off += c;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_counts_and_extent() {
        let g = grid(2.0, 1.0, 4, 2);
        assert_eq!(g.positions.len(), 5 * 3);
        assert_eq!(g.triangle_count(), 4 * 2 * 2);
        assert!(g.indices.iter().all(|&i| (i as usize) < g.positions.len()));
        assert_eq!(g.positions[0], Vec3::new(-1.0, 0.0, 0.0));
        assert_eq!(*g.positions.last().unwrap(), Vec3::new(1.0, 1.0, 0.0));
    }

    #[test]
    fn grid_faces_plus_z() {
        let g = grid(1.0, 1.0, 3, 3);
        for n in vertex_normals(&g) {
            assert!((n - Vec3::Z).length() < 1e-5, "{n:?}");
        }
    }

    #[test]
    fn normals_right_handed_single_triangle() {
        let m = TriMesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            indices: vec![0, 1, 2],
        };
        for n in vertex_normals(&m) {
            assert!((n - Vec3::Z).length() < 1e-6);
        }
    }

    #[test]
    fn normals_area_weighted() {
        // Vertex 0 shared by a big triangle facing +Z and a small one facing +X.
        let m = TriMesh {
            positions: vec![
                Vec3::ZERO,
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(0.0, 10.0, 0.0), // big: +Z, area 50
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0), // small: (0,1,0)x(0,0,1)... see below
            ],
            indices: vec![0, 1, 2, 0, 3, 4],
        };
        let n = vertex_normals(&m);
        // small face normal = cross((0,1,0),(0,0,1)) = +X, area 0.5 -> 2A = 1; big 2A = 100.
        let expect = Vec3::new(1.0, 0.0, 100.0).normalize();
        assert!((n[0] - expect).length() < 1e-5, "{:?}", n[0]);
    }

    #[test]
    fn triangulate_quads_and_ngons() {
        // quad (0..3), triangle (4,5,6), pentagon (7..11), degenerate 2-gon (12,13)
        let fvi: Vec<u32> = (0..14).collect();
        let fvc = [4, 3, 5, 2];
        let t = triangulate_polys(&fvi, &fvc);
        assert_eq!(
            t,
            vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 7, 8, 9, 7, 9, 10, 7, 10, 11]
        );
        // triangle count = sum(c - 2) for c >= 3
        assert_eq!(t.len() / 3, 2 + 1 + 3);
    }

    #[test]
    fn triangulate_truncated_input_is_safe() {
        let t = triangulate_polys(&[0, 1, 2], &[4]);
        assert!(t.is_empty());
    }
}
