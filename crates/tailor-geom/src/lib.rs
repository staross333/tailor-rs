//! tailor-geom: geometry primitives shared by the tailor-rs crates.

pub mod mesh;
pub mod poly2d;

pub use glam;
pub use mesh::{grid, triangulate_polys, vertex_normals, vertex_normals_raw, TriMesh};
