//! PyO3 bindings: Python module `tailor_rs`.

use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2, PyArrayLike3,
    PyArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tailor_body::{Body as RsBody, SdfGrid};
use tailor_geom::glam::{Mat4, Vec3};
use tailor_geom::{self as geom, TriMesh};

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Fan-triangulate polygons. `fvi` flat vertex indices, `fvc` vertex count per face -> (3*T,) uint32.
#[pyfunction]
fn triangulate_polys<'py>(
    py: Python<'py>,
    fvi: PyArrayLike1<'py, u32, AllowTypeChange>,
    fvc: PyArrayLike1<'py, u32, AllowTypeChange>,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let fvi = fvi.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let fvc = fvc.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(geom::triangulate_polys(fvi, fvc).into_pyarray(py))
}

fn positions_from(arr: &PyArrayLike2<'_, f32, AllowTypeChange>) -> PyResult<Vec<Vec3>> {
    let a = arr.as_array();
    if a.ncols() != 3 {
        return Err(PyValueError::new_err("positions must have shape (N, 3)"));
    }
    Ok(a.rows().into_iter().map(|r| Vec3::new(r[0], r[1], r[2])).collect())
}

fn to_flat(v: &[Vec3]) -> Vec<f32> {
    let mut out = Vec::with_capacity(v.len() * 3);
    for p in v {
        out.extend_from_slice(&[p.x, p.y, p.z]);
    }
    out
}

fn to_array2<'py>(py: Python<'py>, v: &[Vec3]) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let n = v.len();
    to_flat(v)
        .into_pyarray(py)
        .reshape([n, 3])
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Area-weighted vertex normals. pos (N,3) f32, idx (3*T,) u32 -> (N,3) f32.
#[pyfunction]
fn vertex_normals<'py>(
    py: Python<'py>,
    pos: PyArrayLike2<'py, f32, AllowTypeChange>,
    idx: PyArrayLike1<'py, u32, AllowTypeChange>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let positions = positions_from(&pos)?;
    let indices = idx.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?.to_vec();
    if indices.len() % 3 != 0 || indices.iter().any(|&i| i as usize >= positions.len()) {
        return Err(PyValueError::new_err("bad index buffer"));
    }
    let n = geom::vertex_normals(&TriMesh { positions, indices });
    to_array2(py, &n)
}

/// Placeholder "cloth": a grid hung at 1.2 m in front of the body, displaced by a travelling sine wave.
#[pyclass]
struct WaveCloth {
    rest: TriMesh,
}

#[pymethods]
impl WaveCloth {
    #[new]
    #[pyo3(signature = (width=0.8, height=0.8, nx=40, ny=40))]
    fn new(width: f32, height: f32, nx: usize, ny: usize) -> Self {
        let mut rest = geom::grid(width, height, nx, ny);
        // Grid spans y in [0, height]; hang it so its top edge is at 1.2 m.
        for p in &mut rest.positions {
            p.y += 1.2 - height;
            p.z = 0.25;
        }
        Self { rest }
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.rest.positions.len()
    }

    fn indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        self.rest.indices.clone().into_pyarray(py)
    }

    fn step<'py>(&self, py: Python<'py>, t: f32) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let out: Vec<Vec3> = self
            .rest
            .positions
            .iter()
            .map(|p| {
                let w = 0.06 * (p.x * 9.0 + p.y * 4.0 - t * 3.0).sin();
                Vec3::new(p.x, p.y, p.z + w)
            })
            .collect();
        to_array2(py, &out)
    }
}

// ---------------------------------------------------------------------------------------------- M1: body

/// (J,4,4) float array of column-vector matrices -> glam matrices.
fn mats_from(arr: &PyArrayLike3<'_, f32, AllowTypeChange>) -> PyResult<Vec<Mat4>> {
    let a = arr.as_array();
    let s = a.shape();
    if s[1] != 4 || s[2] != 4 {
        return Err(PyValueError::new_err("matrices must have shape (J, 4, 4)"));
    }
    let mut out = Vec::with_capacity(s[0]);
    for j in 0..s[0] {
        let mut cols = [0f32; 16];
        for r in 0..4 {
            for c in 0..4 {
                cols[c * 4 + r] = a[[j, r, c]];
            }
        }
        out.push(Mat4::from_cols_array(&cols));
    }
    Ok(out)
}

fn verr(e: String) -> PyErr {
    PyValueError::new_err(e)
}

/// Signed distance grid (negative inside). Created by `Body.bake_sdf`.
#[pyclass(name = "SdfGrid")]
struct PySdfGrid {
    inner: std::sync::Arc<SdfGrid>,
    bake_ms: f64,
}

#[pymethods]
impl PySdfGrid {
    #[getter]
    fn dims(&self) -> (u32, u32, u32) {
        (self.inner.dims.x, self.inner.dims.y, self.inner.dims.z)
    }
    #[getter]
    fn origin(&self) -> (f32, f32, f32) {
        (self.inner.origin.x, self.inner.origin.y, self.inner.origin.z)
    }
    #[getter]
    fn cell(&self) -> f32 {
        self.inner.cell
    }
    #[getter]
    fn bake_ms(&self) -> f64 {
        self.bake_ms
    }

    /// Horizontal slice at height y -> (nx, nz) float32; element [ix, iz] is at
    /// x = origin.x + ix*cell, z = origin.z + iz*cell.
    fn slice_y<'py>(&self, py: Python<'py>, y: f32) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (nx, nz) = (self.inner.dims.x as usize, self.inner.dims.z as usize);
        let s = py.detach(|| self.inner.slice_y(y));
        s.into_pyarray(py).reshape([nx, nz]).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Trilinear samples at points (N,3) -> (N,) float32.
    /// `layer`: collision layer of a layered grid (`Body.bake_layers`), the solver's trilinear sample.
    #[pyo3(signature = (points, layer=0))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        points: PyArrayLike2<'py, f32, AllowTypeChange>,
        layer: usize,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let p = positions_from(&points)?;
        let out: Vec<f32> = if layer == 0 {
            p.iter().map(|&q| self.inner.sample(q)).collect()
        } else {
            p.iter().map(|&q| tailor_sim::solver::sample_grad_layer(&self.inner, q, layer).0).collect()
        };
        Ok(out.into_pyarray(py))
    }

    #[getter]
    fn layers(&self) -> usize {
        self.inner.layers()
    }

    /// Gradients at points (N,3) -> (N,3) float32.
    fn gradient<'py>(
        &self,
        py: Python<'py>,
        points: PyArrayLike2<'py, f32, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let p = positions_from(&points)?;
        let out: Vec<Vec3> = p.iter().map(|&q| self.inner.gradient(q)).collect();
        to_array2(py, &out)
    }
}

/// Rigged SOMA body: LBS posing, normals, body parts, SDF bake, girths / landmarks.
#[pyclass(name = "Body")]
struct PyBody {
    inner: RsBody,
}

#[pymethods]
impl PyBody {
    /// rest (V,3) f32, tris (T,3) u32, joint_names list[str], weights dense (V,J) f32, bind_world (J,4,4) f32.
    #[new]
    fn new<'py>(
        rest: PyArrayLike2<'py, f32, AllowTypeChange>,
        tris: PyArrayLike2<'py, u32, AllowTypeChange>,
        joint_names: Vec<String>,
        weights: PyArrayLike2<'py, f32, AllowTypeChange>,
        bind_world: PyArrayLike3<'py, f32, AllowTypeChange>,
    ) -> PyResult<Self> {
        let rest_v = positions_from(&rest)?;
        let tri_a = tris.as_array();
        if tri_a.ncols() != 3 {
            return Err(PyValueError::new_err("tris must have shape (T, 3)"));
        }
        let idx: Vec<u32> = tri_a.iter().copied().collect();
        let w = weights.as_array();
        if w.nrows() != rest_v.len() || w.ncols() != joint_names.len() {
            return Err(PyValueError::new_err("weights must have shape (V, J)"));
        }
        let wv: Vec<f32> = w.iter().copied().collect();
        let bw = mats_from(&bind_world)?;
        let inner = RsBody::new(rest_v, idx, joint_names, &wv, bw).map_err(verr)?;
        Ok(Self { inner })
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.inner.vertex_count()
    }

    #[getter]
    fn joint_names(&self) -> Vec<String> {
        self.inner.joint_names.clone()
    }

    #[getter]
    fn has_landmarks(&self) -> bool {
        self.inner.landmarks.is_some()
    }

    /// LBS: skinning matrices (J,4,4) (joint world * inverse bind, column vectors) -> (V,3) float32.
    fn pose<'py>(
        &self,
        py: Python<'py>,
        mats: PyArrayLike3<'py, f32, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let m = mats_from(&mats)?;
        let out = py.detach(|| self.inner.pose(&m)).map_err(verr)?;
        to_array2(py, &out)
    }

    /// Vertex normals of a posed mesh (V,3) -> (V,3).
    fn normals<'py>(
        &self,
        py: Python<'py>,
        pos: PyArrayLike2<'py, f32, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let p = positions_from(&pos)?;
        if p.len() != self.inner.vertex_count() {
            return Err(PyValueError::new_err("pos has the wrong vertex count"));
        }
        let n = py.detach(|| self.inner.normals(&p));
        to_array2(py, &n)
    }

    /// Body part id per vertex (uint8). See `part_names()`.
    fn parts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        self.inner.parts.clone().into_pyarray(py)
    }

    fn part_names(&self) -> Vec<&'static str> {
        tailor_body::PART_NAMES.to_vec()
    }

    /// Bake the SDF of the posed mesh `pos` (V,3).
    #[pyo3(signature = (pos, cell=0.01, pad=0.05))]
    fn bake_sdf<'py>(
        &self,
        py: Python<'py>,
        pos: PyArrayLike2<'py, f32, AllowTypeChange>,
        cell: f32,
        pad: f32,
    ) -> PyResult<PySdfGrid> {
        let p = positions_from(&pos)?;
        if p.len() != self.inner.vertex_count() {
            return Err(PyValueError::new_err("pos has the wrong vertex count"));
        }
        if !(cell > 0.0) {
            return Err(PyValueError::new_err("cell must be > 0"));
        }
        let t0 = std::time::Instant::now();
        let g = py.detach(|| self.inner.bake_sdf(&p, cell, pad));
        Ok(PySdfGrid { inner: std::sync::Arc::new(g), bake_ms: t0.elapsed().as_secs_f64() * 1000.0 })
    }

    /// Collision layers of the posed mesh `pos` (V,3) stacked in one grid: 0 full body, 1 no arms, 2 skirt (legs
    /// bridged by their convex hull per height), 3 arms only. `sample` reads layer 0.
    #[pyo3(signature = (pos, cell=0.015, pad=0.05))]
    fn bake_layers<'py>(&self, py: Python<'py>, pos: PyArrayLike2<'py, f32, AllowTypeChange>, cell: f32, pad: f32) -> PyResult<PySdfGrid> {
        let p = positions_from(&pos)?;
        if p.len() != self.inner.vertex_count() {
            return Err(PyValueError::new_err("pos has the wrong vertex count"));
        }
        if !(cell > 0.0) {
            return Err(PyValueError::new_err("cell must be > 0"));
        }
        let t0 = std::time::Instant::now();
        let g = py.detach(|| self.inner.bake_layers(&p, cell, pad));
        Ok(PySdfGrid { inner: std::sync::Arc::new(g), bake_ms: t0.elapsed().as_secs_f64() * 1000.0 })
    }

    /// Measure the figure for arranging garments from the rest pose: `sdf` = rest SDF baked with cell 0.008
    /// (`bake_sdf(rest, 0.008, 0.06)`), figure = "female" | "male" (seeds the arm proportions).
    ///
    /// `arm` = optional `[[x, y, z] shoulder joint, [x, y, z] elbow joint, [x, y, z] wrist joint (optional)]` of the
    /// character's left arm (+x) in the bind pose (metres, world space): the sleeves are placed on that axis (bent at the
    /// elbow with the wrist) instead of the SDF estimate.
    #[pyo3(signature = (sdf, figure="female", arm=None))]
    fn measure_shape<'py>(&self, py: Python<'py>, sdf: PyRef<'py, PySdfGrid>, figure: &str, arm: Option<Vec<[f32; 3]>>) -> PyResult<PyBodyShape> {
        let fig = figure_from(figure)?;
        let (rest, grid) = (&self.inner.rest, &sdf.inner);
        if matches!(&arm, Some(a) if a.len() < 2) {
            return Err(PyValueError::new_err("arm needs [shoulder, elbow] (+ wrist) joints"));
        }
        let arm = arm.map(|a| tailor_garment::ArmJoints { shoulder: Vec3::from(a[0]), elbow: Vec3::from(a[1]), wrist: a.get(2).map(|w| Vec3::from(*w)) });
        let inner = py.detach(|| RsShape::measure_with(rest, grid, fig, arm)).map_err(verr)?;
        Ok(PyBodyShape { inner })
    }

    /// Girths (cm), levels (cm), lengths (cm), landmark points (m) and girth loops (m) of a posed mesh.
    /// `mats` = the skinning matrices of that pose (omit for the rest pose).
    #[pyo3(signature = (pos, mats=None))]
    fn measure<'py>(
        &self,
        py: Python<'py>,
        pos: PyArrayLike2<'py, f32, AllowTypeChange>,
        mats: Option<PyArrayLike3<'py, f32, AllowTypeChange>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let p = positions_from(&pos)?;
        let m = match &mats {
            Some(a) => Some(mats_from(a)?),
            None => None,
        };
        let r = py.detach(|| self.inner.measure(&p, m.as_deref())).map_err(verr)?;
        let json = serde_json::to_string(&r).map_err(|e| PyValueError::new_err(e.to_string()))?;
        py.import("json")?.call_method1("loads", (json,))
    }
}

// ---------------------------------------------------------------------------------------------- M2: patterns

use std::collections::{BTreeMap, HashMap};

fn ser_err(e: serde_json::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn to_py<'py, T: serde::Serialize>(py: Python<'py>, v: &T) -> PyResult<Bound<'py, PyAny>> {
    let json = serde_json::to_string(v).map_err(ser_err)?;
    py.import("json")?.call_method1("loads", (json,))
}

fn frame_from(d: Option<HashMap<String, f32>>) -> PyResult<tailor_pattern::BodyFrame> {
    let mut f = tailor_pattern::BodyFrame::default();
    for (k, v) in d.unwrap_or_default() {
        match k.as_str() {
            "underarm_y" => f.underarm_y = v,
            "shoulder_x" => f.shoulder_x = v,
            "shoulder_y" => f.shoulder_y = v,
            "neck_y" => f.neck_y = v,
            _ => return Err(PyValueError::new_err(format!("unknown frame field '{k}'"))),
        }
    }
    Ok(f)
}

fn params_from(d: Option<HashMap<String, f32>>) -> BTreeMap<String, f32> {
    d.unwrap_or_default().into_iter().collect()
}

/// Garment presets: [{id, label, slot, body (None = any figure), fabric}]; the code presets, then the data garments.
#[pyfunction]
fn presets<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    to_py(py, &tailor_pattern::all_presets())
}

/// Register (or replace) a data garment from its JSON (tailor_pattern::spec); returns its id. ValueError with the
/// located problem (json, expression, piece / seam reference) when it does not check.
#[pyfunction]
fn register_spec(json: &str) -> PyResult<String> {
    tailor_pattern::spec::register(json).map_err(verr)
}

/// Remove a data garment; False if it was not registered.
#[pyfunction]
fn unregister_spec(id: &str) -> bool {
    tailor_pattern::spec::unregister(id)
}

/// Parameter schema of a preset: [{name, label, min, max, step, default, unit, advanced}].
#[pyfunction]
fn param_schema<'py>(py: Python<'py>, preset_id: &str) -> PyResult<Bound<'py, PyAny>> {
    let s = tailor_pattern::schema(preset_id).ok_or_else(|| PyValueError::new_err(format!("unknown preset '{preset_id}'")))?;
    to_py(py, &s)
}

/// Default parameter values of a preset.
#[pyfunction]
fn default_params<'py>(py: Python<'py>, preset_id: &str) -> PyResult<Bound<'py, PyAny>> {
    let s = tailor_pattern::default_params(preset_id).ok_or_else(|| PyValueError::new_err(format!("unknown preset '{preset_id}'")))?;
    to_py(py, &s)
}

/// Generate a garment: JSON string {preset, label, slot, params, frame, outline, validation, ctrl_src}.
/// `params` overrides the defaults by name; `frame` = {underarm_y, shoulder_x, shoulder_y, neck_y} (missing = dress form);
/// `edits` = JSON of the 2D view's manual shape edits (see tailor_pattern::edits).
#[pyfunction]
#[pyo3(signature = (preset_id, params=None, frame=None, edits=None))]
fn make_pattern(
    py: Python<'_>,
    preset_id: &str,
    params: Option<HashMap<String, f32>>,
    frame: Option<HashMap<String, f32>>,
    edits: Option<&str>,
) -> PyResult<String> {
    let f = frame_from(frame)?;
    let p = params_from(params);
    let e = tailor_pattern::edits::parse_edits(edits.unwrap_or("")).map_err(verr)?;
    let r = py.detach(|| tailor_pattern::make_pattern_edited(preset_id, &p, &f, &e)).map_err(verr)?;
    serde_json::to_string(&r).map_err(ser_err)
}

/// PatternFit: parameters sized from `Body.measure` output (JSON string). Returns {preset, params, changes, used, report}.
/// With `frame` (the body frame the garment is drafted on) the cap height of tops with sleeves is also fitted so that the
/// sleeve is wide enough for the arm.
#[pyfunction]
#[pyo3(signature = (preset_id, measurements_json, params=None, tight=false, frame=None))]
fn fit_params<'py>(
    py: Python<'py>,
    preset_id: &str,
    measurements_json: &str,
    params: Option<HashMap<String, f32>>,
    tight: bool,
    frame: Option<HashMap<String, f32>>,
) -> PyResult<Bound<'py, PyAny>> {
    let m = tailor_pattern::Measure::from_json(measurements_json).map_err(verr)?;
    let r = match frame {
        Some(f) => {
            let f = frame_from(Some(f))?;
            tailor_pattern::fit_params_framed(preset_id, &params_from(params), &m, tight, &f)
        }
        None => tailor_pattern::fit_params(preset_id, &params_from(params), &m, tight),
    }
    .map_err(verr)?;
    to_py(py, &r)
}

/// BodyFrame (cm) from `Body.measure` output (JSON string).
#[pyfunction]
fn frame_from_measure<'py>(py: Python<'py>, measure_json: &str) -> PyResult<Bound<'py, PyAny>> {
    let m = tailor_pattern::Measure::from_json(measure_json).map_err(verr)?;
    to_py(py, &tailor_pattern::BodyFrame::from_measure(&m))
}

/// Compare the Rust generator with a Unity fixture file (JSON text). Returns the deviation report.
#[pyfunction]
fn pattern_fixture_compare<'py>(py: Python<'py>, fixture_json: &str) -> PyResult<Bound<'py, PyAny>> {
    let r = tailor_pattern::fixture::compare(fixture_json).map_err(verr)?;
    to_py(py, &r)
}

// ---------------------------------------------------------------------------------------------- M3: garments

use tailor_garment::{ArrangeStats, BodyShape as RsShape, Figure, GarmentData, MeshStyle};

fn figure_from(s: &str) -> PyResult<Figure> {
    Figure::parse(s).ok_or_else(|| PyValueError::new_err(format!("figure must be 'female' or 'male', got '{s}'")))
}

/// The figure the arranger dresses (torso cross sections, legs, arm), measured from the rest-pose SDF of a body.
#[pyclass(name = "BodyShape")]
struct PyBodyShape {
    inner: RsShape,
}

#[pymethods]
impl PyBodyShape {
    /// The standard Unity dress form ("female" | "male") in studio space (for tests).
    #[staticmethod]
    fn dress_form(figure: &str) -> PyResult<Self> {
        Ok(Self { inner: RsShape::dress_form(figure_from(figure)?) })
    }

    #[getter]
    fn report(&self) -> String {
        self.inner.report.clone()
    }

    /// The pattern generators' body frame (`{underarm_y, shoulder_x, shoulder_y, neck_y}` cm) derived from this figure as
    /// Unity does; pass it as `frame` to `make_pattern` / `make_garment_json`.
    fn frame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_py(py, &self.inner.body_frame())
    }

    /// The measured numbers (metres / degrees / cm as named) and the studio frame.
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let b = &self.inner;
        let ja = b.joint_a();
        let v = serde_json::json!({
            "figure": if b.kind == Figure::Male { "male" } else { "female" },
            "measured": b.measured,
            "waist_y": b.waist_y, "neck_cm": b.neck_cm, "arm_angle_deg": b.arm_angle_deg, "scale": b.scale, "underarm_cm": b.underarm_cm,
            "upper_arm_len": b.upper_arm_len, "forearm_len": b.forearm_len, "r_deltoid": b.r_deltoid,
            "shoulder_joint": [ja.x, ja.y, ja.z], "rise_cm": b.rise_cm(),
            "r_thigh": b.r_thigh, "r_knee": b.r_knee, "r_ankle": b.r_ankle,
            "frame": {"cx": b.frame.cx, "cz": b.frame.cz, "floor_y": b.frame.floor_y},
            "torso_levels": b.levels(),
        });
        to_py(py, &v)
    }
}

/// SGarment JSON of a preset (parameters over the defaults, drafted on `frame`): input of `build_garments`.
#[pyfunction]
#[pyo3(signature = (preset_id, params=None, frame=None, edits=None))]
fn make_garment_json(
    preset_id: &str,
    params: Option<HashMap<String, f32>>,
    frame: Option<HashMap<String, f32>>,
    edits: Option<&str>,
) -> PyResult<String> {
    let f = frame_from(frame)?;
    let e = tailor_pattern::edits::parse_edits(edits.unwrap_or("")).map_err(verr)?;
    let (g, _) = tailor_pattern::generate_edited(preset_id, &params_from(params), &f, &e).map_err(verr)?;
    serde_json::to_string(&g).map_err(ser_err)
}

/// Meshed (and optionally arranged) garments: concatenated numpy getters + stats.
#[pyclass(name = "GarmentSet")]
struct PyGarmentSet {
    gs: Vec<GarmentData>,
    arr_stats: Vec<ArrangeStats>,
    build_ms: f64,
    arrange_ms: f64,
    arranged: bool,
    style: MeshStyle,
    spacing: f32,
}

impl PyGarmentSet {
    fn vert_offsets(&self) -> Vec<usize> {
        let mut o = vec![0];
        for g in &self.gs {
            o.push(o.last().unwrap() + g.pos.len());
        }
        o
    }
}

#[pymethods]
impl PyGarmentSet {
    #[getter]
    fn n_garments(&self) -> usize {
        self.gs.len()
    }
    #[getter]
    fn vertex_count(&self) -> usize {
        self.gs.iter().map(|g| g.pos.len()).sum()
    }
    #[getter]
    fn arranged(&self) -> bool {
        self.arranged
    }
    #[getter]
    fn build_ms(&self) -> f64 {
        self.build_ms
    }
    #[getter]
    fn arrange_ms(&self) -> f64 {
        self.arrange_ms
    }

    /// Place the pieces around `shape` (metres, world space) and compute the arrangement stats; `sdf` (rest pose,
    /// any cell size) adds the penetration numbers. With `layering` a top goes outside the bottom garment.
    #[pyo3(signature = (shape, sdf=None, layering=true))]
    fn arrange(&mut self, py: Python<'_>, shape: PyRef<'_, PyBodyShape>, sdf: Option<PyRef<'_, PySdfGrid>>, layering: bool) -> PyResult<f64> {
        let t0 = std::time::Instant::now();
        let gs = &mut self.gs;
        let sh = &shape.inner;
        let grid = sdf.as_ref().map(|s| s.inner.clone());
        let res = py.detach(|| tailor_garment::arrange_with(gs, sh, layering, grid.as_deref()));
        res.map_err(verr)?;
        self.arrange_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.arr_stats = self.gs.iter().map(|g| tailor_garment::arrange_stats(g, sdf.as_ref().map(|s| &*s.inner))).collect();
        self.arranged = true;
        Ok(self.arrange_ms)
    }

    /// Game topology (quad planes) of the patterns at `spacing_cm`, bound to this set's simulation meshes. The seam
    /// directions come from the arranged positions when the set is arranged. `pieces`: optional target edge per piece,
    /// `pieces[garment][piece] = (hx, hy)` cm along pattern x / y (default `spacing_cm` both ways).
    #[pyo3(signature = (spacing_cm=2.5, pieces=None))]
    fn retopo(&self, py: Python<'_>, spacing_cm: f32, pieces: Option<Vec<Vec<(f32, f32)>>>) -> PyResult<PyRetopo> {
        let t0 = std::time::Instant::now();
        let gs = &self.gs;
        let arranged = self.arranged;
        let res: Result<(Vec<tailor_garment::QuadGarment>, Vec<tailor_garment::Binding>), String> = py.detach(|| {
            let mut quads = Vec::new();
            let mut binds = Vec::new();
            let mut off = 0u32;
            for (gi, g) in gs.iter().enumerate() {
                let r = pieces.as_ref().and_then(|p| p.get(gi)).map(|v| v.as_slice());
                let q = if arranged {
                    let mut pl = tailor_garment::sim_placer(g);
                    tailor_garment::build_quadplanes_res(&g.pattern, spacing_cm, r, Some(&mut pl))?
                } else {
                    tailor_garment::build_quadplanes_res(&g.pattern, spacing_cm, r, None)?
                };
                binds.push(tailor_garment::bind_retopo(&q, g, off));
                off += g.pos.len() as u32;
                quads.push(q);
            }
            Ok((quads, binds))
        });
        let (quads, binds) = res.map_err(verr)?;
        Ok(PyRetopo {
            ids: self.gs.iter().map(|g| g.id.clone()).collect(),
            sim_vertices: self.gs.iter().map(|g| g.pos.len()).sum(),
            gs: quads,
            binds,
            spacing: spacing_cm,
            build_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Game topology given as arrays (made in Python, e.g. `toile.bodytopo`: the body's own quads under the cloth).
    /// Vertices grouped by garment, then by piece; quads grouped the same way. `pat` (M,2) pattern cm in the piece of
    /// the vertex, `piece` (M,) garment-local piece, `garment` (M,), `quads` (Q,4) global (CCW in pattern space),
    /// `patch` (Q,) garment-local, `seams` (S,2) global welded pairs (same garment), `loc_idx`/`loc_bary` (M,3) the
    /// locator (global simulation vertices). `spacing_cm`: mean edge (the game cloth's collision size).
    #[pyo3(signature = (pat, piece, garment, quads, patch, seams, loc_idx, loc_bary, spacing_cm, log=""))]
    #[allow(clippy::too_many_arguments)]
    fn retopo_from_arrays(
        &self,
        pat: PyArrayLike2<'_, f32, AllowTypeChange>,
        piece: PyArrayLike1<'_, u32, AllowTypeChange>,
        garment: PyArrayLike1<'_, u32, AllowTypeChange>,
        quads: PyArrayLike2<'_, u32, AllowTypeChange>,
        patch: PyArrayLike1<'_, u32, AllowTypeChange>,
        seams: PyArrayLike2<'_, u32, AllowTypeChange>,
        loc_idx: PyArrayLike2<'_, u32, AllowTypeChange>,
        loc_bary: PyArrayLike2<'_, f32, AllowTypeChange>,
        spacing_cm: f32,
        log: &str,
    ) -> PyResult<PyRetopo> {
        use tailor_geom::glam::Vec2;
        let t0 = std::time::Instant::now();
        let (pat, piece, garment) = (pat.as_array(), piece.as_array(), garment.as_array());
        let (quads, patch, seams) = (quads.as_array(), patch.as_array(), seams.as_array());
        let (li, lb) = (loc_idx.as_array(), loc_bary.as_array());
        let m = pat.nrows();
        if pat.ncols() != 2 || piece.len() != m || garment.len() != m || li.nrows() != m || lb.nrows() != m
            || li.ncols() != 3 || lb.ncols() != 3 || quads.ncols() != 4 || patch.len() != quads.nrows()
            || (seams.nrows() > 0 && seams.ncols() != 2)
        {
            return Err(PyValueError::new_err("retopo_from_arrays: inconsistent array shapes"));
        }
        let sim_n: usize = self.gs.iter().map(|g| g.pos.len()).sum();
        if li.iter().any(|&i| i as usize >= sim_n) {
            return Err(PyValueError::new_err("retopo_from_arrays: locator index out of range"));
        }
        let ng = self.gs.len();
        // vertex range per garment (contiguous, in order)
        let mut vr = vec![(0usize, 0usize); ng];
        let mut start = 0usize;
        for (gi, r) in vr.iter_mut().enumerate() {
            let mut end = start;
            while end < m && garment[end] as usize == gi {
                end += 1;
            }
            *r = (start, end);
            start = end;
        }
        if start != m {
            return Err(PyValueError::new_err("retopo_from_arrays: vertices must be grouped by garment, in order"));
        }
        let mut out_g = Vec::with_capacity(ng);
        let mut binds = Vec::with_capacity(ng);
        for (gi, (src, &(v0, v1))) in self.gs.iter().zip(&vr).enumerate() {
            let np = src.piece_names.len();
            let local = |i: u32| -> PyResult<u32> {
                let i = i as usize;
                if i < v0 || i >= v1 {
                    return Err(PyValueError::new_err(format!("retopo_from_arrays: vertex {i} not in garment {gi}")));
                }
                Ok((i - v0) as u32)
            };
            let mut q = tailor_garment::QuadGarment {
                name: src.name.clone(),
                id: src.id.clone(),
                piece_names: src.piece_names.clone(),
                pat: (v0..v1).map(|v| Vec2::new(pat[[v, 0]], pat[[v, 1]])).collect(),
                piece: (v0..v1).map(|v| piece[v]).collect(),
                quads: vec![],
                quad_patch: vec![],
                tris: vec![],
                seams: vec![],
                seam_labels: vec![],
                pieces: vec![],
                patch_count: 0,
                log: log.to_string(),
            };
            if q.piece.iter().any(|&p| p as usize >= np) {
                return Err(PyValueError::new_err(format!("retopo_from_arrays: piece out of range in garment {gi}")));
            }
            for (k, row) in quads.rows().into_iter().enumerate() {
                if (row[0] as usize) < v0 || (row[0] as usize) >= v1 {
                    continue;
                }
                let c = [local(row[0])?, local(row[1])?, local(row[2])?, local(row[3])?];
                q.tris.extend_from_slice(&[c[0], c[1], c[2], c[0], c[2], c[3]]);
                q.quads.push(c);
                q.quad_patch.push(patch[k]);
            }
            for row in seams.rows() {
                if (row[0] as usize) >= v0 && (row[0] as usize) < v1 {
                    q.seams.push([local(row[0])?, local(row[1])?]);
                    q.seam_labels.push("body".into());
                }
            }
            let mut patches = std::collections::BTreeSet::new();
            for p in 0..np as u32 {
                let pv = q.piece.iter().filter(|&&x| x == p).count();
                let mut pp = std::collections::BTreeSet::new();
                let mut pq = 0;
                for (qq, &pa) in q.quads.iter().zip(&q.quad_patch) {
                    if q.piece[qq[0] as usize] == p {
                        pq += 1;
                        pp.insert(pa);
                    }
                }
                patches.extend(pp.iter().copied());
                q.pieces.push(tailor_garment::QuadPieceInfo {
                    id: src.piece_names[p as usize].clone(),
                    vertices: pv,
                    quads: pq,
                    patches: pp.len(),
                    symmetric: false,
                    fallback: 0,
                    invalid: 0,
                });
            }
            q.patch_count = patches.iter().next_back().map_or(0, |&x| x as usize + 1);
            binds.push(tailor_garment::Binding {
                verts: (v0..v1).map(|v| [li[[v, 0]], li[[v, 1]], li[[v, 2]]]).collect(),
                bary: (v0..v1).map(|v| [lb[[v, 0]], lb[[v, 1]], lb[[v, 2]]]).collect(),
                clamped: 0,
                unbound: 0,
            });
            out_g.push(q);
        }
        Ok(PyRetopo {
            ids: self.gs.iter().map(|g| g.id.clone()).collect(),
            sim_vertices: sim_n,
            gs: out_g,
            binds,
            spacing: spacing_cm,
            build_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Game cloth: a `Simulation` on the game mesh `rt` (made from this set) at `positions` (M,3) (all game vertices,
    /// retopo order): same solver, same fabric, constraints from the flat pattern of the game mesh, already live.
    #[pyo3(signature = (rt, positions, sdf, params=None))]
    fn game_simulation(
        &self,
        py: Python<'_>,
        rt: PyRef<'_, PyRetopo>,
        positions: PyArrayLike2<'_, f32, AllowTypeChange>,
        sdf: PyRef<'_, PySdfGrid>,
        params: Option<&str>,
    ) -> PyResult<PySimulation> {
        if rt.gs.len() != self.gs.len() {
            return Err(PyValueError::new_err("the retopo was not made from this garment set"));
        }
        let pos = positions_from(&positions)?;
        let total: usize = rt.gs.iter().map(|q| q.pat.len()).sum();
        if pos.len() != total {
            return Err(PyValueError::new_err(format!("{} positions for {} game vertices", pos.len(), total)));
        }
        let mut gd = Vec::with_capacity(rt.gs.len());
        let mut off = 0;
        for (q, src) in rt.gs.iter().zip(&self.gs) {
            let n = q.pat.len();
            gd.push(tailor_garment::garment_from_quads(q, src, pos[off..off + n].to_vec()).map_err(verr)?);
            off += n;
        }
        let mut p = sim_params_from(params)?;
        if params.map_or(true, |j| !j.contains("spacing_cm")) {
            p.spacing_cm = rt.spacing;
        }
        let grid = sdf.inner.clone();
        let mut sim = py.detach(|| tailor_sim::Simulation::new(&gd, grid, p)).map_err(verr)?;
        sim.go_live();
        Ok(PySimulation { sim })
    }

    /// (N,3) float32 positions of all garments, concatenated (flat pattern until `arrange` is called).
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let all: Vec<Vec3> = self.gs.iter().flat_map(|g| g.pos.iter().copied()).collect();
        to_array2(py, &all)
    }

    /// (T,3) uint32 triangles with global vertex indices, outward = cross(b - a, c - a) once arranged.
    fn tris<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let offs = self.vert_offsets();
        let mut out = Vec::new();
        for (g, o) in self.gs.iter().zip(&offs) {
            out.extend(g.tris.iter().map(|&i| i + *o as u32));
        }
        let n = out.len() / 3;
        out.into_pyarray(py).reshape([n, 3]).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// (N,2) float32 flat (pattern / fabric) coordinates in cm.
    fn uv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let out: Vec<f32> = self.gs.iter().flat_map(|g| g.uv.iter().flat_map(|v| [v.x, v.y])).collect();
        let n = out.len() / 2;
        out.into_pyarray(py).reshape([n, 2]).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// (N,) uint32 piece id of every particle, global over the set (see `piece_names`).
    fn piece_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        let mut out = Vec::new();
        let mut base = 0u32;
        for g in &self.gs {
            out.extend(g.piece.iter().map(|&p| p + base));
            base += g.piece_names.len() as u32;
        }
        out.into_pyarray(py)
    }

    /// (N,) uint8 garment index of every particle.
    fn garment_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        let mut out = Vec::new();
        for (i, g) in self.gs.iter().enumerate() {
            out.extend(std::iter::repeat(i as u8).take(g.pos.len()));
        }
        out.into_pyarray(py)
    }

    /// (S,2) uint32 seam particle pairs (global indices).
    fn seam_pairs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let offs = self.vert_offsets();
        let mut out = Vec::new();
        for (g, o) in self.gs.iter().zip(&offs) {
            for s in &g.seams {
                out.push(s[0] + *o as u32);
                out.push(s[1] + *o as u32);
            }
        }
        let n = out.len() / 2;
        out.into_pyarray(py).reshape([n, 2]).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Global piece names "<garment id>/<piece id>" (index = `piece_ids` value).
    fn piece_names(&self) -> Vec<String> {
        self.gs.iter().flat_map(|g| g.piece_names.iter().map(move |p| format!("{}/{}", g.id, p))).collect()
    }

    /// Per garment: {id, name, slot, color, vertex_offset, vertex_count, tri_offset, tri_count, piece_offset, pieces,
    /// piece_colors}.
    fn garment_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (mut vo, mut to, mut po) = (0usize, 0usize, 0usize);
        let mut v = Vec::new();
        for g in &self.gs {
            v.push(serde_json::json!({
                "id": g.id, "name": g.name, "slot": g.slot, "color": g.color, "vertex_offset": vo, "vertex_count": g.pos.len(),
                "tri_offset": to, "tri_count": g.tris.len() / 3, "piece_offset": po, "pieces": g.piece_names, "piece_colors": g.piece_colors,
                "piece_helper": g.piece_helper,
            }));
            vo += g.pos.len();
            to += g.tris.len() / 3;
            po += g.piece_names.len();
        }
        to_py(py, &v)
    }

    /// Stats: {spacing_cm, style, build_ms, arrange_ms, arranged, garments: [{id, mesh: {...}, arrange: {...},
    /// build_profile, warnings}]}.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let gs: Vec<serde_json::Value> = self
            .gs
            .iter()
            .enumerate()
            .map(|(i, g)| {
                serde_json::json!({
                    "id": g.id, "name": g.name, "fabric": g.fabric.id, "mesh": tailor_garment::mesh_stats(g),
                    "arrange": self.arr_stats.get(i), "build_profile": g.build_profile, "warnings": g.warnings,
                    "seams": g.seam_info,
                })
            })
            .collect();
        let v = serde_json::json!({
            "spacing_cm": self.spacing, "style": self.style, "build_ms": self.build_ms, "arrange_ms": self.arrange_ms,
            "arranged": self.arranged, "garments": gs,
        });
        to_py(py, &v)
    }
}

// ---------------------------------------------------------------------------------------------- M6: retopo

/// Game topology (`QuadPlanes`) of a `GarmentSet`: quads made on the flat pattern pieces, bound to the triangles of the
/// simulation mesh (`PatternLocator`) so that it follows any simulation positions (`pose`).
#[pyclass(name = "Retopo")]
struct PyRetopo {
    gs: Vec<tailor_garment::QuadGarment>,
    ids: Vec<String>,
    binds: Vec<tailor_garment::Binding>,
    spacing: f32,
    sim_vertices: usize,
    build_ms: f64,
}

impl PyRetopo {
    /// (vertex, piece, quad, patch) offsets per garment
    fn offsets(&self) -> Vec<(usize, usize, usize, usize)> {
        let mut o = Vec::new();
        let (mut v, mut p, mut q, mut pa) = (0, 0, 0, 0);
        for g in &self.gs {
            o.push((v, p, q, pa));
            v += g.pat.len();
            p += g.piece_names.len();
            q += g.quads.len();
            pa += g.patch_count;
        }
        o
    }
}

fn arr2<'py, T: numpy::Element>(py: Python<'py>, data: Vec<T>, cols: usize) -> PyResult<Bound<'py, PyArray2<T>>> {
    let n = data.len() / cols;
    data.into_pyarray(py).reshape([n, cols]).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymethods]
impl PyRetopo {
    #[getter]
    fn vertex_count(&self) -> usize {
        self.gs.iter().map(|g| g.pat.len()).sum()
    }
    #[getter]
    fn quad_count(&self) -> usize {
        self.gs.iter().map(|g| g.quads.len()).sum()
    }
    #[getter]
    fn spacing_cm(&self) -> f32 {
        self.spacing
    }
    #[getter]
    fn build_ms(&self) -> f64 {
        self.build_ms
    }

    /// (M,2) float32 pattern coordinates (cm) of the retopo vertices (all garments concatenated).
    fn uv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        arr2(py, self.gs.iter().flat_map(|g| g.pat.iter().flat_map(|v| [v.x, v.y])).collect(), 2)
    }

    /// (T,3) uint32 triangles (2 per quad, CCW in pattern space), global vertex indices.
    fn tris<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let off = self.offsets();
        arr2(py, self.gs.iter().zip(&off).flat_map(|(g, o)| g.tris.iter().map(move |&i| i + o.0 as u32)).collect(), 3)
    }

    /// (Q,4) uint32 quads `q00, q10, q11, q01` (CCW in pattern space), global vertex indices.
    fn quads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let off = self.offsets();
        arr2(py, self.gs.iter().zip(&off).flat_map(|(g, o)| g.quads.iter().flat_map(move |q| q.map(|i| i + o.0 as u32))).collect(), 4)
    }

    /// (E,2) uint32 unique quad edges (the wireframe), global vertex indices.
    fn wire_edges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let off = self.offsets();
        let mut out: Vec<u32> = Vec::new();
        for (g, o) in self.gs.iter().zip(&off) {
            let mut seen = std::collections::HashSet::new();
            for q in &g.quads {
                for k in 0..4 {
                    let (a, b) = (q[k], q[(k + 1) % 4]);
                    if seen.insert((a.min(b), a.max(b))) {
                        out.push(a + o.0 as u32);
                        out.push(b + o.0 as u32);
                    }
                }
            }
        }
        arr2(py, out, 2)
    }

    /// (Q,) uint32 patch id per quad (global over the set).
    fn patch_id<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        let off = self.offsets();
        let v: Vec<u32> = self.gs.iter().zip(&off).flat_map(|(g, o)| g.quad_patch.iter().map(move |&p| p + o.3 as u32)).collect();
        v.into_pyarray(py)
    }

    /// (M,) uint32 piece id per vertex, global like `GarmentSet.piece_ids` (names: `piece_names`).
    fn piece_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        let off = self.offsets();
        let v: Vec<u32> = self.gs.iter().zip(&off).flat_map(|(g, o)| g.piece.iter().map(move |&p| p + o.1 as u32)).collect();
        v.into_pyarray(py)
    }

    /// (M,) uint8 garment index per vertex.
    fn garment_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        let v: Vec<u8> = self.gs.iter().enumerate().flat_map(|(i, g)| std::iter::repeat(i as u8).take(g.pat.len())).collect();
        v.into_pyarray(py)
    }

    /// (S,2) uint32 welded seam vertex pairs (retopo vertex indices, global).
    fn seam_pairs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let off = self.offsets();
        arr2(py, self.gs.iter().zip(&off).flat_map(|(g, o)| g.seams.iter().flat_map(move |s| [s[0] + o.0 as u32, s[1] + o.0 as u32])).collect(), 2)
    }

    fn piece_names(&self) -> Vec<String> {
        self.gs.iter().flat_map(|g| g.piece_names.iter().map(move |p| format!("{}/{}", g.id, p))).collect()
    }

    /// The locator: ((M,3) uint32 simulation vertex indices (global), (M,3) float32 barycentrics). A retopo vertex is
    /// `sum(bary[k] * sim_pos[idx[k]])`.
    fn locator<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>)> {
        let idx: Vec<u32> = self.binds.iter().flat_map(|b| b.verts.iter().flat_map(|v| *v)).collect();
        let bary: Vec<f32> = self.binds.iter().flat_map(|b| b.bary.iter().flat_map(|v| *v)).collect();
        Ok((arr2(py, idx, 3)?, arr2(py, bary, 3)?))
    }

    /// Retopo vertex positions (M,3) from the simulation positions (N,3) of the whole garment set.
    fn pose<'py>(&self, py: Python<'py>, sim_positions: PyArrayLike2<'py, f32, AllowTypeChange>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let p = positions_from(&sim_positions)?;
        if p.len() != self.sim_vertices {
            return Err(PyValueError::new_err(format!("expected {} simulation positions, got {}", self.sim_vertices, p.len())));
        }
        let mut out = Vec::with_capacity(self.vertex_count());
        for b in &self.binds {
            tailor_garment::pose_retopo(b, &p, &mut out);
        }
        to_array2(py, &out)
    }

    /// JSON of the flat layout: per garment `{id, pieces: [{name, piece, quad_offset, quad_count, vertex_offset,
    /// vertex_count, patches, bbox: [x0, y0, x1, y1] (cm)}]}`; the quads / uv / patch ids come from the getters.
    fn layout_json(&self) -> PyResult<String> {
        let off = self.offsets();
        let mut gj = Vec::new();
        for (gi, (g, o)) in self.gs.iter().zip(&off).enumerate() {
            let mut pieces = Vec::new();
            let mut qbase = 0usize;
            let mut vbase = 0usize;
            for (pi, info) in g.pieces.iter().enumerate() {
                let (mut mn, mut mx) = (tailor_geom::glam::Vec2::splat(f32::MAX), tailor_geom::glam::Vec2::splat(f32::MIN));
                for (v, &pc) in g.piece.iter().enumerate() {
                    if pc as usize == pi {
                        mn = mn.min(g.pat[v]);
                        mx = mx.max(g.pat[v]);
                    }
                }
                pieces.push(serde_json::json!({
                    "name": info.id, "piece": o.1 + pi, "quad_offset": o.2 + qbase, "quad_count": info.quads,
                    "vertex_offset": o.0 + vbase, "vertex_count": info.vertices, "patches": info.patches,
                    "symmetric": info.symmetric, "fallback": info.fallback, "invalid": info.invalid,
                    "bbox": [mn.x, mn.y, mx.x, mx.y],
                }));
                qbase += info.quads;
                vbase += info.vertices;
            }
            gj.push(serde_json::json!({"garment": gi, "id": g.id, "name": g.name, "vertex_offset": o.0, "quad_offset": o.2, "patch_offset": o.3, "pieces": pieces}));
        }
        serde_json::to_string(&serde_json::json!({"garments": gj})).map_err(ser_err)
    }

    /// Per garment: vertices, quads, patches, pieces (quads / patches / flags), triangles, seam pairs, the layout log,
    /// locator numbers (clamped / unbound vertices).
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let gs: Vec<serde_json::Value> = self
            .gs
            .iter()
            .zip(&self.binds)
            .zip(&self.ids)
            .map(|((g, b), id)| {
                serde_json::json!({
                    "id": id, "name": g.name, "vertices": g.pat.len(), "quads": g.quads.len(), "tris": g.tris.len() / 3,
                    "patches": g.patch_count, "seam_pairs": g.seams.len(), "pieces": g.pieces, "log": g.log,
                    "locator_clamped": b.clamped, "locator_unbound": b.unbound,
                })
            })
            .collect();
        let v = serde_json::json!({"spacing_cm": self.spacing, "build_ms": self.build_ms, "vertices": self.vertex_count(), "quads": self.quad_count(), "garments": gs});
        to_py(py, &v)
    }
}

/// Mesh garments from SGarment JSON strings (`make_garment_json`) in parallel. `fabrics`: optional material id per
/// garment (None / "" = the preset's default). With `shape` the pieces are arranged around it straight away.
#[pyfunction]
#[pyo3(signature = (pattern_jsons, spacing_cm=1.2, style="grid", fabrics=None, shape=None, sdf=None, layering=true))]
fn build_garments(
    py: Python<'_>,
    pattern_jsons: Vec<String>,
    spacing_cm: f32,
    style: &str,
    fabrics: Option<Vec<Option<String>>>,
    shape: Option<PyRef<'_, PyBodyShape>>,
    sdf: Option<PyRef<'_, PySdfGrid>>,
    layering: bool,
) -> PyResult<PyGarmentSet> {
    let style_e = MeshStyle::parse(style).ok_or_else(|| PyValueError::new_err("style must be 'grid' or 'irregular'"))?;
    let pats: Vec<tailor_pattern::SGarment> = pattern_jsons
        .iter()
        .map(|j| serde_json::from_str(j).map_err(ser_err))
        .collect::<PyResult<_>>()?;
    let mut fabs: Vec<Option<tailor_garment::Fabric>> = Vec::new();
    for f in fabrics.unwrap_or_default() {
        fabs.push(match f.as_deref() {
            None | Some("") => None,
            Some(id) => Some(tailor_garment::Fabric::by_id(id).ok_or_else(|| PyValueError::new_err(format!("unknown fabric '{id}'")))?),
        });
    }
    let t0 = std::time::Instant::now();
    let gs = py.detach(|| tailor_garment::build_garments(&pats, spacing_cm, style_e, &fabs)).map_err(verr)?;
    let _ = &pats;
    let mut set = PyGarmentSet {
        arr_stats: vec![],
        gs,
        build_ms: t0.elapsed().as_secs_f64() * 1000.0,
        arrange_ms: 0.0,
        arranged: false,
        style: style_e,
        spacing: spacing_cm,
    };
    if let Some(shape) = shape {
        set.arrange(py, shape, sdf, layering)?;
    }
    Ok(set)
}

// ---------------------------------------------------------------------------------------------- M4: simulation

/// Static drape: CPU XPBD solver (`tailor-sim`) on the arranged garments of a `GarmentSet` and a body `SdfGrid`.
#[pyclass(name = "Simulation")]
struct PySimulation {
    sim: tailor_sim::Simulation,
}

fn sim_params_from(json: Option<&str>) -> PyResult<tailor_sim::SimParams> {
    match json {
        None | Some("") => Ok(tailor_sim::SimParams::default()),
        Some(j) => serde_json::from_str(j).map_err(ser_err),
    }
}

#[pymethods]
impl PySimulation {
    /// `garments` must be arranged (`GarmentSet.arrange`), `sdf` = body field (cell ~8 mm), `params` = JSON of the
    /// `SimParams` fields to override (see `default_sim_params`). `spacing_cm` of the set feeds the automatic substeps.
    #[new]
    #[pyo3(signature = (garments, sdf, params=None))]
    fn new(py: Python<'_>, garments: PyRef<'_, PyGarmentSet>, sdf: PyRef<'_, PySdfGrid>, params: Option<&str>) -> PyResult<Self> {
        if !garments.arranged {
            return Err(PyValueError::new_err("the garment set is not arranged"));
        }
        let mut p = sim_params_from(params)?;
        if params.map_or(true, |j| !j.contains("spacing_cm")) {
            p.spacing_cm = garments.spacing;
        }
        let (gs, grid) = (&garments.gs, sdf.inner.clone());
        let sim = py.detach(|| tailor_sim::Simulation::new(gs, grid, p)).map_err(verr)?;
        Ok(Self { sim })
    }

    #[getter]
    fn n_particles(&self) -> usize {
        self.sim.n_particles()
    }
    #[getter]
    fn frame(&self) -> u64 {
        self.sim.frame
    }
    #[getter]
    fn phase(&self) -> &'static str {
        self.sim.phase().name()
    }

    /// Advance `n` frames (GIL released).
    #[pyo3(signature = (n=1))]
    fn step(&mut self, py: Python<'_>, n: usize) {
        let sim = &mut self.sim;
        py.detach(|| sim.step(n));
    }

    fn reset(&mut self) {
        self.sim.reset();
    }

    /// Game cloth: skinned anchor positions `a` -> `b` (N,3) over the next frame(s) (same blend as `set_body`) and max
    /// distance (N,) metres from them (<= 0 = pinned). `a = None`: off.
    #[pyo3(signature = (a=None, b=None, max_dist=None))]
    fn set_anchors(
        &mut self,
        a: Option<PyArrayLike2<'_, f32, AllowTypeChange>>,
        b: Option<PyArrayLike2<'_, f32, AllowTypeChange>>,
        max_dist: Option<PyArrayLike1<'_, f32, AllowTypeChange>>,
    ) -> PyResult<()> {
        let Some(a) = a else { return self.sim.set_anchors(&[], &[], &[]).map_err(verr) };
        let pa = positions_from(&a)?;
        let pb = match b {
            Some(b) => positions_from(&b)?,
            None => pa.clone(),
        };
        let md: Vec<f32> = match max_dist {
            Some(m) => m.as_array().iter().copied().collect(),
            None => vec![0.0; pa.len()],
        };
        self.sim.set_anchors(&pa, &pb, &md).map_err(verr)
    }

    /// Skip the sewing schedule (the cloth is already assembled).
    fn go_live(&mut self) {
        self.sim.go_live();
    }

    /// Put the cloth at `pos` (N,3) with no velocity, keeping the phase.
    fn set_positions(&mut self, pos: PyArrayLike2<'_, f32, AllowTypeChange>) -> PyResult<()> {
        let p = positions_from(&pos)?;
        self.sim.set_positions(&p).map_err(verr)
    }

    /// Velocity (N,3) m/s of the body surface under each particle (friction relative to a moving body); None = static.
    #[pyo3(signature = (vel=None))]
    fn set_body_velocity(&mut self, vel: Option<PyArrayLike2<'_, f32, AllowTypeChange>>) -> PyResult<()> {
        let v = match vel {
            Some(a) => positions_from(&a)?,
            None => Vec::new(),
        };
        self.sim.set_body_velocity(&v).map_err(verr)
    }

    /// Animated body: collide against `a` blended into `b` while the next frame advances the blend from `t0` to `t1`.
    /// `b = None`: static body `a`.
    #[pyo3(signature = (a, b=None, t0=0.0, t1=0.0))]
    fn set_body(&mut self, a: PyRef<'_, PySdfGrid>, b: Option<PyRef<'_, PySdfGrid>>, t0: f32, t1: f32) {
        self.sim.set_body(a.inner.clone(), b.map(|g| g.inner.clone()), t0, t1);
    }

    /// Body collision layer per particle (N,) uint8 (0 full body, 1 no arms, 2 skirt hull, 3 arms only), read from
    /// layered grids (`Body.bake_layers`). None = all 0.
    #[pyo3(signature = (layers=None))]
    fn set_body_layers(&mut self, layers: Option<numpy::PyReadonlyArray1<'_, u8>>) -> PyResult<()> {
        let l: Vec<u8> = match layers {
            Some(a) => a.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?.to_vec(),
            None => Vec::new(),
        };
        self.sim.set_body_layers(&l).map_err(verr)
    }

    fn body_layers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        self.sim.body_layers().into_pyarray(py)
    }

    /// (N,3) float32 particle positions (all garments concatenated, same order as the `GarmentSet`).
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        to_array2(py, self.sim.positions())
    }

    fn velocities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        to_array2(py, self.sim.velocities())
    }

    /// (N,) float32: largest incident edge strain per particle (`length / rest - 1`, >= 0).
    fn strain<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.sim.vertex_strain().into_pyarray(py)
    }

    /// Positions followed by strain as little-endian f32 bytes: (N*3 + N) values (what the websocket streams).
    fn frame_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
        let strain = self.sim.vertex_strain();
        let pos = self.sim.positions();
        let mut out: Vec<u8> = Vec::with_capacity((pos.len() * 4 + strain.len()) * 4);
        for p in pos {
            out.extend_from_slice(&p.x.to_le_bytes());
            out.extend_from_slice(&p.y.to_le_bytes());
            out.extend_from_slice(&p.z.to_le_bytes());
        }
        for s in &strain {
            out.extend_from_slice(&s.to_le_bytes());
        }
        pyo3::types::PyBytes::new(py, &out)
    }

    /// {frame, phase, particles, avg_strain, p95_strain, max_strain, max_seam_gap_cm, penetration, penetration_frac,
    /// ms_frame, ms_avg, speed_max, speed_mean, fast, contacts, substeps, blocks}
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let st = py.detach(|| self.sim.stats());
        to_py(py, &st)
    }

    /// Current parameters as JSON.
    fn params_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.sim.params).map_err(ser_err)
    }

    /// Replace the parameters (JSON with any subset of the fields; the others keep their current value).
    fn set_params(&mut self, json: &str) -> PyResult<()> {
        let mut cur = serde_json::to_value(&self.sim.params).map_err(ser_err)?;
        let upd: serde_json::Value = serde_json::from_str(json).map_err(ser_err)?;
        if let (Some(c), Some(u)) = (cur.as_object_mut(), upd.as_object()) {
            for (k, v) in u {
                c.insert(k.clone(), v.clone());
            }
        }
        let p: tailor_sim::SimParams = serde_json::from_value(cur).map_err(ser_err)?;
        self.sim.set_params(p);
        Ok(())
    }
}

/// Default `SimParams` as JSON (the studio defaults).
#[pyfunction]
fn default_sim_params() -> PyResult<String> {
    serde_json::to_string(&tailor_sim::SimParams::default()).map_err(ser_err)
}

#[pymodule]
fn tailor_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySimulation>()?;
    m.add_function(wrap_pyfunction!(default_sim_params, m)?)?;
    m.add_function(wrap_pyfunction!(make_garment_json, m)?)?;
    m.add_function(wrap_pyfunction!(build_garments, m)?)?;
    m.add_class::<PyBodyShape>()?;
    m.add_class::<PyGarmentSet>()?;
    m.add_class::<PyRetopo>()?;
    m.add_function(wrap_pyfunction!(presets, m)?)?;
    m.add_function(wrap_pyfunction!(param_schema, m)?)?;
    m.add_function(wrap_pyfunction!(default_params, m)?)?;
    m.add_function(wrap_pyfunction!(register_spec, m)?)?;
    m.add_function(wrap_pyfunction!(unregister_spec, m)?)?;
    m.add_function(wrap_pyfunction!(make_pattern, m)?)?;
    m.add_function(wrap_pyfunction!(fit_params, m)?)?;
    m.add_function(wrap_pyfunction!(frame_from_measure, m)?)?;
    m.add_function(wrap_pyfunction!(pattern_fixture_compare, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(triangulate_polys, m)?)?;
    m.add_function(wrap_pyfunction!(vertex_normals, m)?)?;
    m.add_class::<WaveCloth>()?;
    m.add_class::<PyBody>()?;
    m.add_class::<PySdfGrid>()?;
    Ok(())
}
