//! tailor-pattern: the parametric pattern model, garment generators, presets and PatternFit (port of the Unity
//! `Tailor.Studio` pattern code). Pattern space is 2D cm; outlines are CCW seen from outside the garment.

pub mod edits;
pub mod expr;
pub mod fit;
pub mod fixture;
pub mod frame;
pub mod generators;
pub mod model;
pub mod outline;
pub mod params;
pub mod presets;
pub mod spec;

pub use fit::{fit_params, fit_params_framed, FitResult};
pub use frame::{BodyFrame, Measure};
pub use model::{Placement, SFold, SGarment, SPiece, SPoint, SSeam};
pub use outline::{validate, GarmentOut, Validation};
pub use presets::{all_presets, default_params, generate, preset, schema, BodyKind, ParamDef, PresetInfo, Slot, PRESETS};

use serde::Serialize;
use std::collections::BTreeMap;

/// Everything the UI needs for one garment.
#[derive(Debug, Serialize)]
pub struct PatternResult {
    pub preset: String,
    pub label: String,
    pub slot: Slot,
    /// the full parameter set used (defaults + overrides)
    pub params: BTreeMap<String, f32>,
    pub frame: BodyFrame,
    pub outline: GarmentOut,
    pub validation: Validation,
    /// origin of each control point of the non-mirror pieces (see `edits::CtrlSrc`), for the 2D editor
    pub ctrl_src: edits::CtrlSrc,
}

/// Generate + outline + validate preset `id` with `overrides` over the defaults.
pub fn make_pattern(id: &str, overrides: &BTreeMap<String, f32>, frame: &BodyFrame) -> Result<PatternResult, String> {
    make_pattern_edited(id, overrides, frame, &edits::Edits::new())
}

/// `generate` followed by the manual shape edits of the 2D view.
pub fn generate_edited(id: &str, overrides: &BTreeMap<String, f32>, frame: &BodyFrame, e: &edits::Edits) -> Result<(SGarment, edits::CtrlSrc), String> {
    let mut g = generate(id, overrides, frame)?;
    let src = edits::apply_edits(&mut g, e);
    Ok((g, src))
}

/// `make_pattern` with manual shape edits.
pub fn make_pattern_edited(id: &str, overrides: &BTreeMap<String, f32>, frame: &BodyFrame, e: &edits::Edits) -> Result<PatternResult, String> {
    let info = preset(id).ok_or_else(|| format!("unknown preset '{id}'"))?;
    let used = presets::params_with(id, overrides)?;
    let (g, ctrl_src) = generate_edited(id, overrides, frame, e)?;
    Ok(PatternResult {
        preset: id.to_string(),
        label: info.label.to_string(),
        slot: info.slot,
        params: used.to_map(),
        frame: *frame,
        outline: g.outlines(),
        validation: validate(&g),
        ctrl_src,
    })
}
