//! Garment presets (Unity `StudioPresets`): slot, figure filter, parameter schema, generation by id.

use crate::frame::BodyFrame;
use crate::generators as gen;
use crate::model::SGarment;
use crate::params::*;
use crate::spec::{self, SpecParams};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Slot {
    Top,
    Bottom,
    Feet,
}

/// Figure a garment is drafted for (Unity `BodyKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BodyKind {
    Female,
    Male,
}

#[derive(Debug, Clone, Serialize)]
pub struct PresetInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub slot: Slot,
    /// None = any figure
    pub body: Option<BodyKind>,
    pub fabric: &'static str,
}

impl PresetInfo {
    pub fn fits(&self, k: BodyKind) -> bool {
        self.body.is_none() || self.body == Some(k)
    }
}

/// One slider of the UI.
#[derive(Debug, Clone, Serialize)]
pub struct ParamDef {
    pub name: &'static str,
    pub label: &'static str,
    pub min: f32,
    pub max: f32,
    pub step: f32,
    pub default: f32,
    pub unit: &'static str,
    /// Not among the sliders of the Unity UI (shown under "more" in the web UI).
    pub advanced: bool,
}

pub const PRESETS: &[PresetInfo] = &[
    PresetInfo { id: "shirt", label: "T-shirt", slot: Slot::Top, body: None, fabric: "shirting" },
    PresetInfo { id: "blouse", label: "Collared blouse", slot: Slot::Top, body: None, fabric: "shirting" },
    PresetInfo { id: "mshirt", label: "Men's shirt", slot: Slot::Top, body: Some(BodyKind::Male), fabric: "shirting" },
    PresetInfo { id: "trousers", label: "Trousers", slot: Slot::Bottom, body: Some(BodyKind::Male), fabric: "twill" },
    PresetInfo { id: "skirt", label: "A-line skirt", slot: Slot::Bottom, body: None, fabric: "twill" },
    PresetInfo { id: "pleated", label: "Pleated skirt", slot: Slot::Bottom, body: None, fabric: "twill" },
    PresetInfo { id: "socks", label: "Socks", slot: Slot::Feet, body: None, fabric: "knit" },
];

/// A code preset or a registered data garment (`spec`).
pub fn preset(id: &str) -> Option<&'static PresetInfo> {
    PRESETS.iter().find(|p| p.id == id).or_else(|| spec::get(id).map(|s| &s.info))
}

/// The code presets followed by the registered data garments.
pub fn all_presets() -> Vec<PresetInfo> {
    PRESETS.iter().cloned().chain(spec::all().into_iter().map(|s| s.info.clone())).collect()
}

/// (name, label, min, max, unit, step, advanced). The non-advanced rows are the Unity UI sliders (ranges verbatim,
/// except where noted).
type Row = (&'static str, &'static str, f32, f32, &'static str, f32, bool);

fn rows(id: &str) -> &'static [Row] {
    match id {
        "shirt" => &[
            ("bust", "Chest", 80.0, 130.0, "cm", 0.5, false),
            ("length", "Length below waist", -10.0, 40.0, "cm", 0.5, false),
            ("sleeveLength", "Sleeve length", 12.0, 60.0, "cm", 0.5, false),
            // Unity: 6..16; 0 is allowed here because PatternFit's tight fit sets it (cap follows the sleeve width)
            ("capHeight", "Sleeve cap height (0 = from width)", 0.0, 16.0, "cm", 0.5, false),
            ("neckWidth", "Neck width", 5.0, 14.0, "cm", 0.5, false),
            ("neckDepth", "Neck depth", 2.0, 20.0, "cm", 0.5, false),
            ("sleeveWidth", "Sleeve width (when cap = 0)", 20.0, 50.0, "cm", 0.5, true),
            ("waist", "Waist (0 = boxy)", 0.0, 110.0, "cm", 0.5, true),
            ("hem", "Hem circumference (0 = chest + 6)", 0.0, 140.0, "cm", 0.5, true),
        ],
        "blouse" => &[
            ("bust", "Chest", 84.0, 130.0, "cm", 0.5, false),
            ("length", "Length below waist", -4.0, 30.0, "cm", 0.5, false),
            ("sleeveLength", "Sleeve length", 14.0, 40.0, "cm", 0.5, false),
            ("capHeight", "Sleeve cap height", 6.0, 16.0, "cm", 0.5, false),
            ("cuff", "Cuff", 0.0, 6.0, "cm", 0.5, false),
            ("neckWidth", "Neck width", 5.0, 10.0, "cm", 0.5, false),
            ("neckDepth", "Neck depth", 3.0, 12.0, "cm", 0.5, false),
            ("collarStand", "Collar stand", 1.0, 5.0, "cm", 0.5, false),
            ("collarFall", "Collar fall", 2.0, 9.0, "cm", 0.5, false),
            ("collarPoint", "Collar points", 0.0, 6.0, "cm", 0.5, false),
        ],
        "mshirt" => &[
            ("chest", "Chest", 100.0, 140.0, "cm", 0.5, false),
            ("length", "Length below waist", 5.0, 40.0, "cm", 0.5, false),
            ("sleeveLength", "Sleeve length", 20.0, 66.0, "cm", 0.5, false),
            ("capHeight", "Sleeve cap height", 6.0, 16.0, "cm", 0.5, false),
            ("cuff", "Cuff", 2.0, 9.0, "cm", 0.5, false),
            ("cuffLength", "Cuff length", 20.0, 32.0, "cm", 0.5, false),
            ("neckWidth", "Neck width", 6.0, 10.0, "cm", 0.5, false),
            ("neckDepth", "Neck depth", 4.0, 11.0, "cm", 0.5, false),
            ("collarStand", "Collar stand", 1.5, 5.0, "cm", 0.5, false),
            ("collarFall", "Collar fall", 2.0, 8.0, "cm", 0.5, false),
            ("collarPoint", "Collar points", 0.0, 6.0, "cm", 0.5, false),
        ],
        "trousers" => &[
            ("waist", "Waist", 80.0, 100.0, "cm", 0.5, false),
            ("seat", "Seat", 96.0, 124.0, "cm", 0.5, false),
            ("rise", "Rise", 24.0, 34.0, "cm", 0.5, false),
            ("length", "Length", 40.0, 104.0, "cm", 0.5, false),
            ("knee", "Knee width", 18.0, 32.0, "cm", 0.5, false),
            ("hem", "Hem width", 15.0, 32.0, "cm", 0.5, false),
        ],
        "skirt" => &[
            ("waist", "Waist", 62.0, 90.0, "cm", 0.5, false),
            ("hip", "Hip", 90.0, 130.0, "cm", 0.5, false),
            ("length", "Length", 35.0, 90.0, "cm", 0.5, false),
            ("hem", "Hem circumference", 100.0, 320.0, "cm", 1.0, false),
            ("band", "Waistband", 2.0, 8.0, "cm", 0.5, false),
            ("hipDepth", "Waist to hip line", 14.0, 30.0, "cm", 0.5, true),
        ],
        "pleated" => &[
            ("waist", "Waist", 64.0, 90.0, "cm", 0.5, false),
            ("hip", "Hip", 92.0, 120.0, "cm", 0.5, false),
            ("length", "Length", 30.0, 80.0, "cm", 0.5, false),
            ("pleats", "Pleats", 8.0, 30.0, "", 1.0, false),
            ("depth", "Pleat depth", 1.0, 6.0, "cm", 0.5, false),
            ("band", "Waistband", 2.0, 8.0, "cm", 0.5, false),
            ("press", "Pleat press", 0.2, 8.0, "x", 0.1, false),
            ("hipDepth", "Waist to hip line", 14.0, 30.0, "cm", 0.5, true),
        ],
        "socks" => &[
            ("height", "Height", 10.0, 42.0, "cm", 0.5, false),
            ("legEase", "Leg ease", -25.0, 10.0, "%", 1.0, false),
            ("footEase", "Foot ease", -15.0, 10.0, "%", 1.0, false),
        ],
        _ => &[],
    }
}

/// Typed parameter object of a preset.
#[derive(Debug, Clone)]
pub enum AnyParams {
    Shirt(ShirtParams),
    Blouse(BlouseParams),
    MensShirt(MensShirtParams),
    Trousers(TrouserParams),
    Skirt(SkirtParams),
    Pleated(PleatedParams),
    Socks(SockParams),
    /// a data garment (`spec`)
    Spec(SpecParams),
}

impl AnyParams {
    pub fn defaults(id: &str) -> Option<AnyParams> {
        Some(match id {
            "shirt" => AnyParams::Shirt(Default::default()),
            "blouse" => AnyParams::Blouse(Default::default()),
            "mshirt" => AnyParams::MensShirt(Default::default()),
            "trousers" => AnyParams::Trousers(Default::default()),
            "skirt" => AnyParams::Skirt(Default::default()),
            "pleated" => AnyParams::Pleated(Default::default()),
            "socks" => AnyParams::Socks(Default::default()),
            _ => {
                let s = spec::get(id)?;
                AnyParams::Spec(SpecParams { spec: s, vals: s.defaults() })
            }
        })
    }

    pub fn set(&mut self, k: &str, v: f32) -> bool {
        match self {
            AnyParams::Shirt(p) => p.set(k, v),
            AnyParams::Blouse(p) => p.set(k, v),
            AnyParams::MensShirt(p) => p.set(k, v),
            AnyParams::Trousers(p) => p.set(k, v),
            AnyParams::Skirt(p) => p.set(k, v),
            AnyParams::Pleated(p) => p.set(k, v),
            AnyParams::Socks(p) => p.set(k, v),
            AnyParams::Spec(p) => p.set(k, v),
        }
    }

    pub fn get(&self, k: &str) -> Option<f32> {
        match self {
            AnyParams::Shirt(p) => p.get(k),
            AnyParams::Blouse(p) => p.get(k),
            AnyParams::MensShirt(p) => p.get(k),
            AnyParams::Trousers(p) => p.get(k),
            AnyParams::Skirt(p) => p.get(k),
            AnyParams::Pleated(p) => p.get(k),
            AnyParams::Socks(p) => p.get(k),
            AnyParams::Spec(p) => p.get(k),
        }
    }

    pub fn pairs(&self) -> Vec<(&'static str, f32)> {
        match self {
            AnyParams::Shirt(p) => p.to_pairs(),
            AnyParams::Blouse(p) => p.to_pairs(),
            AnyParams::MensShirt(p) => p.to_pairs(),
            AnyParams::Trousers(p) => p.to_pairs(),
            AnyParams::Skirt(p) => p.to_pairs(),
            AnyParams::Pleated(p) => p.to_pairs(),
            AnyParams::Socks(p) => p.to_pairs(),
            AnyParams::Spec(p) => p.to_pairs(),
        }
    }

    pub fn to_map(&self) -> BTreeMap<String, f32> {
        self.pairs().into_iter().map(|(k, v)| (k.to_string(), v)).collect()
    }

    pub fn generate(&self, f: &BodyFrame) -> Result<SGarment, String> {
        Ok(match self {
            AnyParams::Shirt(p) => gen::shirt(p, f),
            AnyParams::Blouse(p) => gen::blouse(p, f),
            AnyParams::MensShirt(p) => gen::mens_shirt(p, f),
            AnyParams::Trousers(p) => gen::trousers(p),
            AnyParams::Skirt(p) => gen::skirt(p),
            AnyParams::Pleated(p) => gen::pleated(p),
            AnyParams::Socks(p) => gen::socks(p),
            AnyParams::Spec(p) => p.spec.generate(&p.vals, f)?,
        })
    }
}

/// Parameter object of `id` with `overrides` applied (unknown names are an error).
pub fn params_with(id: &str, overrides: &BTreeMap<String, f32>) -> Result<AnyParams, String> {
    let mut p = AnyParams::defaults(id).ok_or_else(|| format!("unknown preset '{id}'"))?;
    for (k, v) in overrides {
        if !p.set(k, *v) {
            return Err(format!("preset '{id}' has no parameter '{k}'"));
        }
    }
    Ok(p)
}

pub fn default_params(id: &str) -> Option<BTreeMap<String, f32>> {
    AnyParams::defaults(id).map(|p| p.to_map())
}

/// Generate the garment of preset `id` (mirrored pieces are synced).
pub fn generate(id: &str, overrides: &BTreeMap<String, f32>, frame: &BodyFrame) -> Result<SGarment, String> {
    let mut g = params_with(id, overrides)?.generate(frame)?;
    g.sync_mirrors();
    Ok(g)
}

/// Parameter schema (name, label, min, max, step, default, unit) in UI order.
pub fn schema(id: &str) -> Option<Vec<ParamDef>> {
    if let Some(s) = spec::get(id) {
        return Some(s.params.clone());
    }
    let defaults = AnyParams::defaults(id)?;
    Some(
        rows(id)
            .iter()
            .map(|&(name, label, min, max, unit, step, advanced)| ParamDef {
                name,
                label,
                min,
                max,
                step,
                default: defaults.get(name).unwrap_or(0.0),
                unit,
                advanced,
            })
            .collect(),
    )
}

/// Presets for a slot, optionally restricted to a figure.
pub fn in_slot(slot: Slot, body: Option<BodyKind>) -> Vec<&'static PresetInfo> {
    PRESETS.iter().filter(|p| p.slot == slot && body.map_or(true, |k| p.fits(k))).collect()
}
