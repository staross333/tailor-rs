//! PatternFit: sizes the garment parameters from body measurements (girth + ease), Unity `PatternFit.Apply`.
//! Each girth parameter = the body's girth at the matching landmark + a target ease; values are rounded to 0.5 cm.

use crate::frame::Measure;
use serde::Serialize;
use std::collections::BTreeMap;

/// Ease (cm) added to the body measurement, per garment and parameter (verbatim from Unity).
pub const EASE: &[(&str, f32)] = &[
    ("skirt.waist", 3.0),
    ("skirt.hip", 6.0), // A-line: walking ease at the hip
    ("pleated.waist", -1.0),
    ("pleated.hip", 4.0), // the band grips (pleats give the room)
    ("shirt.bust", 10.0),
    ("shirt.sleeveWidth", 6.0), // casual short sleeve shirt
    ("tshirt.bust", 2.0),
    ("tshirt.waist", 6.0),
    ("tshirt.hem", 4.0),
    ("tshirt.sleeveWidth", 2.0), // tight knit
    ("blouse.bust", 8.0),
    ("mshirt.chest", 16.0), // classic men's shirt block
    ("trousers.waist", 2.0),
    ("trousers.seat", 8.0),
    ("trousers.rise", 3.0),
];

pub fn ease(key: &str) -> f32 {
    EASE.iter().find(|(k, _)| *k == key).map_or(0.0, |(_, v)| *v)
}

#[derive(Debug, Clone, Serialize)]
pub struct FitChange {
    pub name: String,
    pub old: f32,
    pub new: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct FitResult {
    pub preset: String,
    /// full parameter set after fitting
    pub params: BTreeMap<String, f32>,
    pub changes: Vec<FitChange>,
    /// body measurements that went into the fit (cm)
    pub used: BTreeMap<String, f32>,
    pub report: String,
}

/// Ease (cm) of the sleeve over the bicep for the tops whose sleeve width follows from the armhole (see `fit_params_framed`).
const SLEEVE_EASE: &[(&str, f32)] = &[("shirt", 6.0), ("blouse", 6.0), ("mshirt", 8.0)];

/// [`fit_params`] plus the sleeve: the generators derive the sleeve width from the armhole length and the cap height
/// (`capHeight > 0` makes `sleeveWidth` inert), so on a body whose arm is thicker than the dress form's the sleeve came out
/// narrower than the arm (31.7 cm round a 33.8 cm bicep, 15% strain after the drape). The cap height is therefore chosen so
/// that the sleeve is `bicep + ease` wide on the frame the garment is drafted on (never taller than the current cap
/// height, never below 4 cm: a shallower cap would not follow the armhole any more).
pub fn fit_params_framed(id: &str, current: &BTreeMap<String, f32>, m: &Measure, tight: bool, frame: &crate::BodyFrame) -> Result<FitResult, String> {
    let mut r = fit_params(id, current, m, tight)?;
    let ease = SLEEVE_EASE.iter().find(|(k, _)| *k == id).map(|(_, e)| *e);
    let bicep = m.g("bicep_L").max(m.g("bicep_R"));
    let (front, back) = match id {
        "shirt" => ("shirtF", "shirtB"),
        "blouse" => ("frontA", "back"),
        "mshirt" => ("msFrontA", "msBack"),
        _ => return Ok(r),
    };
    let ease = match ease {
        Some(e) if bicep > 0.0 && !(id == "shirt" && tight) => e,
        _ => return Ok(r),
    };
    let g = crate::presets::generate(id, &r.params, frame)?;
    let armhole = |pid: &str| g.pieces.iter().find(|p| p.id == pid).map_or(0.0, |p| p.edge_length(2));
    let target = armhole(front).max(armhole(back)) + 1.5;
    if target < 5.0 {
        return Ok(r);
    }
    let cur = r.params.get("capHeight").copied().unwrap_or(12.0);
    let want = crate::generators::solve_cap((bicep + ease) * 0.5, target).clamp(4.0, cur.max(4.0));
    let new = round05(want);
    if (new - cur).abs() > 1e-4 {
        r.params.insert("capHeight".into(), new);
        r.changes.push(FitChange { name: "capHeight".into(), old: cur, new });
        r.used.insert("bicep".into(), bicep);
        r.report = r.changes.iter().map(|c| format!("{}.{} {:.1} -> {:.1}", id, c.name, c.old, c.new)).collect::<Vec<_>>().join("; ");
    }
    Ok(r)
}

fn round05(v: f32) -> f32 {
    (v * 2.0).round_ties_even() * 0.5 // Mathf.Round (banker's) * 0.5
}

/// Fit preset `id` to the body. `current` = the current parameter values (missing = defaults). `tight` = the
/// T-shirt as fitted knit (little ease, shaped waist) instead of the casual boxy fit (Unity `PatternFit.TightShirt`).
pub fn fit_params(id: &str, current: &BTreeMap<String, f32>, m: &Measure, tight: bool) -> Result<FitResult, String> {
    let mut p = crate::presets::params_with(id, current)?;
    let mut changes = Vec::new();
    let mut used: BTreeMap<String, f32> = BTreeMap::new();
    let mut set = |p: &mut crate::presets::AnyParams, field: &str, v: f32| {
        if let Some(old) = p.get(field) {
            let v = round05(v);
            p.set(field, v);
            changes.push(FitChange { name: field.to_string(), old, new: v });
        }
    };
    let hip_depth = m.len("waist_to_hip").clamp(14.0, 30.0);
    let neck_half = if m.g("neck_base") > 0.0 { m.g("neck_base") / 5.2 } else { 0.0 };
    let bicep = m.g("bicep_L").max(m.g("bicep_R"));
    used.insert("waist".into(), m.g("waist"));
    used.insert("bust".into(), m.g("bust"));
    used.insert("hip".into(), m.g("hip"));
    match id {
        "skirt" => {
            set(&mut p, "waist", m.g("waist") + ease("skirt.waist"));
            set(&mut p, "hip", m.g("hip") + ease("skirt.hip"));
            set(&mut p, "hipDepth", hip_depth);
            used.insert("waist_to_hip".into(), hip_depth);
        }
        "pleated" => {
            set(&mut p, "waist", m.g("waist") + ease("pleated.waist"));
            set(&mut p, "hip", m.g("hip") + ease("pleated.hip"));
            set(&mut p, "hipDepth", hip_depth);
            used.insert("waist_to_hip".into(), hip_depth);
        }
        "shirt" if tight => {
            set(&mut p, "bust", m.g("bust") + ease("tshirt.bust"));
            set(&mut p, "waist", m.g("waist") + ease("tshirt.waist"));
            let len = p.get("length").unwrap_or(14.0);
            let t = (len / hip_depth).clamp(0.0, 1.0);
            let hem_girth = m.g("waist") + (m.g("hip") - m.g("waist")) * t;
            set(&mut p, "hem", hem_girth + ease("tshirt.hem"));
            set(&mut p, "capHeight", 0.0); // the cap follows from the tight sleeve width
            set(&mut p, "sleeveWidth", bicep + ease("tshirt.sleeveWidth"));
            if neck_half > 0.0 {
                set(&mut p, "neckWidth", neck_half);
            }
            used.insert("bicep".into(), bicep);
            used.insert("waist_to_hip".into(), hip_depth);
        }
        "shirt" => {
            set(&mut p, "bust", m.g("bust") + ease("shirt.bust"));
            set(&mut p, "waist", 0.0);
            set(&mut p, "hem", 0.0);
            set(&mut p, "sleeveWidth", bicep + ease("shirt.sleeveWidth"));
            if neck_half > 0.0 {
                set(&mut p, "neckWidth", neck_half);
            }
            used.insert("bicep".into(), bicep);
        }
        "blouse" => {
            set(&mut p, "bust", m.g("bust") + ease("blouse.bust"));
            if neck_half > 0.0 {
                set(&mut p, "neckWidth", neck_half);
            }
        }
        "mshirt" => {
            set(&mut p, "chest", m.g("bust") + ease("mshirt.chest"));
            if neck_half > 0.0 {
                set(&mut p, "neckWidth", neck_half);
            }
        }
        "trousers" => {
            set(&mut p, "waist", m.g("waist") + ease("trousers.waist"));
            set(&mut p, "seat", m.g("hip") + ease("trousers.seat"));
            set(&mut p, "rise", m.len("waist_to_crotch") + ease("trousers.rise"));
            used.insert("waist_to_crotch".into(), m.len("waist_to_crotch"));
        }
        _ => {
            // data garments: their `fit` expressions (socks: nothing to fit, as in Unity)
            if let crate::presets::AnyParams::Spec(sp) = &mut p {
                for (i, old, new) in sp.spec.fit(&mut sp.vals, m, tight)? {
                    changes.push(FitChange { name: sp.spec.params[i].name.to_string(), old, new });
                }
            }
        }
    }
    if neck_half > 0.0 {
        used.insert("neck_base".into(), m.g("neck_base"));
    }
    let report = changes
        .iter()
        .map(|c| format!("{}.{} {:.1} -> {:.1}", id, c.name, c.old, c.new))
        .collect::<Vec<_>>()
        .join("; ");
    Ok(FitResult { preset: id.to_string(), params: p.to_map(), changes, used, report })
}
