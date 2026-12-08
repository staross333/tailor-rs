//! Garments described as data (`data/garments/<id>.json`), registered at run time next to the code presets: same
//! `SGarment` out, so meshing, arranging, simulation, the 2D editor and export work unchanged. Every number may be an
//! expression (`expr`) over the parameters, the body frame and the `let` values.
//!
//! ```json
//! {
//!   "id": "tube", "label": "Tube skirt", "slot": "bottom", "body": null, "fabric": "twill",
//!   "color": [0.3, 0.35, 0.5], "notes": "what it is based on / design decisions",
//!   "params": [{"name": "waist", "label": "Waist", "default": 74, "min": 50, "max": 140},
//!              {"name": "length", "default": 60, "min": 20, "max": 110}],
//!   "fit": [["waist", "girth.waist + 3"]],
//!   "let": [["w", "waist / 4"]],
//!   "pieces": [
//!     {"id": "front", "place": "Front", "clearance": 1.5, "layout": [0, -22],
//!      "pts": [["c", "-w", "-length"], ["c", "w", "-length"], ["c", "w", 0], ["c", "-w", 0]]},
//!     {"id": "back", "place": "Back", "mirror_of": "front", "same_side": true}
//!   ],
//!   "seams": [["front", 1, "back", 3], ["front", 3, "back", 1]]
//! }
//! ```
//!
//! - Pattern space: cm, y up from the natural waist, x = 0 on the centre line; outlines CCW seen from outside.
//! - `pts`: `["c", x, y]` corner, `["s", x, y]` smooth point (curves the edge, Catmull-Rom), `["arc", cx, cy, r, a0, a1,
//!   n]` n smooth points on a circle from angle a0 to a1 (degrees, 0 = +x, CCW). Edge k runs from the k-th corner to the
//!   next; the first point should be a corner.
//! - Variables: the parameters; `underarm_y shoulder_x shoulder_y neck_y` (body frame, from the waist); garment `let`,
//!   then piece `let` (in order; later ones may use earlier ones).
//! - `fit`: [param, expression] in order, over `girth.<name>` (`girth.bicep` = larger arm), `len.<name>`, `level.<name>`
//!   (cm; see the body measurement), `tight` (0 / 1) and the parameters (already fitted ones updated); rounded to 0.5 cm.
//! - Seams: `[a, ea, b, eb]` or `{"a", "ea", "b", "eb", "gather": true, "tack": true}` (`gather`: lengths differ on
//!   purpose, sleeve cap ease).
//! - Pieces: `place` (`Front Back SleeveA SleeveB Around Collar SockOutA ... PantsBackB`), `mirror_of` + `same_side`,
//!   `arm_offset` (sleeves), `collar`: [r0, stand, half_neck] (Collar), `folds`: [{"strength", "gated", "pts": [[x, y], ...]}],
//!   `mesh_scale`, `color` (RGBA, alpha 0 = the garment's), `helper: true` (clear strap: simulated, see-through in
//!   the editor, left out of the exports).

use crate::expr::{eval, Env};
use crate::frame::{BodyFrame, Measure};
use crate::model::*;
use crate::presets::{BodyKind, ParamDef, PresetInfo, Slot};
use serde::Deserialize;
use std::collections::BTreeMap;
use tailor_geom::glam::Vec2;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Num {
    N(f32),
    E(String),
}

impl Num {
    fn get(&self, env: &Env, at: &str) -> Result<f32, String> {
        match self {
            Num::N(v) => Ok(*v),
            Num::E(s) => eval(s, env).map_err(|e| format!("{at}: {e}")),
        }
    }
}

fn zero() -> Num {
    Num::N(0.0)
}
fn one() -> Num {
    Num::N(1.0)
}
fn clear() -> Num {
    Num::N(1.5)
}
fn half() -> f32 {
    0.5
}
fn cm() -> String {
    "cm".into()
}
fn twill() -> String {
    "twill".into()
}
fn grey() -> [f32; 3] {
    [0.6, 0.6, 0.62]
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamFile {
    pub name: String,
    #[serde(default)]
    pub label: String,
    pub default: f32,
    pub min: f32,
    pub max: f32,
    #[serde(default = "half")]
    pub step: f32,
    #[serde(default = "cm")]
    pub unit: String,
    #[serde(default)]
    pub advanced: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoldFile {
    pub strength: f32,
    #[serde(default)]
    pub gated: bool,
    pub pts: Vec<[Num; 2]>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PieceFile {
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub place: Placement,
    #[serde(default)]
    pub layout: Option<[Num; 2]>,
    #[serde(default = "clear")]
    pub clearance: Num,
    #[serde(default)]
    pub mirror_of: Option<String>,
    #[serde(default)]
    pub same_side: bool,
    #[serde(default, rename = "let")]
    pub lets: Vec<(String, String)>,
    #[serde(default)]
    pub pts: Vec<Vec<Num>>,
    #[serde(default)]
    pub folds: Vec<FoldFile>,
    #[serde(default = "zero")]
    pub arm_offset: Num,
    #[serde(default = "one")]
    pub mesh_scale: Num,
    #[serde(default)]
    pub collar: Option<[Num; 3]>,
    #[serde(default)]
    pub color: Option<[f32; 4]>,
    #[serde(default)]
    pub helper: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum SeamFile {
    Short(String, usize, String, usize),
    Full {
        a: String,
        ea: usize,
        b: String,
        eb: usize,
        #[serde(default)]
        gather: bool,
        #[serde(default)]
        tack: bool,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecFile {
    pub id: String,
    pub label: String,
    pub slot: Slot,
    #[serde(default)]
    pub body: Option<BodyKind>,
    #[serde(default = "twill")]
    pub fabric: String,
    #[serde(default = "grey")]
    pub color: [f32; 3],
    #[serde(default)]
    pub notes: String,
    pub params: Vec<ParamFile>,
    #[serde(default)]
    pub fit: Vec<(String, String)>,
    #[serde(default, rename = "let")]
    pub lets: Vec<(String, String)>,
    pub pieces: Vec<PieceFile>,
    pub seams: Vec<SeamFile>,
}

/// A registered data garment (leaked: lives as long as the process, like the code presets).
#[derive(Debug)]
pub struct Spec {
    pub info: PresetInfo,
    pub params: Vec<ParamDef>,
    pub file: SpecFile,
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn ident_ok(s: &str) -> bool {
    let mut c = s.chars();
    c.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && c.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

impl Spec {
    /// Parse + check (generates once with the defaults on the dress-form frame, so expression errors surface here).
    pub fn parse(json: &str) -> Result<Spec, String> {
        let file: SpecFile = serde_json::from_str(json).map_err(|e| format!("spec json: {e}"))?;
        if !ident_ok(&file.id) {
            return Err(format!("id '{}': letters, digits and _ only", file.id));
        }
        let mut seen = std::collections::HashSet::new();
        for p in &file.params {
            if !ident_ok(&p.name) {
                return Err(format!("param '{}': letters, digits and _ only", p.name));
            }
            if !seen.insert(p.name.clone()) {
                return Err(format!("param '{}' twice", p.name));
            }
            if !(p.min <= p.default && p.default <= p.max) {
                return Err(format!("param '{}': default {} outside {}..{}", p.name, p.default, p.min, p.max));
            }
        }
        for (k, _) in file.fit.iter() {
            if !seen.contains(k) {
                return Err(format!("fit: '{k}' is not a parameter"));
            }
        }
        let info = PresetInfo { id: leak(&file.id), label: leak(&file.label), slot: file.slot, body: file.body, fabric: leak(&file.fabric) };
        let params = file
            .params
            .iter()
            .map(|p| ParamDef {
                name: leak(&p.name),
                label: leak(if p.label.is_empty() { &p.name } else { &p.label }),
                min: p.min,
                max: p.max,
                step: p.step,
                default: p.default,
                unit: leak(&p.unit),
                advanced: p.advanced,
            })
            .collect();
        let s = Spec { info, params, file };
        let d = s.defaults();
        let g = s.generate(&d, &BodyFrame::default())?;
        s.check(&g)?;
        Ok(s)
    }

    pub fn defaults(&self) -> Vec<f32> {
        self.params.iter().map(|p| p.default).collect()
    }

    pub fn index(&self, name: &str) -> Option<usize> {
        self.params.iter().position(|p| p.name == name)
    }

    fn base_env(&self, vals: &[f32], f: &BodyFrame) -> Result<Env, String> {
        let mut env = Env::new();
        for (p, v) in self.params.iter().zip(vals) {
            env.insert(p.name.to_string(), *v);
        }
        env.insert("underarm_y".into(), f.underarm_y);
        env.insert("shoulder_x".into(), f.shoulder_x);
        env.insert("shoulder_y".into(), f.shoulder_y);
        env.insert("neck_y".into(), f.neck_y);
        for (k, e) in &self.file.lets {
            let v = eval(e, &env).map_err(|x| format!("let {k}: {x}"))?;
            env.insert(k.clone(), v);
        }
        Ok(env)
    }

    pub fn generate(&self, vals: &[f32], f: &BodyFrame) -> Result<SGarment, String> {
        let base = self.base_env(vals, f)?;
        let mut g = SGarment::new(self.info.id, self.info.label, self.file.color);
        let mut lay_x = 0.0;
        for pf in &self.file.pieces {
            let mut env = base.clone();
            let at = |what: &str| format!("pieces[{}].{what}", pf.id);
            for (k, e) in &pf.lets {
                let v = eval(e, &env).map_err(|x| format!("{}: {x}", at(&format!("let {k}"))))?;
                env.insert(k.clone(), v);
            }
            let num = |n: &Num, what: &str| n.get(&env, &at(what));
            let name = if pf.name.is_empty() { pf.id.as_str() } else { pf.name.as_str() };
            let layout = match &pf.layout {
                Some([x, y]) => (num(x, "layout")?, num(y, "layout")?),
                None => (lay_x, 0.0),
            };
            let mut p = SPiece::new(&pf.id, name, pf.place, layout, num(&pf.clearance, "clearance")?);
            p.mirror_of = pf.mirror_of.clone();
            p.same_side = pf.same_side;
            p.helper = pf.helper;
            p.arm_offset = num(&pf.arm_offset, "arm_offset")?;
            p.mesh_scale = num(&pf.mesh_scale, "mesh_scale")?;
            if let Some(c) = pf.color {
                p.color = c;
            }
            if let Some([r0, st, hn]) = &pf.collar {
                p.collar_r0 = num(r0, "collar")?;
                p.collar_stand = num(st, "collar")?;
                p.collar_half_neck = num(hn, "collar")?;
            }
            for (i, pt) in pf.pts.iter().enumerate() {
                let w = format!("pts[{i}]");
                let kind = match pt.first() {
                    Some(Num::E(k)) => k.as_str(),
                    _ => return Err(format!("{}: starts with \"c\", \"s\" or \"arc\"", at(&w))),
                };
                let a = |j: usize| -> Result<f32, String> {
                    pt.get(j).ok_or_else(|| format!("{}: missing value {j}", at(&w)))?.get(&env, &at(&w))
                };
                match (kind, pt.len()) {
                    ("c", 3) | ("s", 3) => p.pts.push(SPoint::new(a(1)?, a(2)?, kind == "c")),
                    ("arc", 7) => {
                        let (cx, cy, r, a0, a1) = (a(1)?, a(2)?, a(3)?, a(4)?, a(5)?);
                        let n = a(6)?.round().max(1.0) as usize;
                        for k in 0..n {
                            let t = if n == 1 { 0.5 } else { k as f32 / (n - 1) as f32 };
                            let ang = (a0 + (a1 - a0) * t).to_radians();
                            p.pts.push(SPoint::s(cx + r * ang.cos(), cy + r * ang.sin()));
                        }
                    }
                    _ => return Err(format!("{}: [\"c\"|\"s\", x, y] or [\"arc\", cx, cy, r, a0, a1, n]", at(&w))),
                }
            }
            for (i, fo) in pf.folds.iter().enumerate() {
                let mut sf = SFold::new(fo.strength, fo.gated);
                for [x, y] in &fo.pts {
                    let w = format!("folds[{i}]");
                    sf.pts.push(Vec2::new(num(x, &w)?, num(y, &w)?));
                }
                p.folds.push(sf);
            }
            if p.mirror_of.is_none() && !p.pts.is_empty() {
                let (x0, x1) = p.pts.iter().fold((f32::MAX, f32::MIN), |(a, b), q| (a.min(q.p.x), b.max(q.p.x)));
                if pf.layout.is_none() {
                    p.layout.x = lay_x - x0;
                }
                lay_x += x1 - x0 + 8.0;
            }
            g.pieces.push(p);
        }
        for s in &self.file.seams {
            g.seams.push(match s {
                SeamFile::Short(a, ea, b, eb) => SSeam::new(a, *ea, b, *eb),
                SeamFile::Full { a, ea, b, eb, gather, tack } => SSeam { gather: *gather, tack: *tack, ..SSeam::new(a, *ea, b, *eb) },
            });
        }
        // mirrors get their points (and layout next to the source) here, so the checks below see them
        g.sync_mirrors();
        for i in 0..g.pieces.len() {
            if g.pieces[i].mirror_of.is_some() && self.file.pieces[i].layout.is_none() {
                let w = g.pieces[i].pts.iter().fold((f32::MAX, f32::MIN), |(a, b), q| (a.min(q.p.x), b.max(q.p.x)));
                g.pieces[i].layout.x = lay_x - w.0;
                lay_x += w.1 - w.0 + 8.0;
            }
        }
        Ok(g)
    }

    /// Structure checks: piece ids unique, mirrors / seams name existing pieces and edges, every edge sewn at most once.
    fn check(&self, g: &SGarment) -> Result<(), String> {
        let mut ids = std::collections::HashSet::new();
        for p in &g.pieces {
            if !ids.insert(p.id.as_str()) {
                return Err(format!("piece '{}' twice", p.id));
            }
        }
        for p in &g.pieces {
            if let Some(m) = &p.mirror_of {
                if g.piece(m).is_none_or(|s| s.mirror_of.is_some()) {
                    return Err(format!("pieces[{}].mirror_of: '{m}' is not a (non-mirrored) piece", p.id));
                }
            } else if p.pts.len() < 3 || p.pts.iter().filter(|q| q.corner).count() < 2 {
                return Err(format!("pieces[{}]: needs >= 3 points with >= 2 corners", p.id));
            } else if !p.pts[0].corner {
                return Err(format!("pieces[{}].pts[0] must be a corner (\"c\")", p.id));
            }
        }
        let mut used = std::collections::HashMap::new();
        for (i, s) in g.seams.iter().enumerate() {
            for (pid, e) in [(&s.a, s.ea), (&s.b, s.eb)] {
                let p = g.piece(pid).ok_or_else(|| format!("seams[{i}]: no piece '{pid}'"))?;
                if e >= p.edge_count() {
                    return Err(format!("seams[{i}]: {pid} has edges 0..{}, not {e}", p.edge_count() - 1));
                }
                if let Some(j) = used.insert((pid.clone(), e), i) {
                    return Err(format!("seams[{i}]: edge {pid}.{e} already sewn by seams[{j}]"));
                }
            }
        }
        Ok(())
    }

    /// PatternFit of a data garment: the `fit` expressions in order (see the module doc). Returns (param, new value).
    pub fn fit(&self, vals: &mut [f32], m: &Measure, tight: bool) -> Result<Vec<(usize, f32, f32)>, String> {
        let mut env = Env::new();
        for (k, v) in &m.girth_cm {
            env.insert(format!("girth.{k}"), *v);
        }
        env.insert("girth.bicep".into(), m.g("bicep_L").max(m.g("bicep_R")));
        for (k, v) in &m.length_cm {
            env.insert(format!("len.{k}"), *v);
        }
        for (k, v) in &m.level_cm {
            env.insert(format!("level.{k}"), *v);
        }
        env.insert("tight".into(), tight as i32 as f32);
        let mut changes = Vec::new();
        for (name, e) in &self.file.fit {
            for (p, v) in self.params.iter().zip(vals.iter()) {
                env.insert(p.name.to_string(), *v);
            }
            let i = self.index(name).ok_or_else(|| format!("fit: no parameter '{name}'"))?;
            let v = eval(e, &env).map_err(|x| format!("fit {name}: {x}"))?;
            let v = ((v * 2.0).round() * 0.5).clamp(self.params[i].min, self.params[i].max);
            changes.push((i, vals[i], v));
            vals[i] = v;
        }
        Ok(changes)
    }
}

/// The parameter values of a data garment (`presets::AnyParams::Spec`).
#[derive(Debug, Clone)]
pub struct SpecParams {
    pub spec: &'static Spec,
    pub vals: Vec<f32>,
}

impl SpecParams {
    pub fn set(&mut self, k: &str, v: f32) -> bool {
        match self.spec.index(k) {
            Some(i) => {
                self.vals[i] = v;
                true
            }
            None => false,
        }
    }
    pub fn get(&self, k: &str) -> Option<f32> {
        self.spec.index(k).map(|i| self.vals[i])
    }
    pub fn to_pairs(&self) -> Vec<(&'static str, f32)> {
        self.spec.params.iter().map(|p| p.name).zip(self.vals.iter().copied()).collect()
    }
}

// ------------------------------------------------------------------------------------------------ registry
static SPECS: std::sync::RwLock<BTreeMap<String, &'static Spec>> = std::sync::RwLock::new(BTreeMap::new());

/// Register (or replace) a data garment from its JSON; returns its id. Ids of the code presets are refused.
pub fn register(json: &str) -> Result<String, String> {
    let s = Spec::parse(json)?;
    if crate::presets::PRESETS.iter().any(|p| p.id == s.info.id) {
        return Err(format!("id '{}' is a built-in preset", s.info.id));
    }
    let id = s.info.id.to_string();
    SPECS.write().unwrap().insert(id.clone(), Box::leak(Box::new(s)));
    Ok(id)
}

pub fn unregister(id: &str) -> bool {
    SPECS.write().unwrap().remove(id).is_some()
}

pub fn get(id: &str) -> Option<&'static Spec> {
    SPECS.read().unwrap().get(id).copied()
}

pub fn all() -> Vec<&'static Spec> {
    SPECS.read().unwrap().values().copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TUBE: &str = r#"{
      "id": "t_tube", "label": "Tube", "slot": "bottom",
      "params": [{"name": "waist", "default": 74, "min": 50, "max": 140}, {"name": "length", "default": 60, "min": 20, "max": 110}],
      "fit": [["waist", "girth.waist + 3"]],
      "let": [["w", "waist / 4"]],
      "pieces": [
        {"id": "front", "place": "Front", "pts": [["c", "-w", "-length"], ["s", 0, "-length - 1"], ["c", "w", "-length"], ["c", "w", 0], ["c", "-w", 0]]},
        {"id": "back", "place": "Back", "mirror_of": "front", "same_side": true}
      ],
      "seams": [["front", 1, "back", 3], {"a": "front", "ea": 3, "b": "back", "eb": 1}]
    }"#;

    #[test]
    fn tube() {
        let s = Spec::parse(TUBE).unwrap();
        let g = s.generate(&s.defaults(), &BodyFrame::default()).unwrap();
        assert_eq!(g.pieces.len(), 2);
        assert_eq!(g.pieces[1].pts.len(), 5);
        assert_eq!(g.piece("front").unwrap().edge_count(), 4);
        assert!((g.edge_length("front", 1).unwrap() - 60.0).abs() < 1e-3);
        let v = crate::outline::validate(&g);
        assert!(v.ok, "{v:?}");
        let mut vals = s.defaults();
        let mut m = Measure::default();
        m.girth_cm.insert("waist".into(), 66.2);
        let ch = s.fit(&mut vals, &m, false).unwrap();
        assert_eq!(ch, vec![(0, 74.0, 69.0)]);
    }

    #[test]
    fn errors_are_located() {
        let bad = TUBE.replace("\"-w\", 0]]", "\"-ww\", 0]]");
        let e = Spec::parse(&bad).unwrap_err();
        assert!(e.contains("pieces[front].pts[4]") && e.contains("unknown variable 'ww'"), "{e}");
        let bad = TUBE.replace("[\"front\", 1, \"back\", 3]", "[\"front\", 7, \"back\", 3]");
        assert!(Spec::parse(&bad).unwrap_err().contains("edges 0..3"));
        let bad = TUBE.replace("{\"a\": \"front\", \"ea\": 3", "{\"a\": \"front\", \"ea\": 1");
        assert!(Spec::parse(&bad).unwrap_err().contains("already sewn"));
    }
}
