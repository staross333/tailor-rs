//! Fabric physics (port of Unity `FabricDefinition` + the studio's `StudioMaterial`s). Look (materials, palettes)
//! is not part of it.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fabric {
    pub id: String,
    pub density_gsm: f32,
    /// in-plane tensile stiffness (N/m) along the warp (pattern y), weft (pattern x) and the 45 degree bias
    pub warp: f32,
    pub weft: f32,
    pub bias: f32,
    /// N*m, already multiplied by the studio's `bendingScale` (0.1) for the built-in materials
    pub bending: f32,
    pub friction: f32,
    pub thickness: f32,
    pub damping: f32,
    pub air_drag: f32,
}

/// Studio `bendingScale` (bending is tuned for a ~2 cm mesh; 0.1 drapes nicely on 0.6-1.2 cm).
pub const STUDIO_BENDING_SCALE: f32 = 0.1;

impl Fabric {
    fn studio(id: &str, density: f32, warp: f32, weft: f32, bias: f32, bending: f32, friction: f32, thickness: f32, damping: f32, air_drag: f32) -> Fabric {
        Fabric {
            id: id.into(),
            density_gsm: density,
            warp,
            weft,
            bias,
            bending: bending * STUDIO_BENDING_SCALE,
            friction,
            thickness,
            damping,
            air_drag,
        }
    }

    /// Studio materials (`StudioMaterials.All`): poplin, twill, knit are the tuned defaults of the three slots.
    pub fn by_id(id: &str) -> Option<Fabric> {
        Some(match id {
            "poplin" => Self::studio("poplin", 110.0, 3000.0, 2500.0, 120.0, 1.5e-5, 0.45, 0.0015, 0.3, 1.0),
            "twill" => Self::studio("twill", 220.0, 4000.0, 3200.0, 150.0, 4e-5, 0.55, 0.002, 0.3, 0.8),
            "knit" => Self::studio("knit", 230.0, 260.0, 160.0, 60.0, 6e-6, 0.6, 0.002, 0.4, 0.8),
            "satin" => Self::studio("satin", 95.0, 2200.0, 1700.0, 45.0, 2e-6, 0.15, 0.001, 0.12, 1.1),
            "chiffon" => Self::studio("chiffon", 45.0, 1500.0, 1200.0, 40.0, 6e-7, 0.3, 0.0008, 0.18, 1.8),
            "linen" => Self::studio("linen", 170.0, 4500.0, 4000.0, 260.0, 6e-5, 0.6, 0.0018, 0.35, 0.9),
            "denim" => Self::studio("denim", 340.0, 6000.0, 5000.0, 300.0, 1.5e-4, 0.65, 0.0025, 0.35, 0.6),
            "wool" => Self::studio("wool", 280.0, 2800.0, 2400.0, 110.0, 5e-5, 0.75, 0.003, 0.4, 0.7),
            "jersey" => Self::studio("jersey", 190.0, 450.0, 280.0, 110.0, 4e-6, 0.4, 0.0015, 0.3, 0.9),
            "leather" => Self::studio("leather", 600.0, 6000.0, 6000.0, 4000.0, 3e-4, 0.7, 0.0025, 0.4, 0.5),
            _ => return None,
        })
    }

    /// Default material of a preset's fabric slot ("shirting" | "twill" | "knit", `PresetInfo::fabric`).
    pub fn for_slot(fabric: &str) -> Fabric {
        let id = match fabric {
            "twill" => "twill",
            "knit" => "knit",
            _ => "poplin",
        };
        Self::by_id(id).unwrap()
    }

    pub fn density_kg_m2(&self) -> f32 {
        self.density_gsm * 0.001
    }

    /// In-plane shear modulus (N/m): 1/E45 = (1/Ewarp + 1/Eweft + 1/G) / 4.
    pub fn shear_modulus(&self) -> f32 {
        1.0 / (4.0 / self.bias - 1.0 / self.warp - 1.0 / self.weft).max(1e-6)
    }

    /// Directional tensile stiffness for an edge making an angle with the warp: `cos_warp = |dot(dir, warp)|`.
    pub fn stiffness_at(&self, cos_warp: f32) -> f32 {
        let c2 = cos_warp * cos_warp;
        let s2 = 1.0 - c2;
        let x = 4.0 / self.bias - 1.0 / self.warp - 1.0 / self.weft;
        let inv = c2 * c2 / self.warp + s2 * s2 / self.weft + c2 * s2 * x;
        1.0 / inv.max(1e-6)
    }
}
