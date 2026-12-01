//! Garment parameter objects (the float fields of the Unity `*Params` classes, same defaults).
//! Field names in JSON / the UI are the camelCase names of the C# source.

macro_rules! params {
    ($name:ident { $($f:ident / $cc:literal = $d:expr),* $(,)? }) => {
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub struct $name { $(pub $f: f32),* }
        impl Default for $name {
            fn default() -> Self { Self { $($f: $d),* } }
        }
        impl $name {
            /// Sets a field by its camelCase name; false if unknown.
            pub fn set(&mut self, k: &str, v: f32) -> bool {
                $(if k == $cc { self.$f = v; return true; })*
                false
            }
            pub fn get(&self, k: &str) -> Option<f32> {
                $(if k == $cc { return Some(self.$f); })*
                None
            }
            /// (camelCase name, value) of all fields in declaration order.
            pub fn to_pairs(&self) -> Vec<(&'static str, f32)> {
                vec![$(($cc, self.$f)),*]
            }
        }
    };
}

params!(SkirtParams {
    waist / "waist" = 74.0,
    hip / "hip" = 104.0,
    hip_depth / "hipDepth" = 20.0,
    length / "length" = 68.0,
    hem / "hem" = 180.0,
    band / "band" = 4.0,
});

params!(ShirtParams {
    bust / "bust" = 98.0,
    length / "length" = 14.0,
    sleeve_length / "sleeveLength" = 22.0,
    sleeve_width / "sleeveWidth" = 34.0,
    cap_height / "capHeight" = 12.0,
    neck_width / "neckWidth" = 7.5,
    neck_depth / "neckDepth" = 7.0,
    waist / "waist" = 0.0,
    hem / "hem" = 0.0,
});

params!(TrouserParams {
    waist / "waist" = 87.0,
    seat / "seat" = 104.0,
    rise / "rise" = 29.5,
    length / "length" = 99.0,
    knee / "knee" = 23.0,
    hem / "hem" = 20.0,
});

params!(MensShirtParams {
    chest / "chest" = 114.0,
    length / "length" = 26.0,
    sleeve_length / "sleeveLength" = 54.0,
    cap_height / "capHeight" = 11.0,
    cuff / "cuff" = 6.0,
    cuff_length / "cuffLength" = 25.0,
    neck_width / "neckWidth" = 7.5,
    neck_depth / "neckDepth" = 7.0,
    collar_stand / "collarStand" = 3.0,
    collar_fall / "collarFall" = 4.5,
    collar_point / "collarPoint" = 2.0,
});

params!(BlouseParams {
    bust / "bust" = 96.0,
    length / "length" = 14.0,
    sleeve_length / "sleeveLength" = 20.0,
    cap_height / "capHeight" = 12.0,
    cuff / "cuff" = 3.0,
    neck_width / "neckWidth" = 7.0,
    neck_depth / "neckDepth" = 6.0,
    collar_stand / "collarStand" = 2.5,
    collar_fall / "collarFall" = 4.5,
    collar_point / "collarPoint" = 2.5,
});

params!(PleatedParams {
    waist / "waist" = 68.0,
    hip / "hip" = 100.0,
    hip_depth / "hipDepth" = 20.0,
    length / "length" = 58.0,
    pleats / "pleats" = 16.0,
    depth / "depth" = 3.0,
    band / "band" = 4.0,
    press / "press" = 3.0,
});

params!(SockParams {
    height / "height" = 24.0,
    leg_ease / "legEase" = -8.0,
    foot_ease / "footEase" = 0.0,
});
