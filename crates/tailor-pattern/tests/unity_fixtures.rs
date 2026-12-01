//! Point-by-point comparison with the patterns dumped from the Unity C# generators (tests/fixtures/patterns).
use std::path::PathBuf;
use tailor_pattern::{fixture, PRESETS};

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/patterns")
}

#[test]
fn all_presets_match_the_unity_fixtures() {
    let mut worst = 0.0f32;
    for p in PRESETS {
        let path = dir().join(format!("{}.json", p.id));
        let json = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let r = fixture::compare(&json).unwrap();
        for v in &r.variants {
            println!(
                "{:9} {:8} points {:4} max point dev {:.2e} fold {:.2e} edge len {:.2e} scalar {:.2e} {}",
                p.id, v.name, v.points, v.max_point_dev, v.max_fold_dev, v.max_edge_len_dev, v.max_scalar_dev, v.errors.join("; ")
            );
        }
        assert!(r.ok, "{}: {:?}", p.id, r.variants.iter().flat_map(|v| v.errors.clone()).collect::<Vec<_>>());
        worst = worst.max(r.max_dev);
    }
    println!("worst deviation over all presets: {worst:.3e} cm");
    assert!(worst <= fixture::TOLERANCE_CM);
}
