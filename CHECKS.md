# Milestone checks

These checks used to be a checklist at the top of the side panel. They are no longer in the page.
The page still computes them as you use it: type `tailorChecks` in the browser console (devtools) to see the latest
result of each one (`ok`: true = pass, false = fail, null = not measured yet, plus the measured numbers in `text`).
The Rust / Python tests below check the same things headless.

## M0: scaffold

| id | check | how |
|---|---|---|
| `server` | server up, Python version | page load (`GET /api/info`) |
| `rs` | `tailor_rs` imported (version) | page load |
| `body` | body loaded, 18,056 vertices (SOMA mid mesh) | Tailor tab > Load body |
| `stream` | Rust stream > 20 fps | Tailor tab > "stream WaveCloth from Rust" |

## M1: body

Run automatically when a body is loaded (`GET /api/m1check/{job}`).

| id | check | pass |
|---|---|---|
| `lbsrest` | Rust LBS with identity matrices = package rest vertices | max error < 1e-4 m |
| `lbsref` | Rust LBS = float64 numpy LBS on a walk frame | max error < 1e-4 m |
| `sdfsign` | SDF sign: torso centre inside, 0.5 m in front outside | < 0 / > 0 |
| `sdfbake` | SDF bake time at 1 cm | < 1000 ms |
| `girths` | waist / bust / hip girths measured | present |
| `parts` | every vertex has a body part | all labelled |
| `anim` | a clip plays at (almost) its fps | shown fps >= 85% of the clip fps (Animate tab, Play) |

## M2: patterns

`GET /api/m2check`, on page load and when a body is loaded. Test: `cargo test -p tailor-pattern`.

| id | check | pass |
|---|---|---|
| `m2valid` | all presets valid at defaults (closed, CCW, no self-intersection) | all |
| `m2seam` | seam length mismatch (intentional ease / gather listed apart) | max < 1% |
| `m2fix` | Unity fixtures, every control point / fold / edge / seam / default | 7/7, deviation < 1e-3 cm |
| `m2fit` | fitted garments for the loaded body still valid, frame sane | valid |

## M3: garment mesh + arrangement

`GET /api/m3check` plus the stats of each Build & arrange. Test: `cargo test -p tailor-garment`.

| id | check | pass |
|---|---|---|
| `m3count` | counts / hashes vs Unity fixtures (particles, triangles, edges, hinges, seam pairs) | 7/7 identical |
| `m3angle` | min triangle angle; every seam paired | > 10 deg, all paired |
| `m3pen` | initial body penetration of the arranged garments | < 0.5% (expect ~0) |
| `m3gap` | initial seam gap (the solver zips them) | max < 40 cm |
| `m3strain` | initial strain of the arranged pieces | mean < 15% (typically ~2%) |
| `m3time` | build + arrange time | < 1500 ms |

## M4: static drape

Tailor tab > Simulate, read after 300 frames. Tests: `cargo test --release -p tailor-sim` (Unity trajectory,
`tests/unity_drape.rs`; GPU vs CPU, `tests/gpu_drape.rs`), `python tests/drape_soma.py [job] [frames]`.

| id | check | pass |
|---|---|---|
| `m4unity` | Unity trajectory deviation of the last cargo test (`GET /api/m4check`) | frame 1 max < 5e-4 m, frame 10 max < 1e-3 m |
| `m4strain` | drape average strain | < 4% (Unity 2-3%) |
| `m4gap` | max seam gap | < 0.5 cm |
| `m4pen` | body penetration | < 0.5% of the particles |
| `m4time` | ms per frame | < 100 ms average |

## M5 / M6: recording, retopo, game cloth

No page checks. Headless: `python tests/record_soma.py`, `python tests/retopo_server_check.py`,
`python tests/skin_soma.py [job] [clip] [drape frames] [recorded seconds]` (skin + live game cloth timing), and
`python tests/game_backend.py [job] [clip] [frames] [recorded seconds]` (game cloth CPU vs GPU, skinned mesh strain),
`python tests/anim_quality.py <tag> [clip=walk] [seconds=3] [layers=0|1] [param=value ...]` (animated cloth quality: per piece
strain, deviation from skinning, cloth wrapped around an arm, own-layer penetration, seam gap; walk 3 s expected: mean strain
~3%, > 25% strain < 1% of the particles, captured 0, inside own layer 0), `python tests/layers_check.py` (collision layers).
