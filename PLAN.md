# Toile (tailor-rs) — plan

Port of the Unity "Tailor" Pattern Studio (a separate Unity project) to **Rust core + Python + web UI**,
consuming characters from **somax-char** (a checkout next to this repo, or env `SOMAX_CHAR`).

**MVP** = import SOMA character → tailor parametric garments on it → simulate drape → animate (record sim over a clip)
→ retopo (quad planes) visualised on the animation. **Not in MVP**: game/engine export, GPU solver, materials UI,
paint, hair.

The Unity project stays untouched and is the **reference oracle**: same pattern + same body must give comparable
numbers (vertex counts, seam lengths, drape strain).

---

## 1. Architecture

```
tailor-rs/
  Cargo.toml                 workspace
  crates/
    tailor-geom/             2D/3D geometry: Poly2D, PolygonSplit, Triangulator (gridded Bowyer-Watson), SDF grid
    tailor-pattern/          pattern model (SPiece/SSeam/SFold/mirror), generators (shirt, tight shirt, skirt,
                             trousers, blouse), presets, PatternFit (girth + ease), serde JSON
    tailor-garment/          GarmentBuilder (mesh + seams + hinges + folds), StudioArranger, QuadPlanes retopo,
                             PatternLocator (game verts in sim mesh)
    tailor-sim/              XPBD solver (CPU, rayon): membrane, Bergou bending, seams, sewing phases, body SDF
                             collision + friction, self-contact (OGC bounds), animated body keys, in-place/heading
                             frame forces, recording
    tailor-py/               PyO3 bindings (maturin) -> python module `tailor`
  python/toile/
    soma_io.py               read somax-char job: package.npz (rest mesh, weights, bind), BVH via anim_bvh.clip_world
    body.py                  LBS -> body frames (F,V,3) + part labels from weights; landmarks / girths
    server.py                FastAPI + websocket: session state, step commands, binary frame streaming
  web/                       static, no build step (same style as somax-char): three.js 0.170 via importmap
    index.html, studio.js (step tabs), pattern2d.js (SVG/canvas editor), view3d.js, retopo.js
  tests/fixtures/            reference data dumped from Unity (patterns JSON, mesh stats, drape metrics)
```

**Data flow**: Python owns IO and the body (SOMA, torch/numpy, reuses somax-char code); Rust owns everything
geometric and the simulation; the browser only renders and edits parameters.
- Body to Rust: rest triangles + per-key vertex positions (f32 arrays, zero-copy via numpy) + per-vertex part id.
- Rust to browser: Float32 position buffers per frame over websocket (~20k verts × 12 B = 240 KB/frame, fine on
  localhost).

**Body facts (from somax-char)**: `jobs/<id>/fit/package.npz` — `mid_verts` (18,056, Y-up, metres, +Z forward),
`mid_fvi/fvc` (quads/ngons → triangulate), `mid_weights` (V×78), `joint_names`, `parents`, `bind_world` (J,4,4).
Animations: `data/anims/{walk,dance}.bvh` already in SOMA joints; `scripts/anim_bvh.clip_world(...)` → (F,J,4,4)
at 30 fps. Same SOMA topology as Sue in Unity → the landmark heuristics (SomaLandmarks) port directly.

**GPU**: RTX 2070. MVP runs the solver on the CPU (Unity Burst CPU: ~15 ms/frame at 2 cm, 42 ms at 1 cm — fine
for an MVP at 1.2–2 cm). GPU (wgpu compute, port of TailorClothSolver.compute to WGSL) is phase 2, behind the same
solver interface.

---

## 2. Milestones

Each milestone ends with something visible in the browser and a check against Unity.

| # | Milestone | Content | Done when |
|---|---|---|---|
| M0 | Scaffold | cargo workspace, maturin build into a venv, FastAPI server serving `web/`, three.js view of a test mesh | `python -m toile` opens a page, Rust fn callable from Python |
| M1 | Body | load package.npz, triangulate, LBS posing from BVH, body parts from weights, SDF grid bake (CPU, rayon), landmarks + girths (port SomaLandmarks/BodyFitter measurements) | character shown + animated in the 3D view; girths match Unity on the same body (±1 cm) |
| M2 | Patterns | pattern model + generators (shirt, tight shirt, skirt, trousers) + PatternFit + presets; 2D pattern view in the browser with parameter sliders | pattern outlines identical to Unity fixtures (JSON dump) |
| M3 | Garment mesh | Triangulator, GarmentBuilder (seams, hinges, folds), StudioArranger | piece meshes placed around the body in 3D; vertex/triangle counts ≈ Unity |
| M4 | Static drape | CPU XPBD solver: membrane stretch, bending, seams, sewing phases (zip → settle → live), SDF collision + friction, max-speed ease-in, self-contact | fitted shirt + skirt drape on the body; avg strain ≈ Unity (≈2–3%) |
| M5 | Animate | body keys from the clip, moving SDF (per-key bake + motion), in-place + heading frame forces, collision locality masks, record frames to disk, playback/scrub | walk clip recorded, plays back in the browser; strain stays in Unity's range |
| M6 | Retopo | QuadPlanes (multi-patch + symmetry), triangles option, PatternLocator, posing on recorded frames | flat layout + 3D patch/wire overlay following playback, like the Unity Retopo step |
| M7 | Workflow UI | step tabs 1 Tailor / 2 Animate / 3 Retopo, job picker (somax-char jobs), save/load session (pattern JSON + recordings) | full MVP loop from the browser without touching code |

Backlog (user requests, low priority): mouse grab/drag of the cloth in the 3D view (Unity ClothGrabber +
SafeGrabTarget leash).

TODO: pattern edits (2D view "edit shape") are lost when you switch preset, and aren't saved between sessions yet.

Phase 2 (after MVP): wgpu GPU solver, game export (glTF + skin weights + per-vertex dynamic weight), materials,
paint, more garments, integration as a tab inside the somax-char app.

**Order rationale**: M0–M3 are mostly mechanical translation and can run in parallel; M4–M5 carry the risk
(behaviour + tuning lessons from the Unity memory notes); M6 is a direct port of fresh, well-understood code.

---

## 3. Porting notes / risks

- **Solver behaviour, not code, is the risk.** Carry over the verified lessons: 30 substeps × 1 iteration scaled
  by 1.2/spacing; near-zero gravity + low friction while zipping; strips solved in parallel GS; OGC displacement
  bounds; equal-and-opposite contact scaling; seam hinges skipped at junctions; start ease-in max-speed; limb–torso
  contact exclusion per piece; carry/close bits for body motion. Validate each against Unity numbers.
- **Determinism**: CPU solver should be deterministic (fixed strip order) → regression tests on drape metrics.
- **Coordinate conventions**: somax-char is Y-up, +Z forward, metres — same as Unity except handedness (Unity is
  left-handed). Pattern space stays in cm, 2D, as in Unity. Winding: pick right-handed outward = cross(b−a, c−a)
  in the new code and convert fixtures once.
- **Body self-intersection** in clips (hand in thigh): Unity needed a second SDF field without forearms; port
  only if it shows up with the new clips.
- **Unity fixtures**: add an MCP action in the Unity project to dump patterns, body measurements and drape stats
  as JSON into `tests/fixtures/` (one-time, read-only for the Unity logic).

---

## 4. Work split (to save usage)

Delegate to a cheaper model (Sonnet/Haiku subagents) — mechanical, well-specified, testable:
- M0 scaffold (workspace, maturin, FastAPI static server, three.js page).
- Straight translations with unit tests: Poly2D, PolygonSplit, pattern model + serde, garment generators, presets,
  PatternFit tables, Triangulator (with Unity fixtures as tests).
- Web UI widgets: sliders/dropdowns from a parameter schema, SVG pattern drawing, playback controls.
- soma_io.py / LBS posing (reuse somax-char functions).

Keep in the main session — design, tuning, cross-cutting:
- Interfaces between crates/Python/web, data formats.
- Solver (M4–M5), collision, animation frame handling, validation vs Unity.
- QuadPlanes port and review of delegated code.

---

## 5. Open questions (decide as we go, not blocking)

- Standalone app vs tab inside somax-char's viewer — start standalone (port 8770), share the three.js style so
  merging later is cheap.
- Which body LOD to collide against: mid (18k) for the SDF bake; low (4.5k) may be enough for collision masks.
- Recording format: raw f32 frames + JSON header (simple, numpy-readable) vs npz.
