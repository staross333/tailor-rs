# Toile

*Toile*: in couture, the quick muslin test version of a garment made before the real one.

Garment pattern studio + cloth simulation for SOMA-X characters (from [somax-char](#run)): parametric patterns fitted to
the body, drape, animated cloth, retopo + skinning of a game mesh. Rust core (crates `tailor-*`, Python module
`tailor_rs`) + Python server (`python/toile`) + web UI. **Pre-release.**

Releases: Windows x64 zip on the GitHub Releases page (see `RELEASING.md`); unzip, run `Toile.bat`.

Started as a port of the Unity Tailor Pattern Studio. See `PLAN.md` for architecture and milestones.
Status: M4 (static drape, CPU solver) implemented on top of M3 (Garment mesh + arrangement), M2 (Patterns), M1 (Body) and the M0 scaffold.
The milestone checks are listed in `CHECKS.md`. The page no longer shows them; type `tailorChecks` in the browser console.

**Debug API** (localhost only, for remote debugging with curl): `GET /api/debug` lists the endpoints. The open page
connects itself (`web/debug.js`), so `/api/debug/shot` saves a screenshot of the 3D view to `debug/<name>.png`,
`/api/debug/ui` returns the visible UI state, `/api/debug/logs` the console, `POST /api/debug/eval` runs JS in the page,
`/api/debug/sim` summarises the simulation sessions, and `POST /api/debug/py` runs Python on a session's worker thread
(`w` = SimWorker, `save(name, array)` writes `debug/<name>.npy`). Check: `python tests/debug_api.py [port] [job]`.

**Seam repair** (animated body, SimParams `seam_repair`, on by default): a seam pair that a limb splits during the motion
(the line between the two particles goes through the body, or they are pinched on both sides of it) gets the cloth
around it (`seam_repair_radius`, 3 cm) out of body collision while the seam closes at `seam_repair_speed` (1 m/s);
the seam stays hidden in the fold instead of opening around the arm. Stats: `seam_repair` (pairs) and
`seam_repair_particles`. Check: `python tests/seam_repair.py [job] [clip] [drape frames] [seconds] [on,off]`.

**Animated cloth robustness** (all on by default; the Unity reference tests use `SimParams::unity_reference()` without them).
Prior art: per-cloth collider sets of game engines / collision groups of Marvelous and Houdini, skirt proxy colliders,
Baraff, Witkin & Kass "Untangling Cloth" (2003) for pinches, Provot (1995) strain limiting.
- *Collision layers* (`tailor_body::layers`, `Body.bake_layers`): the recorder bakes 4 body fields per key into one grid
  (layer 0 full body, 1 no arms, 2 skirt = no arms + the convex hull of the legs per height, 3 arms only; part subsets are
  closed with a fan cap over each cut). Each particle collides with one layer (`Simulation.set_body_layers`, `plane` bits
  3-4), chosen at record start (`SimWorker.body_layers`): skirts (`skirt`, `pleated`) layer 2 (never pulled between the
  legs, a stride spreads the skirt like a cone), cloth resting on an arm in the drape layer 3, the rest layer 1 (a torso
  panel is not squeezed / wrapped by the arm swinging next to it). The record command takes `layers: false` to go back
  to the single full-body field.
- *Layer split* (`layer_split`): no cloth-cloth contacts between arm cloth (layer 3) and the rest. The two are pushed by
  different body parts, so an arm pressing its sleeve against the torso panel is a pinch the contacts cannot resolve.
- *Tangle release* (`tangle_release`, `tangle_strain` 35%, `tangle_relax` 15%, `tangle_radius` 2 cm): overstretched
  fabric means contacts fight the body or each other (shirt hem caught under the band); that patch leaves the cloth
  contacts until it relaxes, i.e. mesh integrity before exact layering. Stats: `tangle_released`.
- *Body-relative displacement bound*: the OGC bound (0.45 x distance to the nearest other cloth, a few mm where layers
  touch) is measured from the last query position, which moves with the body: the whole cloth with the mean body velocity
  (root motion), cloth on the body (within 2 cm, fading out at 5 cm) with the body under it. Before, touching layers
  (sleeve on torso when the arms come down, shirt hem on the band) could move ~0.3 m/s at most and were left behind,
  frozen, as soon as the character walked (root motion).
- *Air drag with root motion* (`drag_root_follow` 0.7, like Unity Cloth `worldVelocityScale`): the air moves along with
  70% of the root motion, so walking does not lift the back panel off the body.
- *Strain limiting* (`strain_limit` 15%, `band_strain_limit` 3% for band / collar / cuff pieces, `strain_iters` 2 Jacobi
  passes per substep, CPU + GPU `k_strain`): no fabric edge stretches beyond its limit.

Walk clip, shirt + skirt, 3 s (`tests/anim_quality.py`): mean strain 10.0% -> 3.1%, particles over 25% strain 7.1% ->
0.6%, worst frame 44.8% -> 5.9%, max seam gap 6.4 -> 1.3 cm, no shredded hem, no shirt cloth wrapped around an arm.
Recording costs ~110 ms per key for the layer bake (two half-body bakes) instead of ~95 ms.

Tools: `tests/anim_quality.py <tag> [clip=] [seconds=] [layers=0|1] [param=value ...]` (in process: drape, record, per
piece strain / deviation from skinning / limb capture / own-layer penetration, frames to `debug/rec_<tag>.npy`),
`tests/layers_check.py` (layer signs + bake time), `scripts/show.py <tag> <frames> [cam=...]` (puts a saved recording
into the open page's session and screenshots it), `scripts/hot.py <tag>` (where the strain blows up first),
`scripts/band.py` (waistband during the drape), `scripts/build_py.sh` + `scripts/py.sh` (build the module into
`build/pymod` and run Python with it, while the server keeps the `.venv` copy loaded).

### Body showing through the skinned game mesh (Retopo tab, `python/toile/skin.py`)

What game assets do, all three:
- *Exact weights where the cloth touches* (as in "Robust Skin Weights Transfer via Weight Inpainting", SIGGRAPH Asia
  2023): touching game vertices take the body weights interpolated at the closest point of the body surface, unsmoothed;
  only loose cloth gets weights inpainted over the cloth (`loose_weights`) and smoothed.
- *Skin offset*: the bind game mesh is pushed out to `PUSH` (4 mm, just outside the simulated cloth; 8 mm made tight knits stand off the skin) from the body along the SDF gradient.
- *Body hidden under the clothes* (Unreal "clip with mask", Character Creator "hide inner mesh"): body vertices whose
  normal ray hits the game mesh of the same limb within 15 cm (35 cm for the legs and crotch: an inner thigh sees a long
  skirt beyond the other leg), or with the mesh within 3 cm outside (only right over it for an opening of the cloth: a hem, a waistband top), in every 10th frame of the recording, for one of two
  versions of the game mesh (`hide_variants`): as in the game (skinned, recorded where the cloth swings more than 8 cm,
  so a hem does not uncover a hidden shin) or the recorded simulation (it collides with the legs: a long skirt contains
  the striding thigh that its skinning lets out through the front). Pinholes (shown islands of up to 12 vertices) closed, so a bare midriff between a top and leggings stays shown; 1.5 cm of skin kept along the
  openings. Sent with the skin (`hide`, u8 per body vertex) and applied in the Retopo tab ("hide the body under the
  clothes").

Walk recording, shirt + skirt, 1297 game vertices: game vertices inside the body 63-84 per frame -> 11-23, the shirt ones
all over hidden body (linear skinning squeezes any offset at the shoulder folds); the rest is the skinned skirt hem
crossing a leg, simulated in the game (and the thighs under a long skirt are hidden). ~2900 of 18056 body vertices
hidden (torso, upper arms, thighs to the knees); skinning takes 6-15 s (1300-2300 game vertices), most of it the mask
(numpy ray casts).
Tools: `tests/skin_hide.py` (re-skins the live server's recording, poke-through per frame), `scripts/mask_view.py
skinned|both|current [restore]` (shows a mask in the open page without reloading it, cloth hidden, screenshots).

## Build

```
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install maturin numpy fastapi "uvicorn[standard]"
.venv\Scripts\python.exe -m maturin develop --release -m crates\tailor-py\Cargo.toml
cargo test --workspace
```

If maturin complains that both `VIRTUAL_ENV` and `CONDA_PREFIX` are set, clear `CONDA_PREFIX` first
(PowerShell: `Remove-Item Env:CONDA_PREFIX`). Re-run the `maturin develop` line after changing Rust code.

## Run

`run_app.bat` (activates `.venv`, sets `PYTHONPATH=python`, runs `python -m toile`, opens
http://127.0.0.1:8770/). Bodies come from a somax-char checkout: the path pasted under the body list (**Set**)
(Tailor tab; saved in `%APPDATA%\Toile\config.json`), else env `SOMAX_CHAR`, else `../somax-char` next to this repo. Jobs
are read from its `jobs` folder (env `SOMA_JOBS` when no path was set in the page), animation clips from `data/anims`.

## Projects

The Tailor tab's **Projects** section keeps everything set up for one dressed body in `jobs\<name>\` of the app folder
(`tailor-rs\jobs`, git-ignored; `"projects"` in config.json moves it)
(`python/toile/projects.py`): `project.json` (the body's job id, garments with their sizes and shape edits, materials, the
mesh / simulation / animation / retopo / export settings), `sim.npz` (the drape: particle positions, phase, and the
garment request it belongs to) and `rec.npz` (the recording over a clip). **Save** writes the project under the typed name
(default: the body's job id); once a project is open (Save or Open) every change is saved by itself (the drape when the
simulation is paused, a recording when it ends). **Open** loads the body, puts the settings and garments back and, when the
mesh is the saved one, the drape and its recording (Simulate continues from there). The export goes to
`<project>\<name>.blend` unless another path is typed.

## Material and Export tabs

**Material**: a material is a colour for now. Pick one, then click pieces in the pattern view to fill them (click again
to clear, shift-click for the whole garment). Palettes come from colour harmonies of a base colour (complementary,
analogous, triadic, split complementary, tetradic, monochromatic) or fixed sets. The fills show in 2D and on the 3D
cloth and are kept in the browser (localStorage) and in the open project.

**Decals** (Material tab): the images of `data/decals` (.png / .jpg / .webp; `TOILE_DECALS` = another folder). Pick one and
click a piece to print it there, then drag / resize / turn it in the pattern view. A decal belongs to one piece and is cut at
its outline. The pattern view shows a plain overlay; **Bake textures** prints the decals into the colour atlas (under the
fabric's weave and normal map), which the 3D view, the game mesh and the export use. Without a bake they are not exported.

The 3D view of both tabs shows what gets exported: with the game mesh selected in the Export tab, it is the retopo
quad mesh (Retopo tab size) in the material colours, with the body cut under the clothes once it is skinned. With the
simulation mesh selected, it is the simulation cloth.

**Export**: writes a `.blend` through Blender run headless (`python/toile/export.py` gathers the data on the simulation
worker, `python/toile/blender_export.py` builds the scene inside Blender). Blender is looked up in the saved path,
`$TOILE_BLENDER` / `$BLENDER`, `PATH`, the Windows uninstall registry and the usual install folders; when none works the
tab asks for the path, saved in `%APPDATA%\Toile\config.json` (`~/.config/toile` elsewhere). Content: one object per
garment (game quads or simulation triangles, drape on the A-pose, pattern UVs with 1 UV unit = 1 m of fabric, one
material per colour), the body (optionally cut under the clothes when the game mesh is skinned), an armature from the bind
matrices with the skin weights (Retopo skin for the game mesh when available, else the body weights under the cloth), and
an animation clip as an action; the cloth either follows the rig or plays the recorded simulation (absolute shape keys).
When the job has somax-char's own export (`jobs/<id>/export/*.blend`), that file is the base (option on by
default): its textured LOD0 (the package's `mid` mesh, same vertex order), eyes, hair, skeleton and clip actions are kept,
LOD1/LOD2 dropped unless asked, the garments skinned to its skeleton and the textures packed into the new file.
Needs a drape (Tailor tab, Simulate). Check: `python tests/export_blend.py [job] [clip]` (posed body in Blender = LBS to
< 0.01 mm, baked frames exact).

## Layout

- `crates/tailor-geom` - geometry (TriMesh, grid, vertex normals, polygon triangulation)
- `crates/tailor-body` - SOMA body: sparse top-8 LBS (`Skin`), 9 body parts from joint names, `SdfGrid` bake
  (port of Unity MeshSdfBaker), landmarks / girths (`data/soma_landmarks.json` = the Unity-defined landmarks)
- `crates/tailor-pattern` - pattern model (`SGarment / SPiece / SSeam / SFold`, mirror relations, placement tags), the
  generators (T-shirt, blouse, men's shirt, trousers, A-line skirt, pleated skirt, socks), presets + parameter
  schema, `BodyFrame` (+ `from_measure`), `PatternFit` (girth + ease), `outlines()` and `validate()`, Unity fixture
  comparison (`fixture::compare`). `tailor-geom::poly2d` holds the 2D helpers (Catmull-Rom, area, intersections).
- `crates/tailor-garment` - M3: `triangulator` (gridded Bowyer-Watson, Hilbert insertion, Grid / Irregular, fold lines,
  `MeshSizing`), `builder` (`GarmentData` = everything the solver consumes: particles, uv / pattern coords, piece ids,
  triangles, edge springs, membrane triangles, Bergou hinges (regular / fold / seam), seam pairs, near-seam + crease flags;
  `build_garment(pattern, spacing_cm, style)`), `fabric` (studio materials), `bodyshape` (`BodyShape` = Unity
  `MannequinBody` + its measurement from the rest SDF), `arranger` (`StudioArranger`), `arrange(&mut [GarmentData], &BodyShape,
  layering)`, `stats`. Everything is a 1:1 port; see "M3" below for the substitutions.
- `crates/tailor-sim` - M4: CPU XPBD solver (rayon), port of Unity `ClothSolver` / `ClothJobs` + the driving part of
  `ClothSimulation`: `arrays` (`SolverInput` -> `SolverArrays::build`: strips / 3 Gauss-Seidel passes, coupling set, weld ids,
  seam exclusion), `solver` (`run_frame`: vertex job, membrane + edge + Bergou blocks, seams / seam hinges, OGC contacts),
  `Simulation` (`new(garments, Arc<SdfGrid>, SimParams)`, `step_frame`, `positions`, `phase`, `stats`, `vertex_strain`,
  `reset`, `set_params`). Tests: `tests/unity_drape.rs` against the Unity CPU solver dumps in `tests/fixtures/sim`.
- `crates/tailor-py` - PyO3 module `tailor_rs` (`version`, `triangulate_polys`, `vertex_normals`, `WaveCloth`,
  `Body(rest, tris, joint_names, weights, bind_world)` with `pose / normals / parts / part_names / bake_sdf / measure`,
  `SdfGrid` with `slice_y / sample / gradient / dims / origin / cell`; M2: `presets()`, `param_schema(id)`,
  `default_params(id)`, `make_pattern(id, params=None, frame=None) -> json str`,
  `fit_params(id, measurements_json, params=None, tight=False)`, `frame_from_measure(json)`,
  `pattern_fixture_compare(json)`; M3: `make_garment_json(id, params, frame)`, `Body.measure_shape(sdf8, figure)` ->
  `BodyShape` (`.params() / .report`, `BodyShape.dress_form(figure)`), `build_garments(pattern_jsons, spacing_cm, style,
  fabrics, shape, sdf, layering)` -> `GarmentSet` (`positions() (N,3)`, `tris() (T,3)`, `piece_ids()`, `uv()`, `garment_ids()`,
  `seam_pairs() (S,2)`, `piece_names()`, `garment_info()`, `stats()`, `arrange(shape, sdf, layering)`))
- `python/toile` - FastAPI server (`server.py`), SOMA job + BVH clip IO (`soma_io.py`; clips via somax-char
  `scripts/anim_bvh.py::clip_world`, loaded from file, nothing copied)
- `web/` - static three.js UI (no build step)
- `tests/smoke.py` - run against a running server; `tests/inspect_pkg.py` - dev diagnostic of a package.npz

## API

- `GET /api/info` - versions + jobs + `somax {path, jobs_dir, source, ok}`
- `POST /api/somax` `{path}` - set the somax-char folder (its checkout or its `jobs` folder; `""` = default), drops the
  cached bodies; returns the new `somax` info + `jobs`
- `GET /api/projects` - `{root, projects: [{name, job, scan_name, garments, modified, sim, rec}]}` (newest first)
- `GET /api/projects/{name}` - the project.json (+ `dir`); `POST /api/projects/{name}` (JSON body) - save it
- `GET /api/body/{job_id}?lod=mid` - binary: `u32 header_len`, JSON header `{vcount,tcount}`, `f32 pos[V*3]`,
  `f32 normals[V*3]`, `u32 indices[T*3]` (little-endian)
- `WS /ws/wave` - first a JSON text message `{vertex_count, indices}`, then binary `f32[V*3]` positions at ~30 fps
- `GET /api/parts/{job}` - `u32 header_len`, JSON `{vcount,names,counts}`, `u8 part[V]`
- `GET /api/clips` - `{clips: [...]}` (BVH files of somax-char `data/anims`)
- `GET /api/anim/{job}/{clip}/meta?in_place=0|1` - `{frames, fps, lbs_ms, normals_ms, ...}`
- `GET /api/anim/{job}/{clip}/{frame}?in_place=` - binary `f32 pos[V*3]` + `f32 normals[V*3]` (Rust LBS)
- `GET /api/measure/{job}?clip=&frame=&in_place=` - girths / levels / lengths (cm), landmark points + girth loops (m)
- `GET /api/sdf/{job}?y=&clip=&frame=&in_place=&cell=0.01` - `u32 header_len`, JSON header (grid dims, origin, bake_ms,
  cached...), `f32 slice[nx*nz]` indexed `ix*nz+iz`; grids are baked on demand and cached (LRU of 8)
- `GET /api/m1check/{job}` - the numeric M1 checks as JSON

- `GET /api/presets` - `{presets: [{id, label, slot: top|bottom|feet, body: null|"male"|"female", fabric}]}`
- `GET /api/schema/{preset}` - `{params: [{name, label, min, max, step, default, unit, advanced}], defaults}`
- `POST /api/pattern` `{preset, params?, job?, fit?, tight?, frame?}` - `{preset, label, slot, params, frame, outline,
  validation, fit}`. `outline.pieces[]` = dense CCW `polygon` (cm, y up) + `edges[{index,start,end,length}]` (edge k
  = `polygon[start..end]` + `polygon[end % n]`) + `folds` + mirrored pieces already expanded; `outline.seams[]` =
  both edges as polylines with lengths / difference; `validation` = closed / CCW / simple per piece, seam mismatch
  per seam. With `job` the frame comes from that body's rest-pose measurements; `fit: true` (needs `job`) applies
  PatternFit first (`tight` = knit T-shirt fit).
- `GET /api/m2check?job=` - per preset: valid, max seam mismatch, Unity fixture deviation, fitted-garment validity
  (job given: also the frame and the measurements used)

- `POST /api/garments` `{job, garments: [{preset, params?, fit?, tight?}], spacing = 1.2 (cm, 0.4-4), style = grid | irregular,
  layering = true, figure? = female | male}` - patterns drafted on the job's frame (optionally PatternFit), meshed, arranged on
  the job's rest pose. Binary (little endian): `u32 header_len`, JSON header (padded to 4 bytes) `{vcount, tcount, scount, garments:
  [{id, slot, vertex_offset, vertex_count, tri_offset, tri_count, piece_offset, pieces, piece_colors}], piece_names, stats,
  timing, shape, shape_info, fits, figure}`, then `f32 pos[V*3]` (m), `u32 tris[T*3]`, `u32 piece_id[V]` (global), `f32 uv[V*2]` (cm),
  `u32 seam_pairs[S*2]`, `u8 garment_id[V]`.
- `GET /api/m3check?job=` - per preset at 1.2 cm / Grid: counts + mesh quality + comparison with `tests/fixtures/garments`;
  with a job also the fitted shirt + skirt arranged on that body (penetration, seam gap, initial strain, timing)
- `WS /ws/sim` - simulation (one background thread per connection; all Rust calls on that thread). Client -> server JSON:
  `{cmd:"init", job, garments:[{preset, params?, fit?}], spacing, style, layering, figure, params?, start?, max_fps?, restore?}` (builds /
  reuses the cached arranged garments of `POST /api/garments`, creates the simulation, restarts it on every new `init`;
  `restore` = a project name: its saved drape + recording go on the new simulation when it was saved for the same request,
  `ready.restored = {ok, reason?, phase, rec_frames}`), `{cmd:"save_state", project}` (drape + recording into the project,
  answer `{type:"saved"}`),
  `{cmd:"start"|"pause"|"reset"}`, `{cmd:"step", n}`, `{cmd:"params", params:{substeps, bend_scale, friction_scale, gravity_scale,
  slow_motion, self_collision, max_fps, ...any SimParams field}}`. Server -> client: binary `u32 frame, u32 n, f32 pos[n*3],
  f32 strain[n]` at ~30 fps (the sim steps at `max_fps` = 60 by default and skips ahead when slower), and JSON `ready`, `stats`
  (~2/s: frame, phase, avg / p95 / max strain, max seam gap cm, penetration, ms per frame, speeds, contacts), `params`, `error`.
- `GET /api/m4check` - the Unity trajectory deviation numbers of the last `cargo test --release -p tailor-sim` run
  (`tests/fixtures/sim/unity_check.json`)

## Garment mesh + arrangement (M3)

**Meshing** (`crates/tailor-garment`) is a line-by-line port of `Triangulator.BuildClothMesh` + `GarmentBuilder.Build`: pieces from
`SGarment` (`ToBuilderInput`: edge `k` = `EdgePolyline(k)`, fabric space == pattern space), boundary sampled at `0.7 * spacing`,
seams sampled at half spacing (`N = round(max(La, Lb) / (0.5 hs)) + 1`, side B reversed because outlines are CCW), fold lines as
polylines inside the mesh, Delaunay in f64 with a Hilbert insertion order, lattice interior points (Grid) or relaxed blue noise
(Irregular), then per triangle: mass, membrane (continuum) stretch, edge springs, Bergou bend hinges with cotangent weights from the
flat pattern (fold lines: weights of the pressed-folded 180 degree rest state, negative compliance when gated), seam hinges (skipped at
junctions), `nearSeam` (2.6 spacing, per piece) and `crease` flags. Studio fabrics: poplin / twill / knit with `bendingScale` 0.1.
**Winding**: Unity stored `(a, c, b)` of the CCW-in-pattern-space triangle `(a, b, c)` because its front faces are clockwise and the
world is left-handed. `GarmentData::tris` stores `(a, b, c)` and tailor-rs is right-handed, so `cross(b - a, c - a)` points
outward on an arranged garment (`tris_unity_order()` gives the C# list; the fixtures compare that one). Positions are flat
(`x * 0.01, y * 0.01, 0`) until `arrange`.

**Arrangement** is `StudioArranger` unchanged (shell girth = max(body ellipse + clearance, 1.06 * (front + back widths within +-8 cm) + 3),
smoothed; sleeves on the arm cylinder at the arm angle; Accordion for pleats; collar ring; pants zones; socks; a top is kept 1 cm
outside the bottom garment where they overlap) running in **studio space** = Unity's space (front = -Z, side A = +X, torso centred on
the Y axis, floor at y = 0); `BodyShape::frame` maps it to the body (`world = (x + cx, y + floor, cz - z)`), i.e. only the z axis is
mirrored. Substitutions for the `MannequinBody` queries (`TorsoRadiiAt`, `LegAt`, arm joint / direction, `neckCm`, `waistY`):
Unity measured an imported model from its SDF (`BodyFitter.Measure`); this is that code, reading the rest-pose `SdfGrid` of
tailor-body (8 mm cell, trilinear samples on the studio lattice): crotch / underarm / waist / neck heights from torso slices (flood fill
of the inside region around the body axis, arm cells clamped), torso table rows every 3.5 cm (half width, half depth, depth centre),
thigh / knee / ankle centroids + equal-area radii, shoulder joint at chest half width, arm direction from the farthest vertex
(Unity looked beyond 0.5 m only). Not done as in Unity: no rescaling to 1.70 / 1.80 m (native metres, `s = 1`), no rotation to face
-Z (the mirror does it). The torso centre is the median x / mid depth of the waist band (0.58-0.64 of the height). `figure` (female |
male) only seeds the arm lengths / deltoid radius as in `new MannequinBody(kind)`; the web page leaves it to the server
(male if a male-only preset is used, else female). `BodyShape::dress_form(figure)` is the exact Unity dress form (used by the tests).

**Unity fixtures** `tests/fixtures/garments/<preset>.json` (default parameters, dress-form frame, 1.2 cm, Grid, studio fabrics):
counts, FNV hashes of the triangle / seam / hinge index lists, piece sizes, angle stats, the flat uv list; `<preset>_pos.json`
(+ `shirt_skirt_pos.json` layered) = the arranged positions of the Unity arranger on its dress form. `cargo test -p tailor-garment`:
**all 7 presets are identical to Unity** (particles, triangles, edges, membrane, hinges, seam pairs, nearSeam, crease, hashes; uv
max deviation 5e-6 cm; arranged positions within 0.05 mm). This needed one finding: Unity's Mono evaluates a float expression in
double precision and rounds once at the store, which flips the `RoundToInt` of borderline seam sample counts (Men's shirt centre
front: 61.5 cm / 0.6 = 102.5); the helpers in `unity.rs` / `poly.rs` / the lattice code do the same.

## M3 (Garment mesh + arrangement): what to check in the page

**1 Tailor > Mesh** (below the garment list): spacing slider 0.6-3 cm (default 1.2), style Grid / Irregular, **Build & arrange**
(also automatic, debounced, when a garment / slider / spacing changes and a body is loaded), then in the 3D view the arranged garments
around the body: colour per piece, double sided, "transparent", "wireframe", "seam guides" (thin yellow lines between the two particles
of every seam pair: they are the gaps the solver will close). The 2D view has a **mesh** checkbox in its toolbar: the triangulation of
every piece in pattern space. **M3 checks** (`CHECKS.md`; all pass with a body loaded):
- counts vs Unity fixtures: 7/7 presets identical;
- min triangle angle (> 10 deg; Unity 13.2 on the worst preset) and every seam paired (pleat tack seams lose their shared particle);
- initial penetration: fraction of garment vertices inside the rest SDF (1 cm), expect 0;
- initial seam gap (cm, max / mean; the shirt and skirt start open at the sides, the solver zips them);
- initial strain of the arranged pieces (edge length / rest length - 1: mean ~2 %, a handful of edges much more where the shell changes
  shape fast, e.g. at crotch level; the dress form shows the same effect with a smaller peak);
- build + arrange time (ms).

## Simulation (M4)

`crates/tailor-sim` is a line-by-line port of the Unity CPU solver (Burst). Per frame (`ClothSimulation.Update`): phase ramps
(zipping 2 s: gravity 0.02, body friction 0.05, extra damping 3, seam rest length shrinks by smoothstep, seam hinges fade in from
80% of the zip; settling 2.5 s: gravity / friction ramp to 1; live), start ease-in (speed cap 0.1 m/s growing geometrically to 3 m/s
over 0.6 s of simulated time), slow motion (`dt = 1/60 / slow_motion`), then `substeps` XPBD substeps (default 30 x 1 iteration,
`ceil(30 * max(1, 1.2 / spacing))`): vertex finish (OGC displacement bound, SDF collision + Coulomb friction, floor, velocity) +
predict (gravity, quadratic air drag along the surface normal, damping, max speed), contact query 3x per frame (spatial hash, nearest
4 foreign triangles, per-vertex bound = 0.45 x distance to the nearest foreign primitive, rest-distance exclusion within a piece,
geodesic seam exclusion), strips of the pieces solved in parallel Gauss-Seidel (interior / even / odd boundaries; membrane weft /
warp / shear per triangle, Bergou bending), then the serial coupling set (seam hinges gated by `seamBendScale`, seams), then the
cloth-cloth contacts (Jacobi, each contact scaled by 1 / largest active count of its 4 particles = equal and opposite). Edge springs
stay for the strain display (`stretchDisplayOnly`). Strain (colours, stats) per particle = largest incident edge `len / rest - 1`.
Parameters = the studio's (`SimParams::default()`; bending scale 0.1 is part of the studio fabrics, `bend_scale` is relative to it).
The solver is deterministic (rayon only where Unity's jobs were parallel and the writes are disjoint; atomics only for `min`).

**Verification against Unity** (`tests/fixtures/sim`, dumped from Unity's CPU solver in edit mode with `execute_code`: dress form
with legs, default shirt (poplin) + A-line skirt (twill) 1.2 cm Grid, 11,431 particles; `sdf_dressform.bin` = the 8 mm dress-form grid,
`traj.bin` = positions + velocities at frames 0 1 2 3 5 10 20 30 60 90 120, `traj2_*` = 150..360, `*_meta.json` = per-frame stats). Unity
is left-handed: positions and the SDF are mirrored in z. `cargo test --release -p tailor-sim`:
- `trajectory_matches_unity`: frame 1 max deviation 4.8e-5 m (mean 5.5e-7), frame 2 2.1e-4 (mean 1.6e-6), frame 10 8.1e-5 (mean 9.3e-6);
  `float_noise_floor` shows the same numbers for a 1e-7 start jitter, i.e. the difference is float evaluation order (Burst fast-math),
  not a systematic error. Later frames diverge chaotically (frame 60 mean 6e-5, frame 120 mean 5.6e-4) while avg strain / seam gap
  stay equal to 3-4 digits through the zip.
- the strip partition equals Unity's (108 blocks: 58 interior, 28 even, 22 odd; 664 gated hinges in the coupling set).
- `drape_statistics_match_unity` / `settled_variability`: after settling Unity ends at avg strain 1.47% with seam gap 0.31 cm; Rust lands
  at 1.5% (1e-7 start noise) or 1.7% with a larger gap at the same front skirt / band junction: that junction is bistable in both.
- `deterministic`: two runs are bit identical.
The numbers of the last run are written to `tests/fixtures/sim/unity_check.json` and shown in the page by `/api/m4check`.

Headless: `python tests/drape_soma.py [job] [frames] [spacing] [key=value ...]` (prints the strain / seam gap / penetration / ms curve
of the fitted shirt + skirt on a job), `python tests/diag_drape.py` (hot spots per piece). Python: `tailor_rs.Simulation(garment_set,
sdf8, params_json)` with `step(n)`, `positions()`, `velocities()`, `strain()`, `stats()`, `frame_bytes()`, `phase`, `reset()`,
`set_params(json)`; the garment set must be arranged, `floor_y` of the body frame goes into the params (the server does this).

## M4 (Static drape): what to check in the page

**1 Tailor > Simulation** (below the mesh toggles; needs a built mesh, i.e. a loaded body): **Simulate** zips the seams (frame counter,
phase label zipping -> settling -> live, ms/frame and streamed fps in the line below), **Pause**, **Reset** (back to the arranged start,
paused). Sliders act live: substeps (auto = `30 * max(1, 1.2 / spacing)`), bending scale (x studio value), body friction, gravity, slow
motion (2-3x gives a gravity-loaded result like 2-3x the substeps at the same cost per frame, but the phases take that many times
more frames); checkboxes: self-collision, **strain colours** (blue 0% - green 3% - red >= 15%). The body stays shown. Changing the
garments / spacing / style restarts the simulation on the new mesh. **M4 checks**: Unity trajectory deviation of the last cargo test
(frame 1 / frame 10), and after 300 frames: avg strain < 4% (Unity ~2-3%), max seam gap < 0.5 cm, penetration < 0.5% of the particles,
ms per frame. Known: on the SOMA job at 1.2 cm with the studio defaults (30 substeps, slow motion 1x) the shirt armholes / sleeves and
the waistband are the hot spots; at frame 300 / 900 the numbers are: defaults avg 4.27% p95 17% seam gap 1.41 cm; slow motion 3x (900 frames) 2.74% / 0.51 cm; 90
substeps 2.75% / 0.45 cm (68 ms/frame); self-collision off 4.16% / 0.40 cm. No particle penetrates the body in any of them.

## Patterns (M2)

Pattern space is 2D cm, y = 0 at the natural waist (up = +), x = 0 on the piece centre line. **Outlines are CCW
(positive signed area, y up) seen from outside the garment**; edge `k` runs from corner `k` to corner `k+1`, smooth
points between them are a Catmull-Rom curve (10 samples / segment). A seam joins edge `ea` of piece `a` to edge `eb`
of `b` and always runs in opposite directions along the two edges (`reversed = true`). Seams flagged `gather` are
intentionally unequal (sleeve cap = armhole + 1.5 cm ease measured on the longer of front / back armhole,
mshirt cuff 25 cm on a 28 cm sleeve hem); every other seam must match within 1 %.

Unity fixtures: `tests/fixtures/patterns/<preset>.json` were dumped from the Unity C# generators (2 variants each:
the default dress-form frame and an alternative frame) with a one-off `execute_code`; the Rust test
`crates/tailor-pattern/tests/unity_fixtures.rs` and `/api/m2check` compare every control point, fold, edge length,
seam and parameter default (tolerance 1e-3 cm; measured max deviation 1.1e-5 cm = float rounding).

Body frame from the body (`BodyFrame::from_measure`): Unity measures the SDF (underarm = where the torso slice widens,
joint 9 cm above, `shoulderY = underarm + 16`, `shoulderX = chest half width + deltoid radius - 0.7`, neck base height);
here underarm = mean armpit landmark height - waist girth height, `shoulderY = underarm + 16`, `shoulderX` = half the
shoulder-landmark distance, `neckY` = neck_base girth height - waist height. This is an approximation of the Unity
numbers (no SDF slice flood fill), not an identical port.

## M2 (Patterns): what to check in the page

The page has three columns: 3D view, 2D pattern view, narrow control panel. **1 Tailor > Garments**: Top / Bottom /
Feet dropdowns (male-only / female-only presets are marked), sliders generated from the schema (live
re-generate while dragging), "more parameters" for the non-UI parameters, **Fit to body** (needs a loaded body;
sizes the garment with PatternFit, "tight" = knit T-shirt) and **Reset**. The 2D view: wheel zoom, drag to pan, double
click or "Fit view"; pieces (light tint per garment, garments in separate rows), edges in alternating shades with
their index, seams as matching coloured highlights with a shared label `S<n>` on both edges (hover = both edges
highlight and a tooltip shows both lengths and the difference), dashed fold lines, piece names, 10 cm scale bar, grid.

The **M2 checks** (`CHECKS.md`) should all pass: all 7 presets valid at defaults (closed, CCW, no self-intersection);
seam mismatch max < 1 % (intentional ease listed separately); Unity fixtures 7/7 within 1e-3 cm; after loading a body,
the fit line shows the bust / waist / hip used, the frame, and that the fitted garments are still valid.
Known quirk (also in Unity): the sock outline crosses itself at height 42 cm (slider maximum).

## M1 (Body): what to check in the page

Load a body in the **1 Tailor** tab; the **M1 checks** (`CHECKS.md`, `tailorChecks` in the console) run by themselves and
every one should pass: Rust LBS on identity matrices equals the package rest verts (< 1e-4 m), Rust LBS equals a float64
numpy LBS on a walk frame (< 1e-4 m), SDF sign (torso centre < 0, 0.5 m in front > 0), SDF bake time at 1 cm
(< 1 s), girths waist / bust / hip present, every vertex has a body part. The animation check passes
after you played a clip at (almost) the clip fps.

- **Animate tab > Animation**: pick walk / dance, optionally "in place", Play / Pause, scrub with the frame slider.
  Frames are posed by Rust and prefetched in the background (readout: loaded frames, LBS ms, shown fps).
- **Tailor tab > Body checks**:
  - "Show parts": vertex colours by body part with a legend (core, upper arm, forearm+hand, leg, foot, L/R).
  - Measurements table (girths cm + their heights, lengths); "Draw girth loops + landmarks" shows the tape-measure
    loops (convex hull of the cutting-plane crossings) and the landmark points with labels. They follow the
    current animation frame (refreshed a few times per second).
  - "SDF slice": a horizontal plane at the slider height (0-2 m) coloured by signed distance (blue inside, red
    outside, white line = surface, faint lines every 5 cm); works on the current animation frame, the grid is baked
    on demand (time shown) and cached per frame.

Landmarks: the girth definitions (mesh edge crossings) and landmark vertices are the ones Unity defined on its
reference body (`SomaLandmarks.json`); they are canonical SOMA vertex indices, valid unchanged for the package mid
mesh (same order, left = +x, front = +z). Plane normals of arm/leg girths are recomputed from the posed joints.
