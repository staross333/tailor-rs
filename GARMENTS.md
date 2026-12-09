# Adding a garment (agent workflow)

A new garment is a JSON file in `data/garments/<id>.json` (format: top of `crates/tailor-pattern/src/spec.rs`;
example: `data/garments/shell.json`). The server reloads it on every request: no rebuild, no restart. It then shows
up in the app's garment picker like the built-in presets, with its sliders, Fit to body, the 2D editor and export.

Everything goes through one CLI (own server on :8771 + headless Edge; the app on :8770 is never touched):

```
.venv/Scripts/python.exe scripts/garment.py <command>
  bodies                       body jobs (stature, bust, waist, hip) + presets
  schema <id>                  parameters: name default [min..max]
  try <id>[,<id2>] [k=v ...] [job=..] [frames=300] [nofit] [tight] [shot[=name]] [strain]
  check <id>[,...] [save]      both test bodies vs tests/fixtures/agent/<id>.json
  rebuild                      only after Rust changes
```

## Loop

1. Look at a similar garment: `try skirt shot` (front / side / back + the flat pattern with edge numbers, seams in
   matching colours) and its spec or generator (`crates/tailor-pattern/src/generators.rs`).
2. Write `data/garments/<id>.json`. Keep the edge order of a similar preset so the seams read the same (tops: e0 hem,
   e1 side, e2 armhole, e3 shoulder, e4 neck, ...). Pattern space: cm, y up from the waist, x = 0 at the centre
   line, CCW seen from outside; use `underarm_y shoulder_x shoulder_y neck_y` for the bodice landmarks.
3. `try <id>`: read the text report first; it costs far less than a picture. A broken spec answers with the
   location (`pieces[front].pts[3]: unknown variable ...`). Fix every `!` line:
   - `seam lengths differ`: the two edges of a seam must match (or mark the seam `"gather": true` when intended);
   - `tight at <level>` / ease too large: adjust the `fit` expressions (`girth.<name> + ease`);
   - `cloth stretched` (p95 > 10 %, knits 30 %): too small somewhere; `try ... strain shot` shows where;
   - `seams open after the drape: <seam> <gap>`: the worst seams by name. If the gap stays the same with more
     frames, something is stuck, not slow: look at the start (`try <id> frames=0 shot`);
   - `not settled`: more `frames=`.

   Explicit `k=v` win over the fit (the fit sizes the other parameters).

   Arrangement rule: Front / Back pieces are wrapped round the body **by their pattern height** (y). Pieces of one
   garment that overlap in y on the same side start on top of each other and tangle (stuck seams, huge strain).
   Keep stacked pieces apart in y: e.g. a flared skirt's waist curves up at the sides, so shift the panel down until
   its highest point is at the bodice seam (see `data/garments/openback.json`). Darts: two edges of one piece sewn
   to each other (`["bodiceF", 1, "bodiceF", 2]`); the piece the dart's edge is sewn to must be split at the dart.

   Side seams: a convex peak on a side seam (curve widest at one point, then cutting in) stands out of the drape
   as a small "ear"; keep side seams straight or gently curved through the widest level (`leggings.json` hip,
   `sportbra.json` underarm). Knits (`"fabric": "knit"`): the sim knit is soft, 0 % ease already sits on the skin
   and seam gaps grow with the tension, so cut ~5 % negative ease, not the 10-15 % of real stretch garments.

   Helper pieces (`"helper": true`): simulated like cloth, drawn as clear plastic in the editor, left out of every
   export (the skinned game mesh holds without them). Use them to keep a garment in place in animation, e.g. the
   clear back strap of `openback.json` stops the straps sliding off the shoulders. Their stretch is reported apart
   (`helper stretch`) and not judged. Animation is not part of `try`: measure with a recording (see
   `build/agent/strapslide.py` for a drift measurement).
   Hem / top heights are given against the nearest landmark (`hem 92 (high_hip -7.3)`).
4. `try <id> shot` once the numbers look right: one image, check the silhouette.
5. Check the other figure and combinations: `check <id>`, `try <id>,skirt` (layering).
6. `check <id> save` writes the regression fixture; write in `notes` what the garment is based on and what was
   decided. Commit the spec + fixture.

Thresholds and measurements: `python/toile/agent.py`. Report as JSON: `try ... json`.
