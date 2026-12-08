"""Agent API: one call drafts, meshes, arranges, drapes and measures garments headless, and answers with a short JSON
report (numbers first; pictures only on request, rendered by web/agent.html). Driven by scripts/garment.py.

    POST /api/agent/try          {job, garments: [{preset, params, fit, tight, edits}], frames=300, spacing=1.2,
                                  view=false} -> report (+ "view": token for /agent.html?t=<token> when view=true)
    GET  /api/agent/scene/{t}    the scene of a try for web/agent.html: body, draped cloth, pattern outlines
    GET  /api/agent/bodies       the body jobs with their figure guess and key measurements

Report per garment: fitted params, pattern problems, mesh / arrangement / drape numbers, hem and top heights relative
to the body landmarks, and the ease (cloth girth after the drape - body girth) at the landmark levels the garment
covers. `warnings` lists everything outside the thresholds below; `ok` = no warnings.
"""
from __future__ import annotations

import itertools
import threading
import time
from collections import OrderedDict
from typing import Optional

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel

import tailor_rs

from .export import helper_pieces

# thresholds of the warnings
MAX_SEAM_DIFF_CM = 0.5      # seam edges of different lengths (gathered seams excepted)
MAX_PEN_FRAC = 0.005        # cloth particles inside the body after the drape (knit: KNIT_PEN_FRAC)
MAX_SEAM_GAP_CM = 1.0       # open seams after the drape (largest pair; stock presets reach ~0.6)
MAX_STRAIN_P95 = 0.10       # stretched woven cloth: too tight or caught (stock presets: 6-8 %)
KNIT_STRAIN_P95 = 0.30      # knits are cut with negative ease
KNIT_PEN_FRAC = 0.015
MIN_EASE_CM = 0.0           # cloth girth below the body girth = squeezing (woven only)

# girth levels measured per slot (keys of the body measurement `girth_cm` / `level_cm`); `_L` levels are measured on
# the left leg only (x > 0), for garments with leg pieces (trousers, socks)
LEVELS = {"top": ["bust", "underbust", "waist", "high_hip", "hip"],
          "bottom": ["waist", "high_hip", "hip"],
          "feet": []}
LEG_LEVELS = ["thigh_L", "knee_L", "calf_L"]
# placements left out of the torso / leg girths (they hang beside the body at those heights)
NOT_GIRTH = {"SleeveA", "SleeveB", "Collar"}
# landmarks the hem / top are reported against
MARKS = ["neck", "bust", "underbust", "waist", "high_hip", "hip", "knee_L", "calf_L"]

_lock = threading.Lock()                      # one drape at a time (GPU)
_scenes: "OrderedDict[str, dict]" = OrderedDict()
_tokens = itertools.count(1)


class AgentGarment(BaseModel):
    preset: str
    params: Optional[dict[str, float]] = None
    fit: bool = True
    tight: bool = False
    edits: Optional[dict] = None


class AgentTry(BaseModel):
    job: str
    garments: list[AgentGarment]
    frames: int = 300
    spacing: float = 1.2
    view: bool = False


def _hull_perimeter(xz: np.ndarray) -> float:
    """Perimeter of the convex hull of 2D points (monotone chain): what a tape measure round them reads."""
    pts = np.unique(np.round(xz, 5), axis=0)
    if len(pts) < 3:
        return 0.0
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(seq):
        h: list = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h

    lo, up = half(pts), half(pts[::-1])
    hull = np.array(lo[:-1] + up[:-1])
    return float(np.linalg.norm(hull - np.roll(hull, -1, axis=0), axis=1).sum())


def _rel(h_cm: float, levels: dict) -> str:
    """'hip +3.7' for a height (cm above the floor): the nearest landmark."""
    name = min((k for k in MARKS if k in levels), key=lambda k: abs(levels[k] - h_cm))
    return f"{name} {h_cm - levels[name]:+.1f}"


def _round(d, n=2):
    if isinstance(d, float):
        return round(d, n)
    if isinstance(d, dict):
        return {k: _round(v, n) for k, v in d.items()}
    if isinstance(d, list):
        return [_round(v, n) for v in d]
    return d


def run_try(req: AgentTry, srv) -> dict:
    """The whole pipeline of one try (`srv` = the server module). Runs on the calling thread (Rust objects included)."""
    if not req.garments:
        raise HTTPException(400, "no garments")
    if not 0 <= req.frames <= 3000:
        raise HTTPException(400, "frames must be in 0..3000")
    t0 = time.perf_counter()
    warnings: list[str] = []
    fabric = {p["id"]: p["fabric"] for p in tailor_rs.presets()}
    knit = [fabric.get(g.preset) == "knit" for g in req.garments]
    meas, _ = srv.rest_measure(req.job)
    girth, level = meas["girth_cm"], meas["level_cm"]

    # 1. patterns (fit applied here, so the mesh below uses exactly these params)
    pats, specs = [], []
    for g in req.garments:
        pr = srv.pattern(srv.PatternReq(preset=g.preset, params=g.params, job=req.job, fit=g.fit, tight=g.tight,
                                        edits=g.edits))
        if g.fit and g.params and any(pr["params"].get(k) != v for k, v in g.params.items()):
            # parameters given explicitly win over the fit (the fit sizes the rest)
            fitted = pr.get("fit")
            pr = srv.pattern(srv.PatternReq(preset=g.preset, params={**pr["params"], **g.params}, job=req.job,
                                            edits=g.edits))
            if fitted:
                fitted["changes"] = [c for c in fitted["changes"] if c["name"] not in g.params]
                pr["fit"] = fitted
        pats.append(pr)
        specs.append(srv.GarmentSpec(preset=g.preset, params=pr["params"], fit=False, edits=g.edits))
    t_pat = time.perf_counter()

    # 2. mesh + arrangement, 3. drape
    greq = srv.GarmentsReq(job=req.job, garments=specs, spacing=req.spacing)
    with _lock:
        gs, meta = srv.build_cached(greq)
        t_build = time.perf_counter()
        sim, smeta = srv.make_simulation(greq, {})
        if req.frames:
            sim.step(req.frames)
        st = sim.stats()
        pos = np.asarray(sim.positions(), np.float32).copy()
        strain = np.asarray(sim.strain(), np.float32).copy()
    t_sim = time.perf_counter()
    floor_y = smeta["floor_y"]
    gid = np.asarray(gs.garment_ids())
    pid = np.asarray(gs.piece_ids())
    seams = np.asarray(gs.seam_pairs()).reshape(-1, 2)
    gap = np.linalg.norm(pos[seams[:, 0]] - pos[seams[:, 1]], axis=1) * 100 if len(seams) else np.zeros(0)
    gstats = gs.stats()["garments"]
    ginfo = gs.garment_info()
    # seam pairs come per garment, per seam definition, in order: label every pair with its seam
    seam_label = []
    for gst in gstats:
        for sd in gst.get("seams", []):
            seam_label += [sd["label"]] * sd["pairs"]
    if len(seam_label) != len(seams):
        seam_label = ["?"] * len(seams)

    out_g = []
    for i, (g, pr) in enumerate(zip(req.garments, pats)):
        info, gst = ginfo[i], gstats[i]
        tag = f"{info['id']}"
        m = gid == i
        rep: dict = {"preset": g.preset, "slot": pr["slot"], "params": pr["params"]}
        if pr.get("fit"):
            rep["fit_changes"] = {c["name"]: [c["old"], c["new"]] for c in pr["fit"]["changes"] if c["old"] != c["new"]}
        # pattern
        val = pr["validation"]
        bad_pieces = [p["id"] for p in val["pieces"] if not p["ok"]]
        # the validator's verdict (it also judges relative differences, > 1 %) or more than MAX_SEAM_DIFF_CM
        bad_seams = [{"seam": s["label"], "diff_cm": s["diff_cm"]} for s in val["seams"]
                     if not s.get("ok", True) or not s.get("refs_ok", True)
                     or (not s.get("gather") and abs(s["diff_cm"]) > MAX_SEAM_DIFF_CM)]
        rep["pattern"] = {"ok": val["ok"] and not bad_pieces and not bad_seams, "pieces": len(val["pieces"]),
                          "seams": len(val["seams"])}
        if bad_pieces:
            rep["pattern"]["bad_pieces"] = [p for p in val["pieces"] if not p["ok"]]
            warnings.append(f"{tag}: pattern pieces invalid: {', '.join(bad_pieces)}")
        other = [i for i in val.get("issues", []) if not i.startswith("seam ")]
        if not val["ok"] and not bad_pieces and not bad_seams:
            other = other or val.get("issues", []) or ["validation failed (see try ... json)"]
        if other:
            warnings.append(f"{tag}: pattern: " + "; ".join(other))
        if bad_seams:
            rep["pattern"]["seam_mismatch"] = bad_seams
            warnings.append(f"{tag}: seam lengths differ: " + ", ".join(f"{s['seam']} {s['diff_cm']:+.1f} cm" for s in bad_seams))
        # mesh + arrangement
        mesh, arr = gst["mesh"], gst["arrange"]
        rep["mesh"] = {"particles": mesh["particles"], "min_angle_deg": mesh["min_angle_deg"],
                       "seams_fully_paired": mesh["seams_fully_paired"]}
        rep["arrange"] = {"penetration_frac": arr["penetration_frac"], "seam_gap_max_cm": arr["seam_gap_max_cm"]}
        # a dart (one piece's two edges sewn to each other) shares its apex corner: one sample there is expected unpaired
        defs = pr["outline"]["seams"]
        short = [f"{s['label']} ({s['samples'] - s['pairs']})" for s in gst.get("seams", [])
                 if s["pairs"] < s["samples"] and not (s["def"] < len(defs) and defs[s["def"]]["a"] == defs[s["def"]]["b"]
                                                      and s["samples"] - s["pairs"] <= 1)]
        if short:
            warnings.append(f"{tag}: seam samples unpaired: " + ", ".join(short))
        # drape (helper pieces, e.g. clear straps, are tensioners: their stretch is reported apart, not judged)
        sm = m[seams[:, 0]] if len(seams) else np.zeros(0, bool)
        gmax = float(gap[sm].max()) if sm.any() else 0.0
        hp = helper_pieces(ginfo)[pid]
        mh, m_cloth = m & hp, m & ~hp
        p95 = float(np.percentile(strain[m_cloth], 95)) if m_cloth.any() else 0.0
        ys = (pos[m, 1] - floor_y) * 100
        rep["drape"] = {"strain_p95_pct": p95 * 100, "strain_max_pct": float(strain[m_cloth].max()) * 100 if m_cloth.any() else 0.0,
                        "seam_gap_max_cm": gmax,
                        "top_cm": float(ys.max()), "top": _rel(float(ys.max()), level),
                        "hem_cm": float(ys.min()), "hem": _rel(float(ys.min()), level)}
        if mh.any():
            rep["drape"]["helper_strain_p95_pct"] = float(np.percentile(strain[mh], 95)) * 100
        if gmax > MAX_SEAM_GAP_CM:
            worst: dict[str, float] = {}
            for k in np.nonzero(sm & (gap > MAX_SEAM_GAP_CM))[0]:
                worst[seam_label[k]] = max(worst.get(seam_label[k], 0.0), float(gap[k]))
            top = sorted(worst.items(), key=lambda kv: -kv[1])[:3]
            rep["drape"]["open_seams"] = {k: v for k, v in top}
            warnings.append(f"{tag}: seams open after the drape: " + ", ".join(f"{k} {v:.1f} cm" for k, v in top))
        if p95 > (KNIT_STRAIN_P95 if knit[i] else MAX_STRAIN_P95):
            worst = []
            for p in np.unique(pid[m_cloth]):
                pm = pid == p
                worst.append((float(np.percentile(strain[pm], 95)), gs.piece_names()[p]))
            worst.sort(reverse=True)
            warnings.append(f"{tag}: cloth stretched, p95 {p95 * 100:.0f}% (worst piece {worst[0][1]} {worst[0][0] * 100:.0f}%)")
        # ease at the landmark levels the garment covers (torso / leg pieces only)
        places = {p["id"]: p["place"] for p in pr["outline"]["pieces"]}
        helpers = {p["id"] for p in pr["outline"]["pieces"] if p.get("helper")}
        po = info["piece_offset"]
        girth_pieces = [po + k for k, pname in enumerate(info["pieces"])
                        if places.get(pname) not in NOT_GIRTH and pname not in helpers]
        gm = m & np.isin(pid, girth_pieces)
        legs = any(str(pl).startswith(("Pants", "Sock")) for pl in places.values())
        cx = float(meas["points"]["crotch"][0]) if "crotch" in meas.get("points", {}) else 0.0
        ease = {}
        for lv in LEVELS.get(pr["slot"], []) + (LEG_LEVELS if legs else []):
            if lv not in level or lv not in girth:
                continue
            y = floor_y + level[lv] / 100
            if not (ys.min() < level[lv] - 1.5 and ys.max() > level[lv] + 1.5):
                continue                                   # the garment does not cover this level
            band = gm & (np.abs(pos[:, 1] - y) < 0.012)
            if lv.endswith("_L"):
                band &= pos[:, 0] > cx
            if band.sum() < 12:
                continue
            c = _hull_perimeter(pos[band][:, [0, 2]]) * 100
            ease[lv] = {"body": girth[lv], "cloth": c, "ease": c - girth[lv]}
            if c - girth[lv] < MIN_EASE_CM and not knit[i]:
                warnings.append(f"{tag}: tight at {lv} (ease {c - girth[lv]:+.1f} cm)")
        rep["ease_cm"] = ease
        out_g.append(rep)

    drape = {k: st[k] for k in ("frame", "phase", "avg_strain", "p95_strain", "max_seam_gap_cm", "penetration",
                                "penetration_frac", "speed_max", "backend") if k in st}
    if req.frames and st.get("penetration_frac", 0) > (KNIT_PEN_FRAC if any(knit) else MAX_PEN_FRAC):
        warnings.append(f"cloth inside the body after the drape: {st['penetration_frac'] * 100:.2f}% of the particles")
    if req.frames and st.get("phase") == "settling":
        warnings.append(f"drape not settled after {req.frames} frames (phase {st.get('phase')}): more frames?")
    res = {"job": req.job, "figure": meta["figure"], "ok": not warnings, "warnings": warnings, "garments": out_g,
           "drape": drape, "body": {"stature": meas["length_cm"].get("stature"), "girth": girth, "level": level},
           "ms": {"pattern": (t_pat - t0) * 1000, "build": (t_build - t_pat) * 1000, "drape": (t_sim - t_build) * 1000}}
    if req.view:
        tok = f"{next(_tokens)}"
        b = srv.soma_io.load_body(req.job, "mid")
        _scenes[tok] = {
            "job": req.job, "floor_y": floor_y, "levels": {k: floor_y + v / 100 for k, v in level.items()},
            "body": {"pos": np.asarray(b["verts"], np.float32).ravel().round(4).tolist(),
                     "tris": np.asarray(b["tris"]).ravel().tolist()},
            "cloth": {"pos": pos.ravel().round(4).tolist(), "tris": np.asarray(gs.tris()).ravel().tolist(),
                      "gid": gid.tolist(), "strain": strain.round(3).tolist(),
                      "helper": helper_pieces(ginfo)[pid].astype(int).tolist(),
                      "colors": [gi["color"] for gi in ginfo]},
            "patterns": [{"preset": pr["preset"], "label": pr["label"], "outline": pr["outline"]} for pr in pats],
            "warnings": warnings,
        }
        while len(_scenes) > 4:
            _scenes.popitem(last=False)
        res["view"] = tok
    return _round(res)


def install(app, srv) -> None:
    @app.post("/api/agent/try")
    def agent_try(req: AgentTry):
        try:
            return run_try(req, srv)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/agent/scene/{tok}")
    def agent_scene(tok: str):
        s = _scenes.get(tok)
        if s is None:
            raise HTTPException(404, "no such view (only the last 4 are kept)")
        return s

    @app.get("/api/agent/bodies")
    def agent_bodies():
        out = []
        for j in srv.soma_io.list_jobs():
            try:
                meas, _ = srv.rest_measure(j["id"])
            except Exception as e:                       # noqa: BLE001  (a broken job must not hide the others)
                out.append({"id": j["id"], "error": str(e)})
                continue
            g = meas["girth_cm"]
            out.append({"id": j["id"], "scan": j.get("scan_name", ""), "stature": round(meas["length_cm"]["stature"], 1),
                        **{k: round(g[k], 1) for k in ("bust", "waist", "hip") if k in g}})
        return {"bodies": out, "presets": tailor_rs.presets()}
