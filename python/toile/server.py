"""FastAPI server: static web UI + body / animation / measurement / SDF API.

Routes
    GET /api/info                                   versions + jobs
    GET /api/body/{job}                             rest body (binary, see below)
    GET /api/parts/{job}                            body part per vertex (binary)
    GET /api/clips                                  BVH clips of somax-char
    GET /api/anim/{job}/{clip}/meta?in_place=0|1    frame count, fps, per-frame LBS time
    GET /api/anim/{job}/{clip}/{frame}?in_place=    posed positions + normals (Rust LBS), binary
    GET /api/measure/{job}?clip=&frame=&in_place=   girths / levels / lengths / landmark points / loops (JSON)
    GET /api/sdf/{job}?y=&clip=&frame=&in_place=&cell=  horizontal SDF slice (binary), baked on demand + cached
    GET /api/m1check/{job}                          the numeric M1 checks (JSON)
    GET /api/presets                                garment presets (id, label, slot, body filter)
    GET /api/schema/{preset}                        parameter schema (name, label, min, max, step, default, unit)
    POST /api/pattern                               {preset, params?, job?, fit?, tight?, frame?, edits?} -> outline + validation
    GET /api/m2check?job=                           per preset: valid, seam mismatch, fixture deviation, fit for the job
    POST /api/garments                              {job, garments:[{preset, params?, fit?, edits?}], spacing, style, layering?, figure?}
                                                    -> meshed + arranged garments (binary, see `garments`)
    GET /api/m3check?job=                           M3 numbers: counts vs the Unity fixtures, mesh quality, arranged shirt + skirt
    WS  /ws/wave                                    M0 stream test
    POST /api/somax                                 {path}: where the bodies come from (somax-char or its jobs folder)
    GET/POST /api/blender                          Blender used for the export (found / saved path), default folder
    POST /api/export/reveal, /api/export/open       show an exported .blend in the file browser / open it in Blender
    (the export itself is the `export` command of /ws/sim: toile.export + blender_export.py)
    GET /api/fabrics, /api/fabric/{id}/{color|normal}.png   Material tab fabric tiles (toile.fabric)
    GET /api/decals, /api/decal/{name}              Material tab decal images (data/decals, toile.decals)
    POST /api/bake                                  {uv, tris, pid, materials, piece_materials, decals, size} -> atlas bake by
                                                    Blender (toile.bake + blender_bake.py): {id, size, transforms}
    GET /api/bake/{id}/{color|normal|rough}.png     the baked atlas

Binary body layout (all little-endian), GET /api/body/{job_id}:
    uint32  header_len
    bytes   header_len bytes of UTF-8 JSON  {"vcount": V, "tcount": T}
    float32 positions[V*3]
    float32 normals[V*3]
    uint32  indices[T*3]
(No padding; the JS side copies the slices, so alignment is irrelevant.)

GET /api/anim/...: float32 positions[V*3] then float32 normals[V*3] (no header); X-Lbs-Ms response header.
GET /api/parts/..: uint32 header_len, JSON {"vcount","names","counts"}, uint8 part[V].
GET /api/sdf/..:   uint32 header_len, JSON {"nx","ny","nz","origin":[x,y,z],"cell","y","bake_ms","cached","vmin",
                   "vmax"}, float32 slice[nx*nz] with index ix*nz + iz (x = origin.x + ix*cell, z = origin.z + iz*cell).
"""
from __future__ import annotations

import asyncio
import collections
import itertools
import json
import os
import platform
import struct
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict

from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import tailor_rs

from . import debug as debug_mod
from . import guard
from . import projects
from . import soma_io
from . import specs

WEB_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "web"))

app = FastAPI(title="Toile")


@app.middleware("http")
async def _sync_specs(request: Request, call_next):
    """Data garments (data/garments/*.json) are live: (re)registered before any API request; a change drops the
    cached builds (same request, other garment)."""
    if request.url.path.startswith("/api/") and specs.sync():
        with _build_lock:
            _build_cache.clear()
    return await call_next(request)


app.add_middleware(guard.LocalOnly)     # added last = runs first

# ------------------------------------------------------------------------------------------------ caches
_lock = threading.RLock()
_entries: dict[str, dict] = {}          # job -> {"pkg": dict, "body": tailor_rs.Body}
_clips: dict[tuple, dict] = {}          # (job, clip, in_place) -> {"mats", "fps", "lbs_ms", "normals_ms", "load_ms"}
_sdfs: OrderedDict[tuple, object] = OrderedDict()  # LRU of baked grids
_SDF_CACHE_MAX = 8
_sdf_lock = threading.Lock()            # one bake at a time (each bake already uses all cores)
_workers: list = []                     # live SimWorkers (one per /ws/sim connection), for the debug API
_worker_ids = itertools.count(1)


def get_entry(job: str) -> dict:
    with _lock:
        ent = _entries.get(job)
        if ent is None:
            try:
                pkg = soma_io.load_package(job)
            except (FileNotFoundError, ValueError, KeyError) as e:
                raise HTTPException(404, f"job {job}: {e}")
            ent = _entries[job] = {"pkg": pkg, "body": soma_io.make_body(pkg)}
        return ent


def get_clip(job: str, clip: str, in_place: bool) -> dict:
    key = (job, clip, bool(in_place))
    with _lock:
        c = _clips.get(key)
        if c is None:
            ent = get_entry(job)
            t0 = time.perf_counter()
            try:
                mats, fps = soma_io.load_clip(job, clip, in_place, pkg=ent["pkg"])
            except ValueError as e:
                raise HTTPException(404, str(e))
            load_ms = (time.perf_counter() - t0) * 1000
            body = ent["body"]
            n = min(len(mats), 30)
            body.pose(mats[0])  # warm up the thread pool
            t0 = time.perf_counter()
            for f in range(n):
                pos = body.pose(mats[f])
            lbs_ms = (time.perf_counter() - t0) * 1000 / n
            t0 = time.perf_counter()
            for f in range(n):
                body.normals(pos)
            nrm_ms = (time.perf_counter() - t0) * 1000 / n
            c = _clips[key] = {"mats": mats, "fps": fps, "lbs_ms": lbs_ms, "normals_ms": nrm_ms, "load_ms": load_ms}
        return c


def get_pose(job: str, clip: str, frame: int, in_place: bool):
    """(posed positions (V,3) f32, skinning matrices (J,4,4) or None for the rest pose, frame used)."""
    ent = get_entry(job)
    if not clip:
        return ent["pkg"]["verts"], None
    mats = get_clip(job, clip, in_place)["mats"]
    if not 0 <= frame < len(mats):
        raise HTTPException(404, f"frame {frame} out of range 0..{len(mats) - 1}")
    return ent["body"].pose(mats[frame]), mats[frame]


def get_sdf(job: str, clip: str, frame: int, in_place: bool, cell: float):
    """(SdfGrid, cached) for a pose; LRU-cached per (job, clip, frame, in_place, cell)."""
    key = (job, clip, frame if clip else 0, bool(in_place) if clip else False, round(cell, 4))
    with _sdf_lock:
        g = _sdfs.get(key)
        if g is not None:
            _sdfs.move_to_end(key)
            return g, True
        pos, _ = get_pose(job, clip, frame, in_place)
        g = get_entry(job)["body"].bake_sdf(pos, cell, 0.05)
        _sdfs[key] = g
        while len(_sdfs) > _SDF_CACHE_MAX:
            _sdfs.popitem(last=False)
        return g, False


def _flag(v) -> bool:
    return str(v).lower() in ("1", "true", "yes", "on")


# ------------------------------------------------------------------------------------------------ M0 routes
@app.get("/api/info")
def info():
    return {
        "tailor_rs": tailor_rs.version(),
        "python": platform.python_version(),
        "jobs": soma_io.list_jobs(),
        "somax": soma_io.somax_info(),
        "debug": debug_mod.ENABLED,
    }


# ------------------------------------------------------------------------------------------------ somax-char folder
class SomaxPath(BaseModel):
    path: str


@app.post("/api/somax")
def somax_set(req: SomaxPath):
    """Where the bodies come from (somax-char checkout or its jobs folder; "" = default). Drops every cached body."""
    try:
        info_ = soma_io.set_somax(req.path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    with _sdf_lock, _lock, _build_lock:            # get_sdf takes _sdf_lock, then _lock
        _entries.clear()
        _clips.clear()
        _sdfs.clear()
        _build_cache.clear()
    return {**info_, "jobs": soma_io.list_jobs()}


# ------------------------------------------------------------------------------------------------ projects
@app.get("/api/projects")
def projects_list():
    return {"root": projects.projects_root(), "projects": projects.list_projects()}


@app.get("/api/projects/{name}")
def project_get(name: str):
    try:
        return {**projects.load(name), "dir": projects.project_dir(name)}
    except ValueError as e:
        raise HTTPException(400, str(e))
    except (OSError, json.JSONDecodeError) as e:
        raise HTTPException(404, f"project {name}: {e}")


@app.post("/api/projects/{name}")
def project_save(name: str, data: dict):
    try:
        return projects.save(name, data)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/body/{job_id}")
def body(job_id: str, lod: str = "mid"):
    if lod not in ("mid", "low", "xlo"):
        raise HTTPException(400, "bad lod")
    try:
        b = soma_io.load_body(job_id, lod)
    except (FileNotFoundError, ValueError, KeyError) as e:
        raise HTTPException(404, str(e))
    v, n, t = b["verts"], b["normals"], b["tris"]
    header = json.dumps({"vcount": int(v.shape[0]), "tcount": int(t.shape[0])}).encode("utf-8")
    payload = b"".join([
        struct.pack("<I", len(header)),
        header,
        np.ascontiguousarray(v, dtype="<f4").tobytes(),
        np.ascontiguousarray(n, dtype="<f4").tobytes(),
        np.ascontiguousarray(t, dtype="<u4").tobytes(),
    ])
    return Response(payload, media_type="application/octet-stream")


@app.websocket("/ws/wave")
async def ws_wave(ws: WebSocket):
    await ws.accept()
    cloth = tailor_rs.WaveCloth(0.8, 0.8, 40, 40)
    await ws.send_text(json.dumps({
        "vertex_count": cloth.vertex_count,
        "indices": cloth.indices().tolist(),
    }))
    t0 = time.perf_counter()
    period = 1.0 / 30.0
    try:
        while True:
            t = time.perf_counter() - t0
            pos = cloth.step(t)
            await ws.send_bytes(np.ascontiguousarray(pos, dtype="<f4").tobytes())
            await asyncio.sleep(max(0.0, period - ((time.perf_counter() - t0) - t)))
    except (WebSocketDisconnect, RuntimeError):
        pass


# ------------------------------------------------------------------------------------------------ M1 routes
@app.get("/api/parts/{job}")
def parts(job: str):
    ent = get_entry(job)
    p = ent["body"].parts()
    names = ent["body"].part_names()
    counts = np.bincount(p, minlength=len(names)).tolist()
    header = json.dumps({"vcount": int(len(p)), "names": names, "counts": counts}).encode("utf-8")
    return Response(struct.pack("<I", len(header)) + header + np.ascontiguousarray(p, dtype=np.uint8).tobytes(),
                    media_type="application/octet-stream")


@app.get("/api/clips")
def clips():
    return {"clips": soma_io.list_clips()}


@app.get("/api/anim/{job}/{clip}/meta")
def anim_meta(job: str, clip: str, in_place: str = "0"):
    c = get_clip(job, clip, _flag(in_place))
    return {
        "job": job,
        "clip": clip,
        "in_place": _flag(in_place),
        "frames": int(len(c["mats"])),
        "fps": c["fps"],
        "vcount": get_entry(job)["body"].vertex_count,
        "lbs_ms": c["lbs_ms"],
        "normals_ms": c["normals_ms"],
        "load_ms": c["load_ms"],
    }


@app.get("/api/anim/{job}/{clip}/root")
def anim_root(job: str, clip: str):
    """Root motion removed by in_place, per frame (F,3) metres: an in-place frame + this = the travelling frame."""
    full = get_clip(job, clip, False)["mats"]
    inp = get_clip(job, clip, True)["mats"]
    return {"offsets": np.round(full[:, 0, :3, 3] - inp[:, 0, :3, 3], 5).tolist()}


@app.get("/api/anim/{job}/{clip}/{frame}")
def anim_frame(job: str, clip: str, frame: int, in_place: str = "0", lead: float = -1.0):
    """lead in [0, 1): the transition from the rest pose into `frame` (what the cloth recorder simulates first)."""
    ent = get_entry(job)
    mats = get_clip(job, clip, _flag(in_place))["mats"]
    if not 0 <= frame < len(mats):
        raise HTTPException(404, f"frame {frame} out of range 0..{len(mats) - 1}")
    body = ent["body"]
    t0 = time.perf_counter()
    pos = body.pose(lead_mats(ent["pkg"], mats[frame], lead) if 0 <= lead < 1 else mats[frame])
    nrm = body.normals(pos)
    ms = (time.perf_counter() - t0) * 1000
    payload = np.ascontiguousarray(pos, dtype="<f4").tobytes() + np.ascontiguousarray(nrm, dtype="<f4").tobytes()
    return Response(payload, media_type="application/octet-stream", headers={"X-Lbs-Ms": f"{ms:.3f}"})


@app.get("/api/measure/{job}")
def measure(job: str, clip: str = "", frame: int = 0, in_place: str = "0"):
    ent = get_entry(job)
    pos, mats = get_pose(job, clip, frame, _flag(in_place))
    t0 = time.perf_counter()
    try:
        m = ent["body"].measure(pos, mats)
    except ValueError as e:
        raise HTTPException(400, str(e))
    m["ms"] = (time.perf_counter() - t0) * 1000
    m["clip"], m["frame"] = clip, frame
    return m


@app.get("/api/sdf/{job}")
def sdf_slice(job: str, y: float = 1.0, clip: str = "", frame: int = 0, in_place: str = "0", cell: float = 0.01):
    if not 0.004 <= cell <= 0.05:
        raise HTTPException(400, "cell must be in 0.004..0.05")
    g, cached = get_sdf(job, clip, frame, _flag(in_place), cell)
    s = np.ascontiguousarray(g.slice_y(y), dtype="<f4")  # (nx, nz)
    nx, ny, nz = g.dims
    o = g.origin
    header = json.dumps({
        "nx": nx, "ny": ny, "nz": nz, "origin": [o[0], o[1], o[2]], "cell": g.cell, "y": y,
        "bake_ms": g.bake_ms, "cached": cached, "vmin": float(s.min()), "vmax": float(s.max()),
    }).encode("utf-8")
    return Response(struct.pack("<I", len(header)) + header + s.tobytes(), media_type="application/octet-stream")


# ---- numeric M1 checks
def _numpy_lbs(rest: np.ndarray, W: np.ndarray, mats: np.ndarray, top8: bool) -> np.ndarray:
    """Reference LBS in float64. top8: the same sparse weights as Rust (8 largest, renormalised)."""
    p = np.concatenate([rest.astype(np.float64), np.ones((len(rest), 1))], 1)
    M = mats.astype(np.float64)
    if top8:
        idx = np.argsort(-W, axis=1, kind="stable")[:, :8]
        w = np.take_along_axis(W, idx, 1).astype(np.float64)
        w /= w.sum(1, keepdims=True)
        t = np.einsum("vkij,vj->vki", M[idx], p)[..., :3]
        return np.einsum("vk,vki->vi", w, t)
    t = np.einsum("jik,vk->vji", M, p)[..., :3]
    return np.einsum("vj,vji->vi", W.astype(np.float64), t)


@app.get("/api/m1check/{job}")
def m1check(job: str):
    ent = get_entry(job)
    pkg, body = ent["pkg"], ent["body"]
    rest, W, bw = pkg["verts"], pkg["weights"], pkg["bind_world"]
    J = len(pkg["joint_names"])
    out: dict = {"job": job, "vcount": int(len(rest)), "joints": J}

    # 1. rest pose: identity skinning matrices, and bind @ inv(bind)
    ident = np.tile(np.eye(4, dtype=np.float32), (J, 1, 1))
    err_id = float(np.abs(body.pose(ident) - rest).max())
    S = (bw.astype(np.float64) @ np.linalg.inv(bw.astype(np.float64))).astype(np.float32)
    err_bind = float(np.abs(body.pose(S) - rest).max())
    out["lbs_rest_err"] = max(err_id, err_bind)
    out["lbs_rest_ok"] = out["lbs_rest_err"] < 1e-4

    # 2. numpy reference on one walk frame
    clips_avail = soma_io.list_clips()
    clip = "walk" if "walk" in clips_avail else (clips_avail[0] if clips_avail else "")
    if clip:
        c = get_clip(job, clip, True)
        mats = c["mats"]
        f = len(mats) // 2
        pos = body.pose(mats[f])
        ref8 = _numpy_lbs(rest, W, mats[f], True)
        out["lbs_ref_clip"], out["lbs_ref_frame"], out["frames"], out["fps"] = clip, f, int(len(mats)), c["fps"]
        out["lbs_ref_err"] = float(np.abs(pos - ref8).max())
        out["lbs_ref_ok"] = out["lbs_ref_err"] < 1e-4
        # informational: what the top-8 truncation costs against the dense weights
        out["lbs_dense_err"] = float(np.abs(pos - _numpy_lbs(rest, W, mats[f], False)).max())
        out["lbs_ms"], out["normals_ms"] = c["lbs_ms"], c["normals_ms"]
    else:
        out["lbs_ref_ok"] = None

    # 3. body parts
    p = body.parts()
    names = body.part_names()
    counts = np.bincount(p, minlength=len(names))
    out["parts"] = {n: int(k) for n, k in zip(names, counts)}
    out["parts_ok"] = bool(len(p) == len(rest) and int(p.max()) < len(names) and (counts > 0).all())

    # 4. SDF at rest, 1 cm
    t0 = time.perf_counter()
    g = body.bake_sdf(rest, 0.01, 0.05)
    wall = (time.perf_counter() - t0) * 1000
    out["sdf_bake_ms"], out["sdf_wall_ms"], out["sdf_dims"], out["sdf_cell"] = g.bake_ms, wall, list(g.dims), g.cell
    ymax, ymin = float(rest[:, 1].max()), float(rest[:, 1].min())
    h = ymax - ymin
    core = (p == 0) & (rest[:, 1] > ymin + 0.5 * h) & (rest[:, 1] < ymin + 0.8 * h)
    c0 = rest[core].mean(0)
    front = c0 + np.array([0, 0, 0.5], np.float32)
    s_in, s_front = g.sample(c0[None])[0], g.sample(front[None])[0]
    surf = np.abs(g.sample(rest))
    out["sdf_centroid"] = [float(x) for x in c0]
    out["sdf_inside"], out["sdf_front"] = float(s_in), float(s_front)
    out["sdf_surface_err_p95"], out["sdf_surface_err_max"] = float(np.percentile(surf, 95)), float(surf.max())
    out["sdf_sign_ok"] = bool(s_in < 0 < s_front)
    out["sdf_bake_ok"] = bool(g.bake_ms < 1000)

    # 5. girths at rest
    m = body.measure(rest)
    out["girth_cm"] = {k: round(v, 2) for k, v in m["girth_cm"].items()}
    out["level_cm"] = {k: round(v, 2) for k, v in m["level_cm"].items()}
    out["length_cm"] = {k: round(v, 2) for k, v in m["length_cm"].items()}
    out["girths_ok"] = all(m["girth_cm"].get(k, 0) > 30 for k in ("waist", "bust", "hip"))
    return out


# ------------------------------------------------------------------------------------------------ M2: patterns
FIXTURE_DIR = os.environ.get(
    "TAILOR_FIXTURES",
    os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "patterns")))


def rest_measure(job: str) -> tuple[dict, str]:
    """Rest-pose measurements of a job (cached): (dict, json text without the girth loops)."""
    ent = get_entry(job)
    with _lock:
        m = ent.get("measure")
        if m is None:
            d = ent["body"].measure(ent["pkg"]["verts"])
            d.pop("loops", None)
            m = ent["measure"] = (d, json.dumps(d))
        return m


class PatternReq(BaseModel):
    preset: str
    params: Optional[dict[str, float]] = None
    job: Optional[str] = None       # frame (and fit) from this body's rest-pose measurements
    fit: bool = False               # PatternFit: size the parameters to the body (needs job)
    tight: bool = False             # fit the T-shirt tight (knit) instead of casual
    frame: Optional[dict[str, float]] = None  # explicit frame (cm) instead of the job's
    edits: Optional[dict] = None    # manual shape edits of the 2D view: {piece id: {moves, del, ins}}


def _edits_json(edits: Optional[dict]) -> Optional[str]:
    return json.dumps(edits) if edits else None


def _frame_for(job: Optional[str], frame: Optional[dict], figure: str = "female"):
    """(frame dict or None, measurements json or None). The frame is the measured BodyShape's (as the arranger sees the body)."""
    mjson = None
    if job:
        d, mjson = rest_measure(job)
        if frame is None:
            frame = frame_for_job(job, figure)
    return frame, mjson


@app.get("/api/presets")
def presets():
    return {"presets": tailor_rs.presets(), "spec_errors": dict(specs.errors)}


@app.get("/api/schema/{preset}")
def schema(preset: str):
    try:
        return {"preset": preset, "params": tailor_rs.param_schema(preset), "defaults": tailor_rs.default_params(preset)}
    except ValueError as e:
        err = specs.error_for(preset)
        raise HTTPException(404, str(e) + (f" ({preset}.json does not load: {err})" if err else ""))


@app.post("/api/pattern")
def pattern(req: PatternReq):
    try:
        male = any(p["id"] == req.preset and p["body"] == "male" for p in tailor_rs.presets())
        frame, mjson = _frame_for(req.job, req.frame, "male" if male else "female")
        params, fit = req.params, None
        if req.fit:
            if mjson is None:
                raise HTTPException(400, "fit needs a job (body measurements)")
            fit = tailor_rs.fit_params(req.preset, mjson, params, req.tight, frame)
            params = fit["params"]
        res = json.loads(tailor_rs.make_pattern(req.preset, params, frame, _edits_json(req.edits)))
    except ValueError as e:
        err = specs.error_for(req.preset)
        raise HTTPException(400, str(e) + (f" ({req.preset}.json does not load: {err})" if err else ""))
    res["fit"] = fit
    res["job"] = req.job
    return res


@app.get("/api/m2check")
def m2check(job: str = ""):
    out: dict = {"job": job or None, "presets": []}
    frame, mjson, meas = None, None, None
    if job:
        meas, mjson = rest_measure(job)
        frame = frame_for_job(job)
        out["frame"] = frame
        out["fit_used"] = {k: round(meas["girth_cm"].get(k, 0.0), 1) for k in ("bust", "waist", "hip", "neck_base", "bicep_L", "bicep_R")}
        out["fit_used"]["waist_to_hip"] = round(meas["length_cm"].get("waist_to_hip", 0.0), 1)
        out["fit_used"]["waist_to_crotch"] = round(meas["length_cm"].get("waist_to_crotch", 0.0), 1)
    worst_strict, worst_gather, worst_fix = 0.0, 0.0, 0.0
    n_fix = n_fix_ok = 0
    for p in tailor_rs.presets():
        pid = p["id"]
        r = json.loads(tailor_rs.make_pattern(pid))
        v = r["validation"]
        ent = {
            "id": pid, "label": p["label"], "valid": v["ok"], "pieces": len(r["outline"]["pieces"]),
            "seams": len(r["outline"]["seams"]), "max_seam_diff_pct": v["max_seam_diff_pct"],
            "max_gather_diff_pct": v["max_gather_diff_pct"], "issues": v["issues"],
        }
        worst_strict = max(worst_strict, v["max_seam_diff_pct"])
        worst_gather = max(worst_gather, v["max_gather_diff_pct"])
        fx = os.path.join(FIXTURE_DIR, pid + ".json")
        if os.path.isfile(fx):
            with open(fx, "r", encoding="utf-8") as f:
                rep = tailor_rs.pattern_fixture_compare(f.read())
            ent["fixture"] = {"status": "ok" if rep["ok"] else "fail", "max_dev_cm": rep["max_dev"],
                              "errors": [e for vr in rep["variants"] for e in vr["errors"]]}
            n_fix += 1
            n_fix_ok += 1 if rep["ok"] else 0
            worst_fix = max(worst_fix, rep["max_dev"])
        else:
            ent["fixture"] = {"status": "none"}
        if mjson is not None:
            fit = tailor_rs.fit_params(pid, mjson, None, False, frame)
            fr =json.loads(tailor_rs.make_pattern(pid, fit["params"], frame))
            ent["fitted"] = {"valid": fr["validation"]["ok"], "report": fit["report"],
                             "max_seam_diff_pct": fr["validation"]["max_seam_diff_pct"], "issues": fr["validation"]["issues"]}
        out["presets"].append(ent)
    out["all_valid"] = all(e["valid"] for e in out["presets"])
    out["max_seam_diff_pct"] = worst_strict
    out["max_gather_diff_pct"] = worst_gather
    out["fixtures_found"], out["fixtures_ok"], out["max_fixture_dev_cm"] = n_fix, n_fix_ok, worst_fix
    out["fitted_valid"] = all(e["fitted"]["valid"] for e in out["presets"]) if mjson is not None else None
    out["frame_sane"] = None if frame is None else bool(
        frame["underarm_y"] > 5 and frame["shoulder_y"] > frame["underarm_y"] + 4 and frame["neck_y"] > frame["shoulder_y"] and frame["shoulder_x"] > 8)
    return out


# ------------------------------------------------------------------------------------------------ M3: garments
GARMENT_FIXTURE_DIR = os.environ.get(
    "TAILOR_GARMENT_FIXTURES",
    os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "garments")))
_garment_fixtures: dict[str, dict] = {}


def _arm_joints(pkg: dict):
    """[[x,y,z] shoulder, [x,y,z] elbow] of the left arm (+x) in the bind pose, or None when the rig has other names."""
    names = pkg["joint_names"]
    if os.environ.get("TAILOR_NO_RIG"):      # experiments: the SDF estimate of the arm only (Unity's BodyFitter)
        return None
    try:
        sh, el = names.index("LeftArm"), names.index("LeftForeArm")
    except ValueError:
        return None
    bw = pkg["bind_world"]
    out = [[float(v) for v in bw[sh][:3, 3]], [float(v) for v in bw[el][:3, 3]]]
    if "LeftHand" in names:
        out.append([float(v) for v in bw[names.index("LeftHand")][:3, 3]])
    return out


def frame_for_job(job: str, figure: str = "female") -> dict:
    """The pattern generators' body frame of a job: derived from the measured BodyShape (Unity's BodyFrame(MannequinBody))."""
    return get_shape(job, figure)[0].frame()


def get_shape(job: str, figure: str):
    """(BodyShape, info) of a job's rest pose for a figure ("female" | "male"); cached with its 8 mm SDF."""
    ent = get_entry(job)
    with _lock:
        sdf8 = ent.get("sdf8")
        if sdf8 is None:
            t0 = time.perf_counter()
            sdf8 = ent["sdf8"] = ent["body"].bake_sdf(ent["pkg"]["verts"], 0.008, 0.06)
            ent["sdf8_wall_ms"] = (time.perf_counter() - t0) * 1000
        shapes = ent.setdefault("shapes", {})
        s = shapes.get(figure)
        if s is None:
            t0 = time.perf_counter()
            try:
                shape = ent["body"].measure_shape(sdf8, figure, _arm_joints(ent["pkg"]))
            except ValueError as e:
                raise HTTPException(400, f"body shape: {e}")
            s = shapes[figure] = (shape, {"measure_ms": (time.perf_counter() - t0) * 1000, "sdf8_bake_ms": sdf8.bake_ms,
                                          "report": shape.report})
        return s


class GarmentSpec(BaseModel):
    preset: str
    params: Optional[dict[str, float]] = None
    fit: bool = False
    tight: bool = False
    edits: Optional[dict] = None    # manual shape edits (see PatternReq)


class GarmentsReq(BaseModel):
    job: str
    garments: list[GarmentSpec]
    spacing: float = 1.2            # cm
    style: str = "grid"             # grid | irregular
    layering: bool = True           # a top is arranged outside the bottom garment
    figure: Optional[str] = None    # female | male (default: male if a male-only preset is used)


def _pad4(b: bytes) -> bytes:
    return b + b" " * (-len(b) % 4)


def build_arranged(req: GarmentsReq) -> tuple[object, dict]:
    """Pattern -> mesh -> arrangement for a job. Returns (GarmentSet, meta)."""
    if not 0.4 <= req.spacing <= 4.0:
        raise HTTPException(400, "spacing must be in 0.4..4 cm")
    if req.style not in ("grid", "irregular"):
        raise HTTPException(400, "style must be grid or irregular")
    if not req.garments:
        raise HTTPException(400, "no garments")
    t_all = time.perf_counter()
    ent = get_entry(req.job)
    meas, mjson = rest_measure(req.job)
    presets = {p["id"]: p for p in tailor_rs.presets()}
    for g in req.garments:
        if g.preset not in presets:
            raise HTTPException(404, f"unknown preset '{g.preset}'")
    figure = req.figure or ("male" if any(presets[g.preset]["body"] == "male" for g in req.garments) else "female")
    if figure not in ("female", "male"):
        raise HTTPException(400, "figure must be female or male")
    t0 = time.perf_counter()
    shape, shape_info = get_shape(req.job, figure)
    shape_ms = (time.perf_counter() - t0) * 1000
    frame = shape.frame()          # the generators draft on the measured figure, as Unity (BodyFrame(MannequinBody))
    if os.environ.get("TAILOR_OLD_FRAME"):   # experiments: the landmark estimate of M2
        frame = tailor_rs.frame_from_measure(mjson)
    fit_frame = None if os.environ.get("TAILOR_NO_CAPFIT") else frame
    t0 = time.perf_counter()
    jsons, fits = [], []
    for g in req.garments:
        if g.preset not in presets:
            raise HTTPException(404, f"unknown preset '{g.preset}'")
        params, fit = g.params, None
        try:
            if g.fit:
                fit = tailor_rs.fit_params(g.preset, mjson, params, g.tight, fit_frame)
                params = fit["params"]
            jsons.append(tailor_rs.make_garment_json(g.preset, params, frame, _edits_json(g.edits)))
        except ValueError as e:
            raise HTTPException(400, str(e))
        fits.append(fit["report"] if fit else None)
    pattern_ms = (time.perf_counter() - t0) * 1000
    sdf = ent["sdf8"]                  # the 8 mm rest-pose field (baked by get_shape): arrangement push-out + start statistics
    try:
        gs = tailor_rs.build_garments(jsons, req.spacing, req.style, None, shape, sdf, req.layering)
    except ValueError as e:
        raise HTTPException(400, str(e))
    meta = {"figure": figure, "shape": shape.params(), "shape_info": shape_info, "fits": fits, "frame": frame,
            "timing": {"pattern_ms": pattern_ms, "shape_ms": shape_ms, "build_ms": gs.build_ms, "arrange_ms": gs.arrange_ms,
                       "total_ms": (time.perf_counter() - t_all) * 1000}}
    return gs, meta


_build_cache: OrderedDict = OrderedDict()   # request key -> (GarmentSet, meta); the simulation reuses the last builds
_build_lock = threading.Lock()


def _req_key(req: GarmentsReq) -> str:
    d = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    return json.dumps(d, sort_keys=True)


def build_cached(req: GarmentsReq) -> tuple[object, dict]:
    key = _req_key(req)
    with _build_lock:
        hit = _build_cache.get(key)
        if hit is not None:
            _build_cache.move_to_end(key)
            return hit
    res = build_arranged(req)
    with _build_lock:
        _build_cache[key] = res
        while len(_build_cache) > 4:
            _build_cache.popitem(last=False)
    return res


@app.post("/api/garments")
def garments(req: GarmentsReq):
    """Meshed + arranged garments. Binary: uint32 header_len, JSON header (padded to 4 bytes), then
    float32 positions[V*3], uint32 tris[T*3], uint32 piece_id[V] (global), float32 uv[V*2] (cm), uint32 seam_pairs[S*2],
    uint8 garment_id[V]. Header: {vcount, tcount, scount, spacing, style, garments: [...], piece_names, stats, ...}."""
    gs, meta = build_cached(req)
    pos = np.ascontiguousarray(gs.positions(), dtype="<f4")
    tris = np.ascontiguousarray(gs.tris(), dtype="<u4")
    pid = np.ascontiguousarray(gs.piece_ids(), dtype="<u4")
    uv = np.ascontiguousarray(gs.uv(), dtype="<f4")
    seams = np.ascontiguousarray(gs.seam_pairs(), dtype="<u4")
    gid = np.ascontiguousarray(gs.garment_ids(), dtype=np.uint8)
    header = {"vcount": int(len(pos)), "tcount": int(len(tris)), "scount": int(len(seams)), "spacing": req.spacing,
              "style": req.style, "garments": gs.garment_info(), "piece_names": gs.piece_names(), "stats": gs.stats(), **meta}
    hb = _pad4(json.dumps(header).encode("utf-8"))
    payload = b"".join([struct.pack("<I", len(hb)), hb, pos.tobytes(), tris.tobytes(), pid.tobytes(), uv.tobytes(),
                        seams.tobytes(), gid.tobytes()])
    return Response(payload, media_type="application/octet-stream")


def _fixture_garment(pid: str):
    fx = _garment_fixtures.get(pid)
    if fx is None:
        path = os.path.join(GARMENT_FIXTURE_DIR, pid + ".json")
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            fx = json.load(f)
        fx.pop("uv", None)
        _garment_fixtures[pid] = fx
    return fx


@app.get("/api/m3check")
def m3check(job: str = ""):
    """Numeric M3 checks: counts of every preset at 1.2 cm (Grid, default dress-form pattern) against the Unity
    fixtures + mesh quality; with a job also the fitted shirt + skirt arranged on that body."""
    out: dict = {"job": job or None, "presets": []}
    worst_dev = 0.0
    n_fix = n_fix_ok = 0
    all_paired, min_angle = True, 1e9
    for p in tailor_rs.presets():
        pid = p["id"]
        js = tailor_rs.make_garment_json(pid)
        t0 = time.perf_counter()
        gs = tailor_rs.build_garments([js], 1.2, "grid")
        ms = (time.perf_counter() - t0) * 1000
        st = gs.stats()["garments"][0]["mesh"]
        ent = {"id": pid, "particles": st["particles"], "triangles": st["triangles"], "edges": st["edges"],
               "bend_total": st["bend_total"], "bend_regular": st["bend_regular"], "bend_seam": st["bend_seam"],
               "bend_fold": st["bend_fold"], "seam_pairs": st["seam_pairs"], "min_angle_deg": st["min_angle_deg"],
               "mean_min_angle_deg": st["mean_min_angle_deg"], "seams_fully_paired": st["seams_fully_paired"], "build_ms": ms}
        all_paired &= bool(st["seams_fully_paired"])
        min_angle = min(min_angle, st["min_angle_deg"])
        fx = _fixture_garment(pid)
        if fx is None:
            ent["fixture"] = {"status": "none"}
        else:
            keys = {"particles": "particles", "triangles": "triangles", "edges": "edges", "bend_total": "bend_total",
                    "seam_pairs": "seam_pairs"}
            diffs = {k: [st[k], fx[f]] for k, f in keys.items() if st[k] != fx[f]}
            dev = max(abs(st[k] - fx[f]) / max(fx[f], 1) for k, f in keys.items())
            worst_dev = max(worst_dev, dev)
            n_fix += 1
            n_fix_ok += 1 if not diffs else 0
            ent["fixture"] = {"status": "ok" if not diffs else "diff", "unity": {k: fx[f] for k, f in keys.items()},
                              "diffs": diffs, "max_rel_dev": dev}
        out["presets"].append(ent)
    out["fixtures_found"], out["fixtures_ok"], out["max_rel_dev"] = n_fix, n_fix_ok, worst_dev
    out["all_seams_paired"], out["min_angle_deg"] = all_paired, min_angle
    if job:
        req = GarmentsReq(job=job, garments=[GarmentSpec(preset="shirt", fit=True), GarmentSpec(preset="skirt", fit=True)])
        gs, meta = build_arranged(req)
        st = gs.stats()
        out["arranged"] = {"meta": meta, "garments": [
            {"id": g["id"], "particles": g["mesh"]["particles"], "seam_pairs": g["mesh"]["seam_pairs"], "arrange": g["arrange"],
             "build_profile": g["build_profile"]} for g in st["garments"]]}
        a = [g["arrange"] for g in st["garments"]]
        out["penetration_frac"] = max(x["penetration_frac"] for x in a)
        out["seam_gap_max_cm"] = max(x["seam_gap_max_cm"] for x in a)
        out["strain_mean_pct"] = sum(x["strain_mean_pct"] for x in a) / len(a)
        out["strain_max_pct"] = max(x["strain_max_pct"] for x in a)
        out["timing"] = meta["timing"]
    return out


# ------------------------------------------------------------------------------------------------ M4: simulation
def make_simulation(req: GarmentsReq, params: Optional[dict] = None):
    """Build + arrange the garments of `req` on its job (cached) and start a `tailor_rs.Simulation` on the rest-pose SDF
    (8 mm cell). Returns (sim, meta); meta = the build meta + {"floor_y", "particles"}."""
    gs, meta = build_cached(req)
    ent = get_entry(req.job)
    sdf = ent["sdf8"]                                  # baked by get_shape() during the build
    floor_y = float(meta["shape"]["frame"]["floor_y"])
    p = {"floor_y": floor_y, "gpu": True}      # GPU solver (wgpu); the Rust side falls back to the CPU if unavailable
    p.update(params or {})
    sim = tailor_rs.Simulation(gs, sdf, json.dumps(p))
    return sim, {**meta, "floor_y": floor_y, "particles": sim.n_particles, "spacing": req.spacing}


def nearest_vertex(pts: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """Index of the nearest vertex of `verts` for each point (chunked brute force, fine for ~12k x 18k)."""
    pts = np.asarray(pts, np.float32)
    verts = np.asarray(verts, np.float32)
    near = np.empty(len(pts), dtype=np.int64)
    v2 = (verts * verts).sum(1)
    for s in range(0, len(pts), 1024):
        near[s:s + 1024] = (v2[None, :] - 2.0 * (pts[s:s + 1024] @ verts.T)).argmin(1)
    return near


def lead_mats(pkg: dict, m0: np.ndarray, t: float) -> np.ndarray:
    """Skinning matrices between the rest pose (identity) and `m0` (J,4,4) at t in [0, 1]: each joint rotates by the
    fraction t of its rotation (about its own bind position) while that position moves linearly, so limbs swing instead of
    shrinking through each other like a vertex lerp would."""
    m0 = m0.astype(np.float64)
    R = m0[:, :3, :3]
    pb = pkg["bind_world"][:, :3, 3].astype(np.float64)                      # joint at bind
    pw = np.einsum("jab,jb->ja", R, pb) + m0[:, :3, 3]                      # same joint in pose m0
    # rotation -> quaternion (copysign method), then scale the angle by t
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    w = 0.5 * np.sqrt(np.maximum(0.0, 1 + tr))
    x = 0.5 * np.sqrt(np.maximum(0.0, 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2])) * np.sign(R[:, 2, 1] - R[:, 1, 2])
    y = 0.5 * np.sqrt(np.maximum(0.0, 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2])) * np.sign(R[:, 0, 2] - R[:, 2, 0])
    z = 0.5 * np.sqrt(np.maximum(0.0, 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2])) * np.sign(R[:, 1, 0] - R[:, 0, 1])
    v = np.stack([x, y, z], 1)
    s = np.linalg.norm(v, axis=1)
    ang = 2 * np.arctan2(s, w) * t
    ax = v / np.maximum(s, 1e-12)[:, None]
    qw, qv = np.cos(ang / 2), ax * np.sin(ang / 2)[:, None]
    qx, qy, qz = qv[:, 0], qv[:, 1], qv[:, 2]
    Rt = np.stack([
        np.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)], 1),
        np.stack([2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)], 1),
        np.stack([2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)], 1)], 1)
    p = pb + (pw - pb) * t
    out = np.zeros_like(m0)
    out[:, :3, :3] = Rt
    out[:, :3, 3] = p - np.einsum("jab,jb->ja", Rt, pb)
    out[:, 3, 3] = 1
    return out.astype(np.float32)


def cloth_deviation(job: str, frames: list, mats: np.ndarray) -> np.ndarray:
    """How far each cloth particle moves away from where plain skinning would put it during the clip. Reference = the
    first recorded clip frame (after the lead-in from the rest A-pose, which is a pose change, not cloth motion): each
    particle copies the skin weights of its nearest body vertex there and follows mats[f] @ inv(mats[0]).
    Returns the max over the recorded frames (metres, (N,))."""
    ent = get_entry(job)
    pkg = ent["pkg"]
    body = np.asarray(ent["body"].pose(mats[0]), dtype=np.float32)
    W = pkg["weights"].astype(np.float32)                       # (V, J)
    n = len(frames[0]) // 16                                   # pos (3 f32) + strain (1 f32) per particle
    x0 = np.frombuffer(frames[0], dtype="<f4", count=n * 3).reshape(n, 3)
    inv0 = np.linalg.inv(mats[0].astype(np.float64))           # (J, 4, 4)
    w = W[nearest_vertex(x0, body)]                             # (N, J)
    xh = np.concatenate([x0, np.ones((n, 1), np.float32)], 1)    # (N, 4)
    dev = np.zeros(n, np.float32)
    for f, fb in enumerate(frames):
        if f >= len(mats):
            break
        act = np.frombuffer(fb, dtype="<f4", count=n * 3).reshape(n, 3)
        rel = (mats[f].astype(np.float64) @ inv0)[:, :3, :].astype(np.float32).reshape(-1, 12)  # (J, 12) rows of 3x4
        mv = (w @ rel).reshape(n, 3, 4)                         # blended matrix per particle (LBS)
        pred = (mv * xh[:, None, :]).sum(-1)
        dev = np.maximum(dev, np.linalg.norm(act - pred, axis=1))
    return dev


class SimWorker(threading.Thread):
    """One simulation of a websocket session. All Rust calls happen on this thread (commands arrive through a queue);
    the event loop only picks up the latest published frame / the queued JSON messages."""

    PUBLISH_DT = 1.0 / 30.0       # frames are streamed at ~30 fps (the sim itself may step faster and skips ahead)
    STATS_DT = 0.5

    def __init__(self):
        super().__init__(daemon=True, name="sim-worker")
        import queue
        self._queue = queue
        self.cmds = queue.Queue()
        # JSON messages for the client: one deque for the whole session (append / popleft are thread-safe). Never swap it
        # for a new object: `self.msgs.append(<slow expression>)` binds the old object before the argument is built.
        self.msgs = collections.deque()
        self.latest = None              # (seq, bytes)
        self._seq = 0
        self.sim = None
        self.running = False
        self.max_fps = 60.0             # simulated frames per second (0 = as fast as possible)
        self.stopping = False
        self.job = None
        self.rec = None                 # recording: {"clip", "in_place", "lead", "keys", "k", "sdf", "frames": [bytes]}
        self.game = None                # live game cloth (skin.GameCloth) while the Retopo tab plays it
        self.debug_id = next(_worker_ids)

    def debug_summary(self) -> dict:
        """State of this session for GET /api/debug/sim (runs on the worker thread)."""
        r, g, sk = self.rec, self.game, getattr(self, "skin", None)
        out = {"worker": self.debug_id, "job": self.job, "running": self.running, "max_fps": self.max_fps,
               "particles": self.sim.n_particles if self.sim is not None else 0,
               "garments": [x.preset for x in self.req.garments] if getattr(self, "req", None) else []}
        if self.sim is not None:
            out["frame"] = self.sim.frame
            out["stats"] = self.sim.stats()
            out["params"] = json.loads(self.sim.params_json())
        if r is not None:
            out["rec"] = {"clip": r["clip"], "in_place": r["in_place"], "key": r["k"], "keys": r["keys"],
                          "frames": len(r["frames"]), "done": r["done"]}
        if sk is not None:
            out["skin"] = {"game_vertices": int(len(sk["sk"]["dev"])), "retopo_spacing": sk["retopo_spacing"],
                           "retopo_key": sk.get("key"),
                           "current": sk["rec"] is r}
        if g is not None:
            out["game"] = {"clip": g.clip, "in_place": g.in_place, "frame": g.f, **g.info()}
        return out

    # ---- called from the event loop
    def send(self, cmd: dict):
        self.cmds.put(cmd)

    def stop(self):
        self.stopping = True
        self.cmds.put({"cmd": "_stop"})

    def drain(self) -> list:
        out = []
        while True:
            try:
                out.append(self.msgs.popleft())
            except IndexError:
                return out

    # ---- worker thread
    def _publish(self):
        sim = self.sim
        self._seq += 1
        self.latest = (self._seq, struct.pack("<II", sim.frame, sim.n_particles) + sim.frame_bytes())

    def _stats(self):
        st = self.sim.stats()
        st["type"] = "stats"
        st["running"] = self.running
        self.msgs.append(st)

    def _handle(self, c: dict):
        cmd = c.get("cmd")
        if cmd == "_debug":                            # debug API (debug.py): code run on this thread
            debug_mod.run_on_worker(self, c)
            return
        try:
            # anything that drives the high-res simulation (or changes the skin) ends the live game cloth
            if cmd in ("init", "start", "reset", "step", "record", "rec_reset", "skin"):
                self._game_stop()
            if cmd == "init":
                self.running = False
                req = GarmentsReq(job=c["job"], garments=[GarmentSpec(**g) for g in c["garments"]], spacing=c.get("spacing", 1.2),
                                  style=c.get("style", "grid"), layering=c.get("layering", True), figure=c.get("figure"))
                t0 = time.perf_counter()
                self.sim, meta = make_simulation(req, c.get("params"))
                self.job, self.rec, self.req = req.job, None, req
                self.max_fps = float(c.get("max_fps", 60.0))
                restored = self._restore(c["restore"], req) if c.get("restore") else None
                after = restored.pop("msgs", []) if restored else []
                self.msgs.append({"type": "ready", "particles": self.sim.n_particles, "params": json.loads(self.sim.params_json()),
                                  "setup_ms": (time.perf_counter() - t0) * 1000, "floor_y": meta["floor_y"],
                                  "restored": restored})
                self.msgs.extend(after)
                self._publish()
                self._stats()
                self.running = bool(c.get("start", False)) and not (restored and restored.get("ok"))
            elif cmd == "save_state":
                self._save_state(c["project"])
            elif self.sim is None:
                self.msgs.append({"type": "error", "message": "no simulation: send init first"})
            elif cmd == "start":
                self.running = True
            elif cmd == "pause":
                self.running = False
                self._publish()
                self._stats()
            elif cmd == "reset":
                if self.rec is not None and not self.rec["done"]:
                    self._rec_finish(stopped=True, analyse=False)
                if self.rec is not None:
                    self.rec = None
                    self.msgs.append({"type": "rec", "state": "reset"})
                self.sim.reset()
                self._publish()
                self._stats()
            elif cmd == "step":
                self.sim.step(int(c.get("n", 1)))
                self._publish()
                self._stats()
            elif cmd == "record":
                self._rec_start(c["clip"], _flag(c.get("in_place", True)), float(c.get("seconds", self.REC_SECONDS)),
                                _flag(c["layers"]) if "layers" in c else None)
            elif cmd == "rec_stop":
                if self.rec is not None and not self.rec["done"]:
                    self._rec_finish(stopped=True)
            elif cmd == "rec_reset":
                # drop the recording: back to the drape on the rest pose (live simulation can continue from there)
                if self.rec is not None and not self.rec["done"]:
                    self._rec_finish(stopped=True, analyse=False)
                self.rec = None
                self._publish()
                self._stats()
                self.msgs.append({"type": "rec", "state": "reset"})
            elif cmd == "skin":
                self._skin(c)
            elif cmd == "game_start":
                self._game_start(c)
            elif cmd == "game_params":
                if getattr(self, "game", None) is not None:
                    self.game.set_weights(*self._game_weights(c))
            elif cmd == "game_stop":
                self._game_stop()
            elif cmd == "export":
                self._export(c)
            elif cmd == "rec_frame":
                r = self.rec
                if r is not None and r["frames"]:
                    i = max(0, min(int(c.get("f", 0)), len(r["frames"]) - 1))
                    self._seq += 1
                    # high bit = recorded clip frame i (the retopo view skins the game mesh for that frame)
                    self.latest = (self._seq, struct.pack("<II", 0x80000000 | i, self.sim.n_particles) + r["frames"][i])
            elif cmd == "params":
                p = c.get("params", {})
                if "max_fps" in p:
                    self.max_fps = float(p.pop("max_fps"))
                if p:
                    self.sim.set_params(json.dumps(p))
                self.msgs.append({"type": "params", "params": json.loads(self.sim.params_json())})
            elif cmd != "init":
                raise ValueError("unknown command (is the server older than the page? restart it)")
        except Exception as e:  # report to the client, keep the session alive
            self.running = False
            detail = getattr(e, "detail", None) or str(e)
            self.msgs.append({"type": "error", "message": f"{cmd}: {detail}"})

    # ---- projects (projects.py): the cloth and its recording saved with the project, restored on init
    def _save_state(self, name: str):
        try:
            if self.sim is None:
                raise ValueError("no simulation")
            r = self.rec
            if r is not None and not r["done"]:
                raise ValueError("a recording is running")
            d = projects.project_dir(name)
            x = r["x0"] if r is not None else np.asarray(self.sim.positions(), np.float32)  # the drape on the rest pose
            projects.save_sim(name, x, {"phase": r["start_phase"] if r is not None else self.sim.phase,
                                        "frame": int(self.sim.frame), "particles": int(self.sim.n_particles),
                                        "req_key": _req_key(self.req)})
            wrote_rec = False
            if r is None or not r["frames"]:
                projects.save_rec(name, None)
            elif r.get("saved_to") != d:              # a recording is written once per project folder
                projects.save_rec(name, r)
                r["saved_to"] = d
                wrote_rec = True
            self.msgs.append({"type": "saved", "project": name, "particles": int(self.sim.n_particles),
                              "rec_frames": len(r["frames"]) if r is not None else 0, "wrote_rec": wrote_rec})
        except Exception as e:
            self.msgs.append({"type": "saved", "project": name, "error": str(e)})

    def _restore(self, name: str, req: GarmentsReq) -> dict:
        """Put the saved cloth (and recording) of project `name` on the new simulation when it belongs to the same garments."""
        try:
            s = projects.load_sim(name)
        except (OSError, ValueError, KeyError) as e:
            return {"ok": False, "reason": str(e)}
        if s is None:
            return {"ok": False, "reason": "nothing saved"}
        x, info = s
        if info.get("req_key") != _req_key(req) or len(x) != self.sim.n_particles:
            return {"ok": False, "reason": "saved for other garments / mesh"}
        self.sim.set_positions(x)
        if info.get("phase") == "live":
            self.sim.go_live()
        out = {"ok": True, "phase": self.sim.phase, "rec_frames": 0, "msgs": []}
        try:
            r = projects.load_rec(name)
        except (OSError, ValueError, KeyError) as e:
            r, out["rec_error"] = None, str(e)
        if r is not None and r["frames"] and len(r["x0"]) == len(x):
            r["saved_to"] = projects.project_dir(name)
            self.rec = r
            out["rec_frames"] = len(r["frames"])
            out["msgs"].append({"type": "rec", "state": "restored", "clip": r["clip"], "in_place": r["in_place"],
                                "frames": len(r["frames"])})
            dev = r.get("dev")
            if dev is not None:
                out["msgs"].append({"type": "deviation", "dev_cm": np.round(dev * 100, 2).tolist(),
                                    "under_1cm": float((dev < 0.01).mean()), "under_2cm": float((dev < 0.02).mean()),
                                    "p50_cm": float(np.percentile(dev, 50) * 100), "max_cm": float(dev.max() * 100)})
        return out

    # ---- M5: recording the drape over an animation clip
    TRANS_KEYS = 30         # 1 s transition from the rest A-pose (where the cloth was draped) into the first clip frame
    LEAD_KEYS = 45          # ... then 0.5 s holding that frame so the cloth settles before the clip starts
    REC_CELL = 0.015        # body SDF per key (m): coarse is enough to see what moves, and fast
    REC_SECONDS = 3.0       # default clip length recorded (CPU solver: keep it short)

    BODY_LAYERS = True      # collision locality: each particle collides with the body parts that matter for it
    SKIRTS = ("skirt", "pleated")

    def body_layers(self, x0: np.ndarray) -> np.ndarray:
        """Collision layer per particle (tailor_body::layers) from where the drape rests on the rest pose: skirts collide with
        the legs bridged by their hull (never pulled between the legs, hands ignored); cloth resting on an arm collides with
        the arms only; everything else with the body without the arms (a torso panel is not pinched / wrapped by an arm)."""
        ent = get_entry(self.job)
        parts = np.asarray(ent["body"].parts())
        p = parts[nearest_vertex(x0, ent["pkg"]["verts"])]
        layers = np.where((p >= 1) & (p <= 4), 3, 1).astype(np.uint8)
        gid = np.asarray(build_cached(self.req)[0].garment_ids())
        for g, spec in enumerate(self.req.garments):
            if spec.preset in self.SKIRTS:
                layers[gid == g] = 2
        return layers

    def _rec_start(self, clip: str, in_place: bool, seconds: float, layers: Optional[bool] = None):
        mats = get_clip(self.job, clip, in_place)["mats"]
        fps = get_clip(self.job, clip, in_place)["fps"]
        n = max(1, min(len(mats), int(round(seconds * fps))))
        self.running = False
        use_layers = self.BODY_LAYERS if layers is None else layers
        self.sim.set_body_layers(self.body_layers(np.asarray(self.sim.positions())) if use_layers else None)
        self.rec = {"x0": np.array(self.sim.positions(), dtype=np.float32),   # drape on the rest pose
                    "clip": clip, "in_place": in_place, "lead": self.LEAD_KEYS, "keys": self.LEAD_KEYS + n,
                    "k": 0, "sdf": None, "frames": [], "done": False, "t0": time.perf_counter(), "layers": use_layers,
                    "fps": get_clip(self.job, clip, in_place)["fps"], "start_phase": self.sim.phase}
        self.msgs.append({"type": "rec", "state": "start", "clip": clip, "in_place": in_place, "keys": self.rec["keys"],
                          "lead": self.LEAD_KEYS, "frames": n, "phase": self.sim.phase})

    def _lead_t(self, k: int) -> float:
        """Transition weight of key k (eased; 1 = clip frame 0, held for the HOLD keys before the clip starts)."""
        t = min(1.0, k / self.TRANS_KEYS)
        return t * t * (3 - 2 * t)

    def _key_pose(self, k: int):
        ent = get_entry(self.job)
        r = self.rec
        mats = get_clip(self.job, r["clip"], r["in_place"])["mats"]
        if k >= r["lead"]:
            return ent["body"].pose(mats[k - r["lead"]])
        t = self._lead_t(k)
        return ent["body"].pose(mats[0] if t >= 1 else lead_mats(ent["pkg"], mats[0], t))

    def _rec_step(self):
        """One key interval: bake the next body pose, simulate the 2 frames (60 Hz) that blend into it, keep the frame."""
        r = self.rec
        t0 = time.perf_counter()
        body = get_entry(self.job)["body"]
        bake = body.bake_layers if r.get("layers") else body.bake_sdf
        if r["sdf"] is None:
            r["pose"] = self._key_pose(0)
            r["sdf"] = bake(r["pose"], self.REC_CELL, 0.05)
            r["near"] = nearest_vertex(r["x0"], r["pose"])      # body vertex under each particle (carry by friction)
        pose = self._key_pose(r["k"] + 1)
        nxt = bake(pose, self.REC_CELL, 0.05)
        self.sim.set_body_velocity(((pose - r["pose"]) * r["fps"])[r["near"]].astype(np.float32))
        r["pose"] = pose
        bake_ms = (time.perf_counter() - t0) * 1000
        sub = max(1, round(60 / r["fps"]))
        for i in range(sub):
            self.sim.set_body(r["sdf"], nxt, i / sub, (i + 1) / sub)
            self.sim.step(1)
        r["sdf"] = nxt
        r["k"] += 1                                  # key reached = clip frame k - lead once past the lead-in
        if r["k"] >= r["lead"]:
            r["frames"].append(self.sim.frame_bytes())
        self._publish()
        msg = {"type": "rec", "state": "progress", "key": r["k"], "keys": r["keys"], "lead_t": self._lead_t(r["k"]),
               "clip_frame": r["k"] - r["lead"], "bake_ms": bake_ms, "ms": (time.perf_counter() - t0) * 1000}
        if r["k"] % 30 == 0:
            msg["stats"] = self.sim.stats()
        self.msgs.append(msg)
        if r["k"] >= r["keys"] - 1:
            self._rec_finish(stopped=False)

    def _skin(self, c: dict):
        """Skin the game mesh of this simulation's garments with the recording; the result is fetched over HTTP.
        c: the Retopo tab's game mesh fields (`retopo.spec`); body topology pieces are made on the recording's drape."""
        from . import retopo as rt_mod, skin as skin_mod
        r = self.rec
        if r is None or not r["done"] or not r["frames"]:
            raise ValueError("record a clip first (Animate tab)")
        t0 = time.perf_counter()
        gs, _ = build_cached(self.req)
        ent = get_entry(self.job)
        from .export import helper_pieces
        sp = rt_mod.spec(c, gs)
        rt = rt_mod.build(gs, sp, r["x0"], ent["pkg"], nearest_vertex, helper_pieces(gs.garment_info()))
        mats = get_clip(self.job, r["clip"], r["in_place"])["mats"]
        sk = skin_mod.skin_retopo(rt, r["x0"], r["frames"], mats, ent["pkg"], nearest_vertex, ent["sdf8"], ent["body"],
                                  helper_pieces(gs.garment_info()))
        retopo_spacing = rt.spacing_cm                  # body / mixed topology: its own (mean edge)
        self.skin = {"rt": rt, "sk": sk, "rec": r, "retopo_spacing": retopo_spacing, "key": sp["key"]}
        token = _store_blob("skin", None)
        extra = {"token": token, "clip": r["clip"], "in_place": r["in_place"], "fps": r["fps"],
                 "retopo_spacing": retopo_spacing, "retopo_key": sp["key"], "ms": (time.perf_counter() - t0) * 1000}
        _store_blob("skin", skin_mod.payload(sk, extra), token)
        msg = json.loads(_skins[token][4:4 + struct.unpack("<I", _skins[token][:4])[0]])
        msg["type"] = "skin"
        self.msgs.append(msg)

    # ---- Export tab: gather here (worker thread: the Rust objects), then Blender writes the .blend on its own thread
    def _export(self, c: dict):
        from . import export as ex
        # errors go back as export messages: the generic handler would also pause the simulation
        try:
            blender = ex.find_blender()["path"]
            if not blender:
                raise ValueError("Blender not found: set its path in the Export tab")
            if getattr(self, "_exporting", False):
                raise ValueError("an export is already running")
            t0 = time.perf_counter()
            arrays, meta = ex.gather(self, c, nearest_vertex, get_entry, get_clip, build_cached)
        except Exception as e:
            self.msgs.append({"type": "export", "state": "error", "message": getattr(e, "detail", None) or str(e)})
            return
        out = c.get("path") or os.path.join(ex.default_dir(), "toile.blend")
        self._exporting = True
        self.msgs.append({"type": "export", "state": "running", "gather_ms": (time.perf_counter() - t0) * 1000})

        def run():
            try:
                res = ex.write_blend(blender, arrays, meta, out)
                self.msgs.append({"type": "export", "state": "done", "path": res["path"], "ms": res["ms"],
                                  "warnings": meta["warnings"]})
            except Exception as e:  # Blender's own error text goes back to the page
                self.msgs.append({"type": "export", "state": "error", "message": str(e)})
            finally:
                self._exporting = False

        threading.Thread(target=run, daemon=True, name="blender-export").start()

    # ---- live game cloth (Retopo tab): engine-style cloth on the game mesh, looping a clip in real time
    GAME_FLAG = 0x40000000          # binary frame header: GAME_FLAG | clip frame, then u32 M, f32 pos[M*3] (no strain)

    def _game_weights(self, c: dict):
        from . import skin as skin_mod
        sk = self.skin["sk"]
        return (skin_mod.sim_weight(sk["dev"], float(c.get("lo_cm", 2)) / 100, float(c.get("hi_cm", 6)) / 100),
                float(c.get("max_dist_cm", 10)) / 100)

    def _game_start(self, c: dict):
        """Start (or restart on another clip) the live game cloth with the current skin."""
        from . import skin as skin_mod
        g = getattr(self, "skin", None)
        if g is None or g["rec"] is not self.rec:
            raise ValueError("skin to body first")
        if self.game is not None:
            self.game.close()
            self.game = None
        self.running = False
        clip, in_place = c["clip"], _flag(c.get("in_place", False))
        ck = get_clip(self.job, clip, in_place)
        t0 = time.perf_counter()
        gs, _ = build_cached(self.req)
        w, md = self._game_weights(c)
        self.game = skin_mod.GameCloth(gs, g["rt"], g["sk"], ck["mats"], ck["fps"], get_entry(self.job)["body"], w, md)
        self.game.clip, self.game.in_place = clip, in_place
        self._game_next = time.perf_counter()
        self._game_stats_t = 0.0
        self._game_n = 0
        self._game_t0 = time.perf_counter()
        self._game_publish()
        self.msgs.append({"type": "game", "state": "start", "clip": clip, "in_place": in_place,
                          "setup_ms": (time.perf_counter() - t0) * 1000, **self.game.info()})

    def _game_stop(self):
        if getattr(self, "game", None) is None:
            return
        self.game.close()
        self.game = None
        self._publish()                               # the high-res cloth view gets its positions back
        self.msgs.append({"type": "game", "state": "stopped"})

    def _game_publish(self):
        gm = self.game
        pos = gm.positions()
        self._seq += 1
        self.latest = (self._seq, struct.pack("<II", self.GAME_FLAG | gm.f, len(pos)) + np.ascontiguousarray(pos, "<f4").tobytes())

    def _game_step(self):
        """One clip frame of the live game cloth, paced at the clip fps (slower while the body SDFs of the first loop bake)."""
        gm = self.game
        now = time.perf_counter()
        if now < self._game_next:
            time.sleep(min(self._game_next - now, 0.005))
            return
        gm.step()
        self._game_publish()
        self._game_n += 1
        now = time.perf_counter()
        # real time: the next frame is due one clip frame later; behind schedule -> no catching up (no bursts)
        self._game_next = max(self._game_next + 1.0 / gm.fps, now)
        if now >= self._game_stats_t:
            fps = self._game_n / max(now - self._game_t0, 1e-6)
            self._game_n, self._game_t0, self._game_stats_t = 0, now, now + self.STATS_DT
            self.msgs.append({"type": "game", "state": "stats", "fps": fps, "clip_fps": gm.fps, **gm.info()})

    def _rec_finish(self, stopped: bool, analyse: bool = True):
        r = self.rec
        r["done"] = True
        self._stats()                                   # end of the clip (against the posed body)
        # back to the rest-pose body and the drape the recording started from, for live simulation
        self.sim.set_body(get_entry(self.job)["sdf8"])
        self.sim.set_body_velocity(None)
        self.sim.set_positions(r["x0"])
        self.msgs.append({"type": "rec", "state": "stopped" if stopped else "done", "frames": len(r["frames"]),
                          "seconds": time.perf_counter() - r["t0"]})
        if r["frames"] and analyse:
            dev = cloth_deviation(self.job, r["frames"], get_clip(self.job, r["clip"], r["in_place"])["mats"])
            r["dev"] = dev
            self.msgs.append({"type": "deviation", "dev_cm": np.round(dev * 100, 2).tolist(),
                              "under_1cm": float((dev < 0.01).mean()), "under_2cm": float((dev < 0.02).mean()),
                              "p50_cm": float(np.percentile(dev, 50) * 100), "max_cm": float(dev.max() * 100)})

    def run(self):
        next_pub = next_stats = 0.0
        while not self.stopping:
            recording = self.sim is not None and self.rec is not None and not self.rec["done"]
            active = self.sim is not None and (self.running or recording or self.game is not None)
            try:
                c = self.cmds.get(timeout=0 if active else 0.1)
            except self._queue.Empty:
                c = None
            while c is not None:
                if c.get("cmd") == "_stop":
                    return
                self._handle(c)
                try:
                    c = self.cmds.get_nowait()
                except self._queue.Empty:
                    c = None
            if self.sim is not None and self.rec is not None and not self.rec["done"]:
                try:
                    self._rec_step()
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.rec["done"] = True
                    self.msgs.append({"type": "error", "message": f"record: {e}"})
                continue
            if self.game is not None:
                try:
                    self._game_step()
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    self.game.close()
                    self.game = None
                    self.msgs.append({"type": "error", "message": f"game_start: {e}"})
                continue
            if self.sim is None or not self.running:
                continue
            t0 = time.perf_counter()
            self.sim.step(1)
            now = time.perf_counter()
            if now >= next_pub:
                self._publish()
                next_pub = now + self.PUBLISH_DT
            if now >= next_stats:
                self._stats()
                next_stats = now + self.STATS_DT
            if self.max_fps > 0:
                rest = 1.0 / self.max_fps - (time.perf_counter() - t0)
                if rest > 0:
                    time.sleep(rest)


@app.websocket("/ws/sim")
async def ws_sim(ws: WebSocket):
    """Simulation stream. Client -> server (JSON text): {cmd: "init", job, garments:[{preset, params?, fit?, tight?}],
    spacing?, style?, layering?, figure?, params?, start?, max_fps?} (also restarts the simulation), {cmd: "start"},
    {cmd: "pause"}, {cmd: "reset"}, {cmd: "step", n}, {cmd: "params", params: {...}} (SimParams fields: substeps,
    bend_scale, friction_scale, gravity_scale, self_collision, slow_motion, ..., max_fps).
    Server -> client: binary frames `uint32 frame, uint32 n, float32 pos[n*3], float32 strain[n]` at ~30 fps and JSON
    {type: "ready" | "stats" | "params" | "error", ...} (stats ~2 per second).
    Live game cloth (after "skin"): {cmd: "game_start", clip, in_place, lo_cm, hi_cm, max_dist_cm}, {cmd: "game_params",
    lo_cm, hi_cm, max_dist_cm}, {cmd: "game_stop"}; frames `uint32 0x40000000 | clip_frame, uint32 m, float32 pos[m*3]`
    (game mesh, no strain) and JSON {type: "game", state: "start" | "stats" | "stopped", ...}."""
    await ws.accept()
    worker = SimWorker()
    worker.start()
    _workers.append(worker)

    async def pump():
        seq = 0
        while True:
            for m in worker.drain():
                try:
                    txt = json.dumps(m)
                except (TypeError, ValueError) as e:            # never let one bad message kill the stream
                    print(f"[ws] unserialisable {m.get('type')} message: {e}", flush=True)
                    txt = json.dumps({"type": "error", "message": f"server: {m.get('type')}: {e}"})
                await ws.send_text(txt)
            fr = worker.latest
            if fr is not None and fr[0] != seq:
                seq = fr[0]
                await ws.send_bytes(fr[1])
            await asyncio.sleep(0.008)

    task = asyncio.create_task(pump())
    try:
        while True:
            worker.send(json.loads(await ws.receive_text()))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        task.cancel()
        worker.stop()
        if worker in _workers:
            _workers.remove(worker)


@app.get("/api/m4check")
def m4check():
    """Result of the last `cargo test -p tailor-sim` run of the Unity trajectory comparison (written by the test)."""
    path = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "sim", "unity_check.json")
    if not os.path.isfile(path):
        return {"found": False}
    with open(path, "r", encoding="utf-8") as f:
        return {"found": True, **json.load(f)}


# ------------------------------------------------------------------------------------------------ M6: retopo
class RetopoReq(GarmentsReq):
    retopo_spacing: float = 2.5     # cm, base game mesh size (quad planes), per piece default
    retopo_scale: float = 1.0       # x every piece's size
    retopo_topo: str = "quad"       # default: quad (quad planes on the flat pieces) | body (the body's quads under the cloth)
    retopo_pieces: list = []        # per garment: {piece id: {topo, size, rx, ry}} (`toile.retopo.spec`)


def _drape_for(req: GarmentsReq, n: int):
    """The drape on the rest pose of the newest simulation of these garments: its recording's start (what the skin and
    the export use), else the live cloth when it is on the rest pose. None: not simulated."""
    key = _req_key(req)
    for w in reversed(list(_workers)):
        wr = getattr(w, "req", None)
        if wr is None or w.sim is None or _req_key(wr) != key:
            continue
        r = w.rec
        if r is not None:
            return r["x0"]
        fr = w.latest
        if fr is not None:
            head, cnt = struct.unpack("<II", fr[1][:8])
            if not head & 0xC0000000 and cnt == n:      # not a recorded / game frame
                return np.frombuffer(fr[1], dtype="<f4", count=n * 3, offset=8).reshape(n, 3)
    return None


@app.post("/api/retopo")
def retopo_route(req: RetopoReq):
    """Game topology (QuadPlanes) of the garments of a /api/garments request (same build, cached), plus the locator that
    poses it from the simulation positions (`toile.retopo.payload` documents the binary layout)."""
    from . import retopo as rt_mod
    base = GarmentsReq(job=req.job, garments=req.garments, spacing=req.spacing, style=req.style, layering=req.layering, figure=req.figure)
    gs, meta = build_cached(base)
    try:
        sp = rt_mod.spec(req.model_dump(), gs)
        if "body" in sp["topo"]:
            from .export import helper_pieces
            rt = rt_mod.build(gs, sp, _drape_for(base, gs.vertex_count), get_entry(req.job)["pkg"],
                              nearest_vertex, helper_pieces(gs.garment_info()))
        else:
            rt = rt_mod.build(gs, sp)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:                       # shown in the Retopo tab instead of a bare 500
        traceback.print_exc()
        raise HTTPException(500, f"game mesh failed: {type(e).__name__}: {e}")
    return Response(rt_mod.payload(rt, {"sim_vertices": gs.vertex_count, "spacing": req.spacing, "retopo_key": sp["key"],
                                        "body_pieces": "body" in sp["topo"], "piece_topo": sp["topo"]}),
                    media_type="application/octet-stream")


_skins: dict[str, bytes] = {}
_blob_n = 0


def _store_blob(kind: str, data, token: str | None = None) -> str:
    """Keep one result per kind ("skin"; a few MB) for GET /api/skin/{token}. data=None only reserves a token."""
    global _blob_n
    with _lock:
        if token is None:
            _blob_n += 1
            token = f"{kind}-{_blob_n}"
        if data is not None:
            for k in [k for k in _skins if k.startswith(kind + "-")]:
                del _skins[k]
            _skins[token] = data
    return token


@app.get("/api/skin/{token}")
def skin_route(token: str):
    """The skinned game mesh of the last `skin` command (`toile.skin.payload` documents the layout)."""
    with _lock:
        b = _skins.get(token)
    if b is None:
        raise HTTPException(404, "unknown skin token (skin again)")
    return Response(b, media_type="application/octet-stream")


# ------------------------------------------------------------------------------------------------ Export tab: Blender
class BlenderPath(BaseModel):
    path: str


class FilePath(BaseModel):
    path: str


@app.get("/api/blender")
def blender_get():
    """The Blender used for export ({path: null} = not found: the page asks for it) and the default export folder."""
    from . import export as ex
    return {**ex.find_blender(), "default_dir": ex.default_dir()}


@app.post("/api/blender")
def blender_set(req: BlenderPath):
    from . import export as ex
    try:
        return {**ex.set_blender(req.path), "default_dir": ex.default_dir()}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/export/reveal")
def export_reveal(req: FilePath):
    from . import export as ex
    if not os.path.isfile(req.path):
        raise HTTPException(404, "file not found")
    ex.reveal(req.path)
    return {"ok": True}


@app.post("/api/export/open")
def export_open(req: FilePath):
    from . import export as ex
    b = ex.find_blender()["path"]
    if not b or not os.path.isfile(req.path):
        raise HTTPException(404, "Blender or file not found")
    ex.open_in_blender(b, req.path)
    return {"ok": True}


# ------------------------------------------------------------------------------------------------ Material tab: fabrics, bake
_PNG_CACHE = {"Cache-Control": "max-age=86400"}


@app.get("/api/fabrics")
def fabrics_list():
    from . import fabric
    return {"fabrics": fabric.info(), "version": fabric.VERSION}


@app.get("/api/fabric/{fid}/{kind}.png")
def fabric_png(fid: str, kind: str):
    from . import fabric
    if fid not in fabric.FABRICS or kind not in ("color", "normal"):
        raise HTTPException(404, "unknown fabric texture")
    return Response(fabric.png_bytes(fid, kind), media_type="image/png", headers=_PNG_CACHE)


@app.get("/api/decals")
def decals_list():
    from . import decals
    return {"decals": decals.names(), "dir": decals.DECAL_DIR}


@app.get("/api/decal/{name}")
def decal_image(name: str):
    from . import decals
    path = decals.path_of(name)
    if path is None:
        raise HTTPException(404, "no such decal")
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


@app.post("/api/bake")
async def bake_post(request: Request):
    """{uv, tris, pid, materials, piece_materials, decals, size} -> {id, size, transforms, ...} once Blender has baked. The body
    (~0.5 MB of numbers) is parsed as plain JSON: validating it as a model takes seconds."""
    from . import bake as bake_mod
    from . import export as ex
    try:
        req = json.loads(await request.body())
    except ValueError:
        raise HTTPException(400, "bad JSON")
    blender = ex.find_blender()["path"]
    if not blender:
        raise HTTPException(400, "Blender not found: set its path in the Export tab")
    try:
        return await run_in_threadpool(bake_mod.bake, blender, req)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        raise HTTPException(500, str(e))


@app.get("/api/bake/{bid}/{kind}.png")
def bake_png(bid: str, kind: str):
    from . import bake as bake_mod
    files = bake_mod.bake_files(bid)
    if not files or kind not in files or not os.path.isfile(files[kind]):
        raise HTTPException(404, "no such bake")
    return FileResponse(files[kind], media_type="image/png", headers=_PNG_CACHE)


# ------------------------------------------------------------------------------------------------ debug API (curl)
if debug_mod.ENABLED:
    debug_mod.install(app, _workers, __name__)

# ------------------------------------------------------------------------------------------------ agent API (scripts/garment.py)
from . import agent as agent_mod  # noqa: E402

agent_mod.install(app, sys.modules[__name__])


@app.get("/")
def index():
    return FileResponse(os.path.join(WEB_DIR, "index.html"), headers={"Cache-Control": "no-cache"})


class _WebFiles(StaticFiles):
    """The page's JS modules: always revalidated (ETag -> 304), else the browser keeps running stale code after an edit."""
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/", _WebFiles(directory=WEB_DIR), name="web")
