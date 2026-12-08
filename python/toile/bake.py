"""Material tab "Bake": the pieces' fabric baked into one texture atlas by Blender (`blender_bake.py`).

The page sends the cloth mesh as laid out in the pattern (uv cm per vertex, triangles, global piece per vertex) and its
materials; the result lives in Documents/Toile/bakes/<id>/ (color.png, normal.png, rough.png, bake.json), id = a hash of
the input, so baking the same thing again is instant. The per piece transforms (pattern cm -> atlas uv) let the page
preview the atlas on any mesh of those pieces and the export put it on the game mesh too."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from . import fabric
from .config import toile_dir

SCRIPT = os.path.join(os.path.dirname(__file__), "blender_bake.py")
DEFAULT_RGB = (0.62, 0.62, 0.60)          # pieces without a material (bake and export)
SIZES = (512, 1024, 2048, 4096)
KEEP = 12                                 # bakes kept on disk (oldest dropped)
BAKE_VERSION = 1                          # part of the bake id: bump when blender_bake.py bakes differently
KINDS = ("color", "normal", "rough")
_lock = threading.Lock()                  # one bake at a time


def bakes_dir() -> str:
    return os.path.join(toile_dir(), "bakes")


def bake_dir(bid: str) -> str | None:
    """The folder of a finished bake, or None (unknown id / files gone)."""
    if not bid or not all(c in "0123456789abcdef" for c in bid):
        return None
    d = os.path.join(bakes_dir(), bid)
    return d if os.path.isfile(os.path.join(d, "bake.json")) else None


def bake_files(bid: str) -> dict | None:
    d = bake_dir(bid)
    return {k: os.path.join(d, k + ".png") for k in KINDS} if d else None


def material_table(materials: list, piece_materials: list, n_pieces: int) -> tuple[list, np.ndarray]:
    """Blender materials (index 0 = "Fabric" for the blank pieces) and the material of every global piece."""
    out = [{"name": "Fabric", "color": list(DEFAULT_RGB), "roughness": 0.8}]
    for m in materials or []:
        e = {"name": str(m.get("name") or f"Material {len(out)}"), "color": [float(x) for x in m["color"][:3]], "roughness": 0.8}
        fid = m.get("fabric") or ""
        if fid in fabric.FABRICS:
            f = fabric.FABRICS[fid]
            scale = min(max(float(m.get("scale") or 1.0), 0.05), 20.0)
            e.update(fabric=fid, tile_m=f["tile_cm"] * scale / 100.0, gain=fabric.tile(fid)[2], roughness=f["roughness"],
                     color_tile=fabric.tile_file(fid, "color"), normal_tile=fabric.tile_file(fid, "normal"))
        out.append(e)
    piece_mat = np.zeros(n_pieces, np.int32)
    for i, mi in enumerate((piece_materials or [])[:n_pieces]):
        if mi is not None and 0 <= int(mi) < len(out) - 1:
            piece_mat[i] = int(mi) + 1
    return out, piece_mat


def _prune() -> None:
    root = bakes_dir()
    try:
        ds = [os.path.join(root, n) for n in os.listdir(root)]
    except OSError:
        return
    ds = sorted((d for d in ds if os.path.isfile(os.path.join(d, "bake.json"))), key=os.path.getmtime, reverse=True)
    for d in ds[KEEP:]:
        for n in [*(k + ".png" for k in KINDS), "bake.json"]:
            try:
                os.remove(os.path.join(d, n))
            except OSError:
                pass
        try:
            os.rmdir(d)
        except OSError:
            pass


def bake(blender: str, req: dict, timeout: float = 900) -> dict:
    """req: {uv: [x, y, ...] cm, tris: [...], pid: [...] global piece per vertex, materials: [{name, color (sRGB 0..1),
    fabric, scale}], piece_materials: [index or null per global piece], size}. Returns {id, size, transforms, fit_err,
    ms, cached}. Raises ValueError (bad input) / RuntimeError (Blender's output)."""
    uv = np.asarray(req.get("uv") or [], np.float32).reshape(-1, 2)
    tris = np.asarray(req.get("tris") or [], np.int32).reshape(-1, 3)
    pid = np.asarray(req.get("pid") or [], np.int32)
    size = int(req.get("size") or 2048)
    if not len(uv) or not len(tris) or len(pid) != len(uv):
        raise ValueError("no cloth mesh to bake: build the garments first")
    if tris.min() < 0 or tris.max() >= len(uv):
        raise ValueError("bad triangles")
    if size not in SIZES:
        raise ValueError(f"size must be one of {SIZES}")
    n_pieces = int(pid.max()) + 1
    mats, piece_mat = material_table(req.get("materials"), req.get("piece_materials"), n_pieces)
    meta = {"size": size, "pieces": n_pieces, "materials": mats, "margin": 0.004 * 2048 / size + 0.002,
            "margin_px": max(4, size // 128), "samples": 4, "version": BAKE_VERSION, "fabric_version": fabric.VERSION}
    h = hashlib.sha1()
    for a in (uv, tris, pid, piece_mat):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(json.dumps(meta, sort_keys=True).encode())
    bid = h.hexdigest()[:16]
    t0 = time.perf_counter()
    with _lock:
        d = bake_dir(bid)
        if d is None:
            d = os.path.join(bakes_dir(), bid)
            os.makedirs(d, exist_ok=True)
            fd, npz = tempfile.mkstemp(prefix="toile_bake_", suffix=".npz")
            os.close(fd)
            try:
                np.savez(npz, meta=np.array(json.dumps(meta)), uv=uv, tris=tris, pid=pid, piece_mat=piece_mat)
                flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                p = subprocess.run([blender, "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1",
                                    "--python", SCRIPT, "--", npz, d],
                                   capture_output=True, text=True, timeout=timeout, creationflags=flags)
                log = (p.stdout or "") + (p.stderr or "")
                if p.returncode != 0 or not os.path.isfile(os.path.join(d, "bake.json")):
                    tail = "\n".join(log.strip().splitlines()[-12:])
                    raise RuntimeError(f"Blender failed (exit {p.returncode}):\n{tail}")
            finally:
                try:
                    os.remove(npz)
                except OSError:
                    pass
            cached = False
            _prune()
        else:
            cached = True
            os.utime(os.path.join(d, "bake.json"))       # recently used: kept by the pruning
    with open(os.path.join(d, "bake.json"), encoding="utf-8") as f:
        res = json.load(f)
    return {"id": bid, "size": res["size"], "transforms": res["transforms"], "fit_err": res.get("fit_err", 0.0),
            "ms": (time.perf_counter() - t0) * 1000, "cached": cached}


def atlas_uv(uv_cm: np.ndarray, pid: np.ndarray, transforms: list) -> tuple[np.ndarray, int]:
    """Atlas uv of points (pattern cm) of global pieces `pid` through the bake's transforms; (uv, points of pieces
    without a transform, left at 0)."""
    P = len(transforms)
    T = np.zeros((max(P, int(pid.max()) + 1 if len(pid) else 0), 6), np.float64)
    ok = np.zeros(len(T), bool)
    for i, t in enumerate(transforms):
        if t is not None:
            T[i], ok[i] = t, True
    t = T[pid]
    x, y = uv_cm[..., 0], uv_cm[..., 1]
    out = np.stack([t[..., 0] * x + t[..., 1] * y + t[..., 2], t[..., 3] * x + t[..., 4] * y + t[..., 5]], -1)
    out[~ok[pid]] = 0
    return out.astype(np.float32), int((~ok[pid]).sum())
