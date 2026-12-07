"""Read somax-char jobs (jobs/<id>/fit/package.npz)."""
from __future__ import annotations

import json
import os

import numpy as np

import tailor_rs

from .config import load_config, save_config

# somax-char checkout: the path set in the page (config.json "somax"), else env SOMAX_CHAR, else a "somax-char" folder next
# to this repo / install folder. Its jobs: env SOMA_JOBS (when no path was set in the page), else <somax-char>/jobs.
DEFAULT_SOMAX = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "somax-char"))


def somax_root() -> str:
    return load_config().get("somax") or os.environ.get("SOMAX_CHAR") or DEFAULT_SOMAX


def jobs_root() -> str:
    if not load_config().get("somax") and os.environ.get("SOMA_JOBS"):
        return os.environ["SOMA_JOBS"]
    return os.path.join(somax_root(), "jobs")


def anim_dir() -> str:
    return os.path.join(somax_root(), "data", "anims")


def somax_info() -> dict:
    """{path, jobs_dir, source, ok}: ok = the jobs folder exists."""
    saved = load_config().get("somax")
    src = "saved" if saved else "env SOMAX_CHAR" if os.environ.get("SOMAX_CHAR") else "default"
    jr = jobs_root()
    return {"path": somax_root(), "jobs_dir": jr, "source": src, "ok": os.path.isdir(jr)}


def set_somax(path: str) -> dict:
    """Save the somax-char folder (the checkout, or its jobs folder). Empty = back to the default."""
    path = path.strip().strip('"')
    cfg = load_config()
    if not path:
        cfg.pop("somax", None)
    else:
        path = os.path.normpath(os.path.expandvars(os.path.expanduser(path)))
        if os.path.basename(path).lower() == "jobs" and not os.path.isdir(os.path.join(path, "jobs")):
            path = os.path.dirname(path)            # the jobs folder itself was given
        if not os.path.isdir(os.path.join(path, "jobs")):
            raise ValueError(f"no jobs folder in {path}")
        cfg["somax"] = path
    save_config(cfg)
    global _anim_mod
    _anim_mod = None
    return somax_info()


def list_jobs(root: str | None = None) -> list[dict]:
    """Jobs that have a fit/package.npz. Newest first."""
    root = root or jobs_root()
    out = []
    if not os.path.isdir(root):
        return out
    for jid in os.listdir(root):
        pkg = os.path.join(root, jid, "fit", "package.npz")
        if not os.path.isfile(pkg):
            continue
        scan_name = ""
        jj = os.path.join(root, jid, "job.json")
        if os.path.isfile(jj):
            try:
                with open(jj, "r", encoding="utf-8") as f:
                    scan_name = json.load(f).get("scan_name", "") or ""
            except (OSError, ValueError):
                pass
        out.append({"id": jid, "scan_name": scan_name, "mtime": os.path.getmtime(pkg)})
    out.sort(key=lambda j: -j["mtime"])
    for j in out:
        del j["mtime"]
    return out


def load_body(job_id: str, lod: str = "mid", root: str | None = None) -> dict:
    """Rest body mesh: verts (V,3) f32, tris (T,3) u32, normals (V,3) f32, joint_names.

    npz layout: `{lod}_fvi` is a flat int32 vertex-index list, `{lod}_fvc` the int32 vertex count per face.
    """
    if os.sep in job_id or "/" in job_id or ".." in job_id:
        raise ValueError("bad job id")
    pkg = os.path.join(root or jobs_root(), job_id, "fit", "package.npz")
    with np.load(pkg, allow_pickle=False) as z:
        verts = np.ascontiguousarray(z[f"{lod}_verts"], dtype=np.float32)
        fvi = np.ascontiguousarray(z[f"{lod}_fvi"]).ravel()
        fvc = np.ascontiguousarray(z[f"{lod}_fvc"]).ravel()
        joint_names = [str(s) for s in z["joint_names"]]
    idx = tailor_rs.triangulate_polys(fvi, fvc)
    normals = tailor_rs.vertex_normals(verts, idx)
    return {
        "verts": verts,
        "tris": idx.reshape(-1, 3),
        "normals": normals,
        "joint_names": joint_names,
    }


# ------------------------------------------------------------------------------------------------ M1: skinning

def _check_job(job_id: str) -> None:
    if not job_id or os.sep in job_id or "/" in job_id or ".." in job_id:
        raise ValueError("bad job id")


def load_package(job_id: str, lod: str = "mid", root: str | None = None) -> dict:
    """Everything the Rust `Body` needs: rest verts (V,3) f32, tris (T,3) u32, joint_names, parents,
    dense weights (V,J) f32, bind_world (J,4,4) f32 (column vectors, metres, Y-up, +Z forward, left = +x)."""
    _check_job(job_id)
    pkg = os.path.join(root or jobs_root(), job_id, "fit", "package.npz")
    with np.load(pkg, allow_pickle=False) as z:
        verts = np.ascontiguousarray(z[f"{lod}_verts"], dtype=np.float32)
        fvi = np.ascontiguousarray(z[f"{lod}_fvi"]).ravel()
        fvc = np.ascontiguousarray(z[f"{lod}_fvc"]).ravel()
        weights = np.ascontiguousarray(z[f"{lod}_weights"], dtype=np.float32)
        joint_names = [str(s) for s in z["joint_names"]]
        parents = np.asarray(z["parents"], dtype=np.int32)
        bind_world = np.ascontiguousarray(z["bind_world"], dtype=np.float32)
    tris = tailor_rs.triangulate_polys(fvi, fvc).reshape(-1, 3)
    return {
        "verts": verts,
        "tris": tris,
        "joint_names": joint_names,
        "parents": parents,
        "weights": weights,
        "bind_world": bind_world,
    }


def character_blend(job_id: str, root: str | None = None) -> str | None:
    """somax-char's own export of the job (jobs/<id>/export/Character.blend: LOD0..2 with textures, eyes, hair, skeleton,
    clip actions), None when the job has none. Its LOD0 is the package's `mid` mesh, vertex for vertex."""
    _check_job(job_id)
    p = os.path.join(root or jobs_root(), job_id, "export", "Character.blend")
    return p if os.path.isfile(p) else None


def make_body(pkg: dict):
    """tailor_rs.Body from a load_package() dict."""
    return tailor_rs.Body(pkg["verts"], pkg["tris"], pkg["joint_names"], pkg["weights"], pkg["bind_world"])


# BVH clips: the pure-numpy `clip_world` of somax-char (scripts/anim_bvh.py), loaded from its file so that the
# somax-char scripts directory does not have to be on sys.path (no name clashes).
_anim_mod = None


def _anim_bvh():
    global _anim_mod
    if _anim_mod is None:
        import importlib.util

        path = os.path.join(somax_root(), "scripts", "anim_bvh.py")
        spec = importlib.util.spec_from_file_location("somax_anim_bvh", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _anim_mod = mod
    return _anim_mod


def list_clips(folder: str | None = None) -> list[str]:
    folder = folder or anim_dir()
    if not os.path.isdir(folder):
        return []
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(folder) if f.lower().endswith(".bvh"))
    first = [c for c in ("idle", "walk", "dance") if c in names]
    return first + [c for c in names if c not in first]


def load_clip(job_id: str, clip: str, in_place: bool = False, fps: int = 30, pkg: dict | None = None):
    """Skinning matrices (F,J,4,4) f32 = joint world @ inverse(bind_world) (column vectors) and the clip fps.
    `pkg` = an already loaded load_package() dict (saves reading the npz again)."""
    if pkg is None:
        pkg = load_package(job_id)
    if clip not in list_clips():
        raise ValueError(f"unknown clip {clip!r}")
    bw = pkg["bind_world"].astype(np.float64)
    world, out_fps = _anim_bvh().clip_world(
        os.path.join(anim_dir(), clip + ".bvh"), bw, pkg["joint_names"], fps=fps, in_place=in_place
    )
    skin = world @ np.linalg.inv(bw)[None]
    return np.ascontiguousarray(skin, dtype=np.float32), float(out_fps)
