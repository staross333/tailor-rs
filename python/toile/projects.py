"""Projects: everything the page sets up for one dressed body, kept in <projects folder>/<name>/ (default
<app folder>/jobs/<name>/, i.e. tailor-rs/jobs; config.json "projects" overrides it) and reloaded from the Tailor tab.

    project.json   the page state: body (somax-char job id), garments (preset, sizes, shape edits), mesh, simulation,
                   animation, retopo, material and export settings (written by the page, see web/project.js)
    sim.npz        the cloth as last saved: particle positions, phase, the garment request they belong to
    rec.npz        the cloth recording over a clip (drape it started from, every recorded frame, motion vs skinning)
    <name>.blend   the default export path
"""
from __future__ import annotations

import json
import os
import re
import time

import numpy as np

from .config import load_config, save_config

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}$")


# the app folder (tailor-rs checkout / install folder: the one holding web/, as server.WEB_DIR)
APP_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))


def projects_root() -> str:
    return load_config().get("projects") or os.path.join(APP_DIR, "jobs")


def set_projects_root(path: str) -> str:
    path = path.strip().strip('"')
    cfg = load_config()
    if path:
        cfg["projects"] = os.path.normpath(os.path.expandvars(os.path.expanduser(path)))
    else:
        cfg.pop("projects", None)
    save_config(cfg)
    return projects_root()


def check_name(name: str) -> str:
    name = (name or "").strip()
    if not _NAME.match(name) or name.endswith(".") or ".." in name:
        raise ValueError("project name: letters, digits, space, _ . - (up to 64, no leading dot)")
    return name


def project_dir(name: str) -> str:
    return os.path.join(projects_root(), check_name(name))


def list_projects() -> list[dict]:
    """Projects (folders with a project.json), newest first."""
    root = projects_root()
    out = []
    if not os.path.isdir(root):
        return out
    for n in os.listdir(root):
        pj = os.path.join(root, n, "project.json")
        if not _NAME.match(n) or not os.path.isfile(pj):
            continue
        try:
            with open(pj, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        gs = d.get("garments") or []
        if isinstance(gs, dict):   # older projects: {top|bottom|feet: garment or null}
            gs = list(gs.values())
        out.append({"name": n, "job": d.get("job"), "scan_name": d.get("scan_name", ""),
                    "garments": [g.get("preset") for g in gs if isinstance(g, dict) and g.get("preset")],
                    "modified": os.path.getmtime(pj),
                    "sim": os.path.isfile(os.path.join(root, n, "sim.npz")),
                    "rec": os.path.isfile(os.path.join(root, n, "rec.npz"))})
    out.sort(key=lambda p: -p["modified"])
    return out


def load(name: str) -> dict:
    with open(os.path.join(project_dir(name), "project.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _replace(tmp: str, dst: str) -> None:
    for i in range(5):                      # Windows: a reader may hold the old file for a moment
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            time.sleep(0.05 * (i + 1))
    os.replace(tmp, dst)


def save(name: str, data: dict) -> dict:
    d = project_dir(name)
    os.makedirs(d, exist_ok=True)
    data = {**data, "name": check_name(name), "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = os.path.join(d, "project.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    _replace(tmp, os.path.join(d, "project.json"))
    return {"name": data["name"], "dir": d}


def _write_npz(path: str, **arrays) -> None:
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **arrays)
    _replace(tmp, path)


# ------------------------------------------------------------------------------------------------ simulation state
def save_sim(name: str, x: np.ndarray, info: dict) -> None:
    """The cloth positions (N,3) and {phase, req_key, particles, ...} of the simulation."""
    d = project_dir(name)
    os.makedirs(d, exist_ok=True)
    _write_npz(os.path.join(d, "sim.npz"), x=np.asarray(x, np.float32), meta=np.array(json.dumps(info)))


def load_sim(name: str) -> tuple[np.ndarray, dict] | None:
    p = os.path.join(project_dir(name), "sim.npz")
    if not os.path.isfile(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        return np.array(z["x"]), json.loads(str(z["meta"]))


def save_rec(name: str, r: dict | None) -> None:
    """A finished recording (the worker's rec dict), or None = there is none (drop the file)."""
    p = os.path.join(project_dir(name), "rec.npz")
    if r is None:
        if os.path.isfile(p):
            os.remove(p)
        return
    frames = np.stack([np.frombuffer(b, np.uint8) for b in r["frames"]]) if r["frames"] else np.zeros((0, 0), np.uint8)
    meta = {k: r.get(k) for k in ("clip", "in_place", "lead", "keys", "layers", "fps", "start_phase")}
    arrays = {"x0": np.asarray(r["x0"], np.float32), "frames": frames, "meta": np.array(json.dumps(meta))}
    if r.get("dev") is not None:
        arrays["dev"] = np.asarray(r["dev"], np.float32)
    _write_npz(p, **arrays)


def load_rec(name: str) -> dict | None:
    """A recording in the worker's rec dict layout (done), or None."""
    p = os.path.join(project_dir(name), "rec.npz")
    if not os.path.isfile(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        frames = [bytes(f) for f in z["frames"]]
        r = {**meta, "x0": np.array(z["x0"]), "frames": frames, "k": max(0, meta.get("keys", 1) - 1), "sdf": None,
             "done": True, "t0": time.perf_counter()}
        if "dev" in z.files:
            r["dev"] = np.array(z["dev"])
    return r
