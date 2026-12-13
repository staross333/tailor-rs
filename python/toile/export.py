"""Export tab: the dressed character as a .blend, written by Blender itself (run headless on `blender_export.py`).

The simulation worker gathers everything on its thread (the Rust objects live there) into an .npz: garment mesh (game
quads or simulation triangles) on the rest-pose drape, UVs (pattern cm), materials per piece, body, rig (joints, bind
matrices, skin weights), an animation clip (skinning matrices) and, optionally, the recorded cloth frames. Blender turns it
into objects in `blender_export.py`.

Blender is found from (in order): the saved path (config.json), $TOILE_BLENDER / $BLENDER, PATH, the Windows uninstall
registry, the usual install folders. When none works the page asks for the path (POST /api/blender) and it is saved."""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from .config import load_config, save_config, toile_dir

SCRIPT = os.path.join(os.path.dirname(__file__), "blender_export.py")
SKIN_RGB = (0.851, 0.663, 0.553)          # the body colour of the 3D view
GAME_LIFT = 0.004                         # m: the unskinned game mesh sits this far out along its normals (as in the view)


# ------------------------------------------------------------------------------------------------ Blender lookup
_versions: dict = {}                      # (path, mtime) -> version: running Blender takes a second or two


def blender_version(path: str) -> str | None:
    """'Blender 5.2.0' when `path` runs as Blender, else None."""
    if not path or not os.path.isfile(path):
        return None
    key = (path, os.path.getmtime(path))
    if key not in _versions:
        _versions[key] = _probe(path)
    return _versions[key]


def _probe(path: str) -> str | None:
    try:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        out = subprocess.run([path, "-b", "--factory-startup", "--version"], capture_output=True, text=True, timeout=60,
                             creationflags=flags).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if line.startswith("Blender "):
            return line.strip()
    return None


def _registry_candidates() -> list[str]:
    if sys.platform != "win32":
        return []
    import winreg
    out = []
    for root, sub in ((winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
                      (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
                      (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall")):
        try:
            key = winreg.OpenKey(root, sub)
        except OSError:
            continue
        with key:
            for i in range(winreg.QueryInfoKey(key)[0]):
                try:
                    with winreg.OpenKey(key, winreg.EnumKey(key, i)) as k:
                        name = winreg.QueryValueEx(k, "DisplayName")[0]
                        if "blender" not in str(name).lower():
                            continue
                        loc = winreg.QueryValueEx(k, "InstallLocation")[0]
                        out.append(os.path.join(loc, "blender.exe"))
                except OSError:
                    continue
    return out


def _folder_candidates() -> list[str]:
    if sys.platform == "win32":
        pats = []
        for drive in "CDEFG":
            for pf in ("Program Files", "Program Files (x86)"):
                pats.append(rf"{drive}:\{pf}\Blender Foundation\Blender*\blender.exe")
                pats.append(rf"{drive}:\{pf}\Steam\steamapps\common\Blender\blender.exe")
        found = [p for pat in pats for p in glob.glob(pat)]
    elif sys.platform == "darwin":
        found = glob.glob("/Applications/Blender*.app/Contents/MacOS/Blender")
    else:
        found = glob.glob("/opt/blender*/blender") + glob.glob(os.path.expanduser("~/blender*/blender"))
    return sorted(found, reverse=True)          # "Blender 5.2" before "Blender 4.2"


def find_blender() -> dict:
    """{path, version, source}; path None when no Blender was found."""
    cfg = load_config().get("blender")
    tries = [(cfg, "saved")] if cfg else []
    tries += [(os.environ.get(k), "env " + k) for k in ("TOILE_BLENDER", "BLENDER") if os.environ.get(k)]
    w = shutil.which("blender")
    if w:
        tries.append((w, "PATH"))
    tries += [(p, "registry") for p in _registry_candidates()] + [(p, "install folder") for p in _folder_candidates()]
    seen = set()
    for p, src in tries:
        if not p or p in seen or not os.path.isfile(p):
            continue
        seen.add(p)
        v = blender_version(p)
        if v:
            return {"path": p, "version": v, "source": src}
    return {"path": None, "version": None, "source": None}


def set_blender(path: str) -> dict:
    path = os.path.normpath(os.path.expandvars(os.path.expanduser(path.strip().strip('"'))))
    if os.path.isdir(path):                     # the install folder is fine too
        for exe in ("blender.exe", "blender", "Contents/MacOS/Blender"):
            if os.path.isfile(os.path.join(path, exe)):
                path = os.path.join(path, exe)
                break
    v = blender_version(path)
    if not v:
        raise ValueError(f"not a Blender executable: {path}")
    cfg = load_config()
    cfg["blender"] = path
    save_config(cfg)
    return {"path": path, "version": v, "source": "saved"}


def default_dir() -> str:
    return toile_dir()


# ------------------------------------------------------------------------------------------------ data
def _vertex_normals(p: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _weld_map(pairs: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    """Seam welding: (n,) new index of every vertex (the connected components of the seam pairs, a corner shared by
    3+ pieces included) and the new vertex count. New indices follow the first vertex of each component."""
    lab = np.arange(n)
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    while len(pairs):
        m = np.minimum(lab[pairs[:, 0]], lab[pairs[:, 1]])
        new = lab.copy()
        np.minimum.at(new, pairs[:, 0], m)
        np.minimum.at(new, pairs[:, 1], m)
        new = new[new]
        if (new == lab).all():
            break
        lab = new
    roots, rep = np.unique(lab, return_inverse=True)
    return rep.astype(np.int64), len(roots)


def _weld_mean(a: np.ndarray, rep: np.ndarray, m: int) -> np.ndarray:
    """Average of the welded vertices (axis -2 of `a` is the vertex axis: (n, 3) positions or (F, n, 3) frames)."""
    a = np.moveaxis(np.asarray(a, np.float64), -2, 0)
    out = np.zeros((m,) + a.shape[1:])
    np.add.at(out, rep, a)
    out /= np.bincount(rep, minlength=m).reshape((m,) + (1,) * (a.ndim - 1))
    return np.moveaxis(out, 0, -2).astype(np.float32)


def _bind_weights(pts: np.ndarray, pkg: dict, nearest_vertex) -> tuple[np.ndarray, np.ndarray]:
    """Top-4 skin weights of the body surface under each point (garments without a Retopo skin)."""
    from . import skin as skin_mod
    W = skin_mod.surface_weights(pts, pkg["verts"], pkg["tris"].astype(np.int64), pkg["weights"].astype(np.float32), nearest_vertex)
    jidx, jw, _ = skin_mod.top_k(W)
    return np.asarray(jidx, np.int32), np.asarray(jw, np.float32)


def _materials(opts: dict, n_pieces: int) -> tuple[list, np.ndarray]:
    """Materials (name, sRGB 0..1, roughness, and the fabric tile when one is chosen) and the material index of every
    global piece: opts.materials = the page's list, opts.piece_materials[global piece] = index into it or null;
    material 0 = "Fabric" for the pieces left blank. Same table as the Material tab bake (toile.bake)."""
    from . import bake
    return bake.material_table(opts.get("materials"), opts.get("piece_materials"), n_pieces)


def helper_pieces(ginfo: list) -> np.ndarray:
    """Per global piece of a GarmentSet (garment_info()): True for helper pieces (clear straps: simulated, not exported)."""
    return np.array([bool(h) for g in ginfo for h in (g.get("piece_helper") or [False] * len(g["pieces"]))] or [False],
                    dtype=bool)


def gather(w, opts: dict, nearest_vertex, get_entry, get_clip, build_cached) -> tuple[dict, dict]:
    """Arrays + meta for blender_export.py, from a SimWorker `w` (called on its thread)."""
    from . import retopo as rt_mod
    if w.sim is None:
        raise ValueError("drape the garments first (Tailor tab, Simulate)")
    r = w.rec
    if r is not None and not r["done"]:
        raise ValueError("a recording is running: wait for it to finish")
    ent = get_entry(w.job)
    pkg = ent["pkg"]
    gs, meta_b = build_cached(w.req)
    drape = r["x0"] if r is not None else np.asarray(w.sim.positions(), np.float32)
    ginfo = gs.garment_info()
    n_pieces = sum(len(g["pieces"]) for g in ginfo)
    arrays, meta = {}, {"garments": [{"id": g["id"], "name": g["name"]} for g in ginfo], "warnings": []}

    # ---- garment mesh
    rig = bool(opts.get("rig", True))
    sk = getattr(w, "skin", None)
    mesh_kind = opts.get("mesh", "game")
    if mesh_kind == "game":
        sp = rt_mod.spec(opts, gs)
        # the skin's game mesh when it was made from the same settings (the key leaves out what body pieces ignore)
        skin_ok = sk is not None and sk["rec"] is r and r is not None and sk.get("key") == sp["key"]
        rt = sk["rt"] if skin_ok else rt_mod.build(gs, sp, drape, pkg, nearest_vertex, helper_pieces(gs.garment_info()))
        idx, bary = rt.locator()
        idx, bary = np.asarray(idx, np.int64), np.asarray(bary, np.float32)
        tris = np.asarray(rt.tris(), np.int64)
        quads = np.asarray(rt.quads(), np.int64)
        if skin_ok:
            pos = sk["sk"]["bind"].astype(np.float32)
            jidx, jw = sk["sk"]["jidx"], sk["sk"]["jw"]
        else:
            pos = (drape[idx] * bary[:, :, None]).sum(1).astype(np.float32)
            pos = pos + _vertex_normals(pos, tris) * GAME_LIFT
            jidx = jw = None
        # quads in the winding of their triangles (2 per quad, outward normals)
        p = pos
        nq = np.cross(p[quads[:, 2]] - p[quads[:, 0]], p[quads[:, 3]] - p[quads[:, 1]])
        t0 = tris[0::2]
        nt = np.cross(p[t0[:, 1]] - p[t0[:, 0]], p[t0[:, 2]] - p[t0[:, 0]])
        flip = (nq * nt).sum(1) < 0
        quads[flip] = quads[flip][:, ::-1]
        faces, corners = quads.astype(np.int32), 4
        uv = np.asarray(rt.uv(), np.float32)
        pid = np.asarray(rt.piece_ids(), np.int64)
        gid = np.asarray(rt.garment_ids(), np.int32)
        meta["skinned_in_retopo"] = bool(skin_ok)
        loc = (idx, bary, tris)
        seam_pairs = np.asarray(rt.seam_pairs(), np.int64)
    else:
        pos = drape.astype(np.float32)
        faces, corners = np.asarray(gs.tris(), np.int32), 3
        uv = np.asarray(gs.uv(), np.float32)
        pid = np.asarray(gs.piece_ids(), np.int64)
        gid = np.asarray(gs.garment_ids(), np.int32)
        jidx = jw = None
        loc = None
        sk = None
        seam_pairs = np.asarray(gs.seam_pairs(), np.int64)
    # per face / per corner data before welding (the UVs stay split along the seams)
    mats, piece_mat = _materials(opts, n_pieces)
    fmat = piece_mat[pid[faces[:, 0]]].astype(np.int32)
    fhelper = helper_pieces(ginfo)[pid[faces[:, 0]]]       # clear straps etc.: simulated, never exported
    fgid = gid[faces[:, 0]].astype(np.int32)
    cuv = (uv[faces] / 100.0).reshape(-1, 2).astype(np.float32)
    # Material tab bake: the atlas uv of every corner through the per piece transforms (baked on the sim mesh, valid for
    # any mesh of the same pieces); the page sends it only while it matches the materials
    bk = opts.get("bake") or None
    if bk:
        from . import bake as bake_mod
        files = bake_mod.bake_files(str(bk.get("id") or ""))
        tr = bk.get("transforms") or []
        if files is None or len(tr) < n_pieces:
            meta["warnings"].append("baked textures not found or not for these pieces: tiled fabric materials instead")
        else:
            auv, missing = bake_mod.atlas_uv(uv[faces].astype(np.float64), pid[faces], tr)
            if missing:
                meta["warnings"].append(f"{missing} corners on pieces outside the bake")
            arrays["g_cuv_atlas"] = auv.reshape(-1, 2)
            meta["bake"] = files
    # weld the seams: both sides of every seam pair become one vertex (positions averaged), a seamless surface
    weld = None
    if opts.get("weld", True) and len(seam_pairs):
        rep, m = _weld_map(seam_pairs, len(pos))
        if jidx is not None:                        # weights of the first vertex of each group (the sides agree closely)
            first = np.unique(rep, return_index=True)[1]
            jidx, jw = np.asarray(jidx)[first], np.asarray(jw)[first]
        meta["welded"] = int(len(pos) - m)
        pos = _weld_mean(pos, rep, m)
        faces = rep[faces].astype(np.int32)
        weld = (rep, m)
    # helper pieces out: their faces, then the vertices nothing uses any more (a welded seam vertex shared with a
    # kept piece stays)
    vkeep = None
    if fhelper.any():
        keep = ~fhelper
        faces, fmat, fgid = faces[keep], fmat[keep], fgid[keep]
        cuv = cuv.reshape(-1, corners, 2)[keep].reshape(-1, 2)
        if "g_cuv_atlas" in arrays:
            arrays["g_cuv_atlas"] = arrays["g_cuv_atlas"].reshape(-1, corners, 2)[keep].reshape(-1, 2)
        vkeep = np.unique(faces)
        remap = np.full(len(pos), -1, np.int64)
        remap[vkeep] = np.arange(len(vkeep))
        pos, faces = pos[vkeep], remap[faces].astype(np.int32)
        if jidx is not None:
            jidx, jw = np.asarray(jidx)[vkeep], np.asarray(jw)[vkeep]
        meta["helper_faces_removed"] = int(fhelper.sum())
    if rig and jidx is None:
        jidx, jw = _bind_weights(pos, pkg, nearest_vertex)
    arrays.update({"g_pos": pos, "g_faces": faces, "g_cuv": cuv, "g_fmat": fmat, "g_gid": fgid})
    if rig:
        arrays.update({"g_jidx": np.asarray(jidx, np.int32), "g_jw": np.asarray(jw, np.float32)})
    meta.update({"mesh": mesh_kind, "corners": corners, "materials": mats})

    # ---- body + rig
    # base = somax-char's own .blend of the job: its LOD0 (= the package mesh, same vertex order), textures, eyes, hair and
    # skeleton (= the package joints and bind) are kept; Blender opens it and adds the garments
    base = None
    if opts.get("base", True):
        from . import soma_io
        base = soma_io.character_blend(w.job)
        if base is None:
            meta["warnings"].append("no .blend in the export folder of the job: body rebuilt without textures, eyes or hair")
    if base is not None:
        meta["base_blend"] = base
        meta["keep_lods"] = bool(opts.get("keep_lods", False))
    if opts.get("body", True):
        if base is None:
            arrays["b_pos"] = pkg["verts"].astype(np.float32)
            arrays["b_tris"] = pkg["tris"].astype(np.int32)
            if rig:
                arrays["b_w"] = pkg["weights"].astype(np.float32)
        if opts.get("hide_body") and mesh_kind == "game" and meta.get("skinned_in_retopo") and len(sk["sk"].get("hide", [])):
            from . import skin as skin_mod
            off = opts.get("hide_margin_cm")
            off = skin_mod.HIDE_OFFSET if off is None else float(off) / 100
            arrays["b_hide"] = skin_mod.hide_offset(sk["sk"]["hide"], pkg["verts"], pkg["tris"], off).astype(np.uint8)
        elif opts.get("hide_body"):
            meta["warnings"].append("body kept whole: hiding it under the clothes needs the game mesh skinned (Retopo tab)")
    meta["body"] = bool(opts.get("body", True))
    if rig:
        par = np.asarray(pkg["parents"], np.int32).copy()
        par[(par < 0) | (par == np.arange(len(par)))] = -1          # the package's root is its own parent
        arrays["j_parents"] = par
        arrays["j_bind"] = pkg["bind_world"].astype(np.float32)
        meta["joints"] = list(pkg["joint_names"])
    meta["skin_rgb"] = list(SKIN_RGB)

    # ---- animation
    clip = opts.get("clip") or ""
    baked = bool(opts.get("baked")) and bool(clip)
    if clip and rig:
        in_place = bool(opts.get("in_place", True))
        c = get_clip(w.job, clip, in_place)
        mats_clip = c["mats"]
        if baked:
            if r is None or r["clip"] != clip or bool(r["in_place"]) != in_place or not r["frames"]:
                raise ValueError(f"baked cloth needs a recording of {clip}{' (in place)' if in_place else ''} (Animate tab)")
            n = len(drape)
            F = min(len(r["frames"]), len(mats_clip))
            frames = np.stack([np.frombuffer(r["frames"][f], "<f4", count=n * 3).reshape(n, 3) for f in range(F)])
            if loc is not None:
                li, lb, lt = loc
                frames = np.stack([(fr[li] * lb[:, :, None]).sum(1) for fr in frames])
                frames = np.stack([fr + _vertex_normals(fr, lt) * GAME_LIFT for fr in frames])
            if weld is not None:
                frames = _weld_mean(frames, *weld)
            if vkeep is not None:
                frames = frames[:, vkeep]
            arrays["g_frames"] = frames.astype(np.float32)
            mats_clip = mats_clip[:F]
        arrays["a_skin"] = np.asarray(mats_clip, np.float32)
        meta.update({"clip": clip, "in_place": in_place, "fps": float(c["fps"]), "baked": baked})
    elif clip:
        meta["warnings"].append("no animation: it needs the rig")
    return arrays, meta


def write_blend(blender: str, arrays: dict, meta: dict, out_path: str, timeout: float = 600) -> dict:
    """Run Blender headless on the gathered data. Returns {path, ms, log}; raises RuntimeError with Blender's output."""
    out_path = os.path.abspath(os.path.expanduser(out_path))
    if not out_path.lower().endswith(".blend"):
        out_path += ".blend"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fd, npz = tempfile.mkstemp(prefix="toile_export_", suffix=".npz")
    os.close(fd)
    t0 = time.perf_counter()
    try:
        np.savez(npz, meta=np.array(json.dumps(meta)), **arrays)
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        base = [meta["base_blend"]] if meta.get("base_blend") else []      # opened first: the script adds to it
        p = subprocess.run([blender, "-b", "--factory-startup", "-noaudio", *base, "--python-exit-code", "1",
                            "--python", SCRIPT, "--", npz, out_path],
                           capture_output=True, text=True, timeout=timeout, creationflags=flags)
        log = (p.stdout or "") + (p.stderr or "")
        if p.returncode != 0 or not os.path.isfile(out_path):
            tail = "\n".join(log.strip().splitlines()[-12:])
            raise RuntimeError(f"Blender failed (exit {p.returncode}):\n{tail}")
    finally:
        try:
            os.remove(npz)
        except OSError:
            pass
    return {"path": out_path, "ms": (time.perf_counter() - t0) * 1000, "log": log[-4000:]}


def reveal(path: str) -> None:
    """Show the file in the OS file browser."""
    path = os.path.abspath(path)
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", path])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", path])
    else:
        subprocess.Popen(["xdg-open", os.path.dirname(path)])


def open_in_blender(blender: str, path: str) -> None:
    subprocess.Popen([blender, os.path.abspath(path)])
