"""M6 Retopo: game topology (quad planes on the flat pattern pieces) of a built + arranged GarmentSet, bound to the
simulation mesh by a barycentric locator so the client can pose it from any cloth positions (live sim, recorded
playback) without a server round trip.

Per piece settings (the Retopo tab's piece menus): each piece takes the default topology or its own (quad planes / body
topology), and for quad planes its own mesh size and horizontal / vertical resolution. `spec()` turns the request
fields into one resolved description, `build()` makes the game mesh from it; pieces of different topologies are made
separately and joined (`_merge`), their shared seams are not welded."""
from __future__ import annotations

import json
import struct
import time

import numpy as np

SPACING_RANGE = (1.0, 8.0)   # cm (base size x scale)
PIECE_RANGE = (0.5, 20.0)    # cm: per piece edge along x / y
RES_RANGE = (0.25, 4.0)      # per piece resolution factors


def _pad4(b: bytes) -> bytes:
    return b + b" " * (-len(b) % 4)


TOPOLOGIES = ("quad", "body")


def spec(opts: dict, gs) -> dict:
    """Resolved game mesh description from request fields: retopo_spacing (base cm, 2.5), retopo_scale (x all sizes),
    retopo_topo (default topology), retopo_pieces ([per garment index] {piece id: {topo, size (cm, before the scale),
    rx, ry (resolution factors along pattern x / y)}}). -> {spacing_cm, topo: per global piece, res: per garment
    [(hx, hy)] cm, key: compares two builds}."""
    base = float(opts.get("retopo_spacing", 2.5) or 2.5)
    scale = float(opts.get("retopo_scale", 1.0) or 1.0)
    dflt = opts.get("retopo_topo", "quad")
    if dflt not in TOPOLOGIES:
        raise ValueError(f"retopo topology must be one of {TOPOLOGIES}")
    spacing = base * scale
    if not SPACING_RANGE[0] <= spacing <= SPACING_RANGE[1]:
        raise ValueError(f"game mesh size {spacing:.2f} cm out of {SPACING_RANGE[0]}..{SPACING_RANGE[1]} cm")
    per = opts.get("retopo_pieces") or []
    topo, res = [], []
    clamp = lambda x, r: min(max(float(x), r[0]), r[1])
    for gi, g in enumerate(gs.garment_info()):
        gp = per[gi] if gi < len(per) and isinstance(per[gi], dict) else {}
        rg = []
        for pid in g["pieces"]:
            o = gp.get(pid) or {}
            t = o.get("topo") or dflt
            if t not in TOPOLOGIES:
                t = dflt
            size = clamp(o.get("size") or base, (0.5, 10.0)) * scale
            rx, ry = clamp(o.get("rx") or 1.0, RES_RANGE), clamp(o.get("ry") or 1.0, RES_RANGE)
            topo.append(t)
            rg.append((clamp(size / rx, PIECE_RANGE), clamp(size / ry, PIECE_RANGE)))
        res.append(rg)
    # the key: what the mesh depends on (a body piece does not depend on the sizes)
    kp = [t if t == "body" else [t, round(x, 4), round(y, 4)]
          for t, (x, y) in zip(topo, (r for rg in res for r in rg))]
    key = json.dumps({"s": round(spacing, 4), "p": kp}) if "quad" in topo else json.dumps({"p": kp})
    return {"spacing_cm": spacing, "topo": topo, "res": res, "key": key, "default": dflt}


def build(gs, sp: dict, drape=None, pkg=None, nearest_vertex=None, helper=None):
    """Game mesh -> Retopo (raises ValueError) for the resolved spec `sp` (`spec()`). Quad pieces: quad planes on the
    flat pieces (`GarmentSet.retopo`); body pieces: the body's own quads under the cloth (`bodytopo.build`, needs the
    drape on the rest pose and the body package)."""
    topo = sp["topo"]
    body = np.array([t == "body" for t in topo], bool)
    if not body.any():
        return _quads(gs, sp)
    from . import bodytopo
    if not hasattr(gs, "retopo_from_arrays"):
        raise ValueError("body topology needs a newer native module (tailor_rs): close the app and reinstall it "
                         "(maturin develop), then restart")
    if drape is None:
        raise ValueError("body topology: drape the garments first (Tailor tab, Simulate)")
    if body.all():
        return bodytopo.build(gs, drape, pkg, nearest_vertex, helper)
    rb = bodytopo.build(gs, drape, pkg, nearest_vertex, helper, only=body)
    rq = _quads(gs, sp)
    return _merge(gs, rq, rb, body, drape)


def _quads(gs, sp: dict):
    """Quad planes with the per piece sizes. An older native module (no per piece sizes) still builds when every piece
    uses the panel's size."""
    try:
        return gs.retopo(sp["spacing_cm"], sp["res"])
    except TypeError:
        s = sp["spacing_cm"]
        if all(abs(x - s) < 1e-6 and abs(y - s) < 1e-6 for rg in sp["res"] for x, y in rg):
            return gs.retopo(s)
        raise ValueError("per piece mesh sizes need the new native module (tailor_rs): close the app, reinstall it "
                         "(maturin develop), then restart")


def _arrays(rt) -> dict:
    idx, bary = rt.locator()
    return {"pat": np.asarray(rt.uv(), np.float32), "piece": np.asarray(rt.piece_ids(), np.int64),
            "g": np.asarray(rt.garment_ids(), np.int64), "quads": np.asarray(rt.quads(), np.int64).reshape(-1, 4),
            "patch": np.asarray(rt.patch_id(), np.int64), "seams": np.asarray(rt.seam_pairs(), np.int64).reshape(-1, 2),
            "idx": np.asarray(idx, np.int64), "bary": np.asarray(bary, np.float32)}


def _merge(gs, rq, rb, body: np.ndarray, drape) -> object:
    """One Retopo from the quad pieces of `rq` and the body pieces of `rb` (`body`: per global piece). Vertices and
    quads grouped by garment, then by piece (what `retopo_from_arrays` and the layout need)."""
    ginfo = gs.garment_info()
    poff = np.cumsum([0] + [len(g["pieces"]) for g in ginfo])
    A, B = _arrays(rq), _arrays(rb)
    # global patch ids of the body part after the quad ones (colours only)
    B["patch"] = B["patch"] + (int(A["patch"].max()) + 1 if len(A["patch"]) else 0)
    out = {k: [] for k in ("pat", "piece", "g", "quads", "patch", "qg", "seams", "idx", "bary")}
    m_off = 0
    for gi in range(len(ginfo)):
        for p in range(int(poff[gi]), int(poff[gi + 1])):
            S = B if body[p] else A
            vs = np.nonzero(S["piece"] == p)[0]
            if not len(vs):
                continue
            remap = np.full(len(S["pat"]), -1, np.int64)
            remap[vs] = np.arange(len(vs)) + m_off
            qk = np.nonzero(S["piece"][S["quads"][:, 0]] == p)[0]
            out["pat"].append(S["pat"][vs])
            out["piece"].append(np.full(len(vs), p - poff[gi]))
            out["g"].append(np.full(len(vs), gi))
            out["idx"].append(S["idx"][vs])
            out["bary"].append(S["bary"][vs])
            out["quads"].append(remap[S["quads"][qk]])
            out["patch"].append(S["patch"][qk])
            out["qg"].append(np.full(len(qk), gi))
            S.setdefault("remaps", []).append(remap)
            m_off += len(vs)
    # seams inside each source whose two ends were kept
    for S in (A, B):
        if not len(S["seams"]) or not S.get("remaps"):
            continue
        r = np.max(np.stack(S["remaps"]), 0)
        s = r[S["seams"]]
        out["seams"].append(s[(s >= 0).all(1)])
    # patch ids garment-local, compacted
    patch = np.concatenate(out["patch"]) if out["patch"] else np.zeros(0, np.int64)
    qg = np.concatenate(out["qg"]) if out["qg"] else np.zeros(0, np.int64)
    local = np.zeros_like(patch)
    for gi in np.unique(qg):
        k = qg == gi
        local[k] = np.unique(patch[k], return_inverse=True)[1]
    cat = lambda a, dt, shape: np.ascontiguousarray(np.concatenate(a) if a else np.zeros(shape), dtype=dt)
    quads = cat(out["quads"], np.uint32, (0, 4))
    idx, bary = cat(out["idx"], np.int64, (0, 3)), cat(out["bary"], np.float32, (0, 3))
    pos = (np.asarray(drape, np.float32)[idx] * bary[:, :, None]).sum(1)
    e = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]]]).astype(np.int64)
    spacing_cm = float(np.linalg.norm(pos[e[:, 0]] - pos[e[:, 1]], axis=1).mean() * 100) if len(e) else 2.5
    names = [f"{g['id']}/{n}" for g in ginfo for n in g["pieces"]]
    log = "mixed topology: body " + ", ".join(n for n, b in zip(names, body) if b) + "; quad planes on the rest"
    return gs.retopo_from_arrays(cat(out["pat"], np.float32, (0, 2)), cat(out["piece"], np.uint32, (0,)),
                                 cat(out["g"], np.uint32, (0,)), quads, np.ascontiguousarray(local, np.uint32),
                                 cat(out["seams"], np.uint32, (0, 2)), idx.astype(np.uint32), bary, spacing_cm, log)


def payload(rt, extra: dict | None = None) -> bytes:
    """Binary mesh. Little endian: u32 header_len, JSON header (padded to 4 bytes), then
    f32 uv[M*2] (pattern cm), u32 tris[T*3], u32 quads[Q*4] (q00 q10 q11 q01), u32 wire[E*2] (unique quad edges),
    u32 patch_id[Q] (global), u32 piece_id[M] (global, same numbering as the GarmentSet), u32 loc_idx[M*3] (simulation
    vertex indices), f32 loc_bary[M*3] (vertex = sum bary[k] * sim_pos[idx[k]]), u8 garment_id[M].
    Header: {mcount, tcount, qcount, ecount, spacing_cm, layout, stats, piece_names, ...extra}."""
    uv = np.ascontiguousarray(rt.uv(), dtype="<f4")
    tris = np.ascontiguousarray(rt.tris(), dtype="<u4")
    quads = np.ascontiguousarray(rt.quads(), dtype="<u4")
    wire = np.ascontiguousarray(rt.wire_edges(), dtype="<u4")
    patch = np.ascontiguousarray(rt.patch_id(), dtype="<u4")
    pid = np.ascontiguousarray(rt.piece_ids(), dtype="<u4")
    idx, bary = rt.locator()
    idx = np.ascontiguousarray(idx, dtype="<u4")
    bary = np.ascontiguousarray(bary, dtype="<f4")
    gid = np.ascontiguousarray(rt.garment_ids(), dtype=np.uint8)
    header = {
        "mcount": int(len(uv)), "tcount": int(len(tris)), "qcount": int(len(quads)), "ecount": int(len(wire)),
        "spacing_cm": rt.spacing_cm, "layout": json.loads(rt.layout_json()), "stats": rt.stats(),
        "piece_names": rt.piece_names(), **(extra or {}),
    }
    hb = _pad4(json.dumps(header).encode("utf-8"))
    return b"".join([struct.pack("<I", len(hb)), hb, uv.tobytes(), tris.tobytes(), quads.tobytes(), wire.tobytes(),
                     patch.tobytes(), pid.tobytes(), idx.tobytes(), bary.tobytes(), gid.tobytes()])


def check(rt, sim_positions: np.ndarray) -> dict:
    """Numbers for tests: pose with the Rust locator and with the exported arrays must agree."""
    t0 = time.perf_counter()
    p = rt.pose(sim_positions)
    ms = (time.perf_counter() - t0) * 1000
    idx, bary = rt.locator()
    q = (sim_positions[idx] * bary[:, :, None]).sum(1)
    return {"pose_ms": ms, "max_diff": float(np.abs(p - q).max()) if len(p) else 0.0, "vertices": int(len(p))}
