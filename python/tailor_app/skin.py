"""Export prep: skin the game mesh (retopo) to the body and measure, from a cloth recording, how far the simulated cloth
gets from that skinning. That distance decides per game vertex how much is skinned vs simulated in the game.

Weights: each game vertex copies the weights of its nearest body vertex in the bind (rest A-pose, where the cloth was
draped), smoothed over the game mesh, top 4 influences, normalised (what game engines take).

Game cloth: the same Rust solver (`GarmentSet.game_simulation`) on the game mesh, driven like an engine's cloth: weight 0
vertices follow the skinning, the others are simulated within max distance (weight x max_dist) of their skinned
position."""
from __future__ import annotations

import json
import struct

import numpy as np

SMOOTH_WEIGHTS = 8      # Laplacian passes over the game mesh edges (2.5 cm quads -> ~10 cm blur of the weight seams)
SMOOTH_DEV = 3
MAX_INFLUENCES = 4


def _neighbour_mean(a: np.ndarray, edges: np.ndarray) -> np.ndarray:
    s = np.zeros_like(a)
    c = np.zeros(len(a), np.float32)
    np.add.at(s, edges[:, 0], a[edges[:, 1]])
    np.add.at(s, edges[:, 1], a[edges[:, 0]])
    np.add.at(c, edges[:, 0], 1)
    np.add.at(c, edges[:, 1], 1)
    c = np.maximum(c, 1)
    return s / (c[:, None] if a.ndim == 2 else c)


def smooth(a: np.ndarray, edges: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        a = 0.5 * a + 0.5 * _neighbour_mean(a, edges)
    return a


def top_k(W: np.ndarray, k: int = MAX_INFLUENCES):
    """(M,J) dense -> joint idx (M,k), weights (M,k) normalised, and the dense (M,J) version of that."""
    idx = np.argsort(-W, axis=1)[:, :k]
    w = np.take_along_axis(W, idx, 1)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-8)
    dense = np.zeros_like(W)
    np.put_along_axis(dense, idx, w, 1)
    return idx.astype(np.uint32), w.astype(np.float32), dense


def lbs(dense_w: np.ndarray, mats: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Linear blend skinning of points p (M,3) with dense weights (M,J) and skin matrices (J,4,4) (column vectors)."""
    mv = (dense_w @ mats[:, :3, :].reshape(len(mats), 12)).reshape(-1, 3, 4)
    return np.einsum("mab,mb->ma", mv[:, :, :3], p) + mv[:, :, 3]


def skin_retopo(rt, x0: np.ndarray, frames: list, mats: np.ndarray, pkg: dict, nearest_vertex) -> dict:
    """rt: Retopo of the simulated GarmentSet; x0: cloth particles draped on the rest pose (bind); frames: recorded
    frame_bytes (pos + strain per particle) for clip frames 0..F-1; mats: the clip's skin matrices."""
    idx, bary = rt.locator()
    idx = np.asarray(idx, np.int64)
    bary = np.asarray(bary, np.float32)
    edges = np.asarray(rt.wire_edges(), np.int64)
    n = len(x0)
    bind = (x0[idx] * bary[:, :, None]).sum(1).astype(np.float32)                         # game mesh on the A-pose
    W = pkg["weights"].astype(np.float32)[nearest_vertex(bind, pkg["verts"])]
    W = smooth(W, edges, SMOOTH_WEIGHTS)
    jidx, jw, dense = top_k(W)
    F = min(len(frames), len(mats))
    skinned = np.empty((F, len(bind), 3), np.float32)
    dev = np.zeros(len(bind), np.float32)
    dev_mean = np.zeros(len(bind), np.float32)
    for f in range(F):
        pos = np.frombuffer(frames[f], dtype="<f4", count=n * 3).reshape(n, 3)
        sim = (pos[idx] * bary[:, :, None]).sum(1)
        skinned[f] = lbs(dense, mats[f].astype(np.float32), bind)
        d = np.linalg.norm(sim - skinned[f], axis=1)
        dev = np.maximum(dev, d)
        dev_mean += d / F
    dev_s = smooth(dev, edges, SMOOTH_DEV).astype(np.float32)
    return {"bind": bind, "jidx": jidx, "jw": jw, "dev": dev_s, "dev_raw": dev, "dev_mean": dev_mean, "skinned": skinned}


def sim_weight(dev: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """0 below lo (skinned), 1 from hi (simulated), smoothstep in between (same as the browser)."""
    t = np.clip((dev - lo) / max(hi - lo, 1e-5), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def game_sim(gs, rt, sk: dict, weight: np.ndarray, mats: np.ndarray, fps: float, body, max_dist: float,
             params: dict | None = None, warm_frames: int = 30, cell: float = 0.015, progress=None):
    """Game cloth over the clip frames of the skin, with the Rust solver on the game mesh: (F, M, 3) positions + info.
    Sim frames at 60 Hz (2 per 30 fps clip frame), body SDF baked per clip frame, skinned anchors blended in between."""
    S = sk["skinned"]
    F = len(S)
    md = (weight * max_dist).astype(np.float32)
    md[weight <= 1e-3] = 0.0                                     # pinned: follows the skinning exactly
    sdf_prev = body.bake_sdf(body.pose(mats[0]), cell, 0.05)
    sim = gs.game_simulation(rt, S[0], sdf_prev, json.dumps(params or {}))
    sim.set_anchors(S[0], S[0], md)
    sim.set_body(sdf_prev)
    sim.step(warm_frames)                                        # settle on the first frame (0.5 s)
    sub = max(1, round(60 / fps))
    out = np.empty_like(S)
    out[0] = sim.positions()
    for f in range(1, F):
        sdf = body.bake_sdf(body.pose(mats[f]), cell, 0.05)
        sim.set_body_velocity(((S[f] - S[f - 1]) * fps).astype(np.float32))   # the skin carries the cloth by friction
        for i in range(sub):
            a = S[f - 1] + (S[f] - S[f - 1]) * (i / sub)
            b = S[f - 1] + (S[f] - S[f - 1]) * ((i + 1) / sub)
            sim.set_body(sdf_prev, sdf, i / sub, (i + 1) / sub)
            sim.set_anchors(a, b, md)
            sim.step(1)
        sdf_prev = sdf
        out[f] = sim.positions()
        if progress and f % 10 == 0:
            progress(f, F)
    st = sim.stats()
    info = {"particles": int(sim.n_particles), "dynamic": int((md > 0).sum()),
            "avg_strain": float(st["avg_strain"]), "max_strain": float(st["max_strain"]),
            "penetration_frac": float(st["penetration_frac"]), "substeps": int(st["substeps"])}
    return out, info


def payload(sk: dict, extra: dict) -> bytes:
    """u32 header_len, JSON header (padded to 4), f32 dev[M] (m, smoothed max over the clip of |sim - skinned|),
    f32 dev_mean[M], u32 joint[M*4], f32 weight[M*4], f32 bind[M*3], f32 skinned[F*M*3] (clip frames 0..F-1)."""
    M, F = len(sk["bind"]), len(sk["skinned"])
    d = sk["dev"]
    header = {"mcount": M, "frames": F, "influences": MAX_INFLUENCES,
              "under_2cm": float((d < 0.02).mean()), "under_5cm": float((d < 0.05).mean()),
              "p50_cm": float(np.percentile(d, 50) * 100), "max_cm": float(d.max() * 100), **extra}
    hb = json.dumps(header).encode("utf-8")
    hb += b" " * (-len(hb) % 4)
    arrs = [sk["dev"], sk["dev_mean"], sk["jidx"], sk["jw"], sk["bind"], sk["skinned"]]
    return b"".join([struct.pack("<I", len(hb)), hb] + [np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes() for a in arrs])
