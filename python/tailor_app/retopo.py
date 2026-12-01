"""M6 Retopo: game topology (quad planes on the flat pattern pieces) of a built + arranged GarmentSet, bound to the
simulation mesh by a barycentric locator so the client can pose it from any cloth positions (live sim, recorded
playback) without a server round trip."""
from __future__ import annotations

import json
import struct
import time

import numpy as np

SPACING_RANGE = (1.0, 8.0)   # cm (the UI slider is 1.5 - 5)


def _pad4(b: bytes) -> bytes:
    return b + b" " * (-len(b) % 4)


def build(gs, spacing_cm: float):
    """`GarmentSet.retopo(spacing_cm)` -> Retopo (raises ValueError out of range)."""
    if not SPACING_RANGE[0] <= spacing_cm <= SPACING_RANGE[1]:
        raise ValueError(f"retopo_spacing must be in {SPACING_RANGE[0]}..{SPACING_RANGE[1]} cm")
    return gs.retopo(spacing_cm)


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
