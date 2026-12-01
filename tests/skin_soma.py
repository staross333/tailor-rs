"""Export prep check, in process (no server): drape shirt + skirt, record a short clip, skin the game mesh with it.
Usage: python tests/skin_soma.py [job] [clip] [drape_frames] [seconds]"""
import struct
import sys
import time

from tailor_app import server

JOB = sys.argv[1] if len(sys.argv) > 1 else "48a4f2b9"
CLIP = sys.argv[2] if len(sys.argv) > 2 else "walk"
DRAPE = int(sys.argv[3]) if len(sys.argv) > 3 else 300
SECONDS = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0

w = server.SimWorker()          # not started: drive it synchronously


def msgs():
    out = w.drain()
    for m in out:
        if m.get("type") == "error":
            raise SystemExit(m)
    return out


w._handle({"cmd": "init", "job": JOB, "spacing": 1.2, "garments": [{"preset": "shirt", "fit": True}, {"preset": "skirt", "fit": True}]})
msgs()
t0 = time.perf_counter()
w._handle({"cmd": "step", "n": DRAPE})
print(f"drape {DRAPE} frames {time.perf_counter() - t0:.0f} s, phase {w.sim.phase}")
w._handle({"cmd": "record", "clip": CLIP, "in_place": True, "seconds": SECONDS})
t0 = time.perf_counter()
while not w.rec["done"]:
    w._rec_step()
print(f"recorded {len(w.rec['frames'])} frames in {time.perf_counter() - t0:.0f} s")
msgs()
w._handle({"cmd": "skin", "retopo_spacing": 2.5})
sk = [m for m in msgs() if m.get("type") == "skin"][0]
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in sk.items()})
b = server._skins[sk["token"]]
print("payload", len(b) / 1e6, "MB")
t0 = time.perf_counter()
w._handle({"cmd": "game_sim", "lo_cm": 2, "hi_cm": 6, "max_dist_cm": 10})
gm = [m for m in msgs() if m.get("type") == "game_sim" and m["state"] == "done"][0]
print(f"game sim {time.perf_counter() - t0:.1f} s:", gm)
import numpy as np
gb = server._skins[gm["token"]]
hl = struct.unpack("<I", gb[:4])[0]
pos = np.frombuffer(gb[4 + hl:], "<f4").reshape(gm["frames"], gm["mcount"], 3)
skn = w.skin["sk"]["skinned"]
d = np.linalg.norm(pos - skn, axis=2)
print(f"game cloth vs skinned: median {np.median(d) * 100:.2f} cm, p95 {np.percentile(d, 95) * 100:.1f} cm, max {d.max() * 100:.1f} cm, "
      f"nan {np.isnan(pos).any()}")
body = server.get_entry(JOB)["body"]
mats = server.get_clip(JOB, CLIP, True)["mats"]
f = gm["frames"] - 1
sdf = body.bake_sdf(body.pose(mats[f]), 0.008, 0.05)
inside = np.asarray(sdf.sample(pos[f])) < 0
print(f"last frame: {inside.mean() * 100:.2f}% of game vertices inside the body")
w._handle({"cmd": "rec_frame", "f": 3})
seq, data = w.latest
print("rec_frame header", hex(struct.unpack("<I", data[:4])[0]))
