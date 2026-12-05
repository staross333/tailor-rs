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
import numpy as np

# live game cloth: two loops of the clip (the first one bakes the body fields), timed per clip frame
t0 = time.perf_counter()
w._handle({"cmd": "game_start", "clip": CLIP, "in_place": True, "lo_cm": 2, "hi_cm": 6, "max_dist_cm": 10})
st = [m for m in msgs() if m.get("type") == "game"][0]
print(f"game start {time.perf_counter() - t0:.2f} s:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()})
gm = w.game
F = gm.F
for loop in range(2):
    t0 = time.perf_counter()
    for _ in range(F):
        gm.step()
        w._game_publish()
    dt = time.perf_counter() - t0
    print(f"loop {loop}: {F} clip frames in {dt:.2f} s = {dt / F * 1000:.1f} ms/clip frame "
          f"({F / dt:.0f} fps, clip {gm.fps} fps) · {gm.info()}")
seq, data = w.latest
hdr, m = struct.unpack("<II", data[:8])
pos = np.frombuffer(data[8:], "<f4").reshape(m, 3)
print(f"frame header {hex(hdr)}, {m} game vertices, nan {np.isnan(pos).any()}")
d = np.linalg.norm(pos - gm.S[gm.f], axis=1)
print(f"game cloth vs skinned (last frame): median {np.median(d) * 100:.2f} cm, p95 {np.percentile(d, 95) * 100:.1f} cm, "
      f"max {d.max() * 100:.1f} cm")
w._handle({"cmd": "game_stop"})
print("stopped:", [m["state"] for m in msgs() if m.get("type") == "game"], "game", w.game)
