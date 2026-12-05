"""Live game cloth, CPU vs GPU solver on the same skin: strain / penetration / distance from the skinning per clip frame.
Usage: python tests/game_backend.py [job] [clip] [frames] [recorded seconds]"""
import sys
import time

import numpy as np

from tailor_app import server, skin as skin_mod

JOB = sys.argv[1] if len(sys.argv) > 1 else "48a4f2b9"
CLIP = sys.argv[2] if len(sys.argv) > 2 else "walk"
FRAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 90
SECONDS = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0     # recording the skin is fitted to (the app's default)

w = server.SimWorker()
w._handle({"cmd": "init", "job": JOB, "spacing": 1.2, "garments": [{"preset": "shirt", "fit": True}, {"preset": "skirt", "fit": True}]})
w._handle({"cmd": "step", "n": 300})
w._handle({"cmd": "record", "clip": CLIP, "in_place": True, "seconds": SECONDS})
while not w.rec["done"]:
    w._rec_step()
w._handle({"cmd": "skin", "retopo_spacing": 2.5})
for m in w.drain():
    if m.get("type") == "error":
        raise SystemExit(m)
g = w.skin
ck = server.get_clip(JOB, CLIP, True)
gs, _ = server.build_cached(w.req)
wt = skin_mod.sim_weight(g["sk"]["dev"], 0.02, 0.06)
body = server.get_entry(JOB)["body"]
edges = np.asarray(g["rt"].wire_edges(), np.int64)
bind = g["sk"]["bind"]
rest = np.linalg.norm(bind[edges[:, 0]] - bind[edges[:, 1]], axis=1)


def edge_strain(p):
    return np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1) / np.maximum(rest, 1e-6) - 1


J = ck["mats"].shape[1]
dense = np.zeros((len(bind), J), np.float32)
np.put_along_axis(dense, g["sk"]["jidx"].astype(np.int64), g["sk"]["jw"], 1)
print("skinned mesh itself (edge length vs the drape on the A-pose):")
for f in range(0, FRAMES + 1, 15):
    e = np.abs(edge_strain(skin_mod.lbs(dense, ck["mats"][f].astype(np.float32), bind)))
    print(f"  frame {f:3d}: |strain| mean {e.mean() * 100:5.2f}%  p99 {np.percentile(e, 99) * 100:6.1f}%  max {e.max() * 100:6.0f}%")
# where the skinning tears: garment of the worst edges and the dominant bone of both ends
names = server.get_entry(JOB)["pkg"]["joint_names"]
gid = np.asarray(g["rt"].garment_ids(), np.int64)
f = min(75, FRAMES)
e = edge_strain(skin_mod.lbs(dense, ck["mats"][f].astype(np.float32), bind))
top = np.argsort(-e)[:12]
jd = g["sk"]["jidx"][:, 0]
print(f"worst skinned edges at frame {f}:")
for k in top:
    a, b = edges[k]
    ga = f"g{gid[a]} " if gid is not None else ""
    print(f"  {ga}{e[k] * 100:5.0f}%  {a}:{names[jd[a]]} ({g['sk']['jw'][a, 0]:.2f})  -  {b}:{names[jd[b]]} ({g['sk']['jw'][b, 0]:.2f})  "
          f"y {bind[a, 1]:.2f}")
if gid is not None:
    for i in range(gid.max() + 1):
        m = (gid[edges[:, 0]] == i)
        print(f"  garment {i}: edges > 50% strain: {(e[m] > 0.5).sum()} of {m.sum()}")
sdfs = None
for gpu in (False, True):
    gm = skin_mod.GameCloth(gs, g["rt"], g["sk"], ck["mats"][:FRAMES + 1], ck["fps"], body, wt, 0.10, params={"gpu": gpu})
    if sdfs is not None:
        gm.sdfs = sdfs                                   # same body fields, no second bake
    t0 = time.perf_counter()
    print(f"--- gpu={gpu}: start {gm.info()}")
    for f in range(FRAMES):
        gm.step()
        if (f + 1) % 15 == 0:
            i = gm.info()
            d = np.linalg.norm(gm.positions() - gm.S[gm.f], axis=1)
            over = d > gm.md + 0.01
            worst = int(np.argmax(d))
            print(f"  frame {gm.f:3d}: strain avg {i['avg_strain'] * 100:6.2f}%  inside {i['penetration_frac'] * 100:5.2f}%  "
                  f"vs skin median {np.median(d) * 100:5.2f} cm max {d.max() * 100:5.1f} cm (vertex {worst}, md {gm.md[worst] * 100:.1f} cm)  "
                  f"{over.sum()} beyond max dist  {i['backend']} {i['ms_frame']:.1f} ms")
    sdfs = gm.sdfs
    gm.close()
    print(f"  {time.perf_counter() - t0:.1f} s")
