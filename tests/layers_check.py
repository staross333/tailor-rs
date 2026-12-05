"""Body collision layers (Body.bake_layers) on a walk frame: bake time and the sign of each layer at test points.
Usage: scripts/py.sh tests/layers_check.py [job] [clip] [frame]"""
import sys
import time

import numpy as np

from tailor_app import server

JOB = sys.argv[1] if len(sys.argv) > 1 else "48a4f2b9"
CLIP = sys.argv[2] if len(sys.argv) > 2 else "walk"
FRAME = int(sys.argv[3]) if len(sys.argv) > 3 else 20

ent = server.get_entry(JOB)
body = ent["body"]
parts = np.asarray(body.parts())
mats = server.get_clip(JOB, CLIP, True)["mats"]
pose = np.asarray(body.pose(mats[FRAME]))
t0 = time.perf_counter()
g = body.bake_layers(pose, 0.015, 0.05)
ms = (time.perf_counter() - t0) * 1000
t0 = time.perf_counter()
g0 = body.bake_sdf(pose, 0.015, 0.05)
ms0 = (time.perf_counter() - t0) * 1000
print(f"layers {g.layers}, dims {g.dims}; bake_layers {ms:.0f} ms (bake_sdf {ms0:.0f} ms)")
same = np.abs(np.asarray(g.sample(pose)) - np.asarray(g0.sample(pose))).max()
print(f"layer 0 (union of the halves) vs bake_sdf on the body vertices: max diff {same * 100:.2f} cm")
rng = np.random.default_rng(0)
probe = (pose[rng.integers(0, len(pose), 4000)] + rng.normal(0, 0.03, (4000, 3))).astype(np.float32)
a, b = np.asarray(g.sample(probe)), np.asarray(g0.sample(probe))
out = b > 0.003
print(f"near-surface probes outside the body: layer 0 vs bake_sdf max diff {np.abs(a - b)[out].max() * 100:.2f} cm, "
      f"sign disagreements {int(((a < 0) != (b < 0))[np.abs(b) > 0.003].sum())} / {int((np.abs(b) > 0.003).sum())}")


def centroid(sel):
    return pose[sel].mean(0)


pts = {
    "torso centre": centroid(parts == 0) * [1, 1, 1],
    "upper arm L centre": centroid(parts == 1),
    "forearm R centre": centroid(parts == 4),
    "thigh L centre": centroid(parts == 5),
}
legs = pose[(parts == 5) | (parts == 6)]
ymin, ymax = legs[:, 1].min(), legs[:, 1].max()
knee_y = ymin + 0.3 * (ymax - ymin)
kl = pose[(parts == 5) & (np.abs(pose[:, 1] - knee_y) < 0.02)].mean(0)
kr = pose[(parts == 6) & (np.abs(pose[:, 1] - knee_y) < 0.02)].mean(0)
pts["between the knees"] = (kl + kr) / 2
pts["30 cm in front of the chest"] = centroid(parts == 0) + [0, 0.15, 0.3]
print(f"knees {kl.round(3)} {kr.round(3)} distance {np.linalg.norm(kl - kr) * 100:.0f} cm")
names = ["full", "no arms", "skirt", "arms"]
print(f"{'point':30}" + "".join(f"{n:>10}" for n in names))
for k, p in pts.items():
    v = [float(np.asarray(g.sample(np.asarray([p], np.float32), layer=l))[0]) * 100 for l in range(4)]
    print(f"{k:30}" + "".join(f"{x:10.1f}" for x in v))
# share of body vertices on the surface of each layer (|d| < 1 cm) by part
for l in range(4):
    d = np.asarray(g.sample(pose, layer=l))
    print(f"layer {names[l]:8}: inside (< -1 cm) body verts {np.mean(d < -0.01) * 100:5.1f}%, |d| < 1 cm: "
          + " ".join(f"{p}:{np.mean(np.abs(d[parts == p]) < 0.01) * 100:.0f}%" for p in range(9)))
