"""Torso girth (convex hull of a 1 cm slice of the core vertices) by height on the rest pose, and the measured waist / hip.
Usage: scripts/py.sh scripts/girth.py [job]"""
import json
import sys

import numpy as np

from tailor_app import server

JOB = sys.argv[1] if len(sys.argv) > 1 else "48a4f2b9"
m, mj = server.rest_measure(JOB)
d = json.loads(mj) if isinstance(mj, str) else mj
print("measurements:", {k: v for k, v in d.items() if not isinstance(v, (list, dict))})
for k, v in d.items():
    if isinstance(v, dict):
        print(k, {kk: vv for kk, vv in v.items() if any(s in kk for s in ("waist", "hip", "belly"))})


def hull_perimeter(p):
    p = sorted(set(map(tuple, np.round(p, 5))))
    if len(p) < 3:
        return 0.0
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(p):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    h = np.array(lo[:-1] + up[:-1])
    return float(np.linalg.norm(h - np.roll(h, 1, 0), axis=1).sum())


ent = server.get_entry(JOB)
rest = np.asarray(ent["pkg"]["verts"])
parts = np.asarray(ent["body"].parts())
for y in np.arange(0.90, 1.20, 0.02):
    s = rest[(np.abs(rest[:, 1] - y) < 0.005) & ((parts == 0) | (parts == 5) | (parts == 6))][:, [0, 2]]
    print(f"y {y:.2f}: torso hull girth {hull_perimeter(s) * 100:5.1f} cm")
