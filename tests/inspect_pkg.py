"""Dev diagnostic: inspect a somax-char package.npz and check the landmarks (crates/tailor-body/data/soma_landmarks.json,
the Unity-defined SomaLandmarks.json) against it.
python tests/inspect_pkg.py [job]   (jobs folder: env SOMA_JOBS / SOMAX_CHAR, as the app)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from toile.soma_io import jobs_root  # noqa: E402

job = sys.argv[1] if len(sys.argv) > 1 else "48a4f2b9"
z = np.load(os.path.join(jobs_root(), job, "fit", "package.npz"), allow_pickle=False)
print({k: (z[k].shape, str(z[k].dtype)) for k in z.files})
names = [str(s) for s in z["joint_names"]]
print(len(names), names)
print("parents", z["parents"].tolist())
V = z["mid_verts"]
fvi, fvc = z["mid_fvi"], z["mid_fvc"]
print("faces", len(fvc), "count hist", np.bincount(fvc))
# signed volume with fan triangulation, (b-a)x(c-a)
tris = []
o = 0
for c in fvc:
    for k in range(1, c - 1):
        tris.append((fvi[o], fvi[o + k], fvi[o + k + 1]))
    o += c
T = np.array(tris)
a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
print("signed volume (cross(b-a,c-a) outward => >0):", vol, "bbox", V.min(0), V.max(0))
bw = z["bind_world"]
for n in ("Hips", "LeftArm", "RightArm", "LeftShin", "LeftFoot", "Head", "LeftForeArm", "LeftHand", "Root"):
    if n in names:
        print(n, bw[names.index(n), :3, 3])
W = z["mid_weights"]
print("W shape", W.shape, "rowsum", W.sum(1).min(), W.sum(1).max(), "nnz/row max", (W > 0).sum(1).max())

L = json.load(open(os.path.join(os.path.dirname(__file__), "..", "crates", "tailor-body", "data", "soma_landmarks.json")))
for g in L["girths"][:6]:
    v0, v1, t = np.array(g["v0"]), np.array(g["v1"]), np.array(g["t"])
    el = np.linalg.norm(V[v0] - V[v1], axis=1)
    P = V[v0] * (1 - t[:, None]) + V[v1] * t[:, None]
    print(g["name"], len(t), "edge len max %.3f" % el.max(), "y range %.3f..%.3f" % (P[:, 1].min(), P[:, 1].max()))
pts = {p["name"]: p["vertex"] for p in L["points"]}
for n, v in pts.items():
    print(n, v, V[v])
