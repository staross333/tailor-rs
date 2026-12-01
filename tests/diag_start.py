"""Initial strain of the arranged pieces by edge direction (dev):  python tests/diag_start.py <job|dress> <presets> [piece-substring]"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402
import tailor_rs  # noqa: E402

job, presets = sys.argv[1], sys.argv[2].split(",")
sub = sys.argv[3] if len(sys.argv) > 3 else ""
if job == "dress":
    shape = tailor_rs.BodyShape.dress_form("male" if "trousers" in presets else "female")
    jsons = [tailor_rs.make_garment_json(p) for p in presets]
    gs = tailor_rs.build_garments(jsons, 1.2, "grid", None, shape, None, True)
else:
    req = server.GarmentsReq(job=job, garments=[server.GarmentSpec(preset=p, fit=p != "socks") for p in presets])
    gs, meta = server.build_cached(req)
pos, uv, tris, pid, names = gs.positions(), gs.uv(), gs.tris(), gs.piece_ids(), gs.piece_names()
e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
e = np.unique(np.sort(e, axis=1), axis=0)
l3 = np.linalg.norm(pos[e[:, 0]] - pos[e[:, 1]], axis=1)
d2 = uv[e[:, 1]] - uv[e[:, 0]]
l2 = np.linalg.norm(d2, axis=1) * 0.01
ok = (pid[e[:, 0]] == pid[e[:, 1]]) & (l2 > 1e-6)
strain = np.where(ok, l3 / np.maximum(l2, 1e-9) - 1, 0)
horiz = np.abs(d2[:, 0]) > np.abs(d2[:, 1])
for i in np.argsort(-np.abs(strain))[:8]:
    a, b = e[i]
    print(f"worst edge strain {strain[i] * 100:7.0f}% {names[pid[a]]} uv({uv[a, 0]:.1f},{uv[a, 1]:.1f})->({uv[b, 0]:.1f},{uv[b, 1]:.1f}) world y {pos[a, 1]:.3f} x {pos[a, 0]:.3f} z {pos[a, 2]:.3f} len {l3[i] * 100:.1f} cm vs {l2[i] * 100:.1f}")
for p in np.unique(pid):
    if sub not in names[p]:
        continue
    m = ok & (pid[e[:, 0]] == p)
    print(f"{names[p]:18} horiz mean {strain[m & horiz].mean() * 100:6.1f}% (min {strain[m & horiz].min() * 100:6.1f} max {strain[m & horiz].max() * 100:6.1f})  "
          f"vert mean {strain[m & ~horiz].mean() * 100:6.1f}% (min {strain[m & ~horiz].min() * 100:6.1f} max {strain[m & ~horiz].max() * 100:6.1f})")
    if sub:
        # strain per pattern row
        y = np.round(uv[e[:, 0], 1])
        for yy in np.unique(y[m])[::2]:
            mm = m & (y == yy)
            print(f"   y {yy:6.1f}: horiz {strain[mm & horiz].mean() * 100 if (mm & horiz).any() else float('nan'):6.1f}%  vert {strain[mm & ~horiz].mean() * 100 if (mm & ~horiz).any() else float('nan'):6.1f}%")
