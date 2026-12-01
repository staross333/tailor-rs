"""Strain by pattern region after N frames (dev):  python tests/diag_region.py <job> <presets> <piece-substring> [frames=300] [key=value ...]
Prints the mean strain per 3 cm band of the piece's pattern y, and the worst particles."""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402

a = [x for x in sys.argv[1:] if "=" not in x]
job, presets, sub = a[0], a[1].split(","), a[2]
frames = int(a[3]) if len(a) > 3 else 300
over = {}
for x in sys.argv[1:]:
    if "=" in x:
        k, v = x.split("=", 1)
        over[k] = json.loads(v.lower() if v.lower() in ("true", "false") else v)
req = server.GarmentsReq(job=job, garments=[server.GarmentSpec(preset=p, fit=p != "socks") for p in presets])
gs, meta = server.build_cached(req)
sim, _ = server.make_simulation(req, over)
pos0 = sim.positions().copy()
sim.step(frames)
pos, st = sim.positions(), sim.strain()
uv, pid, names = gs.uv(), gs.piece_ids(), gs.piece_names()
for p in np.unique(pid):
    if sub not in names[p]:
        continue
    m = pid == p
    y = uv[m, 1]
    x = uv[m, 0]
    print(f"{names[p]}: uv x {x.min():.1f}..{x.max():.1f} y {y.min():.1f}..{y.max():.1f}; mean strain {st[m].mean() * 100:.1f}%")
    for lo in np.arange(np.floor(y.min() / 3) * 3, y.max(), 3):
        mm = (y >= lo) & (y < lo + 3)
        if mm.any():
            s = st[m][mm]
            print(f"   y {lo:6.1f}..{lo + 3:5.1f}: n {mm.sum():4} mean {s.mean() * 100:5.1f}% p95 {np.percentile(s, 95) * 100:5.1f}% max {s.max() * 100:5.0f}%")
    idx = np.where(m)[0]
    top = idx[np.argsort(-st[idx])[:6]]
    for i in top:
        print(f"   worst v{i} strain {st[i] * 100:.0f}% uv({uv[i, 0]:.1f},{uv[i, 1]:.1f}) pos ({pos[i, 0]:.3f},{pos[i, 1]:.3f},{pos[i, 2]:.3f}) start ({pos0[i, 0]:.3f},{pos0[i, 1]:.3f},{pos0[i, 2]:.3f})")
