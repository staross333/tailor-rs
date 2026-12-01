"""Hot particles (> thr strain) per piece over time (dev):  python tests/diag_hot.py <job> <presets> [frames=300] [every=30] [thr=0.3]"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402

a = sys.argv[1:]
job, presets = a[0], a[1].split(",")
frames = int(a[2]) if len(a) > 2 else 300
every = int(a[3]) if len(a) > 3 else 30
thr = float(a[4]) if len(a) > 4 else 0.3
req = server.GarmentsReq(job=job, garments=[server.GarmentSpec(preset=p, fit=p != "socks") for p in presets])
gs, _ = server.build_cached(req)
sim, _ = server.make_simulation(req)
pid, names, uv = gs.piece_ids(), gs.piece_names(), gs.uv()
ups = np.unique(pid)
for f in range(0, frames + 1, every):
    if f:
        sim.step(every)
    st = sim.strain()
    s = sim.stats()
    print(f"frame {f:4} {s['phase']:8} avg {s['avg_strain'] * 100:5.2f}% gap {s['max_seam_gap_cm']:5.2f} | hot(>{thr * 100:.0f}%): " +
          " ".join(f"{names[p].split('/')[1]}:{int((st[pid == p] > thr).sum())}" for p in ups if (st[pid == p] > thr).any()))
st = sim.strain()
for p in ups:
    m = pid == p
    hot = np.where(m & (st > thr))[0]
    if len(hot):
        print(f"{names[p]}: hot uv centroids:", [(round(float(uv[i, 0])), round(float(uv[i, 1]))) for i in hot[:40:3]])
