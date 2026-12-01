"""Mean height / strain of every piece over time (dev):  python tests/diag_trace.py <job> <presets> [frames] [every] [key=value ...]"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402

a = [x for x in sys.argv[1:] if "=" not in x]
job, presets = a[0], a[1].split(",")
frames = int(a[2]) if len(a) > 2 else 300
every = int(a[3]) if len(a) > 3 else 20
over = {}
for x in sys.argv[1:]:
    if "=" in x:
        k, v = x.split("=", 1)
        over[k] = json.loads(v.lower() if v.lower() in ("true", "false") else v)
req = server.GarmentsReq(job=job, garments=[server.GarmentSpec(preset=p, fit=p != "socks") for p in presets])
gs, _ = server.build_cached(req)
sim, _ = server.make_simulation(req, over)
pid, names = gs.piece_ids(), gs.piece_names()
ups = np.unique(pid)
print("frame phase    " + " ".join(f"{names[p][:14]:>22}" for p in ups))
for f in range(0, frames + 1, every):
    if f:
        sim.step(every)
    pos, st = sim.positions(), sim.strain()
    print(f"{f:5} {sim.stats()['phase']:8} " + " ".join(f"   y {pos[pid == p, 1].mean():.3f} e {st[pid == p].mean() * 100:5.1f}%" for p in ups))
