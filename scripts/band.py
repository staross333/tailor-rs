"""Waistband strain during the static drape: per piece mean strain and the band's height, at a few frames.
Usage: scripts/py.sh scripts/band.py [frames=300] [sim_param=value ...]"""
import json
import sys

import numpy as np

from tailor_app import server

params = {"gpu": True}
frames = 300
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    if k == "frames":
        frames = int(v)
    else:
        params[k] = json.loads(v)
w = server.SimWorker()
w._handle({"cmd": "init", "job": "48a4f2b9", "spacing": 1.2, "params": params,
           "garments": [{"preset": "shirt", "fit": True}, {"preset": "skirt", "fit": True}]})
print([m for m in w.drain() if m.get("type") == "error"])
gs, meta = server.build_cached(w.req)
pid = np.asarray(gs.piece_ids())
names = [n.split("/")[-1] for n in gs.piece_names()]
band = np.isin(pid, [i for i, n in enumerate(names) if n.startswith("band")])
print("fit:", json.dumps(meta["fits"][1])[:400])
done = 0
for f in [0, 30, 60, 120, 200, 300, 450, 600]:
    if f > frames:
        break
    if f > done:
        w.sim.step(f - done)
        done = f
    s = np.asarray(w.sim.strain())
    x = np.asarray(w.sim.positions())
    print(f"frame {f:4} {w.sim.phase:9}: band strain {s[band].mean() * 100:5.1f}% y {x[band, 1].mean():.3f}  "
          + " ".join(f"{n}:{s[pid == i].mean() * 100:.1f}" for i, n in enumerate(names)))
