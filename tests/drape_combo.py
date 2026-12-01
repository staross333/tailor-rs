"""Drape any preset combination on a SOMA job (dev / regression):
    python tests/drape_combo.py <job> <preset[,preset...]> [frames=300] [spacing=1.2] [fit=1] [key=value ...]
e.g. python tests/drape_combo.py 48a4f2b9 shirt,skirt 300
Prints the arrangement (start) stats per garment, the drape statistics and per piece start / end strain and height range."""
import json
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402

pos_args = [a for a in sys.argv[1:] if "=" not in a]
job, presets = pos_args[0], pos_args[1].split(",")
frames = int(pos_args[2]) if len(pos_args) > 2 else 300
spacing = float(pos_args[3]) if len(pos_args) > 3 else 1.2
over, fit = {}, True
for a in sys.argv[1:]:
    if "=" in a:
        k, v = a.split("=", 1)
        if k == "fit":
            fit = v not in ("0", "false")
        else:
            over[k] = json.loads(v.lower() if v.lower() in ("true", "false") else v)

req = server.GarmentsReq(job=job, garments=[server.GarmentSpec(preset=p, fit=fit and p != "socks") for p in presets], spacing=spacing)
gs, meta = server.build_cached(req)
print(f"job {job} {'+'.join(presets)} figure {meta['figure']} | {meta['shape_info']['report']}")
for g in gs.stats()["garments"]:
    a = g["arrange"]
    print(f"  start {g['id']:9} particles {g['mesh']['particles']:6} pen {a['penetration_frac'] * 100:5.2f}% ({a['penetration_count']}) "
          f"sdf_min {a['sdf_min_m'] * 100:6.2f} cm | strain mean {a['strain_mean_pct']:5.1f}% max {a['strain_max_pct']:7.0f}% | seam gap max {a['seam_gap_max_cm']:5.1f} mean {a['seam_gap_mean_cm']:5.1f}")
sim, _ = server.make_simulation(req, over)
pos0, strain0 = sim.positions().copy(), sim.strain().copy()
t0 = time.perf_counter()
sim.step(frames)
wall = time.perf_counter() - t0
st = sim.stats()
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items() if k in ("frame", "phase", "avg_strain", "p95_strain", "max_strain", "max_seam_gap_cm", "penetration", "penetration_frac", "speed_max", "ms_avg")}, f"wall {wall:.1f}s")
pos, strain = sim.positions(), sim.strain()
uv, pid, names = gs.uv(), gs.piece_ids(), gs.piece_names()
for p in np.unique(pid):
    m = pid == p
    print(f"  {names[p]:18} n={m.sum():5} strain start mean {strain0[m].mean() * 100:5.1f}% max {strain0[m].max() * 100:6.0f}% | end mean {strain[m].mean() * 100:5.1f}% p95 {np.percentile(strain[m], 95) * 100:5.1f}% "
          f"| y {pos0[m, 1].min():.3f}..{pos0[m, 1].max():.3f} -> {pos[m, 1].min():.3f}..{pos[m, 1].max():.3f}")
seams = gs.seam_pairs()
gap = np.linalg.norm(pos[seams[:, 0]] - pos[seams[:, 1]], axis=1) * 100
for i in np.argsort(-gap)[:3]:
    a = seams[i, 0]
    print(f"  seam gap {gap[i]:.2f} cm at {names[pid[a]]} uv({uv[a, 0]:.1f},{uv[a, 1]:.1f})")
