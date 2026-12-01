"""Where are the strain / seam-gap hot spots after N frames? (dev diagnostic)  python tests/diag_drape.py [job] [frames] [key=value ...]"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402

args = [a for a in sys.argv[1:] if "=" not in a]
job = args[0] if args else "48a4f2b9"
frames = int(args[1]) if len(args) > 1 else 300
over = {}
for a in sys.argv[1:]:
    if "=" in a:
        k, v = a.split("=", 1)
        over[k] = json.loads(v.lower() if v.lower() in ("true", "false") else v)
req = server.GarmentsReq(job=job, garments=[server.GarmentSpec(preset="shirt", fit=True), server.GarmentSpec(preset="skirt", fit=True)])
gs, meta = server.build_cached(req)
sim, _ = server.make_simulation(req, over)
pos0 = sim.positions().copy()
strain0 = sim.strain().copy()
sim.step(frames)
pos, strain = sim.positions(), sim.strain()
uv, pid, names, info = gs.uv(), gs.piece_ids(), gs.piece_names(), gs.garment_info()
seams = gs.seam_pairs()
st = sim.stats()
print("fits:", meta["fits"], "| shape:", meta["shape_info"]["report"], "| floor_y", meta["shape"]["frame"]["floor_y"])
for p in np.unique(pid):
    m = pid == p
    print(f"  {names[p]:16} y range {pos[m, 1].min():.3f}..{pos[m, 1].max():.3f} (start {pos0[m, 1].min():.3f}..{pos0[m, 1].max():.3f})")
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()})
gap = np.linalg.norm(pos[seams[:, 0]] - pos[seams[:, 1]], axis=1) * 100
gap0 = np.linalg.norm(pos0[seams[:, 0]] - pos0[seams[:, 1]], axis=1) * 100
print("initial gap max %.1f cm; now max %.2f" % (gap0.max(), gap.max()))
for i in np.argsort(-gap)[:8]:
    a = seams[i, 0]
    print(f"  seam {i} gap {gap[i]:.2f} cm (start {gap0[i]:.1f}) at {names[pid[a]]} uv({uv[a, 0]:.1f},{uv[a, 1]:.1f}) y={pos[a, 1]:.2f}")
print("top strain:")
for i in np.argsort(-strain)[:10]:
    print(f"  v{i} strain {strain[i] * 100:.0f}% at {names[pid[i]]} uv({uv[i, 0]:.1f},{uv[i, 1]:.1f}) y={pos[i, 1]:.2f}")
# strain per piece
print("mean strain per piece:")
for p in np.unique(pid):
    m = pid == p
    print(f"  {names[p]:16} n={m.sum():5} start mean {strain0[m].mean() * 100:5.2f}% p95 {np.percentile(strain0[m], 95) * 100:5.1f}% | now mean {strain[m].mean() * 100:5.2f}% p95 {np.percentile(strain[m], 95) * 100:5.1f}% max {strain[m].max() * 100:5.0f}%")
