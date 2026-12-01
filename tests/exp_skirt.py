import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402

job = sys.argv[1]
variants = [("base", {}), ("w71.5", {"waist": 71.5}), ("w69.5", {"waist": 69.5}), ("w72.5", {"waist": 72.5}), ("hip92", {"hip": 92.0}),
            ("hd20", {"hipDepth": 20.0}), ("w71.5 hip92", {"waist": 71.5, "hip": 92.0})]
import tailor_rs
meas, mjson = server.rest_measure(job)
base = tailor_rs.fit_params("skirt", mjson)["params"]
for name, ov in variants:
    p = dict(base)
    p.update(ov)
    req = server.GarmentsReq(job=job, garments=[server.GarmentSpec(preset="skirt", params=p, fit=False)])
    gs, _ = server.build_cached(req)
    sim, _ = server.make_simulation(req)
    pid = gs.piece_ids()
    names = gs.piece_names()
    sim.step(300)
    pos, st = sim.positions(), sim.strain()
    band = np.array(["band" in names[i] for i in pid])
    s = sim.stats()
    print(f"{name:14} band y {pos[band, 1].mean():.3f} (start {sim.positions().shape and 0:.0f}) band strain {st[band].mean() * 100:5.1f}% avg {s['avg_strain'] * 100:.2f}% gap {s['max_seam_gap_cm']:.2f}")
