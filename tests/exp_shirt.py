"""Shirt variants on a job (dev experiment): frame / parameter overrides -> drape numbers.  python tests/exp_shirt.py <job> [preset=shirt]"""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402
import tailor_rs  # noqa: E402

job = sys.argv[1]
preset = sys.argv[2] if len(sys.argv) > 2 else "shirt"
meas, mjson = server.rest_measure(job)
shape, _ = server.get_shape(job, "male" if preset == "mshirt" else "female")
frame0 = shape.frame()
variants = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else [["base", {}, {}]]
for name, fo, po in variants:
    frame = dict(frame0)
    frame.update(fo)
    fit = tailor_rs.fit_params(preset, mjson, None, False, frame)
    params = dict(fit["params"])
    params.update(po)
    js = tailor_rs.make_garment_json(preset, params, frame)
    sdf = server.get_entry(job)["sdf8"]
    gs = tailor_rs.build_garments([js], 1.2, "grid", None, shape, sdf, True)
    sim = tailor_rs.Simulation(gs, sdf, json.dumps({"floor_y": float(shape.params()["frame"]["floor_y"])}))
    sim.step(300)
    pid, names = gs.piece_ids(), gs.piece_names()
    st = sim.strain()
    s = sim.stats()
    groups = {"sleeve": [], "body": []}
    for p in np.unique(pid):
        m = pid == p
        n = names[p]
        (groups["sleeve"] if "leeve" in n else groups["body"] if any(k in n for k in ("Front", "Back", "back", "front", "shirtF", "shirtB")) else []).extend(st[m])
    if len(sys.argv) > 4:
        uv = gs.uv()
        # strain by region of the front piece: 5 cm bands in pattern y
        pos = sim.positions()
        for p in np.unique(pid):
            if sys.argv[4] in names[p]:
                m = pid == p
                for lo in range(-30, 60, 3):
                    mm = m & (uv[:, 1] >= lo) & (uv[:, 1] < lo + 3)
                    if mm.any():
                        print(f"     {names[p]} y {lo:3}..{lo + 3:3} n {mm.sum():3} mean {st[mm].mean() * 100:5.1f}% max {st[mm].max() * 100:5.0f}%")
                idx = np.where(m)[0]
                for i in idx[np.argsort(-st[idx])[:5]]:
                    print(f"       worst strain {st[i] * 100:4.0f}% uv({uv[i, 0]:.1f},{uv[i, 1]:.1f}) pos ({pos[i, 0]:.3f},{pos[i, 1]:.3f},{pos[i, 2]:.3f})")
    print(f"{name:26} avg {s['avg_strain'] * 100:5.2f}% gap {s['max_seam_gap_cm']:5.2f} | body {np.mean(groups['body']) * 100:5.1f}% sleeve {np.mean(groups['sleeve']) * 100:5.1f}% | cap {params.get('capHeight')} swid {params.get('sleeveWidth')}")
