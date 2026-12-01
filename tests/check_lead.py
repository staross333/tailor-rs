"""Sanity check of server.lead_mats: t=0 -> identity, t=1 -> clip frame 0; body size stays sane in between."""
import sys
import numpy as np
from tailor_app import server

job = sys.argv[1] if len(sys.argv) > 1 else "48a4f2b9"
clip = sys.argv[2] if len(sys.argv) > 2 else "walk"
ent = server.get_entry(job)
mats = server.get_clip(job, clip, True)["mats"]
pkg, body = ent["pkg"], ent["body"]
m0 = mats[0].astype(np.float64)
print("t=0 vs identity:", np.abs(server.lead_mats(pkg, m0, 0.0) - np.eye(4)).max())
print("t=1 vs frame 0 :", np.abs(server.lead_mats(pkg, m0, 1.0) - m0).max())
rest = pkg["verts"]
p1 = body.pose(mats[0])
for t in (0.0, 0.25, 0.5, 0.75, 1.0):
    p = body.pose(server.lead_mats(pkg, m0, t))
    lin = rest + (p1 - rest) * t
    print(f"t={t:.2f} bbox {np.ptp(p, 0).round(3)}  max diff vs vertex lerp {np.linalg.norm(p - lin, axis=1).max() * 100:.1f} cm")
