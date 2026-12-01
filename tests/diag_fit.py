"""Frame / fit / arrangement diagnostic of a job (dev):  python tests/diag_fit.py [job]
Prints the body height, the landmark measurements, the BodyShape (BodyFitter port), the skeleton joints in studio space
and the frame / garment parameters derived from them."""
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402
import tailor_rs  # noqa: E402

job = sys.argv[1] if len(sys.argv) > 1 else "48a4f2b9"
ent = server.get_entry(job)
pkg = ent["pkg"]
rest = pkg["verts"]
h = rest[:, 1].max() - rest[:, 1].min()
print(f"job {job}: height {h:.3f} m, ymin {rest[:, 1].min():.3f}")
meas, mjson = server.rest_measure(job)
print("levels:", {k: round(v, 1) for k, v in meas["level_cm"].items()})
print("girths:", {k: round(v, 1) for k, v in meas["girth_cm"].items()})
print("lengths:", {k: round(v, 1) for k, v in meas["length_cm"].items()})
shape, info = server.get_shape(job, "female")
p = shape.params()
fr = p["frame"]
print("shape:", info["report"])
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items() if k not in ("torso_levels", "frame", "shoulder_joint")})
print("shoulder_joint (studio, rel. waist-y absolute):", [round(x, 3) for x in p["shoulder_joint"]], "frame", fr)
print("torso levels (dy from waist, a, b, cz cm):")
for r in p["torso_levels"]:
    print("   ", [round(x, 1) for x in r])
# skeleton joints in studio space
names, bw = pkg["joint_names"], pkg["bind_world"]
def studio(w):
    return np.array([w[0] - fr["cx"], w[1] - fr["floor_y"], fr["cz"] - w[2]])
print("joints (studio, cm): ")
for i, n in enumerate(names):
    low = n.lower()
    if any(k in low for k in ("shoulder", "clavicle", "arm", "elbow", "wrist", "hip", "thigh", "leg", "knee", "ankle", "neck", "spine", "pelvis", "hips", "head", "chest", "foot")):
        s = studio(bw[i][:3, 3]) * 100
        print(f"   {i:3} {n:28} x {s[0]:7.1f} y {s[1]:7.1f} z {s[2]:6.1f}")
print("frame (landmark estimate, old):", tailor_rs.frame_from_measure(mjson))
print("frame (BodyShape, Unity formula):", shape.frame(), "scale", round(p["scale"], 3))
for pid in ("shirt", "skirt", "pleated", "blouse", "mshirt", "trousers"):
    fit = tailor_rs.fit_params(pid, mjson)
    print(pid, "->", fit["report"])
