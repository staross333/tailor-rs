"""Armhole / sleeve numbers of a fitted shirt on a job (dev):  python tests/diag_sleeve_fit.py <job> [preset=shirt]"""
import json
import sys

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402
import tailor_rs  # noqa: E402

job = sys.argv[1]
preset = sys.argv[2] if len(sys.argv) > 2 else "shirt"
meas, mjson = server.rest_measure(job)
shape, info = server.get_shape(job, "male" if preset == "mshirt" else "female")
frame = shape.frame()
fit = tailor_rs.fit_params(preset, mjson, None, False, frame)
print("fit:", fit["report"])
res = json.loads(tailor_rs.make_pattern(preset, fit["params"], frame))
print("frame", {k: round(v, 1) for k, v in frame.items()}, "params", {k: v for k, v in fit["params"].items() if k in ("bust", "chest", "sleeveWidth", "capHeight", "sleeveLength", "length")})
for p in res["outline"]["pieces"]:
    xs = [q[0] for q in p["polygon"]]
    ys = [q[1] for q in p["polygon"]]
    print(f"  {p['id']:10} width {max(xs) - min(xs):5.1f} height {max(ys) - min(ys):5.1f} edges", [round(e["length"], 1) for e in p["edges"]])
for s in res["outline"]["seams"]:
    print("  seam", s.get("a", s.get("pieceA")), s.get("b", s.get("pieceB")), {k: (round(v, 1) if isinstance(v, float) else v) for k, v in s.items() if k.startswith("len") or k in ("difference", "diff")})
p = shape.params()
print("arm angle", round(p["arm_angle_deg"], 1), "joint", [round(x * 100, 1) for x in p["shoulder_joint"]], "r_deltoid", round(p["r_deltoid"] * 100, 1))
print("bicep girth", meas["girth_cm"]["bicep_L"], "elbow", meas["girth_cm"]["elbow_L"], "wrist", meas["girth_cm"]["wrist_L"], "upper_arm_length", meas["length_cm"]["upper_arm_length"])
