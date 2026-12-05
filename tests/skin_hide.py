"""Body showing through the skinned game mesh (Retopo tab), on the live server's last recording + skin.

Reloads tailor_app.skin in the server, re-skins the shown game mesh and reports per sampled clip frame the game vertices
inside the body (posed body SDF), for the old weights (nearest body vertex, smoothed everywhere, no push-out) and the new
skinning, and how much of the body the hide mask removes.

    .venv/Scripts/python.exe tests/skin_hide.py
"""
import json
import urllib.request

CODE = r'''
import importlib, time
import numpy as np
from tailor_app import skin as skm
importlib.reload(skm)
if w.skin is None:
    raise ValueError("skin the game mesh first (Retopo tab)")
r, rt = w.skin["rec"], w.skin["rt"]
ent = srv.get_entry(w.job); body, pkg = ent["body"], ent["pkg"]
mats = srv.get_clip(w.job, r["clip"], r["in_place"])["mats"]
t0 = time.perf_counter()
sk = skm.skin_retopo(rt, r["x0"], r["frames"], mats, pkg, srv.nearest_vertex, ent["sdf8"], body)
ms = (time.perf_counter() - t0) * 1000
old = w.skin["sk"]
rows = []
for f in list(range(0, len(sk["skinned"]), 10)):
    g = body.bake_sdf(body.pose(mats[f]), 0.01, 0.05)
    do = np.asarray(g.sample(old["skinned"][f])); dn = np.asarray(g.sample(sk["skinned"][f]))
    rows.append([f, int((do < 0).sum()), int((dn < 0).sum()), round(float(dn.min()) * 1000, 1)])
h = sk["hide"]; tris = pkg["tris"]
# where the new skinning still pokes in: body part under it, and is the body there hidden by the mask
parts = np.asarray(body.parts())
f = rows[-1][0]
bp = body.pose(mats[f]); g = body.bake_sdf(bp, 0.01, 0.05)
dn = np.asarray(g.sample(sk["skinned"][f])); bad = np.where(dn < 0)[0]
nv = srv.nearest_vertex(sk["skinned"][f][bad], bp)
d0 = np.asarray(ent["sdf8"].sample(sk["bind"][bad]))
where = [[int(parts[v]), bool(h[v]), round(float(dn[i]) * 1000, 1), round(float(d0[k]) * 1000, 1)] for k, (i, v) in enumerate(zip(bad, nv))]
# coverage before erosion, per criterion (frame 0)
bn = np.asarray(body.normals(body.pose(mats[0]))); pts = sk["skinned"][0]; b0 = np.asarray(body.pose(mats[0]))
c = srv.nearest_vertex(b0, pts); dv = pts[c] - b0; dd = np.linalg.norm(dv, axis=1)
st = {}
t1 = time.perf_counter()
skm.body_hide_mask(body, pkg, mats, sk["bind"], [sk["skinned"]], np.asarray(rt.tris(), np.int64), srv.nearest_vertex, st)
cov = {"mask ms (skinned only)": round((time.perf_counter() - t1) * 1000), "mask stages (frame, hidden so far)": st,"near<3cm": int((dd < skm.HIDE_COVER).sum()), "+outside": int(((dd < skm.HIDE_COVER) & ((dv * bn).sum(1) > -0.005)).sum())}
result = {"ms": round(ms), "game_verts": len(sk["bind"]), "frame, inside old, inside new, deepest new mm": rows,
          "body hidden verts": int(h.sum()), "of": len(h), "hidden tris": int(h[tris].all(1).sum()), "tris": len(tris),
          "bind min dist mm": round(float(np.asarray(ent["sdf8"].sample(sk["bind"])).min()) * 1000, 1),
          f"inside at frame {f}: body part, body hidden, depth mm, bind dist mm": where, "coverage frame 0": cov}
'''

req = urllib.request.Request("http://127.0.0.1:8770/api/debug/py", data=CODE.encode(), method="POST")
try:
    out = json.loads(urllib.request.urlopen(req, timeout=600).read())
except urllib.error.HTTPError as e:
    raise SystemExit(f"{e}\n{e.read().decode(errors='replace')}")
for k, v in out.get("result", out).items():
    print(f"{k}: {v}")
