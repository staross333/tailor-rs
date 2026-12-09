"""Show a body hide mask in the open page (without reloading it): hidden body triangles removed, cloth hidden, screenshots.

    .venv/Scripts/python.exe scripts/mask_view.py <variant> [restore]
variant: skinned | both (skinned + recorded sim, what skin_retopo uses) | current (the last skin's mask)
restore: put the full body index and the cloth back
"""
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8770"


def post(path, body):
    req = urllib.request.Request(BASE + path, data=body.encode(), method="POST")
    try:
        return json.loads(urllib.request.urlopen(req, timeout=600).read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{e}\n{e.read().decode(errors='replace')}")


def get(path):
    return json.loads(urllib.request.urlopen(BASE + path, timeout=60).read())


if len(sys.argv) > 2 and sys.argv[2] == "restore":
    print(post("/api/debug/eval", "const g=T.S.bodyMesh.geometry; if(g.userData.fullIndex) g.setIndex(g.userData.fullIndex);"
               " T.retopo.group.visible=true; return 1"))
    raise SystemExit

variant = sys.argv[1] if len(sys.argv) > 1 else "both"
py = f'''
import numpy as np, importlib
from toile import skin as skm
importlib.reload(skm)
sk = w.skin["sk"]; rt = w.skin["rt"]; r = w.skin["rec"]
ent = srv.get_entry(w.job); body = ent["body"]
mats = srv.get_clip(w.job, r["clip"], r["in_place"])["mats"]
if "{variant}" == "current":
    h = sk["hide"]
else:
    meshes = [sk["skinned"]]
    if "{variant}" == "both":
        idx, bary = rt.locator(); idx = np.asarray(idx, np.int64); bary = np.asarray(bary, np.float32); n = len(r["x0"])
        Y = np.stack([(np.frombuffer(r["frames"][f], dtype="<f4", count=n * 3).reshape(n, 3)[idx] * bary[:, :, None]).sum(1)
                      for f in range(len(sk["skinned"]))])
        meshes = skm.hide_variants(sk["skinned"], Y, sk["dev_raw"])
    h = skm.body_hide_mask(body, ent["pkg"], mats, sk["bind"], meshes, np.asarray(rt.tris(), np.int64), srv.nearest_vertex,
                           seams=np.asarray(rt.seam_pairs(), np.int64).reshape(-1, 2), legs_only=(1,) if len(meshes) > 1 else ())
result = np.where(h)[0].tolist()
'''
hid = post("/api/debug/py", py)["result"]
js = f'''const hid = {json.dumps(hid)}; const g = T.S.bodyMesh.geometry;
if (!g.userData.fullIndex) g.userData.fullIndex = g.index;
const h = new Uint8Array(g.attributes.position.count); for (const i of hid) h[i] = 1;
const src = g.userData.fullIndex.array, keep = [];
for (let t = 0; t < src.length; t += 3) if (!(h[src[t]] && h[src[t+1]] && h[src[t+2]])) keep.push(src[t], src[t+1], src[t+2]);
g.setIndex(new T.THREE.BufferAttribute(new Uint32Array(keep), 1));
T.retopo.group.visible = false; if (T.garmentMesh) T.garmentMesh.visible = false;
return [hid.length, src.length / 3 - keep.length / 3];'''
print(variant, "hidden verts, tris:", post("/api/debug/eval", js)["result"])
for name, cam in (("front", "0.9,1.4,2.0,0,1.0,0"), ("back", "-0.9,1.4,-2.0,0,1.0,0")):
    print(get(f"/api/debug/shot?name=mask_{variant}_{name}&cam={cam}")["path"])
