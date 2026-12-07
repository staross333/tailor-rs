"""Export tab check, in process (no server): drape shirt + skirt, record a short clip, skin the game mesh, export .blend
files with Blender and verify them in Blender (objects, materials, and the posed body of a clip frame = the Rust LBS).
Usage: python tests/export_blend.py [job] [clip] [drape_frames] [seconds]   (writes build/export_test/*.blend)"""
import json
import os
import subprocess
import sys
import time

import numpy as np

from toile import export as ex
from toile import server, soma_io

JOB = sys.argv[1] if len(sys.argv) > 1 else soma_io.list_jobs()[0]["id"]
CLIP = sys.argv[2] if len(sys.argv) > 2 else "walk"
DRAPE = int(sys.argv[3]) if len(sys.argv) > 3 else 150
SECONDS = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
OUT = os.path.join(os.path.dirname(__file__), "..", "build", "export_test")
os.makedirs(OUT, exist_ok=True)

blender = ex.find_blender()
print("blender:", blender)
if not blender["path"]:
    raise SystemExit("no Blender")

w = server.SimWorker()          # not started: driven synchronously


def msgs():
    out = w.drain()
    for m in out:
        if m.get("type") == "error":
            raise SystemExit(m)
    return out


def export(name, **opts):
    path = os.path.abspath(os.path.join(OUT, name + ".blend"))
    if os.path.isfile(path):
        os.remove(path)
    t0 = time.perf_counter()
    w._handle({"cmd": "export", "path": path, **opts})
    while True:
        for m in msgs():
            if m.get("type") == "export" and m["state"] != "running":
                if m["state"] == "error":
                    raise SystemExit(m["message"])
                print(f"{name}: {m['path']} in {time.perf_counter() - t0:.1f} s, warnings {m['warnings']}")
                return path
        time.sleep(0.2)


w._handle({"cmd": "init", "job": JOB, "spacing": 1.2, "garments": [{"preset": "shirt", "fit": True}, {"preset": "skirt", "fit": True}]})
msgs()
w._handle({"cmd": "step", "n": DRAPE})
w._handle({"cmd": "record", "clip": CLIP, "in_place": True, "seconds": SECONDS})
while not w.rec["done"]:
    w._rec_step()
msgs()
w._handle({"cmd": "skin", "retopo_spacing": 2.5})
msgs()
n_pieces = sum(len(g["pieces"]) for g in server.build_cached(w.req)[0].garment_info())
mats = [{"name": "Red", "color": [0.8, 0.1, 0.1]}, {"name": "Navy", "color": [0.1, 0.15, 0.4]}]
pm = [i % 2 for i in range(n_pieces)]
common = {"materials": mats, "piece_materials": pm, "retopo_spacing": 2.5, "body": True, "rig": True}

a = export("game_skinned", mesh="game", hide_body=True, clip=CLIP, in_place=True, **common)
b = export("game_baked", mesh="game", hide_body=False, clip=CLIP, in_place=True, baked=True, **common)
c = export("sim_static", mesh="sim", clip="", **{**common, "rig": False})
d = export("game_rebuilt", mesh="game", hide_body=False, clip=CLIP, in_place=True, base=False, **common)   # no Character.blend

# reference: LBS of the body at clip frame FR (Blender frame FR + 1) with all the weights (Blender uses every vertex
# group; the Rust LBS keeps the 8 largest, a few mm to cm apart where many joints mix)
FR = 10
ent = server.get_entry(JOB)
pkg = ent["pkg"]
ref = server._numpy_lbs(pkg["verts"], pkg["weights"], server.get_clip(JOB, CLIP, True)["mats"][FR], top8=False).astype(np.float32)
np.save(os.path.join(OUT, "ref_body.npy"), ref)
rec = w.rec
n = len(rec["x0"])
np.save(os.path.join(OUT, "ref_cloth.npy"), np.frombuffer(rec["frames"][FR], "<f4", count=n * 3).reshape(n, 3))

CHECK = r'''
import bpy, sys, json, numpy as np
argv = sys.argv[sys.argv.index("--") + 1:]
ref = np.load(argv[0]); fr = int(argv[1])
sc = bpy.context.scene
out = {"objects": {o.name: o.type for o in bpy.data.objects}, "frames": [sc.frame_start, sc.frame_end], "fps": sc.render.fps}
for o in bpy.data.objects:
    if o.type == "MESH":
        out[o.name] = {"verts": len(o.data.vertices), "faces": len(o.data.polygons), "groups": len(o.vertex_groups),
                       "materials": [m.name for m in o.data.materials], "uv": len(o.data.uv_layers),
                       "shape_keys": len(o.data.shape_keys.key_blocks) if o.data.shape_keys else 0}
        use = {}                                             # open edges = hems and openings once the seams are welded
        for p in o.data.polygons:
            for k in p.edge_keys:
                use[k] = use.get(k, 0) + 1
        cnt = np.bincount(list(use.values()))
        out[o.name]["open_edges"] = int(cnt[1]) if len(cnt) > 1 else 0
        out[o.name]["nonmanifold_edges"] = int(cnt[3:].sum())
out["images"] = {i.name: {"packed": bool(i.packed_file), "size": list(i.size)} for i in bpy.data.images if i.source == "FILE"}
body = bpy.data.objects.get("Body") or bpy.data.objects.get("Character_LOD0")
if body is not None and body.modifiers and len(body.data.vertices) == len(ref):     # not cut under the clothes
    sc.frame_set(fr + 1)
    dg = bpy.context.evaluated_depsgraph_get()
    me = body.evaluated_get(dg).to_mesh()
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    yup = np.stack([co[:, 0], co[:, 2], -co[:, 1]], 1)
    d = np.linalg.norm(yup - ref, axis=1)
    out["body_vs_lbs_max_mm"] = float(d.max() * 1000)
for o in bpy.data.objects:
    if o.type == "MESH" and o.data.shape_keys:
        sc.frame_set(fr + 1)
        dg = bpy.context.evaluated_depsgraph_get()
        me = o.evaluated_get(dg).to_mesh()
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
        kb = o.data.shape_keys.key_blocks[f"frame_{fr:04d}"]
        k = np.empty(len(kb.data) * 3, np.float32); kb.data.foreach_get("co", k)
        out[o.name + "_baked_frame_err_mm"] = float(np.abs(co - k).max() * 1000)
print("CHECK", json.dumps(out))
'''
script = os.path.join(OUT, "check_blend.py")
with open(script, "w") as f:
    f.write(CHECK)
for p in (a, b, c, d):
    r = subprocess.run([blender["path"], "-b", p, "--python", script, "--", os.path.join(OUT, "ref_body.npy"), str(FR)],
                       capture_output=True, text=True, timeout=300)
    line = [l for l in r.stdout.splitlines() if l.startswith("CHECK")]
    print(os.path.basename(p), json.loads(line[0][6:]) if line else r.stdout[-2000:] + r.stderr[-2000:])
