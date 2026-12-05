"""Show a headless recording (debug/rec_<tag>.npy from tests/anim_quality.py) in the open page and screenshot frames.
The server session's recording frames are replaced by the file's (same job / garments => same particle count), then the page
frame slider is moved so the page fetches the body pose + cloth frame.
Usage: .venv/Scripts/python.exe scripts/show.py <tag> <frame>[,<frame>...] [cam=px,py,pz,tx,ty,tz] [name=prefix]"""
import json
import os
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8770"
tag = sys.argv[1]
frames = [int(f) for f in sys.argv[2].split(",")]
opts = dict(a.split("=", 1) for a in sys.argv[3:])
cam = opts.get("cam", "")
name = opts.get("name", tag)
rec_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "debug", f"rec_{tag}.npy"))


def post(path, body):
    req = urllib.request.Request(BASE + path, data=body.encode(), method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def get(path):
    return json.loads(urllib.request.urlopen(BASE + path, timeout=60).read())


code = f"""
import numpy as np
F = np.load({rec_path!r})
n = w.sim.n_particles
assert F.shape[1] == n, (F.shape, n)
if w.rec is None:
    raise RuntimeError('record something in the page first (the page needs a recording to play)')
w.rec['frames'] = [np.ascontiguousarray(np.concatenate([f[:, :3].ravel(), f[:, 3]])).astype('<f4').tobytes() for f in F]
result = len(w.rec['frames'])
"""
print(post("/api/debug/py", code))
for f in frames:
    js = f"const e=document.getElementById('frame'); e.value={f}; e.dispatchEvent(new Event('input')); return e.value"
    post("/api/debug/eval", js)
    time.sleep(1.2)
    print(get(f"/api/debug/shot?name={name}_{f}&cam={cam}"))
