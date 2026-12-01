"""POST /api/retopo for shirt + skirt on a job (server on PORT, default 8791) and print counts + a posing sanity check.
usage: python tests/retopo_server_check.py [job] [port]"""
import json
import struct
import sys
import time
import urllib.request

import numpy as np

job = sys.argv[1] if len(sys.argv) > 1 else "48a4f2b9"
port = sys.argv[2] if len(sys.argv) > 2 else "8791"
base = f"http://127.0.0.1:{port}"


def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=300).read()


for _ in range(60):
    try:
        urllib.request.urlopen(base + "/api/info", timeout=2).read()
        break
    except Exception:
        time.sleep(1)

body = {"job": job, "garments": [{"preset": "shirt", "fit": True}, {"preset": "skirt", "fit": True}], "spacing": 1.2, "style": "grid", "layering": True}


def split(buf):
    hl = struct.unpack_from("<I", buf, 0)[0]
    return json.loads(buf[4:4 + hl]), 4 + hl


gbuf = post("/api/garments", body)
gh, off = split(gbuf)
sim = np.frombuffer(gbuf, "<f4", gh["vcount"] * 3, off).reshape(-1, 3)
sim_gid = np.frombuffer(gbuf, np.uint8, gh["vcount"], len(gbuf) - gh["vcount"])

t0 = time.perf_counter()
buf = post("/api/retopo", {**body, "retopo_spacing": 2.5})
ms = (time.perf_counter() - t0) * 1000
h, off = split(buf)
M, T, Q, E = h["mcount"], h["tcount"], h["qcount"], h["ecount"]
take = lambda dt, n: (np.frombuffer(buf, dt, n, off), off + n * np.dtype(dt).itemsize)
uv, off = take("<f4", M * 2)
tris, off = take("<u4", T * 3)
quads, off = take("<u4", Q * 4)
wire, off = take("<u4", E * 2)
patch, off = take("<u4", Q)
pid, off = take("<u4", M)
idx, off = take("<u4", M * 3)
bary, off = take("<f4", M * 3)
gid, off = take(np.uint8, M)
assert off == len(buf), (off, len(buf))
print(f"POST /api/retopo {ms:.0f} ms, {len(buf)} bytes: {M} vertices, {Q} quads, {T} tris, {E} wire edges, {int(patch.max()) + 1} patches")
for g in h["stats"]["garments"]:
    print(f"  {g['id']}: {g['quads']} quads, {g['patches']} patches, {g['vertices']} vertices, seam pairs {g['seam_pairs']}, locator clamped {g['locator_clamped']} unbound {g['locator_unbound']}")
    print("   ", g["log"])
    print("   ", [(p["id"], p["quads"], p["patches"], "s" if p["symmetric"] else "", p["fallback"], p["invalid"]) for p in g["pieces"]])
idx = idx.reshape(-1, 3)
bary = bary.reshape(-1, 3)
P = (sim[idx] * bary[:, :, None]).sum(1)
d = np.empty(M, np.float32)
for s in range(0, M, 512):
    a = P[s:s + 512]
    d[s:s + 512] = np.sqrt(((a[:, None, :] - sim[None, :, :]) ** 2).sum(2).min(1))
print(f"posed on the arranged cloth: distance to the nearest sim vertex max {d.max() * 100:.2f} cm, mean {d.mean() * 100:.2f} cm "
      f"(sim spacing 1.2 cm); bary sum err {np.abs(bary.sum(1) - 1).max():.1e}, min bary {bary.min():.3f}; sim vertices {gh['vcount']} == {h['sim_vertices']}")
