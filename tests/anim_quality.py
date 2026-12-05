"""Animated cloth quality, in process (no server needed): drape shirt + skirt on a job, record a clip, report per garment /
piece what goes wrong in animation:
  - strain: mean, p95, share of particles over 10% / 25% (overstretch), worst frame;
  - deviation from plain skinning (cloth_deviation): p50 / p95 / p99 cm. Cloth carried away by a limb (wrapped around an
    arm, pulled between the legs) is far from where skinning would put it;
  - limb capture: torso / skirt particles (rest drape nearest to core / legs) that end up within 2 cm of an arm while
    > 6 cm from the torso (wrapped around the arm);
  - penetration of the full body (particles more than 5 mm inside), max seam gap.
Frames are saved to debug/rec_<tag>.npy (F, N, 4: xyz + strain) for viewing.

Usage: scripts/py.sh tests/anim_quality.py <tag> [clip=walk] [drape=300] [seconds=3] [garments=shirt,skirt] [sim_param=value ...]
"""
import json
import sys
import time

import numpy as np

from tailor_app import server

TAG = sys.argv[1] if len(sys.argv) > 1 else "base"
opts = {"job": "48a4f2b9", "clip": "walk", "drape": "300", "seconds": "3", "garments": "shirt,skirt", "layers": "1",
        "in_place": "1"}
params = {"gpu": True}
for a in sys.argv[2:]:
    k, v = a.split("=", 1)
    if k in opts:
        opts[k] = v
    else:
        try:
            params[k] = json.loads(v)
        except json.JSONDecodeError:
            params[k] = v
JOB, CLIP = opts["job"], opts["clip"]

w = server.SimWorker()          # not started: driven synchronously
w._handle({"cmd": "init", "job": JOB, "spacing": 1.2, "params": params,
           "garments": [{"preset": g, "fit": True} for g in opts["garments"].split(",")]})
for m in w.drain():
    if m.get("type") == "error":
        raise SystemExit(m)
t0 = time.perf_counter()
w._handle({"cmd": "step", "n": int(opts["drape"])})
drape_s = time.perf_counter() - t0
IN_PLACE = opts["in_place"] == "1"
w._handle({"cmd": "record", "clip": CLIP, "in_place": IN_PLACE, "seconds": float(opts["seconds"]), "layers": opts["layers"]})
t0 = time.perf_counter()
while not w.rec["done"]:
    w._rec_step()
rec_s = time.perf_counter() - t0
for m in w.drain():
    if m.get("type") == "error":
        raise SystemExit(m)

gs = server.build_cached(w.req)[0]
n = w.sim.n_particles
F = np.stack([np.concatenate([np.frombuffer(b, dtype="<f4")[:n * 3].reshape(n, 3),
                              np.frombuffer(b, dtype="<f4")[n * 3:n * 4].reshape(n, 1)], 1) for b in w.rec["frames"]])
np.save(f"debug/rec_{TAG}.npy", F.astype(np.float32))
P, S = F[..., :3], F[..., 3]

gid = np.asarray(gs.garment_ids())
pid = np.asarray(gs.piece_ids())
pnames = list(gs.piece_names())
gnames = [g.strip() for g in opts["garments"].split(",")]

ent = server.get_entry(JOB)
mats = server.get_clip(JOB, CLIP, IN_PLACE)["mats"]
body = ent["body"]
parts = np.asarray(body.parts())
dev = server.cloth_deviation(JOB, w.rec["frames"], mats) * 100        # cm, max over the clip
# left behind: particles far from the body at the last frame (cloth that froze while the body walked on)
pose_last = np.asarray(body.pose(mats[len(P) - 1]))
far = np.linalg.norm(P[-1] - pose_last[server.nearest_vertex(P[-1], pose_last)], axis=1) > 0.15

# limb capture: nearest body part per frame (every 3rd frame), from the body vertices
arm = (parts >= 1) & (parts <= 4)
pose0 = np.asarray(body.pose(mats[0]))
near0 = parts[server.nearest_vertex(P[0], pose0)]
torso_like = ~((near0 >= 1) & (near0 <= 4))
captured = np.zeros(n, bool)
pen = []
pen_own = {}
LAY = np.asarray(w.sim.body_layers()) if opts["layers"] == "1" else np.zeros(n, np.uint8)
for f in range(0, len(P), 3):
    pose = np.asarray(body.pose(mats[f]))
    ia = server.nearest_vertex(P[f], pose[arm])
    dist_arm = np.linalg.norm(P[f] - pose[arm][ia], axis=1)
    inn = server.nearest_vertex(P[f], pose[~arm])
    dist_torso = np.linalg.norm(P[f] - pose[~arm][inn], axis=1)
    captured |= torso_like & (dist_arm < 0.02) & (dist_torso > 0.06)
    g = body.bake_layers(pose, 0.015, 0.05)
    pf = P[f].astype(np.float32)
    d_own = np.zeros(n, np.float32)
    for l in range(4):
        m = LAY == l
        if m.any():
            d_own[m] = np.asarray(g.sample(pf[m], layer=l))
    pen.append(int((d_own < -0.01).sum()))
    pen_own[f] = d_own < -0.01

gaps = None
seams = np.asarray(gs.seam_pairs(), dtype=np.int64)
if len(seams):
    gaps = np.linalg.norm(P[:, seams[:, 0]] - P[:, seams[:, 1]], axis=2) * 100

print(f"\n=== {TAG}: {CLIP} {len(P)} frames, drape {drape_s:.0f} s, record {rec_s:.0f} s ({rec_s / max(1, w.rec['keys']) * 1000:.0f} ms/key)"
      f"  layers {opts['layers']}  params {params}")
if opts["layers"] == "1":
    lay = np.asarray(w.sim.body_layers())
    print("particles per layer (full, no arms, skirt, arms):", np.bincount(lay, minlength=4).tolist())
print(f"left behind (> 15 cm from the body at the end): " + ", ".join(f"{gnames[g]} {int(far[gid == g].sum())}" for g in range(len(gnames))))
print(f"overall: strain mean {S.mean() * 100:.2f}%  p95 {np.percentile(S, 95) * 100:.1f}%  >25% {np.mean(S > 0.25) * 100:.2f}%  "
      f"dev p95 {np.percentile(dev, 95):.1f} cm p99 {np.percentile(dev, 99):.1f}  captured {captured.sum()}  "
      f"inside own layer >1cm: max {max(pen)} (per 3rd frame: {' '.join(str(x) for x in pen[::3])})  seam gap p99 {np.percentile(gaps, 99) if gaps is not None else 0:.2f} max {gaps.max() if gaps is not None else 0:.1f} cm")
print(f"{'garment / piece':24} {'n':>6} {'strain%':>7} {'p95%':>6} {'>10%':>6} {'>25%':>6} {'dev50':>6} {'dev95':>6} {'dev99':>6} {'capt':>5}")
for g in range(len(gnames)):
    sel = gid == g
    rows = [(gnames[g], sel)] + [("  " + pnames[p], pid == p) for p in np.unique(pid[sel])]
    for name, m in rows:
        s = S[:, m]
        print(f"{name[:24]:24} {m.sum():6} {s.mean() * 100:7.2f} {np.percentile(s, 95) * 100:6.1f} {np.mean(s > 0.10) * 100:6.1f} "
              f"{np.mean(s > 0.25) * 100:6.2f} {np.percentile(dev[m], 50):6.1f} {np.percentile(dev[m], 95):6.1f} "
              f"{np.percentile(dev[m], 99):6.1f} {captured[m].sum():5}")
worst = int(np.argmax(S.mean(1)))
print(f"worst frame {worst}: strain mean {S[worst].mean() * 100:.2f}%; strain per frame (every 10th): "
      + " ".join(f"{S[f].mean() * 100:.1f}" for f in range(0, len(S), 10)))
