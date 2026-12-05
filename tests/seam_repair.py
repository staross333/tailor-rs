"""Seam repair check, in process: drape shirt + skirt, record a clip with seam repair on and off, compare the seam gaps
(split by a limb, e.g. the left armpit side seam in the walk) per clip frame.
Usage: python tests/seam_repair.py [job] [clip] [drape_frames] [seconds] [modes]   (modes: "on,off" default)"""
import sys
import time

import numpy as np

from tailor_app import server

JOB = sys.argv[1] if len(sys.argv) > 1 else "48a4f2b9"
CLIP = sys.argv[2] if len(sys.argv) > 2 else "walk"
DRAPE = int(sys.argv[3]) if len(sys.argv) > 3 else 300
SECONDS = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
MODES = (sys.argv[5] if len(sys.argv) > 5 else "on,off").split(",")


def run(repair: bool):
    w = server.SimWorker()          # not started: driven synchronously
    w._handle({"cmd": "init", "job": JOB, "spacing": 1.2, "params": {"gpu": True, "seam_repair": repair},
               "garments": [{"preset": "shirt", "fit": True}, {"preset": "skirt", "fit": True}]})
    for m in w.drain():
        if m.get("type") == "error":
            raise SystemExit(m)
    w._handle({"cmd": "step", "n": DRAPE})
    w._handle({"cmd": "record", "clip": CLIP, "in_place": True, "seconds": SECONDS})
    n = w.sim.n_particles
    seams = np.asarray(server.build_cached(w.req)[0].seam_pairs(), dtype=np.int64)   # same indices as the particles
    t0 = time.perf_counter()
    rows = []
    while not w.rec["done"]:
        w._rec_step()
        if w.rec["k"] >= w.rec["lead"] and w.rec["frames"]:
            st = w.sim.stats()
            rows.append((len(w.rec["frames"]) - 1, st["max_seam_gap_cm"], st["avg_strain"] * 100, st["p95_strain"] * 100,
                         st["penetration"], st.get("seam_repair", 0), st.get("seam_repair_particles", 0)))
    wall = time.perf_counter() - t0
    gaps = None
    P = [np.frombuffer(b, dtype="<f4")[:n * 3].reshape(-1, 3) for b in w.rec["frames"]]
    if seams is not None and len(seams):
        gaps = np.array([np.linalg.norm(p[seams[:, 0]] - p[seams[:, 1]], axis=1) for p in P]) * 100   # frames x seams, cm
    # strain hot spots of the worst frame: particles > 50% strain by the body bone under them
    S = [np.frombuffer(b, dtype="<f4")[n * 3:n * 4] for b in w.rec["frames"]]
    f = int(np.argmax([s.mean() for s in S]))
    ent = server.get_entry(JOB)
    mats = server.get_clip(JOB, CLIP, True)["mats"]
    body = np.asarray(ent["body"].pose(mats[f]))
    near = server.nearest_vertex(P[f], body)
    W = np.asarray(ent["pkg"]["weights"])
    names = list(ent["pkg"]["joint_names"])
    bone = W[near].argmax(1)
    hot = S[f] > 0.5
    cnt = {}
    for b in bone[hot]:
        cnt[str(names[b])] = cnt.get(str(names[b]), 0) + 1
    gm = ent["body"].bake_sdf(body, 0.01, 0.05).sample(P[f].astype(np.float32))
    hotspots = (f, float(S[f].mean()), int(hot.sum()), sorted(cnt.items(), key=lambda kv: -kv[1])[:8],
                float(np.median(np.asarray(gm)[hot])) if hot.any() else 0.0)
    w.drain()
    return rows, gaps, wall, hotspots


for mode in MODES:
    rows, gaps, wall, hs = run(mode == "on")
    print(f"\n=== seam repair {mode}: {len(rows)} clip frames recorded in {wall:.0f} s")
    print("frame | max gap cm | avg strain % | p95 % | inside | repairing seams / particles")
    for r in rows[::6] + [rows[-1]]:
        print(f"{r[0]:5} | {r[1]:10.2f} | {r[2]:12.2f} | {r[3]:5.1f} | {r[4]:6} | {r[5]:4} / {r[6]}")
    if gaps is not None:
        print(f"seam pairs open > 1 cm, per frame: mean {np.mean((gaps > 1).sum(1)):.1f}, max {(gaps > 1).sum(1).max()}; "
              f"> 3 cm: max {(gaps > 3).sum(1).max()}; worst gap over the clip {gaps.max():.1f} cm; "
              f"p99 over frames x seams {np.percentile(gaps, 99):.2f} cm")
    print(f"worst frame {hs[0]}: mean strain {hs[1] * 100:.1f}%, {hs[2]} particles > 50%, by bone under them {hs[3]}, "
          f"their median body distance {hs[4] * 100:.1f} cm")
