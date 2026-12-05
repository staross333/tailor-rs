"""Where does strain blow up in a recording (debug/rec_<tag>.npy)? Per piece strain per frame, and the high strain particles of a
frame by height / position. Usage: scripts/py.sh scripts/hot.py <tag> [frame]"""
import sys

import numpy as np

from tailor_app import server

tag = sys.argv[1]
F = np.load(f"debug/rec_{tag}.npy")
P, S = F[..., :3], F[..., 3]
req = server.GarmentsReq(job="48a4f2b9", garments=[server.GarmentSpec(preset="shirt", fit=True), server.GarmentSpec(preset="skirt", fit=True)])
gs = server.build_cached(req)[0]
pid = np.asarray(gs.piece_ids())
names = list(gs.piece_names())
print("frame " + " ".join(f"{n.split('/')[-1]:>8}" for n in names))
for f in range(0, len(S), 5):
    print(f"{f:5} " + " ".join(f"{S[f, pid == p].mean() * 100:8.1f}" for p in range(len(names))))
f = int(sys.argv[2]) if len(sys.argv) > 2 else int(np.argmax(S.mean(1)))
# first frame where each particle exceeds 50 % strain
f0 = int(sys.argv[3]) if len(sys.argv) > 3 else 10       # ignore particles already hot in the first frames (drape spots)
early = (S[:f0] > 0.5).any(0)
first = np.where((S > 0.5).any(0) & ~early, (S > 0.5).argmax(0), -1)
hot = first >= 0
print(f"particles ever > 50%: {hot.sum()}; first frames: {np.bincount(first[hot])[np.bincount(first[hot]) > 0][:20]} at "
      f"{np.nonzero(np.bincount(first[hot]))[0][:20]}")
e = first[hot].min() if hot.any() else 0
seed = hot & (first == e)
print(f"earliest frame {e}: {seed.sum()} particles, pieces {[names[p] for p in np.unique(pid[seed])]}, "
      f"pos mean {P[e, seed].mean(0).round(3)} y range {P[e, seed, 1].min():.3f}..{P[e, seed, 1].max():.3f}")
ent = server.get_entry("48a4f2b9")
parts = np.asarray(ent["body"].parts())
mats = server.get_clip("48a4f2b9", "walk", True)["mats"]
for ff in sorted(set(first[hot]))[:8]:
    sel = first == ff
    pose = np.asarray(ent["body"].pose(mats[ff]))
    near = server.nearest_vertex(P[ff, sel], pose)
    d = np.linalg.norm(P[ff, sel] - pose[near], axis=1)
    print(f"frame {ff}: {sel.sum()} new hot particles, pieces {sorted(set(names[p].split('/')[-1] for p in pid[sel]))}, "
          f"nearest body parts {np.bincount(parts[near], minlength=9).tolist()}, body distance cm {np.round(d * 100, 1).tolist()[:6]}")
