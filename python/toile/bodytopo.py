"""Game mesh with the body's own topology: the SOMA quads under each garment, moved onto the draped cloth.

For tight garments (leggings, sports bra) the cloth follows the skin, so the body's edge loops (made for animation:
rings around the joints) suit the game mesh better than quads laid out on the flat pattern. Every body vertex finds its
closest point on the garment's draped simulation mesh (rest pose); the body quads whose corners all sit on the cloth
(at least 3 right over it, the others clamped onto the hem) make the game mesh. The result is a `tailor_rs.Retopo`
(`GarmentSet.retopo_from_arrays`), so skinning, the live game cloth and the export work on it unchanged:

- locator: the closest point (simulation triangle + barycentrics), so the game mesh follows the cloth;
- pattern coordinates (the game cloth's rest shape, the export UVs): from the simulation mesh at that point. A body quad
  belongs to one piece (most of its corners); a corner over another piece gets a copy in this piece's pattern space
  (extrapolated across the seam in the plane of the nearest triangle), welded to its other copies by seam pairs.
"""
from __future__ import annotations

import time

import numpy as np

MAXD = 0.05          # m: cloth further than this from a body vertex is not over it
LAT_ABS = 0.004      # m: how far sideways the closest cloth point may be (plus LAT_REL x distance) for "right over it"
LAT_REL = 0.35
INSIDE = 0.01        # m: cloth up to this much inside the skin still counts (the drape pokes in a little)
MIN_ISLAND = 4       # quads: smaller pieces of game mesh (stray bits around the hems) are dropped
MAX_SNAP = 6.0       # cm (pattern): open-edge vertices further than this from a free outline stay ragged
SNAP_RELAX = 10      # passes spreading the snapped vertices evenly along the outline
FALLOFF_RINGS = 3    # the snap displacement fades out over this many rings of quads inwards
EAR_EPS = 0.08       # stair-step ear tips stay at least this fraction of the chord outside their neighbours (convex)
RELAX_ITERS = 40     # passes unfolding the quads in 3D (on the cloth)
UNTANGLE_ITERS = 0   # passes unfolding in pattern space (pulls snapped edges back: off, relax_folds does it in 3D)
MAX_HOLE = 300     # quads (~2 cm): uncovered body enclosed by the garment up to this size is part of the game mesh


def body_quads(pkg: dict) -> np.ndarray:
    q = pkg.get("quads")
    if q is None or not len(q):
        raise ValueError("the body mesh has no quads (body topology needs the SOMA polygon mesh)")
    return np.asarray(q, np.int64)


def vertex_normals(V: np.ndarray, T: np.ndarray) -> np.ndarray:
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    out = np.zeros_like(V)
    for k in range(3):
        np.add.at(out, T[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _rings(T: np.ndarray, n: int):
    """Triangles around each vertex: (start, sorted triangle ids, degree)."""
    vt = np.repeat(np.arange(len(T)), 3)
    o = np.argsort(T.ravel(), kind="stable")
    deg = np.bincount(T.ravel(), minlength=n)
    start = np.concatenate([[0], np.cumsum(deg)[:-1]])
    return start, vt[o], deg


def closest_on(pts, X, T, cand, nearest_vertex):
    """Closest point of the triangles T (over X) to each point, searched in the one ring of the nearest vertex of
    `cand` (vertex ids of X that belong to T). Returns (triangle id into T, clamped barycentrics, squared distance)."""
    from .skin import _closest_bary
    near = cand[nearest_vertex(pts, X[cand])]
    start, tl, deg = _rings(T, len(X))
    R = max(1, min(int(deg[cand].max()), 12))
    k = np.minimum(np.arange(R)[None, :], np.maximum(deg[near], 1)[:, None] - 1)
    ct = tl[np.minimum(start[near][:, None] + k, len(tl) - 1)]                       # (P, R)
    TT = T[ct]
    Xf = X.astype(np.float32)
    B, d = _closest_bary(pts[:, None, :].astype(np.float32), Xf[TT[..., 0]], Xf[TT[..., 1]], Xf[TT[..., 2]])
    j = d.argmin(1)
    r = np.arange(len(pts))
    return ct[r, j], B[r, j].astype(np.float32), d[r, j]


def plane_bary(p, a, b, c):
    """Unclamped barycentrics of the projection of p on the plane of (a, b, c) (extrapolates outside the triangle)."""
    e0, e1, v = b - a, c - a, p - a
    d00, d01, d11 = (e0 * e0).sum(-1), (e0 * e1).sum(-1), (e1 * e1).sum(-1)
    d20, d21 = (v * e0).sum(-1), (v * e1).sum(-1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-20)
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - bv - bw, bv, bw], -1)


def _islands(quads: np.ndarray) -> np.ndarray:
    """Component label per quad (quads sharing a vertex are connected)."""
    nq = len(quads)
    parent = np.arange(nq)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = {}
    for qi, q in enumerate(quads):
        for v in q:
            o = first.setdefault(int(v), qi)
            if o != qi:
                a, b = find(o), find(qi)
                if a != b:
                    parent[a] = b
    return np.array([find(i) for i in range(nq)])


def fill_holes(Qb: np.ndarray, sel: np.ndarray, max_quads: int = MAX_HOLE):
    """Add the pieces of uncovered body (components of the other quads) of at most max_quads: holes in the game mesh.
    The garment's openings (waist, legs, neck, arms) lead to the rest of the body: far larger. Returns (sel with the
    hole quads appended at the end, number of hole quads)."""
    rest = np.setdiff1d(np.arange(len(Qb)), sel)
    if not len(rest):
        return sel, 0
    lab = _islands(Qb[rest])
    _, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    add = rest[cnt[inv] <= max_quads]
    return np.concatenate([sel, add]), len(add)


def harmonic_fill(val: np.ndarray, known: np.ndarray, unknown: np.ndarray, quads: np.ndarray, iters: int = 200):
    """val (V,3) on the known vertices, interpolated (mean of the neighbours over the quad edges) on `unknown`."""
    e = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    out = val.copy()
    unk = np.zeros(len(val), bool)
    unk[unknown] = True
    e = e[unk[e[:, 0]]]                                      # edges into the unknown vertices
    deg = np.bincount(e[:, 0], minlength=len(val)).astype(np.float32)
    out[unknown] = 0
    for _ in range(iters):
        s = np.zeros_like(out)
        np.add.at(s, e[:, 0], out[e[:, 1]])
        out[unknown] = s[unknown] / np.maximum(deg[unknown], 1)[:, None]
    return out


def _closest_on_segments(p: np.ndarray, A: np.ndarray, B: np.ndarray):
    """2D: closest point of the segments (A, B) to each point: (point (P,2), distance (P,))."""
    out = np.empty_like(p)
    dist = np.empty(len(p), np.float32)
    e = B - A
    ee = np.maximum((e * e).sum(1), 1e-12)
    for s in range(0, len(p), 512):
        pp = p[s:s + 512, None, :]
        t = np.clip(((pp - A[None]) * e[None]).sum(-1) / ee[None], 0, 1)
        c = A[None] + t[..., None] * e[None]
        d = ((pp - c) ** 2).sum(-1)
        j = d.argmin(1)
        r = np.arange(len(j))
        out[s:s + 512] = c[r, j]
        dist[s:s + 512] = np.sqrt(d[r, j])
    return out, dist


def folded(q: np.ndarray, uv: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """Quads turned over in pattern space: one of the 4 corner triangles against the piece's orientation `sign` (per
    quad) -> both triangulations of the quad would not face the same way (the export's quads fold)."""
    a, b, c, d = (uv[q[:, k]] for k in range(4))
    cr = lambda o, x, y: (x[:, 0] - o[:, 0]) * (y[:, 1] - o[:, 1]) - (x[:, 1] - o[:, 1]) * (y[:, 0] - o[:, 0])
    t = np.stack([cr(a, b, c), cr(a, c, d), cr(a, b, d), cr(b, c, d)], 1) * sign[:, None]
    return (t <= 0).any(1)


def untangle(q, vp, uv, uv0, snap, qe, iters: int = UNTANGLE_ITERS):
    """Fold-free quads in pattern space (in place on uv): the vertices of folded quads (one piece) move to the mean of
    their neighbours; a snapped edge vertex instead gives back half of its snap (towards its first position uv0)."""
    one = (vp[q] == vp[q[:, :1]]).all(1)
    qq = q[one]
    if not len(qq):
        return
    # the piece's orientation in pattern space (the body winding maps to one turn per piece, mirrored pieces flip)
    a, b, c = uv0[qq[:, 0]], uv0[qq[:, 1]], uv0[qq[:, 2]]
    s = np.sign((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    pq = vp[qq[:, 0]]
    sign = np.ones(len(qq))
    for p in np.unique(pq):
        k = pq == p
        sign[k] = 1.0 if s[k].sum() >= 0 else -1.0
    deg0 = np.bincount(qe[:, 0], minlength=len(uv))
    deg = np.maximum(deg0, 1).astype(np.float32)
    for _ in range(iters):
        bad = folded(qq, uv, sign)
        if not bad.any():
            return
        vs = np.unique(qq[bad])
        sn, inner = vs[snap[vs]], vs[~snap[vs] & (deg0[vs] > 0)]
        uv[sn] = 0.5 * (uv[sn] + uv0[sn])
        if len(inner):
            s2 = np.zeros_like(uv)
            np.add.at(s2, qe[:, 0], uv[qe[:, 1]])
            uv[inner] = s2[inner] / deg[inner][:, None]


def folded_3d(q: np.ndarray, p: np.ndarray, nref: np.ndarray) -> np.ndarray:
    """Quads turned over in 3D: one of the 4 corner triangles facing against the body normal under the quad."""
    a, b, c, d = (p[q[:, k]] for k in range(4))
    nr = nref[q].sum(1)
    t = [np.cross(b - a, c - a), np.cross(c - a, d - a), np.cross(b - a, d - a), np.cross(c - b, d - b)]
    return np.stack([(n * nr).sum(1) for n in t], 1).min(1) <= 0


def relax_folds(q, tri, bary, cp, X, Tg, cand, Nb, nearest_vertex, iters: int = RELAX_ITERS) -> int:
    """Quads folded on the cloth (the crotch, where several pieces meet on a narrow bridge, the hem clamping): their
    corners move to the mean of their neighbours in 3D and back onto the cloth (nearest point), until none is folded.
    In place on tri / bary / cp (body vertex ids). Returns the quads still folded."""
    e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    e = np.unique(np.concatenate([e, e[:, ::-1]]), axis=0)
    deg = np.maximum(np.bincount(e[:, 0], minlength=len(cp)), 1).astype(np.float32)
    # open-edge vertices (on the outline) move only once moving the inner ones alone did not unfold
    ue, cnt = np.unique(np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1),
                        axis=0, return_counts=True)
    edge_v = np.zeros(len(cp), bool)
    edge_v[ue[cnt == 1].ravel()] = True
    bad = folded_3d(q, cp, Nb)
    for it in range(iters):
        if not bad.any():
            return 0
        vs = np.unique(q[bad])
        if it < iters // 2:
            vs = vs[~edge_v[vs]]
            if not len(vs):
                continue
        s = np.zeros_like(cp)
        np.add.at(s, e[:, 0], cp[e[:, 1]])
        t2, b2, _ = closest_on((s[vs] / deg[vs][:, None]).astype(np.float32), X, Tg, cand, nearest_vertex)
        tri[vs], bary[vs] = t2, b2
        cp[vs] = (X[Tg[t2]] * b2[:, :, None]).sum(1)
        bad = folded_3d(q, cp, Nb)
    return int(bad.sum())


def snap_free_edges(q, tri, bary, Tg, lpiece, UV, seam_v, nearest_vertex, iters: int = SNAP_RELAX):
    """Body vertices on the open edge of the game mesh `q` (body quads) moved onto the free outline (not a seam) of
    their piece in pattern space, spread evenly along it; the vertices within FALLOFF_RINGS rings follow with a smooth
    falloff. Works in the pattern space of each vertex's own cloth point; `tri`/`bary` (closest cloth point per body
    vertex, into Tg) are updated in place from the new pattern positions. Returns the number of snapped vertices."""
    # pattern position of every used body vertex, in the piece of its cloth point
    used = np.unique(q)
    vp = lpiece[Tg[tri, 0]]
    uv = np.zeros((len(tri), 2), np.float32)
    uv[used] = (UV[Tg[tri[used]]] * bary[used][:, :, None]).sum(1)
    # open edges of the game mesh (body vertex ids: edges across a seam are not open)
    e = np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), 1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    be = ue[cnt == 1]
    be = be[vp[be[:, 0]] == vp[be[:, 1]]]                    # along one piece
    if not len(be):
        return 0
    # free outline segments per piece: boundary edges of the simulation triangles, not both ends on a seam
    se = np.sort(np.concatenate([Tg[:, [0, 1]], Tg[:, [1, 2]], Tg[:, [2, 0]]]), 1)
    us, sc = np.unique(se, axis=0, return_counts=True)
    ob = us[sc == 1]
    free = ob[~(seam_v[ob[:, 0]] & seam_v[ob[:, 1]])]
    seam = ob[seam_v[ob[:, 0]] & seam_v[ob[:, 1]]]
    bv = np.unique(be)
    target = uv.copy()
    snap = np.zeros(len(tri), bool)
    for p in np.unique(vp[bv]):
        vs = bv[vp[bv] == p]
        fp = free[lpiece[free[:, 0]] == p]
        if not len(fp):
            continue
        c, d = _closest_on_segments(uv[vs], UV[fp[:, 0]], UV[fp[:, 1]])
        sp = seam[lpiece[seam[:, 0]] == p]
        ds = _closest_on_segments(uv[vs], UV[sp[:, 0]], UV[sp[:, 1]])[1] if len(sp) else np.full(len(vs), np.inf)
        ok = (d <= ds) & (d < MAX_SNAP)
        target[vs[ok]] = c[ok]
        snap[vs[ok]] = True
        # even spacing along the outline: towards the middle of the open-edge neighbours, back onto the outline
        nb = be[snap[be[:, 0]] & snap[be[:, 1]] & (vp[be[:, 0]] == p)]
        sv = vs[ok]
        if len(nb) and len(sv):
            for _ in range(iters):
                acc = np.zeros_like(target)
                n = np.zeros(len(tri), np.float32)
                np.add.at(acc, nb[:, 0], target[nb[:, 1]])
                np.add.at(acc, nb[:, 1], target[nb[:, 0]])
                np.add.at(n, nb.ravel(), 1)
                has = sv[n[sv] == 2]                          # ends of an open stretch stay where they snapped
                if not len(has):
                    break
                mid = 0.5 * target[has] + 0.5 * acc[has] / 2
                target[has] = _closest_on_segments(mid, UV[fp[:, 0]], UV[fp[:, 1]])[0]
    # ear quads (an open-edge vertex of a single quad: the outer corner of a stair-step): tip and both neighbours on the
    # outline. Split along tip -> opposite corner (build() starts ear quads at the tip) that is two good triangles as long
    # as the tip is not inside the chord of its neighbours; where the outline bends inwards it would be, so the two
    # neighbours step in just enough (EAR_EPS of the chord) to keep the quad convex
    nq = np.bincount(q.ravel(), minlength=len(tri))
    for qi, k in zip(*np.nonzero(nq[q] == 1)):
        v, a, b, o = q[qi, k], q[qi, (k + 3) % 4], q[qi, (k + 1) % 4], q[qi, (k + 2) % 4]
        if not (snap[v] and snap[a] and snap[b]) or len({int(vp[v]), int(vp[a]), int(vp[b]), int(vp[o])}) > 1:
            continue
        ab = target[b] - target[a]
        L = float(np.hypot(*ab))
        if L < 1e-6:
            continue
        nrm = np.array([-ab[1], ab[0]]) / L
        o_uv = target[o] if snap[o] else uv[o]
        if np.dot(o_uv - target[a], nrm) > 0:                  # normal away from the opposite corner
            nrm = -nrm
        need = EAR_EPS * L - float(np.dot(target[v] - target[a], nrm))
        if need > 0:
            target[a] -= need * nrm
            target[b] -= need * nrm
    sv = np.nonzero(snap)[0]
    if not len(sv):
        return 0
    # displacement: fixed on the snapped vertices, 0 from FALLOFF_RINGS rings in, smooth in between (same piece edges)
    disp = np.zeros_like(uv)
    disp[sv] = target[sv] - uv[sv]
    qe = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
    qe = qe[vp[qe[:, 0]] == vp[qe[:, 1]]]
    qe = np.concatenate([qe, qe[:, ::-1]])
    ring = np.full(len(tri), 10 ** 6)
    ring[bv] = 0
    for r in range(1, FALLOFF_RINGS + 1):
        nxt = qe[(ring[qe[:, 1]] == r - 1) & (ring[qe[:, 0]] > r)][:, 0]
        ring[nxt] = r
    free_v = np.nonzero((ring > 0) & (ring < FALLOFF_RINGS))[0]
    if len(free_v):
        fm = np.zeros(len(tri), bool)
        fm[free_v] = True
        ee = qe[fm[qe[:, 0]]]
        deg = np.maximum(np.bincount(ee[:, 0], minlength=len(tri)), 1).astype(np.float32)
        for _ in range(40):
            s = np.zeros_like(disp)
            np.add.at(s, ee[:, 0], disp[ee[:, 1]])
            disp[free_v] = s[free_v] / deg[free_v][:, None]
    new_uv = uv + disp
    untangle(q, vp, new_uv, uv, snap, qe)
    disp = new_uv - uv
    mv = np.nonzero(np.abs(disp).sum(1) > 1e-4)[0]
    if not len(mv):
        return len(sv)
    new = uv[mv] + disp[mv]
    # back onto the cloth: the simulation triangle of the piece holding the new pattern point
    UV3 = np.concatenate([UV, np.zeros((len(UV), 1), np.float32)], 1)
    for p in np.unique(vp[mv]):
        k = mv[vp[mv] == p]
        tp = np.nonzero(lpiece[Tg[:, 0]] == p)[0]
        pts = np.concatenate([new[vp[mv] == p], np.zeros((len(k), 1), np.float32)], 1)
        t2, b2, _ = closest_on(pts, UV3, Tg[tp], np.unique(Tg[tp]), nearest_vertex)
        tri[k], bary[k] = tp[t2], b2
    return len(sv)


def build(gs, drape: np.ndarray, pkg: dict, nearest_vertex, helper=None, only=None):
    """`tailor_rs.Retopo` with the body topology for the garment set `gs` draped at `drape` (N,3) on the rest-pose body
    `pkg` (load_package: verts, tris, quads). helper: per global piece, True = helper piece (no game mesh). only: per
    global piece, True = made here (the others get another topology, `retopo.build`): their cloth is left out, so the
    seams towards them are open edges snapped onto the seam line."""
    t0 = time.perf_counter()
    V = np.asarray(pkg["verts"], np.float32)
    Qb = body_quads(pkg)
    Nb = vertex_normals(V.astype(np.float64), np.asarray(pkg["tris"], np.int64)).astype(np.float32)
    X = np.asarray(drape, np.float32)
    T = np.asarray(gs.tris(), np.int64)
    P = np.asarray(gs.piece_ids(), np.int64)                 # global piece per sim vertex
    UV = np.asarray(gs.uv(), np.float32)
    G = np.asarray(gs.garment_ids(), np.int64)
    if len(X) != len(P):
        raise ValueError(f"drape has {len(X)} positions for {len(P)} simulation vertices")
    ginfo = gs.garment_info()
    poff = np.cumsum([0] + [len(g["pieces"]) for g in ginfo])
    npieces = int(poff[-1])
    hp = np.zeros(npieces, bool)
    if helper is not None:
        h = np.asarray(helper, bool)[:npieces]
        hp[:len(h)] = h
    mine = np.ones(npieces, bool)                             # pieces made here (helper pieces: cloth, no game mesh)
    if only is not None:
        mine[:] = False
        o = np.asarray(only, bool)[:npieces]
        mine[:len(o)] = o
        hp |= ~mine

    out_pat, out_piece, out_g, out_idx, out_bary, out_quads, out_patch, out_seams = [], [], [], [], [], [], [], []
    log, m_off = [], 0
    seam_v = np.zeros(len(P), bool)                           # simulation vertices welded to another piece made here
    sp = np.asarray(gs.seam_pairs(), np.int64).reshape(-1, 2)
    sp = sp[mine[P[sp[:, 0]]] & mine[P[sp[:, 1]]]]
    seam_v[sp.ravel()] = True
    for gi in range(len(ginfo)):
        tri_ok = (G[T[:, 0]] == gi) & ~hp[P[T[:, 0]]]
        Tg = T[tri_ok]
        if not len(Tg):
            log.append(f"{ginfo[gi]['id']}: no cloth")
            continue
        cand = np.unique(Tg)
        tri, bary, d2 = closest_on(V, X, Tg, cand, nearest_vertex)
        cp = (X[Tg[tri]] * bary[:, :, None]).sum(1)
        off = cp - V
        dist = np.sqrt(d2)
        dn = (off * Nb).sum(1)
        lat = np.sqrt(np.maximum(d2 - dn * dn, 0))
        near = dist < MAXD
        over = near & (lat < LAT_ABS + LAT_REL * dist) & (dn > -INSIDE)
        qn, qo = near[Qb].all(1), over[Qb].sum(1)
        sel = np.nonzero(qn & (qo >= 3))[0]
        if len(sel):
            lab = _islands(Qb[sel])
            _, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
            sel = sel[cnt[inv] >= MIN_ISLAND]
        if not len(sel):
            log.append(f"{ginfo[gi]['id']}: no body quad under the cloth")
            continue
        # small holes (the cloth bridges the crotch, between the breasts...): filled. Their vertices keep the offset to
        # the cloth interpolated from the rim, then sit on the cloth point nearest that
        sel, hole_q = fill_holes(Qb, sel)
        if hole_q:
            kv = np.zeros(len(V), bool)
            kv[Qb[sel[:len(sel) - hole_q]]] = True
            hv = np.setdiff1d(Qb[sel[len(sel) - hole_q:]].ravel(), np.nonzero(kv)[0])
            if len(hv):
                o = harmonic_fill(off, kv, hv, Qb[sel])
                t2, b2, _ = closest_on(V[hv] + o[hv], X, Tg, cand, nearest_vertex)
                tri[hv], bary[hv] = t2, b2
                cp[hv] = (X[Tg[t2]] * b2[:, :, None]).sum(1)
        q = Qb[sel]
        # free edges: the ragged body edge pulled onto the pattern outline (hems, neckline, armholes)
        snapped = snap_free_edges(q, tri, bary, Tg, P - poff[gi], UV, seam_v, nearest_vertex)
        cp = (X[Tg[tri]] * bary[:, :, None]).sum(1)
        n_fold = relax_folds(q, tri, bary, cp, X, Tg, cand, Nb, nearest_vertex)
        vpiece = P[Tg[tri, 0]] - poff[gi]                       # garment-local piece of each body vertex's cloth point
        qp = vpiece[q]                                            # (S, 4)
        # piece of each quad: the most frequent of its corners (ties: the first corner's)
        votes = (qp[:, :, None] == qp[:, None, :]).sum(2)
        fpiece = qp[np.arange(len(q)), votes.argmax(1)]
        # vertex copies (body vertex, piece), grouped by piece
        keys = np.unique(np.stack([np.repeat(fpiece, 4), q.ravel()], 1), axis=0)   # sorted by piece, then vertex
        bv, pc = keys[:, 1], keys[:, 0]
        nk = len(keys)
        kid = {(int(p), int(v)): i for i, (p, v) in enumerate(keys)}
        cq = np.array([[kid[(int(fp), int(v))] for v in row] for fp, row in zip(fpiece, q)], np.int64)
        # pattern coordinates: at the cloth point when it is on this piece, else extrapolated from the nearest
        # triangle of this piece
        tv = Tg[tri[bv]]                                          # (K, 3) sim vertices of the cloth point
        pat = (UV[tv] * bary[bv][:, :, None]).sum(1)
        other = vpiece[bv] != pc
        for p in np.unique(pc[other]):
            ks = np.nonzero(other & (pc == p))[0]
            Tp = Tg[(P[Tg[:, 0]] - poff[gi]) == p]
            t2, _, _ = closest_on(cp[bv[ks]], X, Tp, np.unique(Tp), nearest_vertex)
            tt = Tp[t2]
            b2 = plane_bary(cp[bv[ks]], X[tt[:, 0]], X[tt[:, 1]], X[tt[:, 2]])
            pat[ks] = (UV[tt] * b2[:, :, None]).sum(1)
        # winding: the body's own (outward, consistent over the whole mesh), not re-derived from the pattern where
        # snapped / extrapolated corners can turn a quad over. Ear quads (a corner in no other quad) start at that
        # corner: their triangles (0 1 2, 0 2 3) then split along tip -> opposite corner, the good diagonal when the
        # tip and its neighbours lie on the outline
        nqv = np.bincount(q.ravel(), minlength=len(V))
        tip = nqv[q] == 1
        ear = tip.any(1)
        k0 = tip.argmax(1)
        rot = (k0[:, None] + np.arange(4)[None, :]) % 4
        cq[ear] = np.take_along_axis(cq[ear], rot[ear], 1)
        # quads grouped by piece (the copies already are)
        o = np.argsort(fpiece, kind="stable")
        cq, fpiece = cq[o], fpiece[o]
        # seams: copies of the same body vertex, chained
        ov = np.argsort(bv, kind="stable")
        same = bv[ov][1:] == bv[ov][:-1]
        seams = np.stack([ov[:-1][same], ov[1:][same]], 1)
        out_pat.append(pat)
        out_piece.append(pc)
        out_g.append(np.full(nk, gi))
        out_idx.append(tv)
        out_bary.append(bary[bv])
        out_quads.append(cq + m_off)
        out_patch.append(fpiece)
        out_seams.append(seams + m_off)
        m_off += nk
        log.append(f"{ginfo[gi]['id']}: {len(q)} body quads, {nk} vertices ({int(other.sum())} seam copies), "
                   f"{hole_q} filling holes, {snapped} edge vertices snapped to the outline, "
                   f"{n_fold} quads still folded")
    if not m_off:
        raise ValueError("no body quad under the cloth (drape the garments first: Tailor tab, Simulate)")
    cat = lambda a, dt, shape: np.ascontiguousarray(np.concatenate(a) if a else np.zeros(shape), dtype=dt)
    quads = cat(out_quads, np.uint32, (0, 4))
    pat = cat(out_pat, np.float32, (0, 2))
    e = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]]).astype(np.int64)
    pos = (X[cat(out_idx, np.int64, (0, 3))] * cat(out_bary, np.float32, (0, 3))[:, :, None]).sum(1)
    spacing_cm = float(np.linalg.norm(pos[e[:, 0]] - pos[e[:, 1]], axis=1).mean() * 100)
    rt = gs.retopo_from_arrays(pat, cat(out_piece, np.uint32, (0,)), cat(out_g, np.uint32, (0,)), quads,
                               cat(out_patch, np.uint32, (0,)), cat(out_seams, np.uint32, (0, 2)),
                               cat(out_idx, np.uint32, (0, 3)), cat(out_bary, np.float32, (0, 3)), spacing_cm,
                               "body topology: " + "; ".join(log) + f" ({(time.perf_counter() - t0) * 1000:.0f} ms)")
    return rt

