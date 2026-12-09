"""Export prep: skin the game mesh (retopo) to the body and measure, from a cloth recording, how far the simulated cloth
gets from that skinning. That distance decides per game vertex how much is skinned vs simulated in the game.

Weights: game vertices touching the body take the body weights at the closest point of the body surface in the bind (rest
A-pose, where the cloth was draped), loose ones weights interpolated over the cloth, smoothed; top 4 influences,
normalised (what game engines take). The bind is pushed out to PUSH from the body, and the body vertices covered by the
game mesh in the whole recording get a hide mask (`body_hide_mask`): the body cannot show through the cloth.

Game cloth (`GameCloth`, live): the same Rust solver (`GarmentSet.game_simulation`) on the game mesh, driven like an
engine's cloth: weight 0 vertices follow the skinning, the others are simulated within max distance (weight x max_dist)
of their skinned position."""
from __future__ import annotations

import json
import struct

import numpy as np

SMOOTH_WEIGHTS = 8      # Laplacian passes over the game mesh edges (2.5 cm quads -> ~10 cm blur of the weight seams)
SMOOTH_DEV = 3
MAX_INFLUENCES = 4
TOUCH = 0.015           # m from the body (rest SDF): the game vertex copies the weights of the body under it
LOOSE = 0.04            # m: from here on the weights are only interpolated over the cloth (harmonic) from the touching part
DIFFUSE_PASSES = 300    # Jacobi passes of that interpolation
PUSH = 0.004            # m: the bind game mesh is pushed out to at least this far from the body (skin offset): just
                        # outside the simulated cloth (thickness + collision margin, 3.5 mm on the 8 mm SDF). 8 mm made
                        # tight knits stand off the skin; the hide mask, not the offset, keeps the body from showing
                        # through (same poke-through over shown skin at 8, 5 and 4 mm on a walk, all of it swinging arms)
HIDE_RAY = 0.15         # m: a body vertex is covered if the ray along its normal hits the game mesh within this
HIDE_RAY_LEG = 0.35     # m: ... for the legs (an inner thigh sees a long skirt beyond the other leg)
HIDE_COVER = 0.03       # m: ... or the game mesh passes this close outside it (grazing rays at the folds)
HIDE_SAME = 0.045       # m: the body under that cloth point within this of the body vertex (or the same limb for rays)
HIDE_EDGE_LAT = 0.005   # m: ... but a point on an opening (hem, waistband top) covers only the body within this of
                        # its normal line: the skin beyond a hem is not covered (a 4 cm bare midriff stays shown)
HIDE_HOLE = 12          # body vertices: shown islands up to this size inside the hidden part are closed (pinholes)
HIDE_OPEN_STEP = 0.005  # m: the openings of the cloth sampled this often (`opening_skin`) ...
HIDE_OPEN_NEAR = 0.03   # m: ... and the body vertex nearest to a sample within this always shown (a flared hem far
                        # from the legs marks nothing)
HIDE_OFFSET = -0.015    # m: default cut offset from the cloth cover: < 0 keeps that much skin along the openings (neck,
                        # sleeve ends, hems), > 0 cuts further (a coarse collar dipping into the neck); "Cut margin" slider
HIDE_EVERY = 10         # clip frames: covered in every sampled frame of the clip
HIDE_SIM_DEV = 0.08     # m: game vertices deviating more than this from the skinning (swinging: a skirt hem) cover the
                        # body only where their recorded positions do too (the sleeves, ~5 cm in a noisy recording,
                        # are held near the skinning in the game by the max distance)


def _neighbour_mean(a: np.ndarray, edges: np.ndarray) -> np.ndarray:
    s = np.zeros_like(a)
    c = np.zeros(len(a), np.float32)
    np.add.at(s, edges[:, 0], a[edges[:, 1]])
    np.add.at(s, edges[:, 1], a[edges[:, 0]])
    np.add.at(c, edges[:, 0], 1)
    np.add.at(c, edges[:, 1], 1)
    c = np.maximum(c, 1)
    return s / (c[:, None] if a.ndim == 2 else c)


def smooth(a: np.ndarray, edges: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        a = 0.5 * a + 0.5 * _neighbour_mean(a, edges)
    return a


def _adjacency(edges: np.ndarray, n: int):
    """CSR-like neighbour lists (both directions) for fast neighbour sums with np.add.reduceat."""
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    o = np.argsort(dst, kind="stable")
    src, dst = src[o], dst[o]
    deg = np.bincount(dst, minlength=n)
    starts = np.minimum(np.concatenate([[0], np.cumsum(deg)[:-1]]), max(len(src) - 1, 0))
    return src, starts, deg


def _nsum(a: np.ndarray, adj) -> np.ndarray:
    src, starts, deg = adj
    s = np.add.reduceat(a[src], starts, axis=0)
    s[deg == 0] = 0
    return s


def loose_weights(W0: np.ndarray, trust: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Skin weights for cloth that does not touch the body everywhere. trust 1 (touching): the body weights W0 of the
    vertex; trust 0 (loose): the mean of the neighbours, i.e. harmonic interpolation over the cloth from the touching part.
    A skirt then follows the pelvis / hips as one piece instead of tearing between the left and right shin."""
    if not (trust > 0).any():
        return W0
    adj = _adjacency(edges, len(W0))
    deg = np.maximum(adj[2], 1).astype(np.float32)[:, None]
    t = trust.astype(np.float32)[:, None]
    have = trust > 0
    a = np.where(have[:, None], W0, 0).astype(np.float32)
    # start value of the loose part: grown ring by ring from the touching part (fast convergence below)
    while not have.all():
        s = _nsum(a * have[:, None], adj)
        c = _nsum(have.astype(np.float32)[:, None], adj)[:, 0]
        new = ~have & (c > 0)
        if not new.any():                     # a part of the cloth without any touching vertex: keep its own weights
            a[~have] = W0[~have]
            break
        a[new] = s[new] / c[new, None]
        have |= new
    for _ in range(DIFFUSE_PASSES):
        a = t * W0 + (1 - t) * (_nsum(a, adj) / deg)
    return a


def _closest_bary(p, a, b, c):
    """Closest point on triangles (a, b, c) to p (all (..., 3)): barycentrics (..., 3) and squared distance (...)."""
    e0, e1, v = b - a, c - a, p - a
    d00, d01, d11 = (e0 * e0).sum(-1), (e0 * e1).sum(-1), (e1 * e1).sum(-1)
    d20, d21 = (v * e0).sum(-1), (v * e1).sum(-1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-20)
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    cand = [np.stack([1 - bv - bw, bv, bw], -1)]
    for i, j, x, y in ((0, 1, a, b), (1, 2, b, c), (0, 2, a, c)):   # the edges (when the projection falls outside)
        e = y - x
        t = np.clip(((p - x) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-20), 0, 1)
        B = np.zeros(t.shape + (3,), np.float32)
        B[..., i], B[..., j] = 1 - t, t
        cand.append(B)
    best, bd = None, None
    for k, B in enumerate(cand):
        q = B[..., 0:1] * a + B[..., 1:2] * b + B[..., 2:3] * c
        d = ((p - q) ** 2).sum(-1)
        if k == 0:
            d = np.where((B >= -1e-6).all(-1), d, np.inf)
        if best is None:
            best, bd = B, d
        else:
            m = d < bd
            best, bd = np.where(m[..., None], B, best), np.where(m, d, bd)
    return best, bd


def surface_weights(pts: np.ndarray, verts: np.ndarray, tris: np.ndarray, weights: np.ndarray, nearest_vertex) -> np.ndarray:
    """Body skin weights interpolated at the closest point of the body surface (the triangles around the nearest body
    vertex), not copied from the nearest vertex: cloth touching the skin then moves exactly like the skin under it."""
    nv = len(verts)
    near = nearest_vertex(pts, verts)
    vt = np.repeat(np.arange(len(tris)), 3)
    o = np.argsort(tris.ravel(), kind="stable")
    tv, vt = tris.ravel()[o], vt[o]
    deg = np.bincount(tv, minlength=nv)
    start = np.concatenate([[0], np.cumsum(deg)[:-1]])
    R = min(int(deg.max()), 12)
    k = np.minimum(np.arange(R)[None, :], np.maximum(deg[near], 1)[:, None] - 1)   # pad with the last ring triangle
    cand = vt[np.minimum(start[near][:, None] + k, len(vt) - 1)]                      # (M, R) triangle ids
    T = tris[cand].astype(np.int64)                                                   # (M, R, 3)
    V = verts.astype(np.float32)
    B, d = _closest_bary(pts[:, None, :].astype(np.float32), V[T[..., 0]], V[T[..., 1]], V[T[..., 2]])
    j = d.argmin(1)
    r = np.arange(len(pts))
    Tb, Bb = T[r, j], B[r, j]
    return (weights[Tb] * Bb[:, :, None]).sum(1).astype(np.float32)


def push_out(p: np.ndarray, sdf, gap: float = PUSH, passes: int = 3) -> np.ndarray:
    """Move points closer than `gap` to the body out along the SDF gradient (the cloth offset of the game asset)."""
    p = p.astype(np.float32).copy()
    for _ in range(passes):
        d = np.asarray(sdf.sample(p), np.float32)
        m = d < gap
        if not m.any():
            break
        g = np.asarray(sdf.gradient(p[m]), np.float32)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
        p[m] += g * (gap - d[m])[:, None]
    return p


def _ring(mask: np.ndarray, edges: np.ndarray, grow: bool) -> np.ndarray:
    """One ring of dilation (grow) or erosion of a vertex mask over the mesh edges."""
    m = mask.copy()
    a, b = edges[:, 0], edges[:, 1]
    if grow:
        m[a[mask[b]]] = True
        m[b[mask[a]]] = True
    else:
        m[a[~mask[b]]] = False
        m[b[~mask[a]]] = False
    return m


def _fill_small_holes(hidden: np.ndarray, edges: np.ndarray, max_verts: int = 12) -> np.ndarray:
    """Hide the shown islands of at most max_verts body vertices inside the hidden part (pinholes where the rays slip
    between game triangles). A bare strip between two garments (a midriff) is one big island: kept, whatever its width."""
    n = len(hidden)
    free = ~hidden
    e = edges[free[edges[:, 0]] & free[edges[:, 1]]]
    lab = np.arange(n + 1)
    while True:                                          # connected components: min-label propagation + pointer jumping
        m = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        new = lab.copy()
        np.minimum.at(new, e[:, 0], m)
        np.minimum.at(new, e[:, 1], m)
        new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    lab = lab[:n]
    size = np.bincount(lab[free], minlength=n)
    return hidden | (free & (size[lab] <= max_verts))


def _open_edges(game_tris: np.ndarray, seams: np.ndarray | None, mcount: int):
    """The openings of the garment (a hem, a neckline, a waistband top): boundary edges of the game mesh that are not
    sewn (seam_pairs). -> (bool per game vertex, (E, 2) open edges)."""
    e = np.sort(np.concatenate([game_tris[:, [0, 1]], game_tris[:, [1, 2]], game_tris[:, [0, 2]]]), 1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    b = u[cnt == 1]
    edge_v = np.zeros(mcount, bool)
    edge_v[b.ravel()] = True
    if seams is not None and len(seams):
        edge_v[np.asarray(seams, np.int64).ravel()] = False
    return edge_v, b[edge_v[b[:, 0]] & edge_v[b[:, 1]]]


def open_edge_points(game_tris: np.ndarray, seams: np.ndarray | None, mcount: int) -> np.ndarray:
    """Per cloth point of `body_hide_mask` (game vertices, then triangle centroids): on an opening of the garment."""
    edge_v, _ = _open_edges(game_tris, seams, mcount)
    return np.concatenate([edge_v, edge_v[game_tris].any(1)])


def opening_skin(bind: np.ndarray, game_tris: np.ndarray, seams: np.ndarray | None, verts: np.ndarray,
                 nearest_vertex, garment: np.ndarray | None = None, normals: np.ndarray | None = None) -> np.ndarray:
    """Body vertices right under the openings of the garment in the bind (the opening edges sampled every HIDE_OPEN_STEP,
    those within HIDE_OPEN_NEAR of the body): always shown, the border the cut margin keeps skin from. Without them a
    bare strip narrower than a few body edges (a midriff between a bra band and a waistband that nearly touch at the
    sides) is covered from both sides, or broken into pinholes, and hidden whole. garment (per game vertex) + normals
    (rest body): an opening under another garment (a skirt waistband under a shirt) is skipped, the ray along the body
    normal hitting that garment within HIDE_RAY."""
    _, oe = _open_edges(game_tris, seams, len(bind))
    if not len(oe):
        return np.zeros(0, np.int64)
    a, b = bind[oe[:, 0]], bind[oe[:, 1]]
    k = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / HIDE_OPEN_STEP).astype(np.int64), 1)
    t = np.concatenate([np.arange(n) / n for n in k])
    e = np.repeat(np.arange(len(oe)), k)
    pts = (a[e] + (b[e] - a[e]) * t[:, None]).astype(np.float32)
    nv = np.asarray(nearest_vertex(pts, verts.astype(np.float32)), np.int64)
    ok = np.linalg.norm(verts[nv] - pts, axis=1) < HIDE_OPEN_NEAR
    if garment is not None and normals is not None and len(np.unique(garment)) > 1:
        g_s = garment[oe[e, 0]]
        tri_g = garment[game_tris[:, 0]]
        for g in np.unique(g_s):
            s = np.where(ok & (g_s == g))[0]
            other = game_tris[tri_g != g]
            if len(s) and len(other):
                o = verts[nv[s]].astype(np.float32)
                t, _ = _ray_hits(o + normals[nv[s]] * 1e-3, normals[nv[s]], bind, other, HIDE_RAY)
                ok[s[np.isfinite(t)]] = False
    return np.unique(nv[ok])


def body_edges(tris: np.ndarray) -> np.ndarray:
    tris = tris.astype(np.int64)
    return np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [0, 2]]]), 1), axis=0)


def mean_edge(verts: np.ndarray, edges: np.ndarray) -> float:
    return float(np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1).mean())


def hide_offset(cover: np.ndarray, verts: np.ndarray, tris: np.ndarray, offset: float = HIDE_OFFSET) -> np.ndarray:
    """The hide mask from the cloth cover (`body_hide_mask`) moved by offset (m) over the body: shrunk (< 0, skin kept
    along the openings) or grown (> 0, a safer cut), in whole rings of body edges (same as the browser)."""
    cover = np.asarray(cover, bool)
    if not len(cover) or abs(offset) < 1e-6:
        return cover
    edges = body_edges(tris)
    rings = int(np.ceil(abs(offset) / max(mean_edge(verts, edges), 1e-4) - 1e-6))
    for _ in range(rings):
        cover = _ring(cover, edges, offset > 0)
    return cover


def _limb(parts: np.ndarray) -> np.ndarray:
    """0 trunk (core, legs, feet), 1 left arm, 2 right arm (body parts 1/2 and 3/4)."""
    g = np.zeros(len(parts), np.int8)
    g[(parts == 1) | (parts == 2)] = 1
    g[(parts == 3) | (parts == 4)] = 2
    return g


def _ray_hits(o: np.ndarray, d: np.ndarray, V: np.ndarray, T: np.ndarray, maxd):
    """Rays o + t d (unit d), both faces of triangles T over V (Moller-Trumbore, brute force in chunks): nearest hit
    distance (inf: none within maxd, scalar or per ray) and triangle per ray."""
    a, e1, e2 = V[T[:, 0]], V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    best = np.full(len(o), np.inf, np.float32)
    tri = np.zeros(len(o), np.int64)
    for s in range(0, len(o), 256):
        oo, dd = o[s:s + 256, None, :], d[s:s + 256, None, :]
        p = np.cross(dd, e2[None])
        det = (e1[None] * p).sum(-1)
        inv = 1.0 / np.where(np.abs(det) < 1e-12, np.inf, det)
        tv = oo - a[None]
        u = (tv * p).sum(-1) * inv
        q = np.cross(tv, e1[None])
        v = (dd * q).sum(-1) * inv
        t = (e2[None] * q).sum(-1) * inv
        md = maxd[s:s + 256, None] if np.ndim(maxd) else maxd
        ok = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < md)
        t = np.where(ok, t, np.inf)
        j = t.argmin(1)
        best[s:s + 256] = t[np.arange(len(j)), j]
        tri[s:s + 256] = j
    return best, tri


def hide_variants(skinned: np.ndarray, Y: np.ndarray, dev: np.ndarray) -> list:
    """Game mesh frames a body vertex may be covered by (in every frame) to be hidden: as in the game (skinned where the
    cloth stays near the skinning, recorded where it swings more than HIDE_SIM_DEV: a hem does not uncover a hidden
    shin), or the recorded simulation itself (it collides with the body: a long skirt contains the legs even where its
    skinning lets a striding thigh out through the front)."""
    return [np.where((dev < HIDE_SIM_DEV)[None, :, None], skinned, Y), Y]


def body_hide_mask(body, pkg: dict, mats: np.ndarray, bind: np.ndarray, meshes: list, game_tris: np.ndarray,
                   nearest_vertex, stats: dict | None = None, seams: np.ndarray | None = None,
                   legs_only: tuple = (), garment: np.ndarray | None = None) -> np.ndarray:
    """Body vertices hidden under the clothes (the usual game asset fix of the body showing through the cloth, as
    Unreal "clip with mask" / Character Creator "hide inner mesh"). meshes: game mesh frames (F, M, 3) per variant
    (`hide_variants`); a body vertex is hidden if one variant covers it in every sampled frame.
    Covered: the ray along the body normal hits the game mesh within HIDE_RAY (HIDE_RAY_LEG for the legs: inner thighs
    see the skirt beyond the other leg) over the same limb (the shirt side does not cover the inner arm), or the game mesh
    passes within HIDE_COVER outside the skin over the body around it (an opening of the cloth: only right over it,
    HIDE_EDGE_LAT; seams: the sewn game vertex pairs, not openings). legs_only: indices of the variants that cover only
    the legs and the crotch (the recorded simulation: elsewhere the game shows the skinning, and a bra band sliding down
    in the recording would cover a midriff left bare in the game). Small holes closed, the skin right under the
    openings shown (`opening_skin`; garment: index per game vertex, for the openings under another garment). bool per
    body vertex: the cloth cover; `hide_offset` then moves its border (skin
    kept along the openings, or a safer cut)."""
    verts, tris = pkg["verts"], pkg["tris"].astype(np.int64)
    edges = body_edges(tris)
    parts = np.asarray(body.parts())
    limb = _limb(parts)
    leg = (parts == 5) | (parts == 6)
    low = verts[:, 1] < verts[leg, 1].max() if leg.any() else np.zeros(len(verts), bool)   # crotch, lower buttocks
    reach = np.where(leg | ((parts == 0) & low), HIDE_RAY_LEG, HIDE_RAY).astype(np.float32)
    gt = game_tris.astype(np.int64)

    def cloth_pts(S):
        return np.concatenate([S, S[gt].mean(1)]).astype(np.float32)

    # the body vertex under each cloth point in the bind A-pose (arms away from the body; in a clip the hanging arms are
    # nearer to the shirt side than the torso): a cloth point covers only the body around it
    under = nearest_vertex(cloth_pts(bind), pkg["verts"])
    under_limb = limb[under[len(bind):]]                             # per game triangle (its centroid)
    edge_pt = open_edge_points(gt, seams, len(bind))
    F = min(len(m) for m in meshes)
    frames = list(range(0, F, HIDE_EVERY)) + [F - 1]
    posed = []
    for f in frames:
        bp = np.asarray(body.pose(mats[f]), np.float32)
        posed.append((bp, np.asarray(body.normals(bp), np.float32)))
    hidden = np.zeros(len(verts), bool)
    legs = leg | ((parts == 0) & low)
    for vi, M in enumerate(meshes):
        cov = legs.copy() if vi in legs_only else np.ones(len(verts), bool)
        for (bp, bn), f in zip(posed, frames):
            S = np.asarray(M[f], np.float32)
            idx = np.where(cov & ~hidden)[0]                          # only what is still undecided
            if len(idx) == 0:
                break
            pts = cloth_pts(S)
            c = nearest_vertex(bp[idx], pts)
            dv = pts[c] - bp[idx]
            dn = (dv * bn[idx]).sum(1)
            lat = np.linalg.norm(dv - dn[:, None] * bn[idx], axis=1)
            near = ((np.linalg.norm(dv, axis=1) < HIDE_COVER) & (dn > -0.005)
                    & (np.linalg.norm(verts[under[c]] - verts[idx], axis=1) < HIDE_SAME)
                    & (~edge_pt[c] | (lat < HIDE_EDGE_LAT)))
            r = idx[~near]
            for g in range(3):                       # rays hit only the cloth of their limb (a sleeve in front is skipped)
                rg, tg = r[limb[r] == g], under_limb == g
                if len(rg) == 0:
                    continue
                t, _ = _ray_hits(bp[rg] + bn[rg] * 1e-3, bn[rg], S, gt[tg], reach[rg]) if tg.any() else (np.full(len(rg), np.inf), 0)
                cov[rg[~np.isfinite(t)]] = False
        hidden |= cov
        if stats is not None:
            stats.setdefault("variants", []).append([vi, int(cov.sum()), int(hidden.sum())])
    hidden = _fill_small_holes(hidden, edges, HIDE_HOLE)                        # close pinholes
    hidden[opening_skin(bind, gt, seams, verts, nearest_vertex, garment,
                        np.asarray(body.normals(verts.astype(np.float32)), np.float32))] = False
    if stats is not None:
        stats.update(closed=int(hidden.sum()), edge_mm=mean_edge(verts, edges) * 1000)
    return hidden


def top_k(W: np.ndarray, k: int = MAX_INFLUENCES):
    """(M,J) dense -> joint idx (M,k), weights (M,k) normalised, and the dense (M,J) version of that."""
    idx = np.argsort(-W, axis=1)[:, :k]
    w = np.take_along_axis(W, idx, 1)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-8)
    dense = np.zeros_like(W)
    np.put_along_axis(dense, idx, w, 1)
    return idx.astype(np.uint32), w.astype(np.float32), dense


def lbs(dense_w: np.ndarray, mats: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Linear blend skinning of points p (M,3) with dense weights (M,J) and skin matrices (J,4,4) (column vectors)."""
    mv = (dense_w @ mats[:, :3, :].reshape(len(mats), 12)).reshape(-1, 3, 4)
    return np.einsum("mab,mb->ma", mv[:, :, :3], p) + mv[:, :, 3]


def skin_retopo(rt, x0: np.ndarray, frames: list, mats: np.ndarray, pkg: dict, nearest_vertex, sdf=None, body=None,
                helper=None) -> dict:
    """rt: Retopo of the simulated GarmentSet; x0: cloth particles draped on the rest pose (bind); frames: recorded
    frame_bytes (pos + strain per particle) for clip frames 0..F-1; mats: the clip's skin matrices; sdf: rest-pose body
    SDF (distance of the cloth from the body: only touching cloth takes the body weights, see `loose_weights`; the bind is
    pushed out to PUSH from the body); body: the rigged body (the mask of the body hidden under the clothes, "hide");
    helper: per global piece, True = helper piece (not exported: it hides no skin)."""
    idx, bary = rt.locator()
    idx = np.asarray(idx, np.int64)
    bary = np.asarray(bary, np.float32)
    edges = np.asarray(rt.wire_edges(), np.int64)
    seams = np.asarray(rt.seam_pairs(), np.int64).reshape(-1, 2)
    links = np.concatenate([edges, seams])                    # weights flow across the seams too
    n = len(x0)
    bind = (x0[idx] * bary[:, :, None]).sum(1).astype(np.float32)                         # game mesh on the A-pose
    F = min(len(frames), len(mats))
    # recorded game mesh positions (F, M, 3)
    Y = np.stack([(np.frombuffer(frames[f], dtype="<f4", count=n * 3).reshape(n, 3)[idx] * bary[:, :, None]).sum(1)
                  for f in range(F)]).astype(np.float32)
    # touching cloth: exactly the weights of the skin under it (interpolated on the body triangle, not smoothed), so it
    # moves with the skin and the skin cannot come out through it; loose cloth: interpolated over the cloth, smoothed
    W = surface_weights(bind, pkg["verts"], pkg["tris"].astype(np.int64), pkg["weights"].astype(np.float32), nearest_vertex)
    trust = np.zeros(len(bind), np.float32)
    if sdf is not None:
        dist = np.asarray(sdf.sample(bind), np.float32)
        t = np.clip((LOOSE - dist) / (LOOSE - TOUCH), 0, 1)
        trust = (t * t * (3 - 2 * t)).astype(np.float32)
        W = loose_weights(W, trust, links)
        bind = push_out(bind, sdf)
    W = trust[:, None] * W + (1 - trust[:, None]) * smooth(W, links, SMOOTH_WEIGHTS)
    jidx, jw, dense = top_k(W)
    skinned = np.empty((F, len(bind), 3), np.float32)
    dev = np.zeros(len(bind), np.float32)
    dev_mean = np.zeros(len(bind), np.float32)
    for f in range(F):
        sim = Y[f]
        skinned[f] = lbs(dense, mats[f].astype(np.float32), bind)
        d = np.linalg.norm(sim - skinned[f], axis=1)
        dev = np.maximum(dev, d)
        dev_mean += d / F
    dev_s = smooth(dev, edges, SMOOTH_DEV).astype(np.float32)
    cover = np.asarray(rt.tris(), np.int64)
    if helper is not None and np.any(helper):
        cover = cover[~np.asarray(helper, bool)[np.asarray(rt.piece_ids(), np.int64)[cover[:, 0]]]]
    offs = [g["vertex_offset"] for g in json.loads(rt.layout_json())["garments"]]
    garment = np.searchsorted(np.asarray(offs), np.arange(len(bind)), side="right") - 1
    hide = (body_hide_mask(body, pkg, mats, bind, hide_variants(skinned, Y, dev), cover, nearest_vertex, seams=seams,
                           legs_only=(1,), garment=garment)
            if body is not None else np.zeros(0, bool))
    return {"bind": bind, "jidx": jidx, "jw": jw, "dev": dev_s, "dev_raw": dev, "dev_mean": dev_mean, "skinned": skinned,
            "hide": hide, "hide_edge_mm": mean_edge(pkg["verts"], body_edges(pkg["tris"])) * 1000 if len(hide) else 0.0}


def sim_weight(dev: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """0 below lo (skinned), 1 from hi (simulated), smoothstep in between (same as the browser)."""
    t = np.clip((dev - lo) / max(hi - lo, 1e-5), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


class GameCloth:
    """Live game cloth: the Rust solver (GPU when available) on the game mesh, driven like an engine's cloth over a looping
    clip. The skin (weights) comes from `skin_retopo`; any clip can be played with it. One `step()` = one clip frame
    (60 Hz sim frames, 2 per 30 fps clip frame, skinned anchors and body SDF blended in between). Body SDFs are baked once
    per clip frame (BAKE_THREADS threads working ahead of the playback) and kept, so only the first loop can wait for them.
    Clips are cut at MAX_SECONDS (the kept SDFs are ~1 MB per frame)."""

    BAKE_THREADS = 4
    MAX_SECONDS = 20.0

    def __init__(self, gs, rt, sk: dict, mats: np.ndarray, fps: float, body, weight: np.ndarray, max_dist: float,
                 params: dict | None = None, cell: float = 0.015, warm_frames: int = 30):
        from concurrent.futures import ThreadPoolExecutor
        mats = mats[:max(2, int(self.MAX_SECONDS * fps))]
        self.mats, self.fps, self.body, self.cell = mats, float(fps), body, cell
        J = mats.shape[1]
        dense = np.zeros((len(sk["bind"]), J), np.float32)
        np.put_along_axis(dense, sk["jidx"].astype(np.int64), sk["jw"], 1)
        # skinned game mesh of every clip frame (M x J @ J x 12 per frame: cheap)
        self.S = np.stack([lbs(dense, m.astype(np.float32), sk["bind"]) for m in mats]).astype(np.float32)
        self.F = len(self.S)
        self.sdfs = [None] * self.F
        self.bake_ms = 0.0
        # body SDF of every clip frame, baked ahead in playback order (the Rust bake releases the GIL)
        self._pool = ThreadPoolExecutor(self.BAKE_THREADS, thread_name_prefix="game-sdf")
        self._fut = [self._pool.submit(self._bake, f) for f in range(self.F)]
        self.set_weights(weight, max_dist)
        p = {"gpu": True}
        p.update(params or {})
        self.sim = gs.game_simulation(rt, self.S[0], self._sdf(0), json.dumps(p))
        self.sim.set_anchors(self.S[0], self.S[0], self.md)
        self.sim.set_body(self._sdf(0))
        self.sim.step(warm_frames)                               # settle on the first frame
        self.f = 0

    def set_weights(self, weight: np.ndarray, max_dist: float):
        md = (weight * max_dist).astype(np.float32)
        md[weight <= 1e-3] = 0.0                                 # pinned: follows the skinning exactly
        self.md = md

    def _bake(self, f: int):
        import time
        t0 = time.perf_counter()
        g = self.body.bake_sdf(self.body.pose(self.mats[f]), self.cell, 0.05)
        self.bake_ms = (time.perf_counter() - t0) * 1000
        return g

    def _sdf(self, f: int):
        if self.sdfs[f] is None:
            self.sdfs[f] = self._fut[f].result()
        return self.sdfs[f]

    def baked(self) -> int:
        return sum(fu.done() for fu in self._fut)

    def close(self):
        """Stop the bakes still queued (the playback ended)."""
        self._pool.shutdown(wait=False, cancel_futures=True)

    def step(self) -> int:
        """Advance one clip frame (wraps to frame 0 at the end); returns the clip frame now shown."""
        sim, S = self.sim, self.S
        f0, f1 = self.f, (self.f + 1) % self.F
        if f1 == 0:
            # loop: back to the first frame, each vertex keeps its offset from the skinning (no step across the jump)
            pos = np.asarray(sim.positions(), np.float32)
            sim.set_positions(S[0] + (pos - S[f0]))
            sim.set_body(self._sdf(0))
            sim.set_body_velocity(None)
            sim.set_anchors(S[0], S[0], self.md)
            self.f = 0
            return 0
        a_sdf, b_sdf = self._sdf(f0), self._sdf(f1)
        sim.set_body_velocity(((S[f1] - S[f0]) * self.fps).astype(np.float32))   # the skin carries the cloth by friction
        sub = max(1, round(60 / self.fps))
        for i in range(sub):
            a = S[f0] + (S[f1] - S[f0]) * (i / sub)
            b = S[f0] + (S[f1] - S[f0]) * ((i + 1) / sub)
            sim.set_body(a_sdf, b_sdf, i / sub, (i + 1) / sub)
            sim.set_anchors(a, b, self.md)
            sim.step(1)
        self.f = f1
        return f1

    def positions(self) -> np.ndarray:
        return np.asarray(self.sim.positions(), np.float32)

    def info(self) -> dict:
        st = self.sim.stats()
        return {"particles": int(self.sim.n_particles), "dynamic": int((self.md > 0).sum()), "frames": self.F,
                "baked": self.baked(), "bake_ms": self.bake_ms, "ms_frame": float(st["ms_frame"]),
                "backend": st.get("backend", "cpu"), "avg_strain": float(st["avg_strain"]),
                "penetration_frac": float(st["penetration_frac"]), "substeps": int(st["substeps"])}


def payload(sk: dict, extra: dict) -> bytes:
    """u32 header_len, JSON header (padded to 4), f32 dev[M] (m, smoothed max over the clip of |sim - skinned|),
    f32 dev_mean[M], u32 joint[M*4], f32 weight[M*4], f32 bind[M*3], f32 skinned[F*M*3] (clip frames 0..F-1),
    u8 hide[body_vcount] (1 = body vertex under the cloth cover, before the cut offset `hide_offset`, which the browser
    applies itself in rings of hide_edge_mm; padded to 4 bytes)."""
    M, F = len(sk["bind"]), len(sk["skinned"])
    d = sk["dev"]
    hide = sk.get("hide", np.zeros(0, bool)).astype(np.uint8)
    header = {"mcount": M, "frames": F, "influences": MAX_INFLUENCES, "body_vcount": int(len(hide)),
              "hidden": int(hide.sum()), "hide_edge_mm": float(sk.get("hide_edge_mm", 0.0)),
              "under_2cm": float((d < 0.02).mean()), "under_5cm": float((d < 0.05).mean()),
              "p50_cm": float(np.percentile(d, 50) * 100), "max_cm": float(d.max() * 100), **extra}
    hb = json.dumps(header).encode("utf-8")
    hb += b" " * (-len(hb) % 4)
    arrs = [sk["dev"], sk["dev_mean"], sk["jidx"], sk["jw"], sk["bind"], sk["skinned"]]
    hb_hide = hide.tobytes() + b"\0" * (-len(hide) % 4)
    return b"".join([struct.pack("<I", len(hb)), hb] + [np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes() for a in arrs]
                    + [hb_hide])
