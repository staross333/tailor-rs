"""Fabric textures of the Material tab: procedural, tileable tiles (no downloads, no image library).

Every fabric is a square tile of TILE_PX pixels covering `tile_cm` of fabric (warp = the tile's vertical = the grain):
- shade: grey reflectance factor (linear 0..1, stored sRGB in an 8-bit grey PNG) multiplied with the material colour;
  `gain` = 1 / its mean, so the fabric averages to the colour picked (the page and Blender multiply by it);
- normal: tangent-space normal map (OpenGL convention, +Y = up the tile) from the thread height field;
- roughness: one value per fabric.
The tiles are periodic (integer thread counts, noise filtered in Fourier space), so they repeat without seams. They are
served to the page (GET /api/fabric/{id}/{kind}.png) and written once under Documents/Toile/fabrics for Blender."""
from __future__ import annotations

import functools
import os
import struct
import zlib

import numpy as np

from .config import toile_dir

TILE_PX = 1024
R = TILE_PX // 512              # thread counts and tile sizes scale with it: same thread size in pixels
VERSION = 2                     # bump when a generator changes: Blender's copies are re-written


# ------------------------------------------------------------------------------------------------ helpers
def _noise(seed: int, sy: float, sx: float | None = None, n: int = TILE_PX) -> np.ndarray:
    """Periodic gaussian-filtered white noise (sigmas in pixels, y = rows), zero mean, unit std."""
    sx = sy if sx is None else sx
    w = np.random.default_rng(seed).standard_normal((n, n))
    f = np.fft.fftfreq(n)
    g = np.exp(-2 * np.pi ** 2 * ((sy * f[:, None]) ** 2 + (sx * f[None, :]) ** 2))
    out = np.fft.ifft2(np.fft.fft2(w) * g).real
    return (out - out.mean()) / (out.std() + 1e-12)


def _runs(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For a periodic bool sequence: position of every True cell within its run of Trues, and that run's length."""
    n = len(seq)
    pos, ln = np.zeros(n), np.ones(n)
    if seq.all():
        return np.arange(n, dtype=float), np.full(n, float(n))
    for k in range(n):
        if not seq[k]:
            continue
        s = 0
        while seq[(k - s - 1) % n]:
            s += 1
        e = 0
        while seq[(k + e + 1) % n]:
            e += 1
        pos[k], ln[k] = s, s + e + 1
    return pos, ln


def _weave(over: np.ndarray, nx: int, ny: int, width: float = 0.86, arc: float = 0.35,
           warp_w: np.ndarray | None = None, weft_w: np.ndarray | None = None):
    """Woven tile. over[j % ry, i % rx] = the warp (vertical thread i) is on top of the weft (horizontal thread j).
    nx warp threads across the tile, ny weft threads down it. warp_w / weft_w: (N, N) relative thread width fields
    (slubs). Returns (height 0..1, warp on top (bool), warp index per pixel, weft index per pixel)."""
    N = TILE_PX
    ry, rx = over.shape
    assert nx % rx == 0 and ny % ry == 0
    X = (np.arange(N) + 0.5) * nx / N
    Y = (np.arange(N) + 0.5) * ny / N
    ci, rj = np.floor(X).astype(int), np.floor(Y).astype(int)
    u, v = np.broadcast_to(X - ci, (N, N)), np.broadcast_to((Y - rj)[:, None], (N, N))
    oi, oj = ci[None, :] % rx, rj[:, None] % ry
    top = over[oj, oi]
    # float runs: warp along j (columns of `over`), weft along i (rows of `over`, where the warp is under)
    pw, lw = np.zeros((ry, rx)), np.ones((ry, rx))
    for c in range(rx):
        pw[:, c], lw[:, c] = _runs(over[:, c])
    pf, lf = np.zeros((ry, rx)), np.ones((ry, rx))
    for r in range(ry):
        pf[r], lf[r] = _runs(~over[r])
    ww = width * (warp_w if warp_w is not None else 1.0)
    fw = width * (weft_w if weft_w is not None else 1.0)
    prof = lambda c, w: np.sqrt(np.clip(1 - ((c - 0.5) / (w / 2)) ** 2, 0, 1))
    tw = (pw[oj, oi] + v) / lw[oj, oi]
    tf = (pf[oj, oi] + u) / lf[oj, oi]
    h_warp = prof(u, ww) * np.sin(np.pi * np.clip(tw, 0, 1)) ** arc
    h_weft = prof(v, fw) * np.sin(np.pi * np.clip(tf, 0, 1)) ** arc
    h = np.where(top, np.maximum(h_warp, 0.3 * prof(v, fw)), np.maximum(h_weft, 0.3 * prof(u, ww)))
    return h, top, np.broadcast_to(ci[None, :], (N, N)), np.broadcast_to(rj[:, None], (N, N))


def _per_thread(seed: int, n: int, amount: float) -> np.ndarray:
    return 1 + amount * np.random.default_rng(seed).uniform(-1, 1, n)


# ------------------------------------------------------------------------------------------------ fabrics
def _cotton():
    over = np.array([[1, 0], [0, 1]], bool)
    h, top, i, j = _weave(over, 24 * R, 24 * R)
    shade = (0.62 + 0.38 * h) * _per_thread(1, 24 * R, 0.05)[i] * _per_thread(2, 24 * R, 0.05)[j]
    shade *= 1 + 0.03 * _noise(3, 40)
    return shade, h


def _denim():
    # 3/1 right hand twill: the indigo warp on top 3 cells of 4, the undyed weft shows as the light diagonal specks
    over = np.array([[(i - j) % 4 != 0 for i in range(4)] for j in range(4)], bool)
    h, top, i, j = _weave(over, 24 * R, 28 * R, arc=0.3)
    streak = 1 + 0.12 * _noise(11, 220, 3)                         # ring-spun warp: vertical fading streaks
    warp = 0.78 * _per_thread(12, 24 * R, 0.10)[i] * streak
    weft = 1.0 * _per_thread(13, 28 * R, 0.04)[j]
    shade = np.where(top, warp, weft) * (0.55 + 0.45 * h)
    shade *= 1 + 0.05 * _noise(14, 60)
    return shade, h


def _linen():
    over = np.array([[1, 0], [0, 1]], bool)
    slub_v = 1 + 0.35 * np.clip(_noise(21, 70, 2), -1.5, 2.5)        # thick and thin places along the threads
    slub_h = 1 + 0.35 * np.clip(_noise(22, 2, 70), -1.5, 2.5)
    h, top, i, j = _weave(over, 20 * R, 20 * R, width=0.78, warp_w=np.clip(slub_v, 0.6, 1.25), weft_w=np.clip(slub_h, 0.6, 1.25))
    tone = np.where(top, _per_thread(23, 20 * R, 0.12)[i] * (1 + 0.08 * _noise(24, 40, 2)),
                    _per_thread(25, 20 * R, 0.12)[j] * (1 + 0.08 * _noise(26, 2, 40)))
    shade = (0.5 + 0.5 * h) * tone
    return shade, h


def _canvas():
    over = np.array([[(i // 2 + j // 2) % 2 == 0 for i in range(4)] for j in range(4)], bool)   # 2x2 basket weave
    h, top, i, j = _weave(over, 16 * R, 16 * R, width=0.9, arc=0.45)
    shade = (0.5 + 0.5 * h) * _per_thread(31, 16 * R, 0.06)[i] * _per_thread(32, 16 * R, 0.06)[j]
    shade *= 1 + 0.04 * _noise(33, 50)
    return shade, h


def _satin():
    over = np.array([[(2 * i - j) % 5 != 0 for i in range(5)] for j in range(5)], bool)   # 5-harness: long warp floats
    h, top, i, j = _weave(over, 40 * R, 40 * R, width=0.96, arc=0.12)
    shade = (0.85 + 0.15 * h) * (1 + 0.03 * _noise(41, 80, 4))
    return shade, h * 0.5


def _jersey():
    # knit: rows (courses) of interlooped V stitches in columns (wales); every stitch = two slanted legs
    N, nw, nc = TILE_PX, 12 * R, 16 * R
    X = (np.arange(N) + 0.5) * nw / N
    Y = (np.arange(N) + 0.5) * nc / N
    u = (X - np.floor(X))[None, :]
    v = (Y - np.floor(Y))[:, None]
    h = np.zeros((N, N))
    for dv in (-1, 0, 1):
        for cx, ang in ((0.28, 0.42), (0.72, -0.42)):
            dx, dy = u - cx, v - 0.5 - dv
            xr = dx * np.cos(ang) + dy * np.sin(ang)
            yr = -dx * np.sin(ang) + dy * np.cos(ang)
            h = np.maximum(h, np.sqrt(np.clip(1 - (xr / 0.2) ** 2 - (yr / 0.62) ** 2, 0, 1)))
    wale = np.floor(X).astype(int)
    shade = (0.5 + 0.5 * h) * _per_thread(51, nw, 0.04)[wale][None, :] * (1 + 0.03 * _noise(52, 50))
    return shade, h


def _corduroy():
    N, nw = TILE_PX, 4 * R
    X = (np.arange(N) + 0.5) * nw / N
    u = np.broadcast_to((X - np.floor(X))[None, :], (N, N))
    pile = 1 + 0.10 * _noise(61, 1.2)
    h = np.sin(np.pi * u) ** 0.8 * pile
    shade = (0.38 + 0.62 * np.clip(h, 0, 1) ** 0.7) * (1 + 0.06 * _noise(62, 90, 6))
    return shade, np.clip(h, 0, 1)


def _tweed():
    # herringbone: a 2/2 twill whose direction turns every 6 warp threads; heathered threads with flecks
    K = 6
    over = np.array([[((i + (1 if (i // K) % 2 == 0 else -1) * j) % 4) < 2 for i in range(2 * K)] for j in range(4)], bool)
    h, top, i, j = _weave(over, 36 * R, 36 * R, width=0.88, arc=0.4)
    # dark warp, light weft: the diagonals (and so the zig-zag) show
    heather = np.where(top, 0.62 * _per_thread(71, 36 * R, 0.15)[i], _per_thread(72, 36 * R, 0.15)[j]) * (1 + 0.12 * _noise(73, 2.5))
    fleck = _noise(74, 1.5)
    heather = heather * np.where(fleck > 2.4, 1.45, np.where(fleck < -2.6, 0.55, 1.0))
    shade = (0.45 + 0.55 * h) * heather
    return shade, h


# id -> label, tile size (cm of fabric), roughness, bump (normal map slope gain), generator
FABRICS = {
    "cotton": dict(label="Cotton", tile_cm=1.0 * R, roughness=0.85, bump=2.5, gen=_cotton),
    "denim": dict(label="Denim (twill)", tile_cm=1.4 * R, roughness=0.9, bump=3.0, gen=_denim),
    "linen": dict(label="Linen", tile_cm=1.8 * R, roughness=0.9, bump=3.0, gen=_linen),
    "canvas": dict(label="Canvas", tile_cm=1.8 * R, roughness=0.9, bump=3.5, gen=_canvas),
    "satin": dict(label="Satin", tile_cm=0.8 * R, roughness=0.32, bump=0.8, gen=_satin),
    "jersey": dict(label="Jersey knit", tile_cm=0.9 * R, roughness=0.85, bump=3.0, gen=_jersey),
    "corduroy": dict(label="Corduroy", tile_cm=1.2 * R, roughness=0.95, bump=4.0, gen=_corduroy),
    "tweed": dict(label="Herringbone tweed", tile_cm=2.4 * R, roughness=0.95, bump=3.0, gen=_tweed),
}


@functools.lru_cache(maxsize=None)
def tile(fid: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(shade linear 0..1, normal map uint8 (N, N, 3), gain) of a fabric."""
    f = FABRICS[fid]
    shade, h = f["gen"]()
    shade = np.clip(shade / max(float(np.percentile(shade, 99.5)), 1e-6), 0.02, 1.0)   # brightest threads ~ 1
    gain = 1.0 / float(shade.mean())
    # normal from the height field (periodic differences); image rows go down the tile, +Y goes up it
    k = f["bump"]                     # height per pixel: the threads keep their pixel size
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * k
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * k
    n = np.stack([-dx, dy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    normal = np.round((n * 0.5 + 0.5) * 255).astype(np.uint8)
    return shade.astype(np.float32), normal, gain


def info() -> list[dict]:
    """The fabrics for the page: id, label, tile_cm, roughness, gain."""
    return [{"id": k, "label": f["label"], "tile_cm": f["tile_cm"], "roughness": f["roughness"], "gain": tile(k)[2]}
            for k, f in FABRICS.items()]


def _srgb8(lin: np.ndarray) -> np.ndarray:
    s = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.clip(lin, 0, 1), 1 / 2.4) - 0.055)
    return np.round(np.clip(s, 0, 1) * 255).astype(np.uint8)


def png(img: np.ndarray) -> bytes:
    """8-bit PNG of a (H, W) grey or (H, W, 3) RGB uint8 array."""
    img = np.ascontiguousarray(img, np.uint8)
    hgt, wid = img.shape[:2]
    ctype = 0 if img.ndim == 2 else 2
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(hgt))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", wid, hgt, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


@functools.lru_cache(maxsize=None)
def png_bytes(fid: str, kind: str) -> bytes:
    """kind: 'color' (the shade, sRGB grey) or 'normal'."""
    shade, normal, _ = tile(fid)
    return png(_srgb8(shade) if kind == "color" else normal)


def tile_file(fid: str, kind: str) -> str:
    """The tile as a file (for Blender), written once per VERSION."""
    d = os.path.join(toile_dir(), "fabrics", f"v{VERSION}")
    p = os.path.join(d, f"{fid}_{kind}.png")
    if not os.path.isfile(p):
        os.makedirs(d, exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "wb") as f:
            f.write(png_bytes(fid, kind))
        os.replace(tmp, p)
    return p
