"""Decals: images (logos, prints) placed on the pattern pieces in the Material tab and baked into the atlas (`bake.py`).

Folder: $TOILE_DECALS, else <repo>/data/decals; any .png / .jpg / .webp dropped there shows up in the tab."""
from __future__ import annotations

import hashlib
import math
import os

DECAL_DIR = os.environ.get("TOILE_DECALS") or os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "decals"))
EXTS = (".png", ".jpg", ".jpeg", ".webp")


def names() -> list[str]:
    try:
        return sorted((n for n in os.listdir(DECAL_DIR) if n.lower().endswith(EXTS)), key=str.lower)
    except OSError:
        return []


def path_of(name: str) -> str | None:
    """The file of a decal, or None. Only names of the folder's own listing are accepted (no paths)."""
    return os.path.join(DECAL_DIR, name) if name in names() else None


def by_piece(decals: list, n_pieces: int) -> dict[int, list[dict]]:
    """The page's decals [{img, piece: global piece, x, y: centre (pattern cm), w, h (cm), rot (degrees, counterclockwise),
    opacity 0..1, flip}] checked and grouped per piece, in paint order, with the file and its hash (part of the bake id)."""
    out: dict[int, list[dict]] = {}
    sha: dict[str, str] = {}
    for d in decals or []:
        name, p = str(d.get("img") or ""), int(d["piece"])
        if not 0 <= p < n_pieces:
            continue
        path = path_of(name)
        if path is None:
            raise ValueError(f"decal image not found in {DECAL_DIR}: {name}")
        if path not in sha:
            with open(path, "rb") as f:
                sha[path] = hashlib.sha1(f.read()).hexdigest()
        e = {k: float(d[k]) for k in ("x", "y", "w", "h")}
        e["rot"] = float(d.get("rot") or 0.0)
        e["opacity"] = min(max(float(d.get("opacity", 1.0)), 0.0), 1.0)
        if not all(math.isfinite(v) for v in e.values()) or e["w"] <= 0 or e["h"] <= 0:
            raise ValueError(f"bad decal placement: {name}")
        out.setdefault(p, []).append({**e, "flip": bool(d.get("flip")), "path": path, "sha": sha[path]})
    return out
