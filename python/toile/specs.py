"""Data garments: keeps the JSON files of the garments folder registered in the native module (tailor_rs.register_spec),
re-registering a file when it changes and dropping it when it is removed. `sync()` is cheap (one directory listing +
stats) and runs before every API request, so an edited spec is live on the next request without a restart.

Folder: $TOILE_GARMENTS, else <repo>/data/garments. File format: crates/tailor-pattern/src/spec.rs.
"""
from __future__ import annotations

import os
import threading

import tailor_rs

GARMENT_DIR = os.environ.get("TOILE_GARMENTS") or os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "garments"))

_lock = threading.Lock()
_seen: dict[str, tuple[float, int]] = {}      # file -> (mtime, size) last loaded
_ids: dict[str, str] = {}                     # file -> registered id
errors: dict[str, str] = {}                   # file -> problem of its last version (not registered)


def sync() -> bool:
    """Bring the registered data garments in line with the folder; True if anything changed."""
    if not hasattr(tailor_rs, "register_spec"):        # native module older than the data garments
        return False
    try:
        names = sorted(n for n in os.listdir(GARMENT_DIR) if n.endswith(".json"))
    except OSError:
        names = []
    changed = False
    with _lock:
        for gone in set(_seen) - set(names):
            changed = True
            _seen.pop(gone, None)
            errors.pop(gone, None)
            gid = _ids.pop(gone, None)
            if gid:
                tailor_rs.unregister_spec(gid)
        for n in names:
            path = os.path.join(GARMENT_DIR, n)
            try:
                st = os.stat(path)
            except OSError:
                continue
            key = (st.st_mtime, st.st_size)
            if _seen.get(n) == key:
                continue
            _seen[n] = key
            changed = True
            try:
                with open(path, "r", encoding="utf-8") as f:
                    gid = tailor_rs.register_spec(f.read())
            except (ValueError, OSError, UnicodeDecodeError) as e:
                errors[n] = str(e)
                continue
            errors.pop(n, None)
            old = _ids.get(n)
            if old and old != gid:
                tailor_rs.unregister_spec(old)
            _ids[n] = gid
    return changed


def error_for(preset: str) -> str | None:
    """The load problem of the file that would define `preset` (<preset>.json), if any."""
    return errors.get(preset + ".json")
