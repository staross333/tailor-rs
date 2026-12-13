"""Debug bridge: dev tools that look into the running app (the open page and the simulation sessions), for remote
debugging (curl). Off unless the server is started with TOILE_DEBUG=1: it runs any code it is sent. Localhost only (the
server binds 127.0.0.1; requests from elsewhere are refused anyway).

The page (web/debug.js) keeps a websocket /ws/debug open; requests to a page go to the one that had focus last
(or ?page=<id>). Screenshots and dumps are written to <repo>/debug/.

    GET  /api/debug                         this help
    GET  /api/debug/pages                   connected pages
    GET  /api/debug/ui                      UI state of the page: tab, visible inputs / buttons / info lines, camera, checks
    GET  /api/debug/shot?name=&cam=         screenshot of the 3D view -> debug/<name>.png (cam = "px,py,pz,tx,ty,tz":
                                            temporary camera position + target)
    GET  /api/debug/logs?n=100&clear=0      page console (log / warn / error, window errors, app errors)
    POST /api/debug/eval                    body = JS (an expression, or statements with `return`), run in the page with
                                            T = {THREE, scene, camera, renderer, controls, S, A, Sim, Retopo, sim, retopo,
                                            garmentMesh, ...}; returns the JSON-safe result
    GET  /api/debug/sim                     the simulation sessions (one per page websocket): job, particles, state, stats
    POST /api/debug/py?worker=              body = Python, run on the session's worker thread (the Rust objects live
                                            there) with w = SimWorker, np, srv = server module, save(name, array) ->
                                            debug/<name>.npy; set `result` to return a value
"""
from __future__ import annotations

import asyncio
import base64
import itertools
import json
import os
import sys
import time
import traceback

import numpy as np
from fastapi import HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

DEBUG_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "debug"))
ENABLED = os.environ.get("TOILE_DEBUG") == "1"
TIMEOUT = 30.0
LOCAL = {"127.0.0.1", "::1", "localhost"}

_pages: dict[int, dict] = {}            # id -> {"ws", "info", "pending": {req id: future}, "since", "focus"}
_ids = itertools.count(1)
_req = itertools.count(1)


def _local(host) -> None:
    if host not in LOCAL:
        raise HTTPException(403, "debug API: localhost only")


def jsonable(v, depth: int = 6):
    """numpy / Rust results -> JSON (arrays as lists; anything unknown as repr)."""
    if depth < 0:
        return repr(v)
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return v if np.isfinite(v) else str(v)
    if isinstance(v, np.generic):
        return jsonable(v.item(), depth)
    if isinstance(v, np.ndarray):
        if v.size > 200_000:
            return {"shape": list(v.shape), "dtype": str(v.dtype), "note": "too big, use save(name, array)"}
        return jsonable(v.tolist(), depth)
    if isinstance(v, dict):
        return {str(k): jsonable(x, depth - 1) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [jsonable(x, depth - 1) for x in v]
    if isinstance(v, bytes):
        return {"bytes": len(v)}
    return repr(v)


def _page(page: int | None) -> tuple[int, dict]:
    if not _pages:
        raise HTTPException(404, "no page connected (open / reload the app in the browser)")
    if page is None:
        page = max(_pages, key=lambda k: (_pages[k]["focus"], k))
    if page not in _pages:
        raise HTTPException(404, f"no page {page}; connected: {sorted(_pages)}")
    return page, _pages[page]


async def _ask(page: int | None, msg: dict):
    pid, p = _page(page)
    rid = next(_req)
    fut = asyncio.get_running_loop().create_future()
    p["pending"][rid] = fut
    try:
        await p["ws"].send_text(json.dumps({"id": rid, **msg}))
        r = await asyncio.wait_for(fut, TIMEOUT)
    except asyncio.TimeoutError:
        raise HTTPException(504, f"page {pid} did not answer in {TIMEOUT:.0f} s")
    finally:
        p["pending"].pop(rid, None)
    if not r.get("ok"):
        raise HTTPException(500, f"page {pid}: {r.get('error')}")
    return r.get("result")


def install(app, workers: list, server_module_name: str):
    """Add the debug routes. `workers`: the live SimWorker list of the server (one per /ws/sim connection)."""

    @app.get("/api/debug", response_class=PlainTextResponse)
    def debug_help(request: Request):
        _local(request.client.host)
        return __doc__

    @app.websocket("/ws/debug")
    async def ws_debug(ws: WebSocket):
        if ws.client.host not in LOCAL:
            await ws.close(code=1008)
            return
        await ws.accept()
        pid = next(_ids)
        p = _pages[pid] = {"ws": ws, "info": {}, "pending": {}, "since": time.time(), "focus": time.time()}
        try:
            while True:
                m = json.loads(await ws.receive_text())
                if "hello" in m:
                    p["info"] = m["hello"]
                elif m.get("focus"):
                    p["focus"] = time.time()
                elif "id" in m:
                    fut = p["pending"].get(m["id"])
                    if fut is not None and not fut.done():
                        fut.set_result(m)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for fut in p["pending"].values():
                if not fut.done():
                    fut.set_result({"ok": False, "error": "page disconnected"})
            _pages.pop(pid, None)

    @app.get("/api/debug/pages")
    def debug_pages(request: Request):
        _local(request.client.host)
        default = _page(None)[0] if _pages else None
        return [{"id": k, "default": k == default, "since": p["since"], "last_focus": p["focus"], **p["info"]} for k, p in _pages.items()]

    @app.get("/api/debug/ui")
    async def debug_ui(request: Request, page: int | None = None):
        _local(request.client.host)
        return await _ask(page, {"op": "ui"})

    @app.get("/api/debug/logs")
    async def debug_logs(request: Request, page: int | None = None, n: int = 100, clear: int = 0):
        _local(request.client.host)
        return await _ask(page, {"op": "logs", "n": n, "clear": bool(clear)})

    @app.get("/api/debug/shot")
    async def debug_shot(request: Request, page: int | None = None, name: str = "shot", cam: str = "", keep: int = 0):
        _local(request.client.host)
        msg = {"op": "shot", "keep_camera": bool(keep)}
        if cam:
            v = [float(x) for x in cam.split(",")]
            if len(v) not in (3, 6):
                raise HTTPException(400, "cam = px,py,pz[,tx,ty,tz]")
            msg["camera"] = {"position": v[:3], **({"target": v[3:]} if len(v) == 6 else {})}
        r = await _ask(page, msg)
        name = "".join(ch for ch in name if ch.isalnum() or ch in "-_") or "shot"
        os.makedirs(DEBUG_DIR, exist_ok=True)
        path = os.path.join(DEBUG_DIR, name + ".png")
        with open(path, "wb") as f:
            f.write(base64.b64decode(r["png"].split(",", 1)[1]))
        return {"path": path, "width": r["width"], "height": r["height"]}

    @app.post("/api/debug/eval")
    async def debug_eval(request: Request, page: int | None = None):
        _local(request.client.host)
        code = (await request.body()).decode("utf-8")
        return {"result": await _ask(page, {"op": "eval", "code": code})}

    @app.get("/api/debug/sim")
    async def debug_sim(request: Request):
        _local(request.client.host)
        out = []
        for w in list(workers):
            out.append(await _on_worker(w, "result = w.debug_summary()"))
        return out

    @app.post("/api/debug/py")
    async def debug_py(request: Request, worker: int | None = None):
        _local(request.client.host)
        code = (await request.body()).decode("utf-8")
        if worker is None and not workers:
            raise HTTPException(404, "no simulation session (open the app)")
        ws_ = [w for w in workers if worker is None or w.debug_id == worker]
        if not ws_:
            raise HTTPException(404, f"no worker {worker}; live: {[w.debug_id for w in workers]}")
        return await _on_worker(ws_[-1], code)

    async def _on_worker(w, code: str):
        loop = asyncio.get_running_loop()
        fut = loop.create_future()

        def reply(ok, res):
            def done():
                if not fut.done():
                    fut.set_result((ok, res))
            loop.call_soon_threadsafe(done)

        env = {"np": np, "srv": sys.modules[server_module_name], "save": _save, "result": None}
        w.send({"cmd": "_debug", "code": code, "env": env, "reply": reply})
        try:
            ok, res = await asyncio.wait_for(fut, TIMEOUT)
        except asyncio.TimeoutError:
            raise HTTPException(504, f"worker {w.debug_id} busy for {TIMEOUT:.0f} s")
        if not ok:
            raise HTTPException(500, res)
        return {"worker": w.debug_id, "result": jsonable(res)}


def _save(name: str, a) -> str:
    os.makedirs(DEBUG_DIR, exist_ok=True)
    name = "".join(ch for ch in name if ch.isalnum() or ch in "-_") or "dump"
    path = os.path.join(DEBUG_DIR, name + ".npy")
    np.save(path, np.asarray(a))
    return path


def run_on_worker(w, c: dict) -> None:
    """Called on the SimWorker thread for {"cmd": "_debug"}."""
    env = dict(c["env"], w=w)
    try:
        exec(compile(c["code"], "<debug>", "exec"), env)
        c["reply"](True, env.get("result"))
    except Exception:
        c["reply"](False, traceback.format_exc())
