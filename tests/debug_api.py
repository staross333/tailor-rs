"""Debug API check against a running server: opens a /ws/sim session (init shirt + skirt, 10 frames), then asks
/api/debug/sim and /api/debug/py about it. The page endpoints (ui / shot / eval / logs) need the app open in a browser.
Usage: python tests/debug_api.py [port] [job]"""
import asyncio
import json
import sys
import urllib.request

import websockets

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8770
JOB = sys.argv[2] if len(sys.argv) > 2 else "48a4f2b9"
BASE = f"http://127.0.0.1:{PORT}"


def http(path, body=None):
    req = urllib.request.Request(BASE + path, data=body.encode() if body is not None else None, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"http": e.code, "detail": e.read().decode()[:500]}


async def main():
    async with websockets.connect(f"ws://127.0.0.1:{PORT}/ws/sim", max_size=None) as ws:
        await ws.send(json.dumps({"cmd": "init", "job": JOB, "spacing": 1.2,
                                  "garments": [{"preset": "shirt", "fit": True}, {"preset": "skirt", "fit": True}]}))
        while True:
            m = await ws.recv()
            if isinstance(m, str) and json.loads(m).get("type") == "ready":
                break
        await ws.send(json.dumps({"cmd": "step", "n": 10}))
        await asyncio.sleep(1.0)
        loop = asyncio.get_running_loop()
        sim = await loop.run_in_executor(None, http, "/api/debug/sim")
        print("sim:", json.dumps(sim)[:600])
        code = "p = np.array(w.sim.positions()).reshape(-1, 3)\nresult = {'n': len(p), 'p0': p[0], 'ymin': p[:, 1].min(), 'file': save('dbg_test', p)}"
        print("py:", await loop.run_in_executor(None, http, "/api/debug/py", code))
        print("py error:", (await loop.run_in_executor(None, http, "/api/debug/py", "1/0"))["detail"][-80:])
    print("pages:", http("/api/debug/pages"))


asyncio.run(main())
