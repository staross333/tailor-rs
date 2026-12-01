"""M5 headless check against a running server: drape shirt + skirt, record a clip, print per-key timing and the cloth
stats along the clip. Usage: python tests/record_soma.py [job] [clip] [drape_frames]"""
import asyncio
import json
import sys
import time

import websockets

JOB = sys.argv[1] if len(sys.argv) > 1 else "48a4f2b9"
CLIP = sys.argv[2] if len(sys.argv) > 2 else "walk"
DRAPE = int(sys.argv[3]) if len(sys.argv) > 3 else 330
SECONDS = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
print = __import__("functools").partial(print, flush=True)


async def main():
    async with websockets.connect("ws://127.0.0.1:8770/ws/sim", max_size=None) as ws:
        await ws.send(json.dumps({"cmd": "init", "job": JOB, "spacing": 1.2,
                                  "garments": [{"preset": "shirt", "fit": True}, {"preset": "skirt", "fit": True}]}))
        while True:
            m = await ws.recv()
            if isinstance(m, str) and json.loads(m)["type"] in ("ready", "error"):
                print(m[:200])
                break
        t0 = time.perf_counter()
        await ws.send(json.dumps({"cmd": "step", "n": DRAPE}))
        st = None
        while st is None:
            m = await ws.recv()
            if isinstance(m, str):
                d = json.loads(m)
                if d["type"] == "stats" and d["frame"] >= DRAPE:
                    st = d
        print(f"drape {DRAPE} frames {time.perf_counter() - t0:.0f} s: phase {st['phase']} strain {st['avg_strain'] * 100:.2f}% "
              f"gap {st['max_seam_gap_cm']:.2f} cm pen {st['penetration']}")
        await ws.send(json.dumps({"cmd": "record", "clip": CLIP, "in_place": True, "seconds": SECONDS}))
        last = time.perf_counter()
        while True:
            m = await ws.recv()
            if not isinstance(m, str):
                continue
            d = json.loads(m)
            if d["type"] == "error":
                print("ERROR", d)
                return
            if d["type"] == "stats":
                s = d
                print(f"stats: strain avg {s['avg_strain'] * 100:.2f}% p95 {s['p95_strain'] * 100:.1f}% max {s['max_strain'] * 100:.0f}% "
                      f"gap {s['max_seam_gap_cm']:.2f} cm pen {s['penetration']} ({s['penetration_frac'] * 100:.2f}%) fast {s['fast']}")
            if d["type"] != "rec":
                continue
            if d["state"] == "progress" and (d["key"] % 10 == 0):
                s = d.get("stats") or {}
                print(f"key {d['key']}/{d['keys']} clip frame {d['clip_frame']}: {d['ms']:.0f} ms/key (bake {d['bake_ms']:.0f}) "
                      f"strain {s.get('avg_strain', 0) * 100:.2f}% p95 {s.get('p95_strain', 0) * 100:.1f}% gap {s.get('max_seam_gap_cm', 0):.2f} "
                      f"pen {s.get('penetration', 0)} fast {s.get('fast', 0)}")
            if d["state"] in ("done", "stopped"):
                print(d)
                break
        while True:
            m = await ws.recv()
            if isinstance(m, str) and json.loads(m)["type"] == "error":
                print("ERROR", m)
                break
            if isinstance(m, str) and json.loads(m)["type"] == "deviation":
                d = json.loads(m)
                d.pop("dev_cm")
                print("deviation:", d)
                break


asyncio.run(main())
