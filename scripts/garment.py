"""Garment workbench for agents (and people): draft -> drape -> measure -> look, one command per step, short text out.
Runs its own server on :8771 (PYTHONPATH build/pymod if built, so a rebuild never touches the app on :8770) and a
headless Edge (CDP :9333) for pictures. All output files go to debug/agent/.

    garment.py up | down | status              start / stop the test server + headless Edge (other commands start them)
    garment.py rebuild                         stop, rebuild the Rust module (scripts/build_py.sh), start again
    garment.py bodies                          body jobs with stature / bust / waist / hip, and the presets
    garment.py schema <preset>                 parameters: name default [min..max] unit
    garment.py try <preset>[,<preset>...] [name=value | preset.name=value ...] [job=<id>] [frames=300] [spacing=1.2]
                   [nofit] [tight] [shot[=name]] [strain] [views=front,side,back,pattern] [h=560] [json]
        draft (fitted to the body unless nofit), mesh, drape headless, report; `shot` also renders debug/agent/<name>.png
        (front / side / back + the flat pattern with edge numbers and seams in matching colours; `strain` colours the
        cloth by stretch). An unprefixed name=value goes to every garment that has that parameter.
    garment.py check <preset>[,...] [save] [k=v ...]
        try on every body of CHECK_BODIES and compare with tests/fixtures/agent/<presets>.json (save = write it)
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PORT, CDP = 8771, 9333
BASE = f"http://127.0.0.1:{PORT}"
WORK = os.path.join(ROOT, "build", "agent")
OUT = os.path.join(ROOT, "debug", "agent")
FIXTURES = os.path.join(ROOT, "tests", "fixtures", "agent")
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CHECK_BODIES = ["3d74280b", "db454a70"]     # the bodies of jobs/ (in the repo)
# check tolerances (fixture vs now)
TOL_EASE, TOL_HEIGHT, TOL_STRAIN = 1.5, 2.0, 2.0   # cm, cm, % points


# ------------------------------------------------------------------------------------------------ http
def http(path, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    except urllib.error.HTTPError as e:
        sys.exit(f"error {e.code} {path}: {e.read().decode(errors='replace')[:2000]}")


def alive(url):
    try:
        urllib.request.urlopen(url, timeout=2).read()
        return True
    except (urllib.error.URLError, OSError):
        return False


# ------------------------------------------------------------------------------------------------ processes
def _pids():
    p = os.path.join(WORK, "pids.json")
    return json.load(open(p)) if os.path.isfile(p) else {}


def _save_pids(d):
    os.makedirs(WORK, exist_ok=True)
    json.dump(d, open(os.path.join(WORK, "pids.json"), "w"))


def _use_pymod():
    """build/pymod when it is newer than the .venv module (a rebuild), else the .venv one."""
    def mt(d):
        p = os.path.join(d, "tailor_rs")
        fs = [os.path.join(p, f) for f in os.listdir(p) if f.endswith(".pyd")] if os.path.isdir(p) else []
        return max((os.path.getmtime(f) for f in fs), default=0)
    return mt(os.path.join(ROOT, "build", "pymod")) >= mt(os.path.join(ROOT, ".venv", "Lib", "site-packages"))


def up(quiet=False):
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    pids = _pids()
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    if not alive(BASE + "/api/info"):
        path = [os.path.join(ROOT, "build", "pymod")] if _use_pymod() else []
        env = {**os.environ, "PORT": str(PORT), "PYTHONPATH": os.pathsep.join(path + [os.path.join(ROOT, "python")])}
        log = open(os.path.join(WORK, "server.log"), "w")
        pids["server"] = subprocess.Popen([PY, "-m", "toile"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                          creationflags=flags).pid
        for _ in range(120):
            if alive(BASE + "/api/info"):
                break
            time.sleep(0.5)
        else:
            sys.exit("server did not start, see build/agent/server.log")
    if not alive(f"http://127.0.0.1:{CDP}/json/version"):
        pids["edge"] = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={CDP}",
                                         f"--user-data-dir={os.path.join(WORK, 'edge')}", "--window-size=2000,800",
                                         "--hide-scrollbars", "--no-first-run", "about:blank"],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags).pid
        for _ in range(40):
            if alive(f"http://127.0.0.1:{CDP}/json/version"):
                break
            time.sleep(0.25)
    _save_pids(pids)
    if not quiet:
        print(f"server {BASE} (module: {'build/pymod' if _use_pymod() else '.venv'}), edge cdp :{CDP}")


def down():
    for k, pid in _pids().items():
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        print(f"stopped {k} ({pid})")
    _save_pids({})


# ------------------------------------------------------------------------------------------------ screenshots (CDP)
class Cdp:
    def __init__(self):
        from websockets.sync.client import connect
        tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{CDP}/json"))
        tab = next((t for t in tabs if t["type"] == "page" and f":{PORT}/agent.html" in t["url"]), None) \
            or next((t for t in tabs if t["type"] == "page" and t["url"] == "about:blank"), None)
        if tab is None:
            req = urllib.request.Request(f"http://127.0.0.1:{CDP}/json/new?about:blank", method="PUT")
            tab = json.load(urllib.request.urlopen(req))
        self.ws = connect(tab["webSocketDebuggerUrl"], max_size=100_000_000).__enter__()
        self.n = 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(self.ws.recv())
            if m.get("id") == self.n:
                if "error" in m:
                    sys.exit(f"cdp {method}: {m['error']}")
                return m["result"]

    def ev(self, js):
        return self.call("Runtime.evaluate", expression=js, returnByValue=True)["result"].get("value")


def shot(token, name, views, h, strain):
    c = Cdp()
    c.call("Emulation.setDeviceMetricsOverride", width=2400, height=h + 40, deviceScaleFactor=1, mobile=False)
    url = f"{BASE}/agent.html?t={token}&h={h}&views={views}&strain={1 if strain else 0}"
    c.call("Page.navigate", url=url)
    for _ in range(200):
        time.sleep(0.15)
        st = c.ev("window.agentReady ? 'ok' : (window.agentError || '')")
        if st:
            break
    if st != "ok":
        sys.exit(f"view failed: {st or 'timeout'}")
    w, hh = c.ev("window.agentSize")
    d = c.call("Page.captureScreenshot", format="png", clip={"x": 0, "y": 0, "width": w, "height": hh, "scale": 1})
    path = os.path.join(OUT, name + ".png")
    with open(path, "wb") as f:
        f.write(base64.b64decode(d["data"]))
    return os.path.relpath(path, ROOT).replace("\\", "/")


# ------------------------------------------------------------------------------------------------ try
def parse(args):
    o = {"presets": args[0].split(","), "params": {}, "flags": set(), "opts": {}}
    for a in args[1:]:
        if "=" in a:
            k, v = a.split("=", 1)
            if k in ("job", "frames", "spacing", "shot", "views", "h"):
                o["opts"][k] = v
            else:
                o["params"][k] = float(v)
        else:
            o["flags"].add(a)
    return o


def request(o, job):
    schemas = {p: http(f"/api/schema/{p}")["params"] for p in set(o["presets"])}
    gs = []
    for p in o["presets"]:
        names = {s["name"] for s in schemas[p]}
        params = {}
        for k, v in o["params"].items():
            pre, _, n = k.rpartition(".")
            if (pre == p or not pre) and n in names:
                params[n] = v
        gs.append({"preset": p, "params": params, "fit": "nofit" not in o["flags"], "tight": "tight" in o["flags"]})
    for k in o["params"]:
        pre, _, n = k.rpartition(".")
        if not any(n in {s["name"] for s in schemas[p]} for p in o["presets"] if not pre or pre == p):
            sys.exit(f"unknown parameter {k} (see: garment.py schema <preset>)")
    return {"job": job, "garments": gs, "frames": int(o["opts"].get("frames", 300)),
            "spacing": float(o["opts"].get("spacing", 1.2)), "view": "shot" in o["flags"] or "shot" in o["opts"]}


def fmt(r):
    L = [f"{'+'.join(g['preset'] for g in r['garments'])} on {r['job']} ({r['figure']}) | frame {r['drape'].get('frame')} "
         f"{r['drape'].get('phase')} | {'OK' if r['ok'] else 'WARN'} | ms pattern {r['ms']['pattern']:.0f} build "
         f"{r['ms']['build']:.0f} drape {r['ms']['drape']:.0f}"]
    for g in r["garments"]:
        ps = " ".join(f"{k}={v:g}" for k, v in g["params"].items())
        L.append(f"{g['preset']} [{g['slot']}] {ps}")
        if g.get("fit_changes"):
            L.append("  fit: " + ", ".join(f"{k} {a:g}->{b:g}" for k, (a, b) in g["fit_changes"].items()))
        p, m, a, d = g["pattern"], g["mesh"], g["arrange"], g["drape"]
        L.append(f"  pattern {'ok' if p['ok'] else 'BAD'} {p['pieces']} pieces {p['seams']} seams | mesh {m['particles']} p, "
                 f"min angle {m['min_angle_deg']:.0f} | arranged: pen {a['penetration_frac'] * 100:.1f}% seam gap {a['seam_gap_max_cm']:.0f} cm")
        L.append(f"  drape: strain p95 {d['strain_p95_pct']:.1f}% max {d['strain_max_pct']:.0f}% | seam gap {d['seam_gap_max_cm']:.2f} cm"
                 f" | top {d['top_cm']:.0f} ({d['top']}) hem {d['hem_cm']:.0f} ({d['hem']})"
                 + (f" | helper stretch p95 {d['helper_strain_p95_pct']:.0f}%" if "helper_strain_p95_pct" in d else ""))
        if g["ease_cm"]:
            L.append("  ease: " + ", ".join(f"{k} {e['ease']:+.1f} ({e['body']:.0f}->{e['cloth']:.0f})" for k, e in g["ease_cm"].items()))
    for w in r["warnings"]:
        L.append("! " + w)
    return "\n".join(L)


def do_try(args):
    o = parse(args)
    up(quiet=True)
    job = o["opts"].get("job") or CHECK_BODIES[0]
    r = http("/api/agent/try", request(o, job))
    if "json" in o["flags"]:
        print(json.dumps({k: v for k, v in r.items() if k != "body"}, indent=1))
    else:
        print(fmt(r))
    if r.get("view"):
        name = o["opts"].get("shot") or "_".join(o["presets"])
        print("shot:", shot(r["view"], name, o["opts"].get("views", "front,side,back,pattern"), int(o["opts"].get("h", 560)),
                            "strain" in o["flags"]))
    return r


def summary(r):
    return {"ok": r["ok"], "warnings": len(r["warnings"]),
            "garments": [{"preset": g["preset"], "hem_cm": g["drape"]["hem_cm"], "top_cm": g["drape"]["top_cm"],
                          "strain_p95_pct": g["drape"]["strain_p95_pct"],
                          "ease": {k: e["ease"] for k, e in g["ease_cm"].items()}} for g in r["garments"]]}


def do_check(args):
    o = parse(args)
    up(quiet=True)
    fx_path = os.path.join(FIXTURES, "+".join(o["presets"]) + ".json")
    fx = json.load(open(fx_path)) if os.path.isfile(fx_path) else None
    now, bad = {}, 0
    for job in CHECK_BODIES:
        r = http("/api/agent/try", request(o, job))
        s = now[job] = summary(r)
        line = f"{job} ({r['figure']}): {'OK' if r['ok'] else 'WARN'}"
        for g in r["garments"]:
            e = " ".join(f"{k} {v['ease']:+.1f}" for k, v in g["ease_cm"].items())
            line += f" | {g['preset']} hem {g['drape']['hem']} strain {g['drape']['strain_p95_pct']:.1f}% ease {e}"
        print(line)
        for w in r["warnings"]:
            print("  ! " + w)
        known = fx["bodies"][job]["warnings"] if fx and job in fx["bodies"] else 0
        if len(r["warnings"]) > known:              # warnings the fixture already had are known, not failures
            bad += 1
            if known:
                print(f"  more warnings than the fixture ({known})")
        if fx and job in fx["bodies"]:
            for g0, g1 in zip(fx["bodies"][job]["garments"], s["garments"]):
                diffs = []
                for k, tol in (("hem_cm", TOL_HEIGHT), ("top_cm", TOL_HEIGHT), ("strain_p95_pct", TOL_STRAIN)):
                    if abs(g0[k] - g1[k]) > tol:
                        diffs.append(f"{k} {g0[k]:.1f}->{g1[k]:.1f}")
                for k in set(g0["ease"]) | set(g1["ease"]):
                    a, b = g0["ease"].get(k), g1["ease"].get(k)
                    if a is None or b is None or abs(a - b) > TOL_EASE:
                        diffs.append(f"ease {k} {a}->{b}")
                if diffs:
                    bad += 1
                    print(f"  changed vs fixture ({g1['preset']}): " + ", ".join(diffs))
    if "save" in o["flags"]:
        os.makedirs(FIXTURES, exist_ok=True)
        with open(fx_path, "w") as f:
            json.dump({"presets": o["presets"], "params": o["params"], "bodies": now}, f, indent=1)
        print("saved", os.path.relpath(fx_path, ROOT).replace("\\", "/"))
    elif fx is None:
        print("no fixture yet (run with save once it is right)")
    print("CHECK", "PASS" if not bad else f"FAIL ({bad})")
    return bad


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")    # Windows console: labels may be non-ASCII
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help", "help"):
        print(__doc__)
        return
    cmd = a[0]
    if cmd == "up":
        up()
    elif cmd == "down":
        down()
    elif cmd == "status":
        print(f"server {'up' if alive(BASE + '/api/info') else 'down'}, edge {'up' if alive(f'http://127.0.0.1:{CDP}/json/version') else 'down'}")
    elif cmd == "rebuild":
        down()
        r = subprocess.run(["sh", os.path.join(ROOT, "scripts", "build_py.sh")], cwd=ROOT)
        if r.returncode:
            sys.exit("build failed")
        up()
    elif cmd == "bodies":
        up(quiet=True)
        r = http("/api/agent/bodies")
        for b in r["bodies"]:
            print(" ".join(f"{k}={v}" for k, v in b.items()))
        print("presets: " + ", ".join(f"{p['id']} ({p['slot']}{', ' + p['body'] if p.get('body') else ''})" for p in r["presets"]))
    elif cmd == "schema":
        up(quiet=True)
        for s in http(f"/api/schema/{a[1]}")["params"]:
            print(f"{s['name']} {s['default']:g} [{s['min']:g}..{s['max']:g}] {s['unit']}  {s['label']}{' (adv)' if s['advanced'] else ''}")
    elif cmd == "try":
        do_try(a[1:])
    elif cmd == "check":
        sys.exit(1 if do_check(a[1:]) else 0)
    else:
        sys.exit(f"unknown command {cmd}\n{__doc__}")


if __name__ == "__main__":
    main()
