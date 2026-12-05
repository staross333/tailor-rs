"""Smoke test against a running server: python tests/smoke.py [job]"""
import asyncio
import json
import struct
import sys
import time
import urllib.error
import urllib.request

import numpy as np

BASE = "http://127.0.0.1:8770"


def get(path):
    return urllib.request.urlopen(BASE + path).read()


def get_json(path):
    return json.loads(get(path))


info = get_json("/api/info")
print("info:", {k: (v if k != "jobs" else v[:3]) for k, v in info.items()})
jid = sys.argv[1] if len(sys.argv) > 1 else info["jobs"][0]["id"]
t0 = time.perf_counter()
data = get(f"/api/body/{jid}")
dt = (time.perf_counter() - t0) * 1000
hl = struct.unpack_from("<I", data, 0)[0]
hdr = json.loads(data[4:4 + hl])
expect = 4 + hl + hdr["vcount"] * 24 + hdr["tcount"] * 12
print("body", jid, hdr, len(data), "bytes, expected", expect, f"{dt:.0f} ms")
assert len(data) == expect
V = hdr["vcount"]
html = get("/").decode("utf-8")
print("index.html bytes", len(html))
for p in ("/app.js", "/theme.css", "/app.css"):
    print(p, len(get(p)))
assert "M1 checks" in html

# ------------------------------------------------------------------ M1
print("\n== M1 ==")
clips = get_json("/api/clips")["clips"]
print("clips:", clips)
assert "walk" in clips and "dance" in clips

for clip in ("walk", "dance"):
    for ip in (0, 1):
        m = get_json(f"/api/anim/{jid}/{clip}/meta?in_place={ip}")
        print(f"anim {clip} in_place={ip}: {m['frames']} frames @ {m['fps']} fps, "
              f"LBS {m['lbs_ms']:.2f} ms, normals {m['normals_ms']:.2f} ms, load {m['load_ms']:.0f} ms")
        assert m["frames"] > 10 and m["vcount"] == V
meta = get_json(f"/api/anim/{jid}/walk/meta?in_place=1")
t0 = time.perf_counter()
n = 0
for f in range(0, meta["frames"], max(1, meta["frames"] // 20)):
    b = get(f"/api/anim/{jid}/walk/{f}?in_place=1")
    assert len(b) == V * 24
    a = np.frombuffer(b, "<f4").reshape(2, V, 3)
    assert np.isfinite(a).all()
    nl = np.linalg.norm(a[1], axis=1)
    assert abs(nl.mean() - 1) < 1e-3
    n += 1
print(f"{n} frames fetched, {(time.perf_counter() - t0) / n * 1000:.1f} ms each (HTTP incl.)")
try:
    get(f"/api/anim/{jid}/walk/{meta['frames']}?in_place=1")
    raise SystemExit("out-of-range frame should 404")
except urllib.error.HTTPError as e:
    assert e.code == 404

pb = get(f"/api/parts/{jid}")
hl = struct.unpack_from("<I", pb, 0)[0]
ph = json.loads(pb[4:4 + hl])
parts = np.frombuffer(pb[4 + hl:], np.uint8)
print("parts:", dict(zip(ph["names"], ph["counts"])))
assert len(parts) == V and parts.max() < len(ph["names"]) and min(ph["counts"]) > 0

m = get_json(f"/api/measure/{jid}")
print("measure (rest) girths cm:", {k: round(v, 1) for k, v in m["girth_cm"].items()})
print("  lengths cm:", {k: round(v, 1) for k, v in m["length_cm"].items()})
print("  points:", len(m["points"]), "loops:", len(m["loops"]), f"{m['ms']:.1f} ms")
for k in ("waist", "bust", "hip"):
    assert 50 < m["girth_cm"][k] < 160, k
mw = get_json(f"/api/measure/{jid}?clip=walk&frame=10&in_place=1")
print("measure (walk f10) waist/bust/hip:", [round(mw["girth_cm"][k], 1) for k in ("waist", "bust", "hip")],
      "thigh_L", round(mw["girth_cm"]["thigh_L"], 1), "bicep_L", round(mw["girth_cm"]["bicep_L"], 1))

for q in ("y=1.0", "y=1.25&clip=walk&frame=5&in_place=1", "y=1.25&clip=walk&frame=5&in_place=1&cell=0.02"):
    t0 = time.perf_counter()
    sb = get(f"/api/sdf/{jid}?{q}")
    wall = (time.perf_counter() - t0) * 1000
    hl = struct.unpack_from("<I", sb, 0)[0]
    sh = json.loads(sb[4:4 + hl])
    s = np.frombuffer(sb[4 + hl:], "<f4")
    assert len(s) == sh["nx"] * sh["nz"]
    print(f"sdf {q}: grid {sh['nx']}x{sh['ny']}x{sh['nz']} cell {sh['cell']}, bake {sh['bake_ms']:.0f} ms, "
          f"cached={sh['cached']}, wall {wall:.0f} ms, range [{sh['vmin']:.3f}, {sh['vmax']:.3f}]")
    assert sh["vmin"] < 0 < sh["vmax"]
sb = get(f"/api/sdf/{jid}?y=1.0")
assert json.loads(sb[4:4 + struct.unpack_from("<I", sb, 0)[0]])["cached"] is True

c = get_json(f"/api/m1check/{jid}")
print("\nm1check:")
for k, v in c.items():
    print(f"  {k}: {v}")
for k in ("lbs_rest_ok", "lbs_ref_ok", "parts_ok", "sdf_sign_ok", "sdf_bake_ok", "girths_ok"):
    assert c[k] is True, k


# ------------------------------------------------------------------ M2
print("\n== M2 ==")


def post_json(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())


html = get("/").decode("utf-8")
assert "M2 checks" in html and "pat-box" in html
for p in ("/pattern2d.js", "/garments.js"):
    print(p, len(get(p)))

pr = get_json("/api/presets")["presets"]
print("presets:", [(p["id"], p["slot"], p["body"]) for p in pr])
assert {p["id"] for p in pr} == {"shirt", "blouse", "mshirt", "trousers", "skirt", "pleated", "socks"}
assert {p["slot"] for p in pr} == {"top", "bottom", "feet"}

for p in pr:
    sc = get_json("/api/schema/" + p["id"])
    names = [d["name"] for d in sc["params"]]
    assert set(names) == set(sc["defaults"]), p["id"]
    assert all(d["min"] < d["max"] and d["step"] > 0 for d in sc["params"])
    r = post_json("/api/pattern", {"preset": p["id"]})
    assert r["validation"]["ok"], (p["id"], r["validation"]["issues"])
    pcs = r["outline"]["pieces"]
    assert all(pc["area"] > 0 and len(pc["polygon"]) >= 4 for pc in pcs)
    assert all(pc["edges"][-1]["end"] == len(pc["polygon"]) for pc in pcs)
    print(f"  {p['id']:9} {len(pcs)} pieces, {len(r['outline']['seams'])} seams, "
          f"seam diff max {r['validation']['max_seam_diff_pct']:.2f}% (eased {r['validation']['max_gather_diff_pct']:.1f}%)")
try:
    get("/api/schema/nope")
    raise SystemExit("unknown preset should 404")
except urllib.error.HTTPError as e:
    assert e.code == 404
try:
    post_json("/api/pattern", {"preset": "shirt", "params": {"bogus": 1}})
    raise SystemExit("unknown param should 400")
except urllib.error.HTTPError as e:
    assert e.code == 400

# slider change -> the outline changes; frame + fit from the body
base = post_json("/api/pattern", {"preset": "shirt"})
wide = post_json("/api/pattern", {"preset": "shirt", "params": {"bust": 120}})
assert wide["outline"]["pieces"][0]["bbox"][2] > base["outline"]["pieces"][0]["bbox"][2] + 4
fit = post_json("/api/pattern", {"preset": "skirt", "job": jid, "fit": True})
print("skirt fit:", fit["fit"]["report"], "| frame", {k: round(v, 1) for k, v in fit["frame"].items()})
assert fit["fit"]["changes"] and fit["validation"]["ok"] and fit["params"]["hip"] != 104
tight = post_json("/api/pattern", {"preset": "shirt", "job": jid, "fit": True, "tight": True})
assert tight["params"]["capHeight"] == 0 and tight["params"]["waist"] > 0 and tight["validation"]["ok"]
try:
    post_json("/api/pattern", {"preset": "skirt", "fit": True})
    raise SystemExit("fit without job should 400")
except urllib.error.HTTPError as e:
    assert e.code == 400

for q in ("", f"?job={jid}"):
    c = get_json("/api/m2check" + q)
    print("m2check", q or "(no job)", {k: c[k] for k in ("all_valid", "max_seam_diff_pct", "max_gather_diff_pct", "fixtures_found",
                                                         "fixtures_ok", "max_fixture_dev_cm", "fitted_valid", "frame_sane")})
    assert c["all_valid"] and c["max_seam_diff_pct"] < 1.0
    if c["fixtures_found"]:
        assert c["fixtures_ok"] == c["fixtures_found"] and c["max_fixture_dev_cm"] < 1e-3
    if q:
        assert c["fitted_valid"] and c["frame_sane"]
        print("  frame", {k: round(v, 2) for k, v in c["frame"].items()}, "fit used", c["fit_used"])


# ------------------------------------------------------------------------------------------------ M3
print("\n== M3 ==")
html = get("/").decode("utf-8")
assert "M3 checks" in html and "mesh-build" in html and "pat-mesh" in html and "g3d-wire" in html
app_js = get("/app.js").decode("utf-8")
assert "showGarmentMesh" in app_js and "seam guides" in app_js
for p in ("/garments.js", "/pattern2d.js"):
    assert b"mesh" in get(p)


def parse_mesh(buf):
    hl = struct.unpack_from("<I", buf, 0)[0]
    hdr = json.loads(buf[4:4 + hl])
    off = 4 + hl
    assert off % 4 == 0
    V, T, S = hdr["vcount"], hdr["tcount"], hdr["scount"]
    pos = np.frombuffer(buf, "<f4", V * 3, off).reshape(V, 3); off += V * 12
    tris = np.frombuffer(buf, "<u4", T * 3, off).reshape(T, 3); off += T * 12
    pid = np.frombuffer(buf, "<u4", V, off); off += V * 4
    uv = np.frombuffer(buf, "<f4", V * 2, off).reshape(V, 2); off += V * 8
    seams = np.frombuffer(buf, "<u4", S * 2, off).reshape(S, 2); off += S * 8
    gid = np.frombuffer(buf, np.uint8, V, off); off += V
    assert off == len(buf), (off, len(buf))
    return hdr, pos, tris, pid, uv, seams, gid


def post_bin(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req).read()


t0 = time.perf_counter()
buf = post_bin("/api/garments", {"job": jid, "garments": [{"preset": "shirt", "fit": True}, {"preset": "skirt", "fit": True}],
                                 "spacing": 1.2, "style": "grid"})
wall = (time.perf_counter() - t0) * 1000
hdr, pos, tris, pid, uv, seams, gid = parse_mesh(buf)
tm = hdr["timing"]
print(f"garments shirt+skirt: {hdr['vcount']} V, {hdr['tcount']} T, {hdr['scount']} seam pairs, wall {wall:.0f} ms "
      f"(pattern {tm['pattern_ms']:.0f}, shape {tm['shape_ms']:.0f}, build {tm['build_ms']:.0f}, arrange {tm['arrange_ms']:.0f})")
print("  body shape:", hdr["shape_info"]["report"])
assert np.isfinite(pos).all() and tris.max() < hdr["vcount"] and seams.max() < hdr["vcount"]
assert set(np.unique(gid)) == {0, 1} and len(hdr["piece_names"]) == pid.max() + 1
# arranged around the body: inside the body's bounding box (+ sleeves) in height, not flat any more
bb = get(f"/api/body/{jid}")
body_pos = np.frombuffer(bb, "<f4", V * 3, 4 + struct.unpack_from("<I", bb, 0)[0]).reshape(V, 3)
assert pos[:, 1].min() > body_pos[:, 1].min() and pos[:, 1].max() < body_pos[:, 1].max()
assert pos[:, 2].std() > 0.05
# outward normals: torso triangles look away from the body axis
cen = pos[tris].mean(1)
nrm = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
axis = cen - np.array([body_pos[:, 0].mean(), 0, body_pos[:, 2].mean()])
axis[:, 1] = 0
frac_out = float(((nrm * axis).sum(1) > 0).mean())
print(f"  triangles facing away from the body axis: {frac_out * 100:.1f}%")
assert frac_out > 0.8
for g in hdr["stats"]["garments"]:
    a, m = g["arrange"], g["mesh"]
    print(f"  {g['id']:6} {m['particles']} particles, min angle {m['min_angle_deg']:.1f}, penetration {a['penetration_frac'] * 100:.2f}% ({a['penetration_count']}), "
          f"seam gap max {a['seam_gap_max_cm']:.1f} / mean {a['seam_gap_mean_cm']:.1f} cm, strain mean {a['strain_mean_pct']:.2f}% max {a['strain_max_pct']:.1f}%")
    assert m["seams_fully_paired"] and m["min_angle_deg"] > 10
    assert a["penetration_frac"] < 0.005

# slider-like change, irregular style, finer spacing, errors
b2 = parse_mesh(post_bin("/api/garments", {"job": jid, "garments": [{"preset": "shirt", "params": {"bust": 120}}], "spacing": 2.0, "style": "irregular"}))
assert b2[0]["vcount"] < hdr["vcount"] and b2[0]["style"] == "irregular"
for bad in ({"job": jid, "garments": []}, {"job": jid, "garments": [{"preset": "nope"}]}, {"job": jid, "garments": [{"preset": "shirt"}], "spacing": 9},
            {"job": jid, "garments": [{"preset": "shirt"}], "style": "x"}):
    try:
        post_bin("/api/garments", bad)
        raise SystemExit(f"{bad} should fail")
    except urllib.error.HTTPError as e:
        assert e.code in (400, 404, 422), e.code

c = get_json("/api/m3check?job=" + jid)
print("m3check:", {k: c[k] for k in ("fixtures_found", "fixtures_ok", "max_rel_dev", "all_seams_paired", "min_angle_deg", "penetration_frac",
                                      "seam_gap_max_cm", "strain_mean_pct", "strain_max_pct")})
print("  timing", {k: round(v, 1) for k, v in c["timing"].items()})
for p in c["presets"]:
    print(f"  {p['id']:9} {p['particles']:5} particles {p['triangles']:5} tris {p['edges']:5} edges {p['bend_total']:5} bends "
          f"(seam {p['bend_seam']}, fold {p['bend_fold']}) {p['seam_pairs']} seam pairs, min angle {p['min_angle_deg']:.1f}, "
          f"{p['build_ms']:.0f} ms, fixture {p['fixture']['status']}")
assert c["fixtures_found"] == 7 and c["fixtures_ok"] == 7 and c["all_seams_paired"] and c["min_angle_deg"] > 10
assert c["penetration_frac"] < 0.005


# ------------------------------------------------------------------------------------------------ M4
print("\n== M4 ==")
html = get("/").decode("utf-8")
assert "M4 checks" in html and "sim-start" in html and "sim-strain" in html
sim_js = get("/sim.js").decode("utf-8")
assert "/ws/sim" in sim_js
m4 = get_json("/api/m4check")
print("m4check (last cargo test):", m4 if not m4.get("found") else [(f["frame"], f"{f['max_dev']:.1e}", f"{f['mean_dev']:.1e}") for f in m4["frames"]])


async def sim_test(frames_wanted=45):
    import websockets
    req = {"cmd": "init", "job": jid, "garments": [{"preset": "shirt", "fit": True}, {"preset": "skirt", "fit": True}],
           "spacing": 1.2, "style": "grid", "layering": True, "start": True, "max_fps": 0}
    async with websockets.connect("ws://127.0.0.1:8770/ws/sim", max_size=64 * 2 ** 20) as ws:
        t0 = time.perf_counter()
        await ws.send(json.dumps(req))
        ready, stats, frames, last_bin, gap_first = None, None, 0, None, None
        deadline = time.perf_counter() + 120
        while time.perf_counter() < deadline:
            m = await asyncio.wait_for(ws.recv(), 60)
            if isinstance(m, str):
                d = json.loads(m)
                if d["type"] == "error":
                    raise SystemExit("sim error: " + d["message"])
                if d["type"] == "ready":
                    ready = d
                    print(f"sim ready: {d['particles']} particles, setup {d['setup_ms']:.0f} ms (wall {(time.perf_counter() - t0) * 1000:.0f}), "
                          f"membrane={d['params']['membrane']}")
                if d["type"] == "stats":
                    stats = d
                    if gap_first is None and d["frame"] == 0:
                        gap_first = d["max_seam_gap_cm"]
                    if d["frame"] >= frames_wanted:
                        break
            else:
                fr, n = struct.unpack_from("<II", m, 0)
                assert len(m) == 8 + n * 16, (len(m), n)
                last_bin = np.frombuffer(m, "<f4", n * 4, 8)
                frames += 1
        assert ready is not None and stats is not None and frames >= 3, (ready, frames)
        n = ready["particles"]
        pos, strain = last_bin[:n * 3].reshape(n, 3), last_bin[n * 3:]
        assert np.isfinite(pos).all() and np.isfinite(strain).all() and strain.min() >= 0
        print(f"sim stream: {frames} binary frames, last at sim frame {fr}, stats frame {stats['frame']} phase {stats['phase']}: "
              f"avg strain {stats['avg_strain'] * 100:.2f}%, seam gap {stats['max_seam_gap_cm']:.1f} cm (start {gap_first:.1f}), "
              f"{stats['ms_avg']:.1f} ms/frame")
        assert stats["max_seam_gap_cm"] < gap_first and stats["speed_max"] < 5
        # pause, a step command, a live parameter change, reset
        await ws.send(json.dumps({"cmd": "pause"}))
        await asyncio.sleep(0.5)
        await ws.send(json.dumps({"cmd": "params", "params": {"bend_scale": 2.0, "self_collision": False}}))
        await ws.send(json.dumps({"cmd": "reset"}))
        got = {}
        t_end = time.perf_counter() + 20
        while time.perf_counter() < t_end and not ({"params", "stats"} <= set(got) and got["stats"]["frame"] == 0):
            m = await asyncio.wait_for(ws.recv(), 20)
            if isinstance(m, str):
                d = json.loads(m)
                got[d["type"]] = d
        assert got["params"]["params"]["bend_scale"] == 2.0 and got["params"]["params"]["self_collision"] is False
        assert got["stats"]["frame"] == 0 and got["stats"]["phase"] == "zipping"
        print("sim control OK (pause, params, reset)")


asyncio.run(sim_test())


async def ws_test():
    import websockets
    async with websockets.connect("ws://127.0.0.1:8770/ws/wave") as ws:
        first = json.loads(await ws.recv())
        print("ws first:", first["vertex_count"], len(first["indices"]))
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < 2:
            m = await ws.recv()
            assert len(m) == first["vertex_count"] * 12
            n += 1
        print("ws fps", n / (time.perf_counter() - t0))

asyncio.run(ws_test())
print("\nSMOKE OK")
