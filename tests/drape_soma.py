"""Headless drape of the fitted shirt + skirt on a SOMA job (no server, no browser).

    PYTHONPATH=python .venv\\Scripts\\python.exe tests\\drape_soma.py [job] [frames=600] [spacing_cm=1.2] [key=value ...]

Extra key=value arguments are SimParams overrides (e.g. self_collision=false bend_scale=2). Prints the statistics curve
every 30 frames and a summary (frames to settle, final strain / seam gap / penetration, ms per frame).
"""
import json
import sys
import time

sys.path.insert(0, __file__.rsplit("tests", 1)[0] + "python")
from tailor_app import server  # noqa: E402  (also loads the job cache)

args = [a for a in sys.argv[1:] if "=" not in a]
job = args[0] if args else "48a4f2b9"
frames = int(args[1]) if len(args) > 1 else 600
spacing = float(args[2]) if len(args) > 2 else 1.2
over = {}
for a in sys.argv[1:]:
    if "=" in a:
        k, v = a.split("=", 1)
        over[k] = json.loads(v.lower() if v.lower() in ("true", "false") else v)

req = server.GarmentsReq(job=job, garments=[server.GarmentSpec(preset="shirt", fit=True), server.GarmentSpec(preset="skirt", fit=True)],
                         spacing=spacing)
t0 = time.perf_counter()
sim, meta = server.make_simulation(req, over)
print(f"job {job}: {sim.n_particles} particles, setup {(time.perf_counter() - t0) * 1000:.0f} ms, floor_y {meta['floor_y']:.3f}, params {sim.params_json()}")
print("frame phase     avg%   p95%   max%  gap_cm  pen   pen%   v_max  fast  ms/frame")
hist = []
settled = None
for f in range(30, frames + 1, 30):
    sim.step(30)
    s = sim.stats()
    hist.append(s)
    print(f"{s['frame']:5} {s['phase']:8} {s['avg_strain'] * 100:5.2f} {s['p95_strain'] * 100:6.1f} {s['max_strain'] * 100:6.1f} {s['max_seam_gap_cm']:7.2f} "
          f"{s['penetration']:4} {s['penetration_frac'] * 100:5.2f} {s['speed_max']:7.3f} {s['fast']:5} {s['ms_frame']:7.1f}")
    if settled is None and s["phase"] == "live" and len(hist) > 1 and abs(hist[-1]["avg_strain"] - hist[-2]["avg_strain"]) < 5e-4 and s["speed_mean"] < 0.01:
        settled = s["frame"]
s = hist[-1]
print(f"\nsummary: settled (live, d avg strain < 0.05%/30 frames, mean speed < 1 cm/s) at frame {settled}; final avg strain {s['avg_strain'] * 100:.2f}%, "
      f"p95 {s['p95_strain'] * 100:.1f}%, max {s['max_strain'] * 100:.0f}%, seam gap {s['max_seam_gap_cm']:.2f} cm, "
      f"penetration {s['penetration']} ({s['penetration_frac'] * 100:.2f}%), {s['ms_avg']:.1f} ms/frame avg, {s['substeps']} substeps")
