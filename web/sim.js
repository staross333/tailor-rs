// Simulation section of the Tailor tab (M4): Simulate / Pause / Reset, live parameters, strain colours, M4 checks.
// The solver runs in a background thread of the server (CPU XPBD, Rust); /ws/sim streams positions + per-vertex strain.
const $ = (id) => document.getElementById(id);

const S = {
  view: null, request: null, ws: null, ready: false, running: false, wantStart: false,
  lastFrame: 0, stats: null, strainOn: false, strain: null, recvT0: 0, recvN: 0, fps: 0, auto: true,
  game: false,                    // the live game cloth (Retopo tab) drives the stream
  restore: null,                  // project name: put its saved drape (+ recording) on the next simulation built
};

// project.js: the drape / recording changed (autosave)
const simChanged = () => document.dispatchEvent(new CustomEvent('tailor:changed', { detail: { what: 'sim' } }));

// milestone checks (CHECKS.md): kept in window.tailorChecks, read them in the browser console
function chk(id, state, text) {
  const all = (window.tailorChecks ||= {});
  all[id] = { ok: state, text: text || all[id]?.text || '' };
}

function send(o) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(o)); }

function setInfo(t) { $('sim-info').textContent = t; }

function buttons() {
  $('sim-start').disabled = !S.view || !S.request() || (S.running && S.ready) || R.active;
  $('sim-pause').disabled = !S.running || R.active;
  $('sim-reset').disabled = !S.ready || R.active;
  $('rec-start').disabled = !S.ready || R.active || !$('clip').value;
  $('rec-stop').disabled = !R.active;
  $('rec-reset').disabled = !S.ready;
}

// ---------- M5: cloth recording over a clip ----------
const R = { active: false, clip: '', inPlace: false, frames: 0, done: false, dev: null, devOn: false };

function onRec(m) {
  if (m.state === 'start') {
    Object.assign(R, { active: true, clip: m.clip, inPlace: m.in_place, frames: 0, done: false, dev: null });
    $('rec-dev-info').textContent = '';
    document.dispatchEvent(new CustomEvent('tailor:recorded', { detail: null }));   // body back to the A-pose, no playback
    $('rec-info').textContent = `recording ${m.clip}: ${m.lead} lead-in keys + ${m.frames} frames` +
      (m.phase !== 'live' ? ` (warning: drape phase is "${m.phase}", not live yet)` : '');
  } else if (m.state === 'progress') {
    const pct = (100 * m.key / m.keys).toFixed(0);
    const phase = m.clip_frame >= 0 ? `clip frame ${m.clip_frame}` : m.lead_t < 1 ? 'transition from the A-pose' : 'settling at the clip start';
    $('rec-info').textContent = `recording ${R.clip}: key ${m.key}/${m.keys} (${pct}%) · ${m.ms.toFixed(0)} ms/key ` +
      `(body SDF ${m.bake_ms.toFixed(0)} ms) · ${phase}`;
    if (m.clip_frame >= 0) document.dispatchEvent(new CustomEvent('tailor:showframe', { detail: { f: m.clip_frame } }));
    else document.dispatchEvent(new CustomEvent('tailor:leadpose', { detail: { t: m.lead_t } }));
  } else if (m.state === 'reset') {
    Object.assign(R, { active: false, done: false, frames: 0, dev: null, devOn: false });
    $('rec-dev').checked = false; $('rec-dev').disabled = true; $('rec-dev-info').textContent = '';
    if (!S.strainOn) S.view.setStrain(null);
    $('rec-info').textContent = 'reset: cloth back to its drape on the A-pose';
    document.dispatchEvent(new CustomEvent('tailor:recorded', { detail: null }));
    simChanged();
  } else if (m.state === 'restored') {
    // a project's saved recording: playable at once (select its clip in the Animation section)
    Object.assign(R, { active: false, done: true, clip: m.clip, inPlace: m.in_place, frames: m.frames, dev: null, devOn: false });
    $('rec-dev').checked = false; $('rec-dev').disabled = true; $('rec-dev-info').textContent = '';
    $('rec-info').textContent = `recording of ${m.clip}${m.in_place ? ' (in place)' : ''} from the project: ${m.frames} frames. ` +
      'Play / scrub in the Animation section above; Reset to go back to the drape.';
    if ($('clip').value !== m.clip || $('inplace').checked !== m.in_place) {
      $('clip').value = m.clip; $('inplace').checked = m.in_place;
      $('clip').dispatchEvent(new Event('change'));
    }
    document.dispatchEvent(new CustomEvent('tailor:recorded', { detail: { clip: R.clip, inPlace: R.inPlace, frames: m.frames } }));
  } else {
    Object.assign(R, { active: false, done: m.frames > 0, frames: m.frames });
    $('rec-info').textContent = `${m.state === 'done' ? 'recorded' : 'stopped'}: ${R.clip}${R.inPlace ? ' (in place)' : ''}, ` +
      `${m.frames} frames in ${m.seconds.toFixed(0)} s. Play / scrub in the Animation section above; Reset to go back to the drape.`;
    document.dispatchEvent(new CustomEvent('tailor:recorded', { detail: { clip: R.clip, inPlace: R.inPlace, frames: m.frames } }));
    simChanged();
  }
  buttons();
}

// app.js shows clip frame f of the body: show the recorded cloth of that frame
document.addEventListener('tailor:animframe', (e) => {
  const d = e.detail;
  if (!S.game && R.done && !R.active && d.clip === R.clip && d.inPlace === R.inPlace && d.f < R.frames) send({ cmd: 'rec_frame', f: d.f });
});

function livePrefs() {
  return {
    bend_scale: +$('sim-bend').value, friction_scale: +$('sim-fric').value, gravity_scale: +$('sim-grav').value,
    slow_motion: +$('sim-slow').value, self_collision: $('sim-self').checked, gpu: $('sim-gpu').checked,
    substeps: $('sim-auto').checked ? 0 : +$('sim-sub').value,
  };
}

function open(start) {
  const req = S.request();
  if (!req) { setInfo('build the garments first (load a body)'); return; }
  S.wantStart = start;
  const go = () => {
    S.ready = false;
    setInfo('building the simulation...');
    send({ cmd: 'init', job: req.job, garments: req.garments, spacing: req.spacing, style: req.style, layering: req.layering,
      figure: req.figure, params: livePrefs(), start, restore: S.restore });
  };
  if (S.ws && S.ws.readyState <= 1) { if (S.ws.readyState === 1) go(); else S.ws.addEventListener('open', go, { once: true }); return; }
  const ws = new WebSocket(`ws://${location.host}/ws/sim`);
  ws.binaryType = 'arraybuffer';
  S.ws = ws;
  ws.onopen = go;
  ws.onclose = () => {
    if (S.ws !== ws) return;
    S.ws = null; S.ready = false; S.running = false; setInfo('disconnected'); buttons();
    if (S.game) { S.game = false; document.dispatchEvent(new CustomEvent('tailor:game', { detail: { state: 'stopped' } })); }
  };
  ws.onmessage = onMessage;
}

function onMessage(ev) {
  if (typeof ev.data !== 'string') {
    const dv = new DataView(ev.data);
    const frame = dv.getUint32(0, true), n = dv.getUint32(4, true);
    const pos = new Float32Array(ev.data, 8, n * 3);
    if (frame >= 0x40000000 && frame < 0x80000000) {
      // live game cloth (retopo.js): game mesh positions of clip frame f; the body is posed to that frame
      const f = frame - 0x40000000;
      document.dispatchEvent(new CustomEvent('tailor:showframe', { detail: { f } }));
      document.dispatchEvent(new CustomEvent('tailor:gameframe', { detail: { pos, f } }));
      return;
    }
    S.lastFrame = frame;
    // high bit set = recorded clip frame (playback), else a live / recording-in-progress simulation frame
    S.view.setPositions(pos, frame >= 0x80000000 ? frame - 0x80000000 : -1);
    if (R.devOn && R.dev && R.dev.length === n) S.view.setStrain(R.dev);
    else if (S.strainOn) S.view.setStrain(new Float32Array(ev.data, 8 + n * 12, n));
    S.recvN++;
    const now = performance.now();
    if (now - S.recvT0 > 1000) { S.fps = S.recvN / ((now - S.recvT0) / 1000); S.recvN = 0; S.recvT0 = now; showStats(); }
    return;
  }
  const m = JSON.parse(ev.data);
  if (m.type === 'ready') {
    S.ready = true;
    S.running = S.wantStart;
    const r = m.restored;
    if (r && (r.ok || r.reason === 'nothing saved')) S.restore = null;   // else: keep it for the mesh of the project's garments
    if (r && r.ok) {
      S.running = false;
      setInfo(`drape from the project (${r.phase})` + (r.rec_frames ? `, recording of ${r.rec_frames} frames` : '') + ': Simulate to continue');
    }
    if (r) document.dispatchEvent(new CustomEvent('tailor:simrestored', { detail: r }));
    syncSliders(m.params);
    buttons();
  } else if (m.type === 'stats') {
    S.stats = m;
    S.running = m.running;
    showStats();
    buttons();
  } else if (m.type === 'params') {
    syncSliders(m.params);
  } else if (m.type === 'rec') {
    onRec(m);
  } else if (m.type === 'deviation') {
    // shown through the strain colour ramp (blue 0 - green 3% - red 15%): 1 cm of motion = 3%, so green = 1 cm, red >= 5 cm
    R.dev = Float32Array.from(m.dev_cm, (d) => d * 0.03);
    $('rec-dev-info').textContent = `motion vs skinning (max over the recording): ${(m.under_1cm * 100).toFixed(0)}% of the cloth ` +
      `stays within 1 cm (skinnable), ${(m.under_2cm * 100).toFixed(0)}% within 2 cm; median ${m.p50_cm.toFixed(1)} cm, max ${m.max_cm.toFixed(1)} cm`;
    $('rec-dev').disabled = false;
  } else if (m.type === 'saved') {
    document.dispatchEvent(new CustomEvent('tailor:simsaved', { detail: m }));
  } else if (m.type === 'skin') {
    document.dispatchEvent(new CustomEvent('tailor:skin', { detail: m }));
  } else if (m.type === 'export') {
    document.dispatchEvent(new CustomEvent('tailor:export', { detail: m }));
    return;
  } else if (m.type === 'game') {
    if (m.state === 'start') S.game = true; else if (m.state === 'stopped') S.game = false;
    document.dispatchEvent(new CustomEvent('tailor:game', { detail: m }));
  } else if (m.type === 'error') {
    if (m.message.startsWith('skin:')) document.dispatchEvent(new CustomEvent('tailor:skin', { detail: { error: m.message } }));
    if (m.message.startsWith('game_')) document.dispatchEvent(new CustomEvent('tailor:game', { detail: { error: m.message } }));
    if (m.message.startsWith('export:')) { document.dispatchEvent(new CustomEvent('tailor:export', { detail: { error: m.message } })); return; }
    setInfo('error: ' + m.message);
    S.running = false;
    buttons();
  }
}

function syncSliders(p) {
  // only the substep slider follows the server (automatic substeps depend on the mesh spacing)
  if ($('sim-auto').checked && S.stats) return;
  if (p && p.substeps > 0) { $('sim-sub').value = p.substeps; $('sim-subval').textContent = p.substeps; }
}

function showStats() {
  const s = S.stats;
  if (!s) return;
  if ($('sim-auto').checked) { $('sim-sub').value = s.substeps; $('sim-subval').textContent = s.substeps + ' (auto)'; }
  const ms = s.ms_avg;
  setInfo(`frame ${s.frame} · ${s.phase}${S.running ? '' : ' (paused)'} · ${(s.backend || 'cpu').toUpperCase()} ${s.ms_frame.toFixed(1)} ms/frame (avg ${ms.toFixed(1)}) · ` +
    `${s.particles.toLocaleString()} particles · streamed ${S.fps.toFixed(0)} fps`);
  $('sim-stats').textContent = `strain avg ${(s.avg_strain * 100).toFixed(2)}% · p95 ${(s.p95_strain * 100).toFixed(1)}% · max ${(s.max_strain * 100).toFixed(0)}% · ` +
    `seam gap ${s.max_seam_gap_cm.toFixed(2)} cm · penetration ${s.penetration} (${(s.penetration_frac * 100).toFixed(2)}%) · ` +
    `speed max ${s.speed_max.toFixed(2)} m/s (${s.fast} > 1 m/s) · contacts ${s.contacts}`;
  const settled = s.frame >= 300;
  const pre = settled ? '' : ` (after 300 frames; now ${s.frame})`;
  chk('m4strain', settled ? s.avg_strain < 0.04 : null, `drape avg strain ${(s.avg_strain * 100).toFixed(2)}% (< 4%; Unity 2-3%), p95 ${(s.p95_strain * 100).toFixed(1)}%${pre}`);
  chk('m4gap', settled ? s.max_seam_gap_cm < 0.5 : null, `max seam gap ${s.max_seam_gap_cm.toFixed(2)} cm (< 0.5)${pre}`);
  chk('m4pen', settled ? s.penetration_frac < 0.005 : null, `body penetration ${s.penetration} particles = ${(s.penetration_frac * 100).toFixed(2)}% (< 0.5%)${pre}`);
  chk('m4time', s.frame > 5 ? s.ms_avg < 100 : null, `${s.ms_avg.toFixed(1)} ms/frame average at ${s.particles.toLocaleString()} particles, ${s.substeps} substeps (Unity CPU 33 ms at 11.4k)`);
}

function stop() {
  if (S.ws) { S.ws.onclose = null; S.ws.close(); S.ws = null; }
  S.ready = S.running = false;
}

async function checkUnity() {
  try {
    const c = await (await fetch('/api/m4check')).json();
    if (!c.found) { chk('m4unity', null, 'Unity trajectory match: run `cargo test --release -p tailor-sim` to produce the numbers'); return; }
    const f = (k) => c.frames.find((x) => x.frame === k);
    const a = f(1), b = f(10);
    chk('m4unity', a.max_dev < 5e-4 && b.max_dev < 1e-3,
      `Unity trajectory (${c.particles.toLocaleString()} particles, last cargo test): frame 1 max ${a.max_dev.toExponential(1)} m (mean ${a.mean_dev.toExponential(1)}), ` +
      `frame 10 max ${b.max_dev.toExponential(1)} m (mean ${b.mean_dev.toExponential(1)}) = float noise floor`);
  } catch (e) { chk('m4unity', false, 'Unity trajectory check failed: ' + e); }
}

export const Sim = {
  state: S,                       // for the debug bridge (debug.js)
  init({ view, request }) {
    S.view = view; S.request = request;
    $('sim-start').onclick = () => {
      S.restore = null;
      if (S.ready && !S.running) { send({ cmd: 'start' }); S.running = true; buttons(); } else open(true);
    };
    $('sim-pause').onclick = () => { send({ cmd: 'pause' }); S.running = false; buttons(); simChanged(); };
    $('sim-reset').onclick = () => { S.restore = null; send({ cmd: 'reset' }); S.running = false; buttons(); simChanged(); };
    const bind = (id, fmt, key) => {
      $(id).oninput = () => { $(id + 'val').textContent = fmt(+$(id).value); send({ cmd: 'params', params: { [key]: +$(id).value } }); };
    };
    bind('sim-bend', (v) => v.toFixed(2) + 'x', 'bend_scale');
    bind('sim-fric', (v) => v.toFixed(2) + 'x', 'friction_scale');
    bind('sim-grav', (v) => v.toFixed(2) + 'x', 'gravity_scale');
    bind('sim-slow', (v) => v.toFixed(1) + 'x', 'slow_motion');
    $('sim-sub').oninput = () => { $('sim-auto').checked = false; $('sim-subval').textContent = $('sim-sub').value; send({ cmd: 'params', params: { substeps: +$('sim-sub').value } }); };
    $('sim-auto').onchange = () => { send({ cmd: 'params', params: { substeps: $('sim-auto').checked ? 0 : +$('sim-sub').value } }); };
    $('sim-self').onchange = () => send({ cmd: 'params', params: { self_collision: $('sim-self').checked } });
    $('sim-gpu').onchange = () => send({ cmd: 'params', params: { gpu: $('sim-gpu').checked } });
    $('sim-strain').onchange = () => { S.strainOn = $('sim-strain').checked; if (!S.strainOn) S.view.setStrain(null); };
    $('rec-start').onclick = () => {
      send({ cmd: 'pause' }); S.running = false;
      send({ cmd: 'record', clip: $('clip').value, in_place: $('inplace').checked, seconds: +$('rec-sec').value });
    };
    $('rec-stop').onclick = () => send({ cmd: 'rec_stop' });
    // other tabs talk to the simulation worker through events (retopo.js: skin)
    document.addEventListener('tailor:simcmd', (e) => {
      if (!S.ready) {
        const c = String(e.detail.cmd);
        const ev = c.startsWith('game_') ? 'tailor:game' : c === 'export' ? 'tailor:export' : 'tailor:skin';
        if (c !== 'game_stop') document.dispatchEvent(new CustomEvent(ev, { detail: { error: 'no simulation: drape first (Tailor tab, Simulate)' } }));
        return;
      }
      send(e.detail);
    });
    $('rec-reset').onclick =() => { send({ cmd: 'pause' }); S.running = false; send({ cmd: 'rec_reset' }); buttons(); };
    $('rec-dev').onchange = () => {
      R.devOn = $('rec-dev').checked;
      if (R.devOn && R.dev) S.view.setStrain(R.dev); else if (!S.strainOn) S.view.setStrain(null);
    };
    $('clip').addEventListener('change', buttons);
    // another clip: show the drape again (pause publishes the live positions, which are back on the A-pose after a recording)
    const clipChanged = () => { if (R.done && !R.active && S.ready && !S.running) send({ cmd: 'pause' }); };
    $('clip').addEventListener('change', clipChanged);
    $('inplace').addEventListener('change', clipChanged);
    // the Tailor and Retopo tabs work on the fitted drape: stop any playback, body back to the A-pose, cloth back to
    // its drape (pause publishes the live positions, on the A-pose after a recording)
    document.addEventListener('tailor:tab', (e) => {
      if ((e.detail.tab !== 'retopo' && e.detail.tab !== 'tailor') || R.active || S.game) return;
      document.dispatchEvent(new CustomEvent('tailor:restpose'));
      if (S.ready && !S.running) send({ cmd: 'pause' });
    });
    buttons();
    checkUnity();
  },
  /** A new mesh was built (garments / spacing changed): restart the simulation on it, or stop when there is none. */
  onMesh(m) {
    if (!m) { stop(); buttons(); return; }
    if (S.restore) open(false);                 // a project was opened: its drape goes on this mesh if it is its garments'
    else if (S.ws && S.ws.readyState <= 1) open(S.running || S.wantStart && !S.ready);
    else buttons();
  },
  /** Project opened: put its saved drape on the next simulation of its garments (null = none). */
  restoreFrom(name) { S.restore = name || null; },
  /** Save the drape (+ recording) into project `name`; false when there is no simulation (answer: tailor:simsaved). */
  saveState(name) {
    // not while a project's drape waits for its mesh: this simulation would overwrite it
    if (!S.ready || R.active || S.restore) return false;
    send({ cmd: 'save_state', project: name });
    return true;
  },
};
