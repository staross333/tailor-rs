import { Debug } from '/debug.js';      // first: captures the console of the other modules too
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { Garments } from '/garments.js';
import { Sim } from '/sim.js';
import { Retopo } from '/retopo.js';
import { Materials } from '/materials.js';
import { Export } from '/export.js';
import { Project } from '/project.js';

const $ = (id) => document.getElementById(id);

// ---------- milestone checks (CHECKS.md): kept in window.tailorChecks, read them in the browser console ----------
function check(id, state, text) {
  const all = (window.tailorChecks ||= {});
  all[id] = { ok: state, text: text || all[id]?.text || '' };
}

// ---------- three.js scene ----------
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
view.appendChild(renderer.domElement);
const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.style.position = 'absolute';
labelRenderer.domElement.style.top = '0';
labelRenderer.domElement.style.left = '0';
labelRenderer.domElement.style.pointerEvents = 'none';
view.appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x24272e);
const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 100);
camera.position.set(0.6, 1.4, 3.6);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1.0, 0);
controls.update();

scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x3a3326, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(2, 4, 3);
scene.add(sun);
let grid = null;
// light / dark UI theme (html[data-theme], see theme.css): the 3D backdrop and floor grid follow it
const THEME3D = {
  light: { bg: 0xe6e6e0, g1: 0x9a998f, g2: 0xc9c8bf },
  dark: { bg: 0x24272e, g1: 0x555b66, g2: 0x333841 },
};
function applyTheme(name) {
  const t = THEME3D[name] ? name : 'light';
  document.documentElement.dataset.theme = t;
  localStorage.setItem('tailor-theme', t);
  scene.background = new THREE.Color(THEME3D[t].bg);
  const vis = grid ? grid.visible : true;
  if (grid) { scene.remove(grid); grid.geometry.dispose(); grid.material.dispose(); }
  grid = new THREE.GridHelper(6, 24, THEME3D[t].g1, THEME3D[t].g2);
  grid.visible = vis;
  scene.add(grid);
  const btn = document.getElementById('theme-btn');
  if (btn) btn.textContent = t === 'light' ? '◐ dark' : '◑ light';
}
applyTheme(document.documentElement.dataset.theme);
const themeBtn = document.getElementById('theme-btn');
if (themeBtn) themeBtn.onclick = () =>
  applyTheme(document.documentElement.dataset.theme === 'light' ? 'dark' : 'light');
{
  const clock = document.getElementById('clock');
  const tick = () => {
    if (!clock) return;
    const d = new Date(), p = (n) => String(n).padStart(2, '0');
    clock.textContent = `${p(d.getMonth() + 1)}/${p(d.getDate())}/${String(d.getFullYear()).slice(2)} ${p(d.getHours())}:${p(d.getMinutes())}`;
  };
  tick();
  setInterval(tick, 10000);
}

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h);
  labelRenderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

// ---------- state ----------
const S = {
  job: null, vcount: 0, bodyMesh: null,
  restPos: null, restNrm: null,
  parts: null, partNames: [], partCounts: [],
  meas: null,
};
const A = {                       // animation
  clip: '', inPlace: true, meta: null, frames: [], loaded: 0, token: 0,
  playing: false, frame: 0, playStart: 0, fpsCount: 0, fpsT0: performance.now(), shownFps: 0,
  rec: null,                      // recorded cloth {clip, inPlace, frames}: playback only exists for a recording
};
// frames that can be played: the recorded ones of the selected clip (the body alone, without its cloth, is useless)
const playable = () => (A.meta && A.rec && A.rec.clip === A.clip && A.rec.inPlace === A.inPlace ? Math.min(A.rec.frames, A.meta.frames) : 0);

const SKIN = new THREE.Color(0xd9a98d).toArray();
const PALETTE_HEX = [0x8395a7, 0xee5253, 0xfeca57, 0x10ac84, 0x48dbfb, 0xff9f43, 0x2e86de, 0xfd79a8, 0x8e44ad];
const PALETTE = PALETTE_HEX.map((h) => new THREE.Color(h).toArray());
const cssHex = (h) => '#' + h.toString(16).padStart(6, '0');

function animate() {
  requestAnimationFrame(animate);
  if (A.playing && A.meta) {
    const now = performance.now();
    const F = Math.max(1, playable()), fps = A.meta.fps;
    const f = Math.floor(((now - A.playStart) / 1000) * fps) % F;
    if (f !== A.frame) {
      if (A.frames[f]) { A.frame = f; showFrame(f); }
      else A.playStart = now - ((A.frame + 1) / fps) * 1000 - 1; // wait for the prefetch
    }
  }
  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
}
animate();

// ---------- tabs ----------
// Tailor and Retopo work on the drape: the body stays in the rest A-pose there (sim.js puts the cloth back on its
// drape), the clip frames only pose it in the other tabs
let curTab = document.querySelector('#tabs button.on')?.dataset.tab || 'tailor';
const restTab = () => curTab === 'tailor' || curTab === 'retopo';
for (const b of document.querySelectorAll('#tabs button')) {
  b.onclick = () => {
    for (const x of document.querySelectorAll('#tabs button')) x.classList.toggle('on', x === b);
    for (const t of document.querySelectorAll('.tab')) t.hidden = t.id !== 'tab-' + b.dataset.tab;
    const st = document.getElementById('side-title');
    if (st) st.textContent = b.dataset.tab;
    const was = curTab;
    curTab = b.dataset.tab;
    document.dispatchEvent(new CustomEvent('tailor:tab', { detail: { tab: b.dataset.tab } }));
    // back from a rest-pose tab: show the recorded frame the clip is on again
    if (was !== curTab && (was === 'tailor' || was === 'retopo') && !restTab() && playable() && A.frames[A.frame]) showFrame(A.frame);
  };
}

// ---------- info / jobs / clips ----------
function fillJobs(jobs) {
  const sel = $('jobs'), keep = sel.value;
  sel.innerHTML = '';
  for (const j of jobs) {
    const o = document.createElement('option');
    o.value = j.id;
    o.textContent = j.scan_name ? `${j.id}  (${j.scan_name})` : j.id;
    o.dataset.scan = j.scan_name || '';
    sel.appendChild(o);
  }
  if (jobs.some((j) => j.id === keep)) sel.value = keep;
  $('loadbody').disabled = jobs.length === 0;
  $('bodyinfo').textContent = jobs.length ? '' : 'no bodies found: set the somax-char path below';
}

// where the bodies come from (somax-char checkout): paste a path, Set saves it on the server
function showSomax(sx) {
  $('somax-input').value = sx.path;
  $('somax-path').textContent = sx.ok ? `bodies: ${sx.jobs_dir}` : `no jobs folder at ${sx.jobs_dir}`;
  $('somax-path').title = `somax-char: ${sx.path} (${sx.source})`;
}
async function setSomax() {
  const btn = $('somax-ok');
  btn.disabled = true;
  $('somax-path').textContent = 'checking...';
  try {
    const r = await fetch('/api/somax', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: $('somax-input').value }) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || r.status);
    showSomax(d);
    fillJobs(d.jobs);
    loadClips();
  } catch (e) {
    $('somax-path').textContent = 'error: ' + e.message;
  } finally { btn.disabled = false; }
}
$('somax-ok').onclick = setSomax;
$('somax-input').onkeydown = (e) => { if (e.key === 'Enter') setSomax(); };

async function loadClips() {
  try {
    const c = await (await fetch('/api/clips')).json();
    const keep = $('clip').value;
    $('clip').innerHTML = '<option value="">(rest pose)</option>';
    for (const n of c.clips) {
      const o = document.createElement('option');
      o.value = n; o.textContent = n;
      $('clip').appendChild(o);
    }
    if (c.clips.includes(keep)) $('clip').value = keep;
  } catch (e) { $('animinfo').textContent = 'clips: ' + e; }
}

async function loadInfo() {
  try {
    const r = await fetch('/api/info');
    const info = await r.json();
    check('server', true, `server up (python ${info.python})`);
    check('rs', !!info.tailor_rs, `tailor_rs imported (v${info.tailor_rs})`);
    fillJobs(info.jobs);
    if (info.somax) showSomax(info.somax);
  } catch (e) {
    check('server', false, 'server up: ' + e);
    $('bodyinfo').textContent = 'server not reachable (reload the page once it is up)';
    check('rs', false);
  }
  await loadClips();
}

// ---------- body ----------
async function loadBody() {
  const id = $('jobs').value;
  if (!id) return false;
  $('loadbody').disabled = true;
  $('bodyinfo').textContent = 'loading...';
  const t0 = performance.now();
  try {
    const r = await fetch('/api/body/' + encodeURIComponent(id));
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    const buf = await r.arrayBuffer();
    const dv = new DataView(buf);
    const hlen = dv.getUint32(0, true);
    const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
    let off = 4 + hlen;
    const nv = hdr.vcount * 3, ni = hdr.tcount * 3;
    // slice() copies, so alignment of `off` does not matter
    const pos = new Float32Array(buf.slice(off, off + nv * 4)); off += nv * 4;
    const nrm = new Float32Array(buf.slice(off, off + nv * 4)); off += nv * 4;
    const idx = new Uint32Array(buf.slice(off, off + ni * 4));
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(nv), 3));
    geo.setIndex(new THREE.BufferAttribute(idx, 1));
    geo.computeBoundingSphere();
    if (S.bodyMesh) { scene.remove(S.bodyMesh); S.bodyMesh.geometry.dispose(); }
    S.bodyMesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0xffffff, vertexColors: true, roughness: 0.7, metalness: 0 }));
    S.bodyMesh.frustumCulled = false;
    scene.add(S.bodyMesh);
    S.job = id; S.vcount = hdr.vcount; S.restPos = pos.slice(); S.restNrm = nrm.slice();
    S.parts = null; S.meas = null;
    const ms = performance.now() - t0;
    $('bodyinfo').textContent = `${hdr.vcount.toLocaleString()} V / ${hdr.tcount.toLocaleString()} T, ${ms.toFixed(0)} ms`;
    $('hud').textContent = `body ${id}: ${hdr.vcount} V, ${hdr.tcount} T`;
    const ok = hdr.vcount === 18056;
    check('body', ok, `body loaded: ${hdr.vcount.toLocaleString()} verts` + (ok ? '' : ' (expect 18,056)'));
    applyColors();
    resetAnimation();
    measKey = ''; sdfKey = '';
    fetchParts();
    runM1Checks();
    Garments.setJob(id);
    refreshMeas();
    refreshSdf();
    return true;
  } catch (e) {
    $('bodyinfo').textContent = 'error: ' + e;
    check('body', false, 'body load failed');
    return false;
  } finally {
    $('loadbody').disabled = false;
  }
}
$('loadbody').onclick = loadBody;

async function ensureBody() {
  if (S.bodyMesh && S.job === $('jobs').value) return;
  await loadBody();
}

// ---------- body parts ----------
async function fetchParts() {
  try {
    const r = await fetch('/api/parts/' + encodeURIComponent(S.job));
    if (!r.ok) throw new Error(r.status);
    const buf = await r.arrayBuffer();
    const hlen = new DataView(buf).getUint32(0, true);
    const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
    S.parts = new Uint8Array(buf.slice(4 + hlen));
    S.partNames = hdr.names; S.partCounts = hdr.counts;
    applyColors();
  } catch (e) { console.error('parts', e); }
}

function applyColors() {
  if (!S.bodyMesh) return;
  const col = S.bodyMesh.geometry.attributes.color;
  const a = col.array;
  const show = $('showparts').checked && S.parts && S.parts.length === S.vcount;
  for (let i = 0; i < S.vcount; i++) {
    const c = show ? PALETTE[S.parts[i]] : SKIN;
    a[3 * i] = c[0]; a[3 * i + 1] = c[1]; a[3 * i + 2] = c[2];
  }
  col.needsUpdate = true;
  const lg = $('legend');
  lg.style.display = $('showparts').checked ? 'flex' : 'none';
  lg.innerHTML = S.partNames.map((n, i) =>
    `<span><i style="background:${cssHex(PALETTE_HEX[i])}"></i>${n} <small class="mut">${(S.partCounts[i] ?? 0).toLocaleString()}</small></span>`).join('');
}
$('showparts').onchange = applyColors;

// ---------- animation ----------
function resetAnimation() {
  A.token++; A.playing = false; A.meta = null; A.frames = []; A.loaded = 0; A.frame = 0; A.clip = ''; A.rec = null;
  $('clip').value = '';
  $('play').textContent = 'Play'; $('play').disabled = true;
  $('frame').disabled = true; $('frame').max = 0; $('frame').value = 0; $('framelbl').textContent = '0 / 0';
  $('animinfo').textContent = ''; $('fpsinfo').textContent = '';
  check('anim', null, 'animation playback (Animate tab)');
  restoreRest();
}

function restoreRest() {
  if (!S.bodyMesh || !S.restPos) return;
  const g = S.bodyMesh.geometry;
  g.attributes.position.array.set(S.restPos); g.attributes.position.needsUpdate = true;
  g.attributes.normal.array.set(S.restNrm); g.attributes.normal.needsUpdate = true;
}

function bodyFrame(f) {
  const fr = A.frames[f];
  if (!fr || !S.bodyMesh) return;
  const n = S.vcount * 3, g = S.bodyMesh.geometry;
  g.attributes.position.array.set(fr.subarray(0, n)); g.attributes.position.needsUpdate = true;
  g.attributes.normal.array.set(fr.subarray(n, 2 * n)); g.attributes.normal.needsUpdate = true;
}

// Playback of a recording: asks for the recorded cloth of frame f (sim.js); the body is posed when that cloth frame
// arrives (GarmentView.setPositions), so body and cloth always show the same frame (no lag of the round trip).
function showFrame(f) {
  if (!A.frames[f] || !S.bodyMesh) return false;
  $('frame').value = f;
  $('framelbl').textContent = `${f} / ${Math.max(0, playable() - 1)}`;
  A.fpsCount++;
  document.dispatchEvent(new CustomEvent('tailor:animframe', { detail: { clip: A.clip, inPlace: A.inPlace, f } }));
  return true;
}

// the recorder (sim.js) moves the body to the clip frame it is simulating
document.addEventListener('tailor:showframe', (e) => {
  const f = e.detail.f;
  if (!A.meta || f >= A.meta.frames) return;
  A.playing = false; $('play').textContent = 'Play';
  A.frame = f;
  if (A.frames[f]) {
    const fr = A.frames[f], n = S.vcount * 3, g = S.bodyMesh.geometry;
    g.attributes.position.array.set(fr.subarray(0, n)); g.attributes.position.needsUpdate = true;
    g.attributes.normal.array.set(fr.subarray(n, 2 * n)); g.attributes.normal.needsUpdate = true;
    $('frame').value = f; $('framelbl').textContent = `clip frame ${f}`;
  }
});

// ... and through the transition from the rest A-pose into clip frame 0 before that (t = 0..1; latest request wins)
let leadBusy = false, leadWant = null;
document.addEventListener('tailor:leadpose', async (e) => {
  leadWant = e.detail.t;
  if (leadBusy || !A.clip || !S.bodyMesh) return;
  leadBusy = true;
  try {
    while (leadWant !== null) {
      const t = leadWant; leadWant = null;
      const clip = A.clip;
      const r = await fetch(`/api/anim/${S.job}/${clip}/0?in_place=${A.inPlace ? 1 : 0}&lead=${t >= 1 ? -1 : t}`);
      if (!r.ok || clip !== A.clip) continue;
      const fr = new Float32Array(await r.arrayBuffer()), n = S.vcount * 3, g = S.bodyMesh.geometry;
      g.attributes.position.array.set(fr.subarray(0, n)); g.attributes.position.needsUpdate = true;
      g.attributes.normal.array.set(fr.subarray(n, 2 * n)); g.attributes.normal.needsUpdate = true;
      $('framelbl').textContent = t >= 1 ? 'at clip start' : `A-pose -> clip ${(t * 100).toFixed(0)}%`;
    }
  } finally { leadBusy = false; }
});

// sim.js: a recording finished (frames > 0) / was reset (null)
function playButtons() {
  const F = playable();
  $('play').disabled = !F; $('frame').disabled = !F;
  $('frame').max = Math.max(0, F - 1);
  if (!F) { A.playing = false; $('play').textContent = 'Play'; }
}
document.addEventListener('tailor:recorded', (e) => {
  A.rec = e.detail && e.detail.frames > 0 ? e.detail : null;
  playButtons();
  if (!A.rec) { A.frame = 0; $('frame').value = 0; $('framelbl').textContent = '0 / 0'; restoreRest(); }
});

function updateAnimInfo() {
  if (!A.meta) return;
  const m = A.meta;
  $('animinfo').textContent = `${m.frames} frames @ ${m.fps} fps` + (A.loaded < m.frames ? `, loading ${A.loaded}/${m.frames}` : '');
  $('fpsinfo').textContent = `Rust LBS ${m.lbs_ms.toFixed(2)} ms + normals ${m.normals_ms.toFixed(2)} ms per frame` +
    (A.playing ? ` · showing ${A.shownFps.toFixed(1)} fps` : '');
}

async function selectClip() {
  const clip = $('clip').value;
  const inPlace = $('inplace').checked;
  A.token++;
  const tok = A.token;
  A.playing = false; A.meta = null; A.frames = []; A.loaded = 0; A.frame = 0; A.clip = clip; A.inPlace = inPlace;
  $('play').textContent = 'Play';
  if (!clip) {
    $('play').disabled = true; $('frame').disabled = true; $('animinfo').textContent = ''; $('fpsinfo').textContent = '';
    check('anim', null, 'animation playback (Animate tab)');
    restoreRest();
    return;
  }
  await ensureBody();
  if (tok !== A.token) return;
  $('animinfo').textContent = 'loading clip...';
  try {
    const r = await fetch(`/api/anim/${S.job}/${clip}/meta?in_place=${inPlace ? 1 : 0}`);
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    const meta = await r.json();
    if (tok !== A.token) return;
    A.meta = meta;
    A.frames = new Array(meta.frames).fill(null);
    if (!playable()) restoreRest();   // no cloth recorded for this clip: the body stays in the A-pose the cloth is draped on
    $('frame').value = 0;
    playButtons();
    updateAnimInfo();
    prefetch(tok);
  } catch (e) {
    $('animinfo').textContent = 'error: ' + e;
    check('anim', false, 'animation: ' + e);
  }
}

async function prefetch(tok) {
  const F = A.meta.frames;
  const url = (f) => `/api/anim/${S.job}/${A.clip}/${f}?in_place=${A.inPlace ? 1 : 0}`;
  let next = 0;
  const worker = async () => {
    while (tok === A.token) {
      const f = next++;
      if (f >= F) return;
      const r = await fetch(url(f));
      if (tok !== A.token) return;
      if (!r.ok) throw new Error(`frame ${f}: ${r.status}`);
      A.frames[f] = new Float32Array(await r.arrayBuffer());
      A.loaded++;
      // else the body stays in the pose the cloth is on (always the A-pose in the Tailor / Retopo tabs)
      if (f === A.frame && !A.playing && playable() && !restTab()) showFrame(f);
      if (f % 8 === 0) updateAnimInfo();
    }
  };
  try {
    await Promise.all(Array.from({ length: 6 }, worker));
    if (tok === A.token) updateAnimInfo();
  } catch (e) {
    if (tok === A.token) { $('animinfo').textContent = 'error: ' + e; check('anim', false, 'animation: ' + e); }
  }
}

$('clip').onchange = selectClip;
$('inplace').onchange = () => { if ($('clip').value) selectClip(); };
$('play').onclick = () => {
  if (!playable()) return;
  A.playing = !A.playing;
  $('play').textContent = A.playing ? 'Pause' : 'Play';
  if (A.playing) { A.playStart = performance.now() - (A.frame / A.meta.fps) * 1000; A.fpsCount = 0; A.fpsT0 = performance.now(); }
};
$('frame').oninput = () => {
  if (!playable()) return;
  A.playing = false; $('play').textContent = 'Play';
  A.frame = +$('frame').value;
  showFrame(A.frame);
  refreshMeas(); refreshSdf();
};

setInterval(() => {
  const now = performance.now();
  A.shownFps = A.fpsCount / ((now - A.fpsT0) / 1000);
  A.fpsCount = 0; A.fpsT0 = now;
  if (A.meta) {
    updateAnimInfo();
    if (A.playing && A.loaded >= A.meta.frames) {
      const ok = A.shownFps >= 0.85 * A.meta.fps;
      check('anim', ok, `animation: ${A.clip}${A.inPlace ? ' (in place)' : ''} plays at ${A.shownFps.toFixed(1)} fps (clip ${A.meta.fps}), ` +
        `${A.meta.frames} frames, LBS ${A.meta.lbs_ms.toFixed(2)} ms/frame`);
    }
  }
}, 1000);

// ---------- pose of the current frame (shared by measurements and SDF) ----------
function poseQuery() {
  return A.clip && A.meta ? `clip=${encodeURIComponent(A.clip)}&frame=${A.frame}&in_place=${A.inPlace ? 1 : 0}` : '';
}
function poseLabel() {
  return A.clip && A.meta ? `${A.clip}${A.inPlace ? ' (in place)' : ''} frame ${A.frame}` : 'rest';
}
// follow the current frame while playing / after changes (requests are coalesced: one in flight each)
setInterval(() => { if (S.job) { refreshMeas(); refreshSdf(); } }, 200);

// ---------- measurements ----------
const measGroup = new THREE.Group();
scene.add(measGroup);
let measBusy = false, measKey = '';
const GIRTH_ORDER = ['neck', 'neck_base', 'bust', 'underbust', 'waist', 'high_hip', 'hip',
  'bicep_L', 'elbow_L', 'wrist_L', 'bicep_R', 'elbow_R', 'wrist_R',
  'thigh_L', 'knee_L', 'calf_L', 'thigh_R', 'knee_R', 'calf_R'];
const girthColor = (name) => {
  const i = Math.max(0, GIRTH_ORDER.indexOf(name));
  return new THREE.Color().setHSL((i * 0.137) % 1, 0.85, 0.55);
};

async function refreshMeas() {
  if (!S.job || measBusy) return;
  const q = poseQuery();
  const key = S.job + '|' + q;
  if (key === measKey) return;
  measBusy = true;
  try {
    const r = await fetch(`/api/measure/${encodeURIComponent(S.job)}?${q}`);
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    S.meas = await r.json();
    measKey = key;
    renderMeasTable();
    drawMeas();
  } catch (e) {
    $('measinfo').textContent = 'error: ' + e;
  } finally {
    measBusy = false;
  }
}

function renderMeasTable() {
  const m = S.meas;
  if (!m) { $('meastable').innerHTML = ''; return; }
  $('measinfo').textContent = `pose: ${poseLabel()} · ${m.ms.toFixed(1)} ms`;
  $('poseinfo').textContent = 'pose: ' + poseLabel();
  const names = Object.keys(m.girth_cm).sort((a, b) => {
    const ia = GIRTH_ORDER.indexOf(a), ib = GIRTH_ORDER.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
  });
  let h = '<table><tr><th>girth</th><th>cm</th><th>height cm</th></tr>';
  for (const n of names) {
    h += `<tr><td><i style="background:#${girthColor(n).getHexString()}"></i>${n}</td><td>${m.girth_cm[n].toFixed(1)}</td><td>${m.level_cm[n].toFixed(1)}</td></tr>`;
  }
  h += '</table><table style="margin-top:6px"><tr><th>length</th><th>cm</th></tr>';
  for (const [n, v] of Object.entries(m.length_cm)) h += `<tr><td>${n}</td><td>${v.toFixed(1)}</td></tr>`;
  h += '</table>';
  $('meastable').innerHTML = h;
}

function clearGroup(g) {
  for (const c of [...g.children]) {
    g.remove(c);
    if (c.geometry) c.geometry.dispose();
    // a dressed cloth (materials.js): several materials, and its own one kept aside
    for (const mt of new Set([].concat(c.material || [], c.userData.plainMat || [], c.userData.dressed || []))) mt.dispose();
    const labels = [];
    c.traverse((o) => { if (o.element) labels.push(o); });
    for (const o of labels) o.removeFromParent(); // CSS2DObject removes its DOM element on 'removed'
  }
}

function drawMeas() {
  clearGroup(measGroup);
  const m = S.meas;
  if (!m || !$('showmeas').checked) return;
  for (const [name, loop] of Object.entries(m.loops)) {
    if (loop.length < 3) continue;
    const arr = new Float32Array(loop.length * 3);
    loop.forEach((p, i) => arr.set(p, i * 3));
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(arr, 3));
    const line = new THREE.LineLoop(geo, new THREE.LineBasicMaterial({ color: girthColor(name), depthTest: false }));
    line.renderOrder = 5; line.frustumCulled = false;
    measGroup.add(line);
  }
  const sph = new THREE.SphereGeometry(0.008, 10, 8);
  for (const [name, p] of Object.entries(m.points)) {
    const s = new THREE.Mesh(sph, new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false }));
    s.position.set(p[0], p[1], p[2]);
    s.renderOrder = 6;
    const el = document.createElement('div');
    el.className = 'lbl'; el.textContent = name;
    const lab = new CSS2DObject(el);
    lab.position.set(0, 0.012, 0);
    s.add(lab);
    measGroup.add(s);
  }
}
$('showmeas').onchange = drawMeas;
$('measnow').onclick = () => { measKey = ''; refreshMeas(); };

// ---------- SDF slice ----------
let sdfBusy = false, sdfKey = '';
let sdfMesh = null, sdfCanvas = null, sdfTex = null, sdfDims = '';
const SDF_UP = 4; // CPU upsampling of the slice (crisp iso-line)

function sdfRgb(d, out, o) {
  const a = Math.abs(d);
  const t = Math.min(a / 0.15, 1);
  let r, g, b;
  if (d < 0) { r = 60 - 45 * t; g = 120 - 90 * t; b = 255 - 145 * t; }
  else { r = 255 - 145 * t; g = 90 - 65 * t; b = 70 - 50 * t; }
  const k = a / 0.05;
  if (Math.abs(k - Math.round(k)) * 0.05 < 0.0012) { r *= 0.7; g *= 0.7; b *= 0.7; }
  if (a < 0.0035) { r = g = b = 255; }
  out[o] = r; out[o + 1] = g; out[o + 2] = b; out[o + 3] = 240;
}

function paintSdf(hdr, data) {
  const { nx, nz } = hdr;
  const W = (nx - 1) * SDF_UP, H = (nz - 1) * SDF_UP;
  const dimsKey = `${W}x${H}`;
  if (!sdfCanvas || sdfDims !== dimsKey) {
    sdfCanvas = document.createElement('canvas');
    sdfCanvas.width = W; sdfCanvas.height = H;
    if (sdfTex) sdfTex.dispose();
    sdfTex = new THREE.CanvasTexture(sdfCanvas);
    sdfTex.colorSpace = THREE.SRGBColorSpace;
    sdfTex.minFilter = THREE.LinearFilter;
    sdfDims = dimsKey;
    if (sdfMesh) { scene.remove(sdfMesh); sdfMesh.geometry.dispose(); sdfMesh.material.dispose(); sdfMesh = null; }
  }
  const ctx = sdfCanvas.getContext('2d');
  const img = ctx.createImageData(W, H);
  const px = img.data;
  for (let j = 0; j < H; j++) {
    const fz = j / SDF_UP, iz = Math.min(Math.floor(fz), nz - 2), tz = fz - iz;
    for (let i = 0; i < W; i++) {
      const fx = i / SDF_UP, ix = Math.min(Math.floor(fx), nx - 2), tx = fx - ix;
      const d00 = data[ix * nz + iz], d10 = data[(ix + 1) * nz + iz];
      const d01 = data[ix * nz + iz + 1], d11 = data[(ix + 1) * nz + iz + 1];
      const d = (d00 * (1 - tx) + d10 * tx) * (1 - tz) + (d01 * (1 - tx) + d11 * tx) * tz;
      sdfRgb(d, px, (j * W + i) * 4);
    }
  }
  ctx.putImageData(img, 0, 0);
  sdfTex.needsUpdate = true;

  const [ox, , oz] = hdr.origin;
  const x0 = ox, x1 = ox + (nx - 1) * hdr.cell, z0 = oz, z1 = oz + (nz - 1) * hdr.cell, y = hdr.y;
  const pos = new Float32Array([x0, y, z0, x1, y, z0, x0, y, z1, x1, y, z1]);
  if (!sdfMesh) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]), 2));
    geo.setIndex([0, 2, 1, 1, 2, 3]);
    sdfMesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      map: sdfTex, transparent: true, opacity: 0.88, side: THREE.DoubleSide, depthWrite: false,
    }));
    sdfMesh.renderOrder = 2; sdfMesh.frustumCulled = false;
    scene.add(sdfMesh);
  } else {
    sdfMesh.geometry.attributes.position.array.set(pos);
    sdfMesh.geometry.attributes.position.needsUpdate = true;
    sdfMesh.material.map = sdfTex;
  }
  sdfMesh.visible = true;
}

async function refreshSdf() {
  if (!S.job || sdfBusy) return;
  if (!$('showsdf').checked) return;
  const y = +$('sdfy').value;
  const q = poseQuery();
  const key = `${S.job}|${q}|${y}`;
  if (key === sdfKey) return;
  sdfBusy = true;
  try {
    const r = await fetch(`/api/sdf/${encodeURIComponent(S.job)}?y=${y}${q ? '&' + q : ''}`);
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    const buf = await r.arrayBuffer();
    const hlen = new DataView(buf).getUint32(0, true);
    const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
    const data = new Float32Array(buf.slice(4 + hlen));
    paintSdf(hdr, data);
    sdfKey = key;
    $('sdfinfo').textContent = `${poseLabel()} · grid ${hdr.nx}x${hdr.ny}x${hdr.nz} @ ${(hdr.cell * 100).toFixed(1)} cm · ` +
      (hdr.cached ? `cached (baked in ${hdr.bake_ms.toFixed(0)} ms)` : `bake ${hdr.bake_ms.toFixed(0)} ms`) +
      ` · slice [${hdr.vmin.toFixed(2)}, ${hdr.vmax.toFixed(2)}] m`;
  } catch (e) {
    $('sdfinfo').textContent = 'error: ' + e;
  } finally {
    sdfBusy = false;
  }
}
$('showsdf').onchange = () => {
  if ($('showsdf').checked) { sdfKey = ''; refreshSdf(); } else if (sdfMesh) sdfMesh.visible = false;
};
$('sdfy').oninput = () => {
  $('sdfyval').textContent = (+$('sdfy').value).toFixed(2) + ' m';
  refreshSdf();
};

// ---------- M1 numeric checks ----------
async function runM1Checks() {
  for (const k of ['lbsrest', 'lbsref', 'sdfsign', 'sdfbake', 'girths', 'parts']) check(k, null);
  try {
    const r = await fetch('/api/m1check/' + encodeURIComponent(S.job));
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    const c = await r.json();
    const e = (x) => x.toExponential(1);
    check('lbsrest', c.lbs_rest_ok, `Rust LBS rest pose = package verts: max err ${e(c.lbs_rest_err)} m (< 1e-4)`);
    check('lbsref', c.lbs_ref_ok, c.lbs_ref_ok === null ? 'Rust LBS vs numpy: no clip available'
      : `Rust LBS = numpy reference (${c.lbs_ref_clip} frame ${c.lbs_ref_frame}): max err ${e(c.lbs_ref_err)} m (< 1e-4); ` +
        `vs dense weights ${e(c.lbs_dense_err)} m`);
    check('sdfsign', c.sdf_sign_ok, `SDF sign: torso centre ${c.sdf_inside.toFixed(3)} m (< 0), ` +
      `0.5 m in front ${c.sdf_front.toFixed(3)} m (> 0); on-surface |d| p95 ${(c.sdf_surface_err_p95 * 1000).toFixed(1)} mm`);
    check('sdfbake', c.sdf_bake_ok, `SDF bake at ${(c.sdf_cell * 100).toFixed(0)} cm: ${c.sdf_bake_ms.toFixed(0)} ms, ` +
      `grid ${c.sdf_dims.join('x')} (< 1000 ms)`);
    const g = c.girth_cm;
    check('girths', c.girths_ok, `girths: waist ${g.waist.toFixed(1)} / bust ${g.bust.toFixed(1)} / hip ${g.hip.toFixed(1)} cm`);
    check('parts', c.parts_ok, `body parts: all ${c.vcount.toLocaleString()} vertices labelled, ${Object.keys(c.parts).length} parts`);
  } catch (err) {
    for (const k of ['lbsrest', 'lbsref', 'sdfsign', 'sdfbake', 'girths', 'parts']) check(k, false, 'M1 check failed: ' + err);
  }
}

// ---------- M3: arranged garments ----------
const garmentGroup = new THREE.Group();
scene.add(garmentGroup);
let garmentMesh = null, garmentWire = null, garmentSeams = null, garmentData = null, garmentColors0 = null;

function pieceColorTable(m) {
  // one colour per global piece: its material (Material tab), else the piece's own colour when set (alpha > 0), else a
  // hue per garment varied per piece; white under a baked texture (it holds the colours)
  const cols = [];
  if (Materials.baked()) {
    for (const g of m.hdr.garments) for (const _ of g.pieces) cols.push(new THREE.Color(1, 1, 1));
    return cols;
  }
  m.hdr.garments.forEach((g, gi) => {
    const base = [0.58, 0.08, 0.35, 0.82][gi % 4];
    const s = m.slots && m.slots[gi], key = s ? s.slot + ':' + s.preset : '';
    g.pieces.forEach((_, pi) => {
      const pc = g.piece_colors[pi], mc = Materials.colorOf(key, pi);
      if (mc) cols.push(new THREE.Color().setRGB(mc[0], mc[1], mc[2], THREE.SRGBColorSpace));
      else if (pc && pc[3] > 0) cols.push(new THREE.Color(pc[0], pc[1], pc[2]));
      else cols.push(new THREE.Color().setHSL((base + 0.045 * (pi % 5)) % 1, 0.55, 0.40 + 0.07 * (pi % 4)));
    });
  });
  return cols;
}

function applyGarmentToggles() {
  garmentGroup.visible = $('g3d-show').checked;
  if (garmentMesh) {
    const t = $('g3d-transp').checked;
    for (const mt of [].concat(garmentMesh.material)) {        // an array when dressed in several fabrics
      if (mt.userData.helper) continue;                        // clear straps stay clear
      mt.transparent = t; mt.opacity = t ? 0.55 : 1; mt.depthWrite = !t;
      mt.needsUpdate = true;
    }
  }
  if (garmentWire) garmentWire.visible = $('g3d-wire').checked;
  if (garmentSeams) garmentSeams.visible = $('g3d-seams').checked;
}
for (const id of ['g3d-show', 'g3d-transp', 'g3d-wire', 'g3d-seams']) $(id).onchange = applyGarmentToggles;

function fillPieceColors(m, c) {
  const cols = pieceColorTable(m);
  for (let i = 0; i < m.hdr.vcount; i++) { const k = cols[m.pid[i]]; c[3 * i] = k.r; c[3 * i + 1] = k.g; c[3 * i + 2] = k.b; }
}

/** The cloth in its materials (fabric tiles or the baked atlas, materials.js), then the view toggles on them. */
function dressCloth() {
  Materials.dress(garmentMesh, { uv: garmentData.uv, pid: garmentData.pid, vmap: null });
  applyGarmentToggles();
}

// Material tab changed: new piece colours / fabrics on the cloth (a strain / motion overlay repaints over them on its next frame)
document.addEventListener('tailor:materials', () => {
  if (!garmentMesh || !garmentData) return;
  fillPieceColors(garmentData, garmentColors0);
  const ca = garmentMesh.geometry.attributes.color;
  if (!$('sim-strain').checked && !$('rec-dev').checked) { ca.array.set(garmentColors0); ca.needsUpdate = true; }
  dressCloth();
});

function showGarmentMesh(m) {
  clearGroup(garmentGroup);
  garmentMesh = garmentWire = garmentSeams = null;
  // first: the piece colours ask Materials.baked(), which checks the bake against this mesh (garmentData); with the
  // previous mesh there a bake made before a garment was added counted as current and every piece went white
  garmentData = m;
  if (!m) return;
  const V = m.hdr.vcount;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(m.pos, 3));
  const c = new Float32Array(V * 3);
  fillPieceColors(m, c);
  geo.setAttribute('color', new THREE.BufferAttribute(c, 3));
  geo.setIndex(new THREE.BufferAttribute(m.tris, 1));
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  garmentColors0 = c.slice();
  geo.attributes.position.setUsage(THREE.DynamicDrawUsage);
  geo.attributes.color.setUsage(THREE.DynamicDrawUsage);
  garmentMesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.85, metalness: 0 }));
  garmentMesh.frustumCulled = false;
  garmentGroup.add(garmentMesh);
  garmentWire = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0x0c0e12, wireframe: true, transparent: true, opacity: 0.4 }));
  garmentWire.frustumCulled = false;
  garmentGroup.add(garmentWire);
  // seam guides: a thin yellow line between the two particles of every seam pair (Unity's sewing guides)
  const S = m.hdr.scount, sp = new Float32Array(S * 6);
  for (let i = 0; i < S; i++) {
    const a = m.seams[2 * i], b = m.seams[2 * i + 1];
    sp.set(m.pos.subarray(3 * a, 3 * a + 3), 6 * i);
    sp.set(m.pos.subarray(3 * b, 3 * b + 3), 6 * i + 3);
  }
  const sg = new THREE.BufferGeometry();
  sg.setAttribute('position', new THREE.BufferAttribute(sp, 3));
  garmentSeams = new THREE.LineSegments(sg, new THREE.LineBasicMaterial({ color: 0xffe14d, transparent: true, opacity: 0.9, depthTest: false }));
  garmentSeams.renderOrder = 4; garmentSeams.frustumCulled = false;
  garmentGroup.add(garmentSeams);
  dressCloth();
}
/** What the simulation drives: particle positions (same order as the mesh) and a strain colour overlay. */
const GarmentView = {
  has() { return !!garmentMesh; },
  setPositions(arr, recFrame = -1) {
    if (recFrame >= 0 && playable()) bodyFrame(recFrame);   // recorded frame: the body of that same frame
    if (!garmentMesh || arr.length !== garmentMesh.geometry.attributes.position.array.length) return;
    const geo = garmentMesh.geometry, pa = geo.attributes.position;
    pa.array.set(arr);
    pa.needsUpdate = true;
    geo.computeVertexNormals();
    if (garmentSeams && garmentData) {
      const sp = garmentSeams.geometry.attributes.position, S = garmentData.hdr.scount;
      for (let i = 0; i < S; i++) {
        const a = garmentData.seams[2 * i], b = garmentData.seams[2 * i + 1];
        for (let k = 0; k < 3; k++) { sp.array[6 * i + k] = arr[3 * a + k]; sp.array[6 * i + 3 + k] = arr[3 * b + k]; }
      }
      sp.needsUpdate = true;
    }
    // the retopo view (retopo.js) poses its game mesh from whatever positions the cloth shows (live sim, recording)
    document.dispatchEvent(new CustomEvent('tailor:clothpos', { detail: { pos: arr, recFrame } }));
  },
  /** strain: Float32Array per particle (fraction) or null = piece colours again. blue 0% -> green 3% -> red >= 15%. */
  setStrain(strain) {
    if (!garmentMesh) return;
    const ca = garmentMesh.geometry.attributes.color, c = ca.array;
    if (!strain) c.set(garmentColors0);
    else {
      for (let i = 0; i < strain.length; i++) {
        const s = Math.max(0, strain[i]);
        let r, g, b;
        if (s < 0.03) { const t = s / 0.03; r = 0.1; g = 0.25 + 0.65 * t; b = 1 - 0.8 * t; }
        else { const t = Math.min(1, (s - 0.03) / 0.12); r = 0.1 + 0.9 * t; g = 0.9 - 0.8 * t; b = 0.2 - 0.1 * t; }
        c[3 * i] = r; c[3 * i + 1] = g; c[3 * i + 2] = b;
      }
    }
    ca.needsUpdate = true;
  },
};
Garments.onMesh = (m) => { showGarmentMesh(m); Sim.onMesh(m); Retopo.onMesh(m); };
Sim.init({ view: GarmentView, request: () => Garments.request() });
// retopo.js: the live game cloth stopped, the high-res cloth is back on its drape: body back to the A-pose it is draped on
document.addEventListener('tailor:restpose', () => { A.playing = false; $('play').textContent = 'Play'; restoreRest(); });
Retopo.init({
  THREE, scene, request: () => Garments.request(), patternView: () => Garments.patternView(),
  cloth: () => ({ mesh: garmentMesh, wire: garmentWire, seams: garmentSeams, group: garmentGroup }),
  // normals follow the shown cloth: the retopo wireframe sits 4 mm outside it (the patches replace it, not lifted)
  positions: () => (garmentMesh ? garmentMesh.geometry.attributes.position.array : null),
  bodyMesh: () => S.bodyMesh,                       // the skin's hide mask removes its triangles under the clothes
  pieceColors: () => (garmentData ? pieceColorTable(garmentData) : []),   // Material / Export views colour the game mesh
  dress: (mesh, src) => Materials.dress(mesh, src),                        // ... and put the fabrics / the bake on it
  undress: (mesh) => Materials.undress(mesh),
});
// debug bridge (python/toile/debug.py): what the server-side dev tools can reach as `T` in /api/debug/eval
Debug.init({
  THREE, scene, camera, renderer, controls, $, S, A, Sim, Retopo, Garments, GarmentView,
  sim: Sim.state, retopo: Retopo.state,
  get garmentMesh() { return garmentMesh; }, get garmentData() { return garmentData; },
});

const infoReady = loadInfo();
const garmentsReady = Garments.init();
Materials.init({ patternView: () => Garments.patternView(), garmentData: () => garmentData });
Export.init({
  request: () => Garments.request(),
  materials: () => Materials.forExport(garmentData),
  decals: () => Materials.decalCount(),
  skinned: () => !!Retopo.state.skin,
  retopo: () => Retopo.params(),                    // the game mesh settings (default + per piece)
  project: () => Project.current(),
});
Project.init({
  ready: Promise.all([infoReady, garmentsReady]),
  job: () => S.job, loadBody, Garments, Materials, Sim, Export, Retopo,
});
