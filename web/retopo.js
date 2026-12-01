// Retopo tab (M6): game topology made on the flat pattern pieces (quad planes), shown in 3D on the cloth and in 2D as a flat
// layout coloured by patch. The server (POST /api/retopo) sends the quad mesh in pattern space plus the locator (3 simulation
// vertices + barycentrics per game vertex); every time the cloth view gets positions (`tailor:clothpos`, dispatched by
// app.js: live simulation, recorded playback, the arranged start) the game mesh is posed here, lifted OFFSET along its normals.
const $ = (id) => document.getElementById(id);
const OFFSET = 0.004; // m, along the vertex normals (the wire / patch mesh sits above the cloth)

const R = {
  ctx: null, data: null, req: null, busy: false, again: false, timer: 0, seq: 0, cloth: null, active: false, stale: false,
  mesh: null, wire: null, group: null, P: null, N: null, Q: null, meshPos: null, raf: 0, lastPos: null,
  skin: null, w: null, recFrame: -1, patchCol: null,   // export prep: skinned game mesh + per-vertex sim weight
  game: null,                                         // game cloth result {hdr, pos (F*M*3), key}
};

const gameKey = () => `${$('rt-lo').value}/${$('rt-hi').value}/${$('rt-maxd').value}`;

function gameInfo() {
  const g = R.game;
  $('rt-gsim').disabled = !skinOk();
  if (!g) return;
  const h = g.hdr;
  $('rt-gsim-info').textContent = (g.key !== gameKey() ? '(sliders changed: simulate again) ' : '') +
    `${h.dynamic}/${h.particles} simulated vertices, ${h.frames} frames in ${(h.ms / 1000).toFixed(1)} s · ` +
    `strain avg ${(h.avg_strain * 100).toFixed(1)}%, inside body ${(h.penetration_frac * 100).toFixed(1)}%`;
}

function requestGame() {
  if (!skinOk()) return;
  $('rt-gsim').disabled = true;
  $('rt-gsim-info').textContent = 'simulating...';
  R.pendingKey = gameKey();
  document.dispatchEvent(new CustomEvent('tailor:simcmd', { detail: {
    cmd: 'game_sim', lo_cm: +$('rt-lo').value, hi_cm: +$('rt-hi').value, max_dist_cm: +$('rt-maxd').value } }));
}

async function onGame(m) {
  if (m.error) { $('rt-gsim-info').textContent = m.error; $('rt-gsim').disabled = !skinOk(); return; }
  if (m.state === 'progress') { $('rt-gsim-info').textContent = `simulating frame ${m.frame} / ${m.frames}...`; return; }
  try {
    const r = await fetch('/api/skin/' + m.token);
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    const buf = await r.arrayBuffer();
    const hlen = new DataView(buf).getUint32(0, true);
    const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
    R.game = { hdr, pos: new Float32Array(buf, 4 + hlen, hdr.frames * hdr.mcount * 3), key: R.pendingKey };
    $('rt-motion').value = 'game';
    gameInfo();
    if (!$('frame').disabled) $('frame').dispatchEvent(new Event('input'));
  } catch (e) { $('rt-gsim-info').textContent = 'game cloth error: ' + e; }
  $('rt-gsim').disabled = !skinOk();
}

function parseSkin(buf) {
  const hlen = new DataView(buf).getUint32(0, true);
  const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  let off = 4 + hlen;
  const take = (Type, n) => { const a = new Type(buf, off, n); off += n * 4; return a; };
  const M = hdr.mcount, F = hdr.frames, K = hdr.influences;
  return { hdr, M, F, dev: take(Float32Array, M), devMean: take(Float32Array, M), jidx: take(Uint32Array, M * K),
    jw: take(Float32Array, M * K), bind: take(Float32Array, M * 3), skinned: take(Float32Array, F * M * 3) };
}

/** The skin belongs to the shown game mesh (same vertex count and size)? */
function skinOk() {
  return !!(R.skin && R.data && R.skin.M === R.data.hdr.mcount && Math.abs(R.skin.hdr.retopo_spacing - R.data.hdr.spacing_cm) < 1e-3);
}

/** sim weight per game vertex = smoothstep(lo, hi, deviation) */
function updateWeights() {
  $('rt-loval').textContent = (+$('rt-lo').value).toFixed(1) + ' cm';
  $('rt-hival').textContent = (+$('rt-hi').value).toFixed(1) + ' cm';
  if (!R.skin) { R.w = null; $('rt-wstats').textContent = ''; recolor(); return; }
  const lo = +$('rt-lo').value / 100, hi = Math.max(+$('rt-hi').value / 100, lo + 1e-3), d = R.skin.dev, M = R.skin.M;
  R.w = new Float32Array(M);
  let n0 = 0, n1 = 0;
  for (let i = 0; i < M; i++) {
    const t = Math.min(1, Math.max(0, (d[i] - lo) / (hi - lo)));
    const w = t * t * (3 - 2 * t);
    R.w[i] = w;
    if (w <= 0) n0++; else if (w >= 1) n1++;
  }
  const pc = (x) => (100 * x / M).toFixed(0) + '%';
  $('rt-wstats').textContent = `game vertices: ${pc(n0)} skinned only, ${pc(M - n0 - n1)} blended, ${pc(n1)} fully simulated ` +
    `(sim distance median ${R.skin.hdr.p50_cm.toFixed(1)} cm, max ${R.skin.hdr.max_cm.toFixed(1)} cm)`;
  recolor();
  repose();
}

function recolor() {
  if (!R.mesh || !R.patchCol) return;
  const ca = R.mesh.geometry.attributes.color;
  if ($('rt-wcol').checked && R.w && skinOk()) {
    const tris = R.data.tris, c = ca.array;
    for (let k = 0; k < tris.length; k++) {
      const w = R.w[tris[k]];
      c[3 * k] = 0.15 + 0.8 * w; c[3 * k + 1] = 0.35 * (1 - Math.abs(2 * w - 1)) + 0.1; c[3 * k + 2] = 0.95 - 0.8 * w;
    }
  } else ca.array.set(R.patchCol);
  ca.needsUpdate = true;
}

function repose() {
  const p = R.ctx && R.ctx.positions();
  if (p) poseSoon(p, R.recFrame);
}

function hsv(h, s, v) {
  const i = Math.floor(h * 6), f = h * 6 - i, p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
  return [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i % 6];
}

function parse(buf) {
  const hlen = new DataView(buf).getUint32(0, true);
  const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  let off = 4 + hlen;
  const take = (Type, n) => { const a = new Type(buf, off, n); off += n * Type.BYTES_PER_ELEMENT; return a; };
  const M = hdr.mcount, T = hdr.tcount, Q = hdr.qcount, E = hdr.ecount;
  const uv = take(Float32Array, M * 2), tris = take(Uint32Array, T * 3), quads = take(Uint32Array, Q * 4), wire = take(Uint32Array, E * 2);
  const patch = take(Uint32Array, Q), pid = take(Uint32Array, M), locIdx = take(Uint32Array, M * 3), locBary = take(Float32Array, M * 3);
  const gid = new Uint8Array(buf, off, M);
  return { hdr, uv, tris, quads, wire, patch, pid, locIdx, locBary, gid };
}

// the retopo overlays (3D view + flat layout) only apply while the Retopo tab is open: elsewhere the cloth is the sim mesh
function mode() { return R.active ? $('rt-view').value : 'off'; }
function quadTopology() { return $('rt-topo').value === 'quad'; }

function clearObjects() {
  if (R.group) {
    R.ctx.scene.remove(R.group);
    for (const c of R.group.children) { c.geometry.dispose(); c.material.dispose(); }
  }
  R.group = R.mesh = R.wire = null;
}

function buildObjects() {
  const { THREE, scene } = R.ctx, d = R.data;
  clearObjects();
  const M = d.hdr.mcount, T = d.hdr.tcount;
  R.P = new Float32Array(M * 3); R.N = new Float32Array(M * 3); R.Q = new Float32Array(M * 3);
  R.meshPos = new Float32Array(T * 9);
  R.group = new THREE.Group();
  // patch mesh: not indexed (a vertex on a patch border belongs to several colours)
  const col = new Float32Array(T * 9);
  for (let t = 0; t < T; t++) {
    const c = hsv(((d.patch[t >> 1] * 0.618) % 1), 0.35, 0.95);
    for (let k = 0; k < 3; k++) col.set(c, 9 * t + 3 * k);
  }
  R.patchCol = col.slice();
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(R.meshPos, 3).setUsage(THREE.DynamicDrawUsage));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3).setUsage(THREE.DynamicDrawUsage));
  g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(T * 9), 3).setUsage(THREE.DynamicDrawUsage));
  R.mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({
    vertexColors: true, side: THREE.DoubleSide, roughness: 0.8, metalness: 0, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
  }));
  R.mesh.frustumCulled = false;
  R.group.add(R.mesh);
  // wireframe: the quad edges only (no diagonals)
  const wg = new THREE.BufferGeometry();
  wg.setAttribute('position', new THREE.BufferAttribute(R.Q, 3).setUsage(THREE.DynamicDrawUsage));
  wg.setIndex(new THREE.BufferAttribute(d.wire, 1));
  R.wire = new THREE.LineSegments(wg, new THREE.LineBasicMaterial({ color: 0x15171c }));
  R.wire.frustumCulled = false;
  R.wire.renderOrder = 3;
  R.group.add(R.wire);
  scene.add(R.group);
}

/** Retopo vertex positions from the simulation positions `pos` (N x 3). */
function pose(pos, recFrame) {
  const d = R.data, M = d.hdr.mcount, P = R.P, idx = d.locIdx, bw = d.locBary;
  for (let m = 0; m < M; m++) {
    const a = 3 * idx[3 * m], b = 3 * idx[3 * m + 1], c = 3 * idx[3 * m + 2], w0 = bw[3 * m], w1 = bw[3 * m + 1], w2 = bw[3 * m + 2];
    for (let k = 0; k < 3; k++) P[3 * m + k] = w0 * pos[a + k] + w1 * pos[b + k] + w2 * pos[c + k];
  }
  // recorded clip frame: the game cloth simulation, or the plain skinning, instead of the high-res cloth
  const mo = $('rt-motion').value;
  if (skinOk() && recFrame >= 0 && recFrame < R.skin.F) {
    if (mo === 'skin') P.set(R.skin.skinned.subarray(recFrame * M * 3, (recFrame + 1) * M * 3));
    else if (mo === 'game' && R.game && R.game.hdr.mcount === M && recFrame < R.game.hdr.frames) {
      P.set(R.game.pos.subarray(recFrame * M * 3, (recFrame + 1) * M * 3));
    }
  }
  // smooth vertex normals (area weighted) -> lift
  const N = R.N, Q = R.Q, tris = d.tris, T = d.hdr.tcount;
  N.fill(0);
  for (let t = 0; t < T; t++) {
    const a = 3 * tris[3 * t], b = 3 * tris[3 * t + 1], c = 3 * tris[3 * t + 2];
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const i of [a, b, c]) { N[i] += nx; N[i + 1] += ny; N[i + 2] += nz; }
  }
  for (let m = 0; m < M; m++) {
    const l = Math.hypot(N[3 * m], N[3 * m + 1], N[3 * m + 2]) || 1, s = OFFSET / l;
    for (let k = 0; k < 3; k++) Q[3 * m + k] = P[3 * m + k] + N[3 * m + k] * s;
  }
  const mp = R.meshPos;
  for (let k = 0; k < tris.length; k++) { const v = 3 * tris[k]; mp[3 * k] = Q[v]; mp[3 * k + 1] = Q[v + 1]; mp[3 * k + 2] = Q[v + 2]; }
  R.mesh.geometry.attributes.position.needsUpdate = true;
  R.mesh.geometry.computeVertexNormals();
  R.wire.geometry.attributes.position.needsUpdate = true;
}

function flush() {
  R.raf = 0;
  if (!R.data || !R.group || !R.lastPos || !R.group.visible) return;
  if (R.lastPos.length / 3 !== R.data.hdr.sim_vertices) return;
  pose(R.lastPos, R.recFrame);
}

function poseSoon(pos, recFrame = R.recFrame) {
  R.lastPos = pos; R.recFrame = recFrame;
  if (!R.raf) R.raf = requestAnimationFrame(flush);
}

/** Visibility of the cloth / retopo objects for the selected 3D view. */
function applyView() {
  const m = mode(), quad = quadTopology(), c = R.ctx ? R.ctx.cloth() : null;
  const have = quad && R.data && R.group;
  if (R.group) R.group.visible = !!have && m !== 'off';
  if (R.mesh) R.mesh.visible = m === 'patches' || m === 'both';
  if (R.wire) R.wire.visible = m === 'wire' || m === 'both';
  if (c && c.mesh) {
    if (quad) c.mesh.visible = !(have && (m === 'patches' || m === 'both'));
    else c.mesh.visible = true;
    if (c.wire) {
      if (!quad && m !== 'off') c.wire.visible = m === 'wire' || m === 'both';
      else if (m === 'off' || quad) c.wire.visible = $('g3d-wire').checked && !(have && (m === 'patches' || m === 'both'));
    }
  }
  if (have && R.mesh.visible || have && R.wire.visible) {
    const p = R.ctx.positions();
    if (p) poseSoon(p);
  }
}

// ---- skinning: ask the sim worker (it has the recording), then fetch the result
function requestSkin() {
  if (!quadTopology() || !R.data) { $('rt-skin-info').textContent = 'build the quad game mesh first'; return; }
  $('rt-skin-info').textContent = 'skinning...';
  $('rt-skin').disabled = true;
  document.dispatchEvent(new CustomEvent('tailor:simcmd', { detail: { cmd: 'skin', retopo_spacing: R.data.hdr.spacing_cm } }));
}

async function onSkin(m) {
  $('rt-skin').disabled = false;
  if (m.error) { $('rt-skin-info').textContent = m.error; return; }
  try {
    const r = await fetch('/api/skin/' + m.token);
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    R.skin = parseSkin(await r.arrayBuffer());
    R.game = null; $('rt-gsim-info').textContent = 'skinned: simulate the game cloth';
    gameInfo();
    const h = R.skin.hdr;
    $('rt-skin-info').textContent = `${h.clip}${h.in_place ? ' (in place)' : ''}: ${h.mcount} vertices x ${h.frames} frames, ` +
      `${h.influences} bones max · ${h.ms.toFixed(0)} ms`;
    updateWeights();
    syncPlay();
    // show the current recorded frame with the skin
    if (!$('frame').disabled) $('frame').dispatchEvent(new Event('input'));
  } catch (e) { $('rt-skin-info').textContent = 'skin error: ' + e; }
}

// ---- root motion (display only): in-place recordings travel along the clip's root path during playback
const roots = { key: '', offsets: null, busy: false };

async function rootOffsets(clip) {
  const key = R.ctx.job() + '/' + clip;
  if (roots.key === key) return roots.offsets;
  if (roots.busy) return null;
  roots.busy = true;
  try {
    const r = await fetch(`/api/anim/${R.ctx.job()}/${clip}/root`);
    if (r.ok) { roots.offsets = (await r.json()).offsets; roots.key = key; }
  } finally { roots.busy = false; }
  return roots.key === key ? roots.offsets : null;
}

function setRoot(o) {
  R.ctx.setRootOffset(o);
  if (R.group) R.group.position.set(o[0], o[1], o[2]);
}

async function applyRoot(d) {
  const rec = R.ctx.recording();
  const on = R.active && $('rt-root').checked && rec && rec.inPlace && d && d.clip === rec.clip && d.inPlace;
  if (!on) { setRoot([0, 0, 0]); return; }
  const off = await rootOffsets(d.clip);
  if (off && d.f < off.length && $('rt-root').checked && R.active) setRoot(off[d.f]);
}
let lastAnim = null;

// playback = the Animate tab's (body + recorded cloth); mirrored here
function syncClip() {
  const src = $('clip'), dst = $('rt-clip');
  if (dst.options.length !== src.options.length) dst.innerHTML = src.innerHTML;
  if (document.activeElement !== dst && dst.value !== src.value) dst.value = src.value;
  $('rt-inplace').checked = $('inplace').checked;
  $('rt-rec').disabled = $('rec-start').disabled;
}

function syncPlay() {
  syncClip();
  $('rt-play').disabled = $('play').disabled;
  $('rt-play').textContent = $('play').textContent;
  $('rt-frame').disabled = $('frame').disabled;
  $('rt-frame').max = $('frame').max;
  $('rt-frame').value = $('frame').value;
  $('rt-framelbl').textContent = $('frame').disabled ? '-' : `${$('frame').value} / ${$('frame').max}`;
}

function applyFlat() {
  const pv = R.ctx.patternView(), on = R.active && $('rt-flat').checked;
  if (!pv) return;
  if (!R.active) {
    pv.setOption('retopo', false);
    pv.setOption('mesh', $('pat-mesh').checked);
  } else if (quadTopology()) {
    pv.setOption('mesh', $('pat-mesh').checked);
    pv.setOption('retopo', on);
  } else {
    pv.setOption('retopo', false);
    pv.setOption('mesh', on || $('pat-mesh').checked);
    if (on) $('pat-mesh').checked = true;
  }
}

function maps2d() {
  const d = R.data, req = R.req, out = {};
  d.hdr.layout.garments.forEach((lg, gi) => {
    const st = d.hdr.stats.garments[gi], vo = lg.vertex_offset, vc = st.vertices, qo = lg.quad_offset, qc = st.quads;
    const quads = new Uint32Array(qc * 4);
    for (let i = 0; i < qc * 4; i++) quads[i] = d.quads[qo * 4 + i] - vo;
    const byPiece = lg.pieces.map((p) => { const a = new Uint32Array(p.quad_count); for (let i = 0; i < a.length; i++) a[i] = p.quad_offset - qo + i; return a; });
    const g = req.garments[gi];
    out[(g.slot || '') + ':' + g.preset] = { uv: d.uv.subarray(vo * 2, (vo + vc) * 2), quads, patch: d.patch.subarray(qo, qo + qc), byPiece };
  });
  return out;
}

function summary() {
  const d = R.data;
  if (!d) { $('rt-summary').textContent = ''; return; }
  const lines = [];
  for (const g of d.hdr.stats.garments) {
    lines.push(`${g.id}: ${g.quads} quads, ${g.patches} patches, ${g.vertices} verts (${g.seam_pairs} seam pairs)`);
    for (const p of g.pieces) {
      const fl = [p.symmetric ? 'symmetric' : '', p.fallback ? p.fallback + ' fallback' : '', p.invalid ? p.invalid + ' INVALID' : ''].filter(Boolean).join(', ');
      lines.push(`  ${p.id}: ${p.quads}q ${p.patches}p${fl ? ' (' + fl + ')' : ''}`);
    }
    if (g.locator_clamped || g.locator_unbound) lines.push(`  locator: ${g.locator_clamped} outside their piece mesh (clamped), ${g.locator_unbound} unbound`);
  }
  $('rt-summary').textContent = lines.join('\n');
}

async function build() {
  if (R.busy) { R.again = true; return; }
  const info = $('rt-info');
  const base = R.ctx.request();
  if (!base) { info.textContent = 'build the garments first (Tailor tab, load a body)'; return; }
  R.busy = true; R.again = false;
  const seq = ++R.seq;
  info.textContent = 'building...';
  try {
    const body = { ...base, retopo_spacing: +$('rt-sp').value };
    const t0 = performance.now();
    const r = await fetch('/api/retopo', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    const data = parse(await r.arrayBuffer());
    if (seq === R.seq && !R.again) {
      R.data = data; R.req = base; R.stale = false;
      buildObjects();
      R.ctx.patternView()?.setRetopo(maps2d());
      applyView(); applyFlat(); summary(); recolor();
      if (R.skin && !skinOk()) $('rt-skin-info').textContent = 'game mesh changed: skin again';
      info.textContent = `${data.hdr.mcount} vertices, ${data.hdr.qcount} quads at ${data.hdr.spacing_cm.toFixed(1)} cm · server ${data.hdr.stats.build_ms.toFixed(0)} ms, total ${(performance.now() - t0).toFixed(0)} ms`;
    }
  } catch (e) {
    info.textContent = 'retopo error: ' + e;
  } finally {
    R.busy = false;
    if (R.again) schedule(0);
  }
}

function schedule(delay) {
  clearTimeout(R.timer);
  R.timer = setTimeout(build, delay);
}

export const Retopo = {
  init(ctx) {
    R.ctx = ctx;
    $('rt-sp').oninput = () => { $('rt-spval').textContent = (+$('rt-sp').value).toFixed(1) + ' cm'; schedule(300); };
    $('rt-build').onclick = () => schedule(0);
    $('rt-topo').onchange = () => { applyView(); applyFlat(); if (quadTopology() && !R.data) schedule(0); };
    $('rt-view').onchange = applyView;
    $('rt-flat').onchange = applyFlat;
    // the cloth view got positions (live sim / recording / arranged start): pose the game mesh with them
    document.addEventListener('tailor:clothpos', (e) => {
      R.recFrame = e.detail.recFrame ?? -1;
      // root motion moves with the frame actually shown (the body is posed from the same message)
      const rec = R.ctx.recording();
      if (R.recFrame >= 0 && rec) { lastAnim = { clip: rec.clip, inPlace: rec.inPlace, f: R.recFrame }; applyRoot(lastAnim); }
      if (R.group && R.group.visible) poseSoon(e.detail.pos, R.recFrame);
    });
    $('rt-skin').onclick = requestSkin;
    document.addEventListener('tailor:skin', (e) => onSkin(e.detail));
    $('rt-lo').oninput = () => { updateWeights(); gameInfo(); };
    $('rt-hi').oninput = () => { updateWeights(); gameInfo(); };
    $('rt-maxd').oninput = () => { $('rt-maxdval').textContent = $('rt-maxd').value + ' cm'; gameInfo(); };
    $('rt-gsim').onclick = requestGame;
    document.addEventListener('tailor:gamesim', (e) => onGame(e.detail));
    $('rt-motion').onchange = repose;
    $('rt-wcol').onchange = recolor;
    $('rt-play').onclick = () => { $('play').click(); syncPlay(); };
    // clip / in place / record: the Animate tab's controls (one playback state)
    $('rt-clip').onmousedown = syncClip;
    $('rt-clip').onchange = () => { $('clip').value = $('rt-clip').value; $('clip').dispatchEvent(new Event('change')); syncPlay(); };
    $('rt-inplace').onchange = () => { $('inplace').checked = $('rt-inplace').checked; $('inplace').dispatchEvent(new Event('change')); syncPlay(); };
    $('rt-rec').onclick = () => { $('rec-start').click(); syncPlay(); };
    setInterval(() => { if (R.active) syncPlay(); }, 500);   // play / record buttons follow the Animate tab's state
    $('rt-frame').oninput = () => { $('frame').value = $('rt-frame').value; $('frame').dispatchEvent(new Event('input')); syncPlay(); };
    document.addEventListener('tailor:animframe', syncPlay);
    $('rt-root').onchange = () => applyRoot(lastAnim);
    document.addEventListener('tailor:recorded', () => {
      // a new recording / reset: the skin measured the old one
      if (R.skin) { R.skin = null; R.w = null; updateWeights(); $('rt-skin-info').textContent = 'recording changed: skin again'; }
      R.game = null; $('rt-gsim-info').textContent = ''; $('rt-gsim').disabled = true;
      lastAnim = null; setRoot([0, 0, 0]);
      setTimeout(syncPlay, 0);
    });
    document.addEventListener('tailor:tab', (e) => {
      R.active = e.detail.tab === 'retopo';
      if (R.active && quadTopology() && (R.stale || !R.data)) schedule(0);
      applyView(); applyFlat(); syncPlay();
      applyRoot(lastAnim);                    // root motion only while this tab is open
    });
  },
  /** A new arranged garment mesh was built (or null): rebuild the retopo for it. */
  onMesh(m) {
    if (!m) { R.data = null; clearObjects(); R.ctx.patternView()?.setRetopo({}); summary(); return; }
    // the meshes of the cloth view are new objects: keep our visibility rules
    R.cloth = null;
    R.stale = true;                                   // rebuilt when the Retopo tab is (or gets) open
    if (R.active && quadTopology()) schedule(250);
    else applyView();
    setTimeout(applyView, 0);
  },
};
