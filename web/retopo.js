// Retopo tab (M6): game topology made on the flat pattern pieces (quad planes), shown in 3D on the cloth and in 2D as a flat
// layout coloured by patch. The server (POST /api/retopo) sends the quad mesh in pattern space plus the locator (3 simulation
// vertices + barycentrics per game vertex); every time the cloth view gets positions (`tailor:clothpos`, dispatched by
// app.js: live simulation, recorded playback, the arranged start) the game mesh is posed here, lifted OFFSET along its normals
// while drawn over the high-res cloth (wireframe view; the patches and the live game cloth replace the cloth: not lifted).
// Export prep: skin the game mesh (needs a cloth recording, Animate tab), then play the game cloth live: the server steps the
// solver on the game mesh in real time over a looping clip and streams its positions (`tailor:gameframe`).
const $ = (id) => document.getElementById(id);
const OFFSET = 0.004; // m, along the vertex normals (the wire / patch mesh sits above the cloth)

const R = {
  ctx: null, data: null, req: null, busy: false, again: false, timer: 0, seq: 0, active: false, stale: false,
  mesh: null, wire: null, group: null, P: null, N: null, Q: null, meshPos: null, raf: 0, lastPos: null, patchCol: null,
  skin: null, w: null,                                 // export prep: skinned game mesh + per-vertex sim weight
  live: false, starting: false, gamePos: null,         // live game cloth: running on the server / latest game mesh positions
};

const simcmd = (detail) => document.dispatchEvent(new CustomEvent('tailor:simcmd', { detail }));
const fullSkin = () => $('rt-fullskin').checked;
// fully skinned: max distance 0 pins every game vertex to its skinned position (server: weight x max distance)
const weights = () => ({ lo_cm: +$('rt-lo').value, hi_cm: +$('rt-hi').value, max_dist_cm: fullSkin() ? 0 : +$('rt-maxd').value });

// ---- live game cloth
function gameButtons() {
  $('rt-gsim').disabled = !skinOk() || !$('rt-clip').value || R.starting;
  $('rt-gsim').textContent = R.live ? '↻ Restart' : '▶ Play game cloth';
  $('rt-gstop').disabled = !R.live && !R.starting;
}

function startGame() {
  if (!skinOk()) return;
  const clip = $('rt-clip').value, inPlace = $('rt-inplace').checked;
  if (!clip) { $('rt-gsim-info').textContent = 'pick a clip'; return; }
  // the Animate tab's clip is the body shown: the game frames pose it
  if ($('clip').value !== clip || $('inplace').checked !== inPlace) {
    $('clip').value = clip; $('inplace').checked = inPlace;
    $('clip').dispatchEvent(new Event('change'));
  }
  R.starting = true;
  $('rt-gsim-info').textContent = 'starting (skinning the clip, first body field)...';
  gameButtons();
  simcmd({ cmd: 'game_start', clip, in_place: inPlace, ...weights() });
  // the server answers within a second or two: no answer = it does not know the command (older than the page)
  clearTimeout(R.startTimer);
  R.startTimer = setTimeout(() => {
    if (!R.starting) return;
    R.starting = false;
    $('rt-gsim-info').textContent = 'no answer from the server: restart it (run_app.bat) if it is older than the page';
    gameButtons();
  }, 15000);
}

function stopGame() {
  if (!R.live && !R.starting) return;
  simcmd({ cmd: 'game_stop' });
  // do not wait for the server to get the buttons back
  clearTimeout(R.startTimer);
  R.live = R.starting = false;
  R.gamePos = null;
  $('rt-gsim-info').textContent = 'stopped';
  applyView();
  gameButtons();
}

function onGame(m) {
  if (m.error) {
    R.live = R.starting = false;
    $('rt-gsim-info').textContent = m.error;
  } else if (m.state === 'start') {
    R.live = true; R.starting = false;
    R.gameClip = `${m.clip}${m.in_place ? ' (in place)' : ''}`;
    $('rt-gsim-info').textContent = `playing ${R.gameClip}`;
  } else if (m.state === 'stats') {
    if (!R.live) return;
    R.lastStats = m;                                    // full numbers for debugging: Retopo.state.lastStats
    const warm = m.baked < m.frames ? ` · first loop, preparing ${Math.round(100 * m.baked / m.frames)}%` : '';
    $('rt-gsim-info').textContent = `playing ${R.gameClip} · ${m.fps.toFixed(0)} / ${m.clip_fps} fps${warm}`;
  } else if (m.state === 'stopped') {
    const was = R.live;
    R.live = R.starting = false;
    R.gamePos = null;
    if (was) $('rt-gsim-info').textContent = 'stopped';
    document.dispatchEvent(new CustomEvent('tailor:restpose'));
  }
  applyView();
  gameButtons();
}

function onGameFrame(d) {
  if (!R.live) return;
  R.gamePos = d.pos;
  if (!R.raf) R.raf = requestAnimationFrame(flush);
}

// ---- skinning: ask the sim worker (it has the recording), then fetch the result
function parseSkin(buf) {
  const hlen = new DataView(buf).getUint32(0, true);
  const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  let off = 4 + hlen;
  const take = (Type, n) => { const a = new Type(buf, off, n); off += n * 4; return a; };
  const M = hdr.mcount, F = hdr.frames, K = hdr.influences;
  const s = { hdr, M, F, dev: take(Float32Array, M), devMean: take(Float32Array, M), jidx: take(Uint32Array, M * K),
    jw: take(Float32Array, M * K), bind: take(Float32Array, M * 3), skinned: take(Float32Array, F * M * 3) };
  s.hide = new Uint8Array(buf, off, hdr.body_vcount || 0);   // 1 = body vertex hidden under the clothes
  return s;
}

/** Body triangles under the clothes (all 3 vertices in the skin's hide mask) removed while the game mesh is shown and
 *  "hide the body" is ticked; the full index is restored otherwise. */
function applyBodyMask(on) {
  const body = R.ctx.bodyMesh && R.ctx.bodyMesh();
  if (!body) return;
  const g = body.geometry;
  if (!g.userData.fullIndex) g.userData.fullIndex = g.index;
  const full = g.userData.fullIndex;
  const ok = on && R.skin && R.skin.hide.length === g.attributes.position.count;
  const want = ok ? hideMask(full.array) : null, h = want;
  if (g.userData.maskOf === want) return;
  g.userData.maskOf = want;
  if (!want) { g.setIndex(full); return; }
  const src = full.array, keep = [];
  for (let t = 0; t < src.length; t += 3) {
    if (!(h[src[t]] && h[src[t + 1]] && h[src[t + 2]])) keep.push(src[t], src[t + 1], src[t + 2]);
  }
  g.setIndex(new R.ctx.THREE.BufferAttribute(new Uint32Array(keep), 1));
}

/** The skin's cloth cover moved by the "Cut margin" (cm): whole rings of body edges shrunk (< 0, skin kept along the
 *  openings) or grown (> 0, a safer cut), as skin.hide_offset does for the export. Cached per skin and margin. */
function hideMask(index) {
  const s = R.skin, cm = +$('rt-hidem').value;
  if (s.maskCm === cm && s.mask) return s.mask;
  const el = (s.hdr.hide_edge_mm || 10) / 1000, off = cm / 100;
  const rings = Math.abs(off) < 1e-6 ? 0 : Math.ceil(Math.abs(off) / el - 1e-6), grow = off > 0;
  let m = Uint8Array.from(s.hide);
  for (let r = 0; r < rings; r++) {
    const n = m.slice();
    for (let t = 0; t < index.length; t += 3) {
      for (let j = 0; j < 3; j++) {
        const a = index[t + j], b = index[t + (j + 1) % 3];
        if (grow) { if (m[b]) n[a] = 1; if (m[a]) n[b] = 1; } else { if (!m[b]) n[a] = 0; if (!m[a]) n[b] = 0; }
      }
    }
    m = n;
  }
  s.mask = m; s.maskCm = cm;
  return m;
}

/** The skin belongs to the shown game mesh (same vertex count and size)? */
function skinOk() {
  return !!(R.skin && R.data && R.skin.M === R.data.hdr.mcount && Math.abs(R.skin.hdr.retopo_spacing - R.data.hdr.spacing_cm) < 1e-3);
}

function requestSkin() {
  if (!quadTopology() || !R.data) { $('rt-skin-info').textContent = 'build the quad game mesh first'; return; }
  $('rt-skin-info').textContent = 'skinning...';
  $('rt-skin').disabled = true;
  simcmd({ cmd: 'skin', retopo_spacing: R.data.hdr.spacing_cm });
}

async function onSkin(m) {
  $('rt-skin').disabled = false;
  if (m.error) { $('rt-skin-info').textContent = m.error; return; }
  try {
    const r = await fetch('/api/skin/' + m.token);
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    R.skin = parseSkin(await r.arrayBuffer());
    const h = R.skin.hdr;
    $('rt-skin-info').textContent = `skinned on ${h.clip}${h.in_place ? ' (in place)' : ''}`;
    if (!$('rt-clip').value) { $('rt-clip').value = h.clip; $('rt-inplace').checked = h.in_place; }
    $('rt-gsim-info').textContent = 'skinned: play the game cloth';
    updateWeights();
    applyView();                                        // the body under the clothes (hide mask)
  } catch (e) { $('rt-skin-info').textContent = 'skin error: ' + e; }
  gameButtons();
}

/** sim weight per game vertex = smoothstep(lo, hi, deviation) */
function updateWeights() {
  $('rt-loval').textContent = (+$('rt-lo').value).toFixed(1) + ' cm';
  $('rt-hival').textContent = (+$('rt-hi').value).toFixed(1) + ' cm';
  $('rt-maxdval').textContent = $('rt-maxd').value + ' cm';
  const full = fullSkin();
  for (const id of ['rt-lo', 'rt-hi', 'rt-maxd']) { $(id).disabled = full; $(id).parentElement.classList.toggle('off', full); }
  if (R.live) simcmd({ cmd: 'game_params', ...weights() });
  if (!R.skin) { R.w = null; $('rt-wstats').textContent = ''; recolor(); return; }
  const M = R.skin.M;
  if (full) { R.w = new Float32Array(M); $('rt-wstats').textContent = 'all vertices skinned'; recolor(); return; }
  const lo = +$('rt-lo').value / 100, hi = Math.max(+$('rt-hi').value / 100, lo + 1e-3), d = R.skin.dev;
  R.w = new Float32Array(M);
  let n0 = 0, n1 = 0;
  for (let i = 0; i < M; i++) {
    const t = Math.min(1, Math.max(0, (d[i] - lo) / (hi - lo)));
    const w = t * t * (3 - 2 * t);
    R.w[i] = w;
    if (w <= 0) n0++; else if (w >= 1) n1++;
  }
  const pc = (x) => (100 * x / M).toFixed(0) + '%';
  $('rt-wstats').textContent = `${pc(n0)} skinned · ${pc(M - n0 - n1)} blended · ${pc(n1)} simulated`;
  recolor();
}

function recolor() {
  if (!R.mesh || !R.patchCol) return;
  const ca = R.mesh.geometry.attributes.color;
  if (assetView()) R.ctx.dress(R.mesh, { uv: R.data.uv, pid: R.data.pid, vmap: R.data.tris });   // fabrics / bake
  else R.ctx.undress(R.mesh);
  if (assetView()) {
    // Material / Export tabs: the piece colours of the cloth (its material, else the piece colour), per game vertex piece
    const cols = R.ctx.pieceColors(), tris = R.data.tris, pid = R.data.pid, c = ca.array;
    for (let t = 0; t < tris.length / 3; t++) {
      const k = cols[pid[tris[3 * t]]];
      for (let j = 0; j < 3; j++) {
        const o = 9 * t + 3 * j;
        if (k) { c[o] = k.r; c[o + 1] = k.g; c[o + 2] = k.b; } else { c[o] = c[o + 1] = c[o + 2] = 0.5; }
      }
    }
  } else if ($('rt-wcol').checked && R.w && skinOk()) {
    const tris = R.data.tris, c = ca.array;
    for (let k = 0; k < tris.length; k++) {
      const w = R.w[tris[k]];
      c[3 * k] = 0.15 + 0.8 * w; c[3 * k + 1] = 0.35 * (1 - Math.abs(2 * w - 1)) + 0.1; c[3 * k + 2] = 0.95 - 0.8 * w;
    }
  } else ca.array.set(R.patchCol);
  ca.needsUpdate = true;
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

// the retopo overlays (3D view + flat layout) apply while the Retopo tab is open; the Material and Export tabs show the
// game mesh in material colours when it is what gets exported (Export tab: game mesh); elsewhere the cloth is the sim mesh
function quadTopology() { return $('rt-topo').value === 'quad'; }
function assetView() { return (R.tab === 'material' || R.tab === 'export') && $('ex-mesh').value === 'game'; }
function mode() { return R.active ? $('rt-view').value : assetView() ? ($('g3d-wire').checked ? 'both' : 'patches') : 'off'; }
function wantQuad() { return R.active ? quadTopology() : assetView(); }

function clearObjects() {
  if (R.group) {
    R.ctx.scene.remove(R.group);
    for (const c of R.group.children) {
      c.geometry.dispose();
      for (const mt of new Set([].concat(c.material, c.userData.plainMat || [], c.userData.dressed || []))) mt.dispose();
    }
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

/** Game vertex positions P from the simulation positions `pos` (N x 3) through the locator. */
function locate(pos) {
  const d = R.data, M = d.hdr.mcount, P = R.P, idx = d.locIdx, bw = d.locBary;
  for (let m = 0; m < M; m++) {
    const a = 3 * idx[3 * m], b = 3 * idx[3 * m + 1], c = 3 * idx[3 * m + 2], w0 = bw[3 * m], w1 = bw[3 * m + 1], w2 = bw[3 * m + 2];
    for (let k = 0; k < 3; k++) P[3 * m + k] = w0 * pos[a + k] + w1 * pos[b + k] + w2 * pos[c + k];
  }
}

/** P -> smooth vertex normals (area weighted) -> lifted positions of the patch mesh and the wireframe. */
function finish() {
  const d = R.data, M = d.hdr.mcount, P = R.P, N = R.N, Q = R.Q, tris = d.tris, T = d.hdr.tcount;
  N.fill(0);
  for (let t = 0; t < T; t++) {
    const a = 3 * tris[3 * t], b = 3 * tris[3 * t + 1], c = 3 * tris[3 * t + 2];
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const i of [a, b, c]) { N[i] += nx; N[i + 1] += ny; N[i + 2] += nz; }
  }
  // lifted only over the shown high-res cloth (the wireframe on it); the patches / the live game cloth replace that cloth
  // and are shown where they are (3.5 mm from the skin, the solver's contact distance; the skinned asset skin.PUSH)
  const c = R.ctx && R.ctx.cloth(), off = c && c.mesh && c.mesh.visible ? OFFSET : 0;
  for (let m = 0; m < M; m++) {
    const l = Math.hypot(N[3 * m], N[3 * m + 1], N[3 * m + 2]) || 1, s = off / l;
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
  if (!R.data || !R.group || !R.group.visible) return;
  if (R.live) {
    // live game cloth: the server sends the game mesh itself
    if (!R.gamePos || R.gamePos.length !== R.data.hdr.mcount * 3) return;
    R.P.set(R.gamePos);
  } else {
    if (!R.lastPos || R.lastPos.length / 3 !== R.data.hdr.sim_vertices) return;
    locate(R.lastPos);
  }
  finish();
}

function poseSoon(pos) {
  R.lastPos = pos;
  if (!R.raf) R.raf = requestAnimationFrame(flush);
}

/** Visibility of the cloth / retopo objects for the selected 3D view. */
function applyView() {
  const m = mode(), quad = wantQuad(), c = R.ctx ? R.ctx.cloth() : null;
  const have = quad && R.data && R.group;
  const live = R.live && have;
  if (R.group) R.group.visible = !!have && (m !== 'off' || live);
  if (R.mesh) R.mesh.visible = live ? m !== 'wire' : m === 'patches' || m === 'both';
  if (R.wire) R.wire.visible = m === 'wire' || m === 'both';
  if (c && c.mesh) {
    if (live) c.mesh.visible = false;                 // the game cloth replaces the high-res cloth (which stays on its drape)
    else if (quad) c.mesh.visible = !(have && (m === 'patches' || m === 'both'));
    else c.mesh.visible = true;
    if (c.wire) {
      if (live) c.wire.visible = false;
      else if (!quad && m !== 'off') c.wire.visible = m === 'wire' || m === 'both';
      else if (m === 'off' || quad) c.wire.visible = $('g3d-wire').checked && !(have && (m === 'patches' || m === 'both'));
    }
    // the seam guides belong to the simulation, not to the exported mesh
    if (c.seams) c.seams.visible = $('g3d-seams').checked && !(have && assetView());
  }
  if (have && (R.mesh.visible || R.wire.visible)) {
    if (live) { if (!R.raf) R.raf = requestAnimationFrame(flush); }
    else { const p = R.ctx.positions(); if (p) poseSoon(p); }
  }
  // the skinned game mesh is the asset: show the body as it would be exported with it (cut under the clothes)
  const hide = R.active ? $('rt-hidebody').checked : assetView() && $('ex-body').checked && $('ex-hide').checked;
  applyBodyMask(!!(hide && have && R.mesh.visible && skinOk()));
}

/** The 3D view changed what it shows (tab, export mesh): build the game mesh when it is missing or stale, recolour. */
function refresh() {
  if (wantQuad() && (R.stale || !R.data)) schedule(0);
  recolor(); applyView(); applyFlat();
}

// the clips of the Animate tab (its clip is the body shown)
function syncClips() {
  const src = $('clip'), dst = $('rt-clip');
  if (dst.options.length !== src.options.length) {
    const v = dst.value;
    dst.innerHTML = src.innerHTML;
    dst.options[0].textContent = '(pick a clip)';
    dst.value = v;
  }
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

/** Only what needs the user's attention: pieces whose quad layout failed. The full per piece stats stay in
 *  Retopo.state.data.hdr.stats (debug bridge / console). */
function summary() {
  const d = R.data, bad = [];
  if (d) for (const g of d.hdr.stats.garments) for (const p of g.pieces) if (p.invalid) bad.push(`${g.id} / ${p.id}`);
  $('rt-summary').textContent = bad.length ? `⚠ invalid quads on ${bad.join(', ')}: try another game mesh size` : '';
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
      stopGame();                                       // the game cloth ran on the old game mesh
      R.data = data; R.req = base; R.stale = false;
      buildObjects();
      R.ctx.patternView()?.setRetopo(maps2d());
      applyView(); applyFlat(); summary(); recolor();
      if (R.skin && !skinOk()) $('rt-skin-info').textContent = 'game mesh changed: skin again';
      gameButtons();
      info.textContent = `${data.hdr.mcount.toLocaleString()} vertices · ${data.hdr.qcount.toLocaleString()} quads`;
      info.title = `server ${data.hdr.stats.build_ms.toFixed(0)} ms, total ${(performance.now() - t0).toFixed(0)} ms`;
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
  state: R,                       // for the debug bridge (debug.js)
  init(ctx) {
    R.ctx = ctx;
    $('rt-sp').oninput = () => { $('rt-spval').textContent = (+$('rt-sp').value).toFixed(1) + ' cm'; schedule(300); };
    $('rt-build').onclick = () => schedule(0);
    $('rt-topo').onchange = () => { if (!quadTopology()) stopGame(); applyView(); applyFlat(); if (quadTopology() && !R.data) schedule(0); };
    $('rt-view').onchange = applyView;
    $('rt-flat').onchange = applyFlat;
    // the cloth view got positions (live sim / recording / arranged start): pose the game mesh with them
    document.addEventListener('tailor:clothpos', (e) => {
      if (!R.live && R.group && R.group.visible) poseSoon(e.detail.pos);
    });
    $('rt-skin').onclick = requestSkin;
    document.addEventListener('tailor:skin', (e) => onSkin(e.detail));
    for (const id of ['rt-lo', 'rt-hi', 'rt-maxd']) $(id).oninput = updateWeights;
    $('rt-fullskin').onchange = updateWeights;
    updateWeights();                                    // slider state of the "fully skinned" box (browsers keep it on reload)
    $('rt-wcol').onchange = recolor;
    $('rt-hidebody').onchange = applyView;
    const cutMargin = () => { const v = +$('rt-hidem').value; $('rt-hidemval').textContent = (v > 0 ? '+' : '') + v.toFixed(1) + ' cm'; applyView(); };
    $('rt-hidem').oninput = cutMargin;
    cutMargin();                                        // label of the browser-kept value on reload
    $('rt-clip').onmousedown = syncClips;
    $('rt-clip').onchange = () => { gameButtons(); if (R.live) startGame(); };
    $('rt-inplace').onchange = () => { if (R.live) startGame(); };
    $('rt-gsim').onclick = startGame;
    $('rt-gstop').onclick = stopGame;
    document.addEventListener('tailor:game', (e) => onGame(e.detail));
    document.addEventListener('tailor:gameframe', (e) => onGameFrame(e.detail));
    document.addEventListener('tailor:recorded', () => {
      // a new recording / reset: the skin measured the old one (the server stops the game cloth itself)
      if (R.skin) { R.skin = null; R.w = null; updateWeights(); applyBodyMask(false); $('rt-skin-info').textContent = 'recording changed: skin again'; }
      gameButtons();
    });
    document.addEventListener('tailor:tab', (e) => {
      R.tab = e.detail.tab;
      R.active = R.tab === 'retopo';
      if (!R.active) stopGame();                        // the game cloth is a Retopo tab view
      if (R.active) syncClips();
      refresh(); gameButtons();
    });
    // the Material / Export views: the exported mesh, its colours, the body cut under the clothes
    for (const id of ['ex-mesh', 'ex-body', 'ex-hide', 'g3d-wire']) $(id).addEventListener('change', refresh);
    document.addEventListener('tailor:materials', () => { if (assetView()) recolor(); });
  },
  /** A new arranged garment mesh was built (or null): rebuild the retopo for it. */
  onMesh(m) {
    stopGame();
    if (!m) { R.live = R.starting = false; R.data = null; clearObjects(); R.ctx.patternView()?.setRetopo({}); summary(); return; }
    R.stale = true;                                   // rebuilt when the Retopo tab is (or gets) open
    if (wantQuad()) schedule(250);
    else applyView();
    setTimeout(applyView, 0);
  },
};
