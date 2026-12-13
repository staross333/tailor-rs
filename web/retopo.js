// Retopo tab (M6): game topology made on the flat pattern pieces (quad planes), shown in 3D on the cloth and in 2D as a flat
// layout coloured by patch. The server (POST /api/retopo) sends the quad mesh in pattern space plus the locator (3 simulation
// vertices + barycentrics per game vertex); every time the cloth view gets positions (`tailor:clothpos`, dispatched by
// app.js: live simulation, recorded playback, the arranged start) the game mesh is posed here, lifted OFFSET along its normals
// while drawn over the high-res cloth (wireframe view; the patches and the live game cloth replace the cloth: not lifted).
// Export prep: skin the game mesh (needs a cloth recording, Animate tab), then play the game cloth live: the server steps the
// solver on the game mesh in real time over a looping clip and streams its positions (`tailor:gameframe`).
// Per piece settings: the ⚙ on each piece of the pattern view opens a menu (topology, mesh size, horizontal / vertical
// resolution); the panel's topology is the default of the pieces left on "default", its scale multiplies every size.
const $ = (id) => document.getElementById(id);
const OFFSET = 0.004; // m, along the vertex normals (the wire / patch mesh sits above the cloth)
const BASE_CM = 2.5;  // piece mesh size when not set in its menu (x the panel's scale)

const R = {
  pieces: {},                                          // {garment key: {source piece id: {topo, size, rx, ry}}} (set fields only)
  menu: null,                                          // the open piece menu {el, gkey, id}
  dataKey: '', dataParams: null,                       // the settings R.data was built with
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

/** The skin belongs to the shown game mesh (same settings, same vertex count)? */
function skinOk() {
  return !!(R.skin && R.data && R.skin.M === R.data.hdr.mcount && R.skin.hdr.retopo_key === R.data.hdr.retopo_key);
}

function requestSkin() {
  if (!quadTopology() || !R.data) { $('rt-skin-info').textContent = 'build the quad game mesh first'; return; }
  $('rt-skin-info').textContent = 'skinning...';
  $('rt-skin').disabled = true;
  simcmd({ cmd: 'skin', ...R.dataParams });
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
// game mesh shown (quad planes or the body topology) vs the simulation triangles
function quadTopology() { return $('rt-topo').value !== 'tri'; }
/** Default game mesh topology of the pieces: quad planes, or the body's own quads under the drape. */
function gameTopo() { return $('rt-topo').value === 'body' ? 'body' : 'quad'; }
/** Some piece gets the body topology (made on the drape: rebuilt when the drape changes). */
function anyBody() {
  if (gameTopo() === 'body') return true;
  return Object.values(R.pieces).some((g) => Object.values(g).some((s) => s.topo === 'body'));
}
const gkeyOf = (g) => (g.slot || '') + ':' + g.preset;

/** The game mesh settings for the server (/api/retopo, skin, export): the default, the scale, and per garment (request
 *  order) the settings of every piece id (a mirror takes its source's). */
function params(base) {
  const req = base || R.ctx.request(), pv = R.ctx.patternView();
  const per = (req ? req.garments : []).map((g) => {
    const k = gkeyOf(g), set = R.pieces[k];
    if (!set || !Object.keys(set).length) return {};
    const out = {}, pg = pv && pv.garments.find((x) => x.key === k);
    if (pg) for (const p of pg.outline.pieces) { const s = set[p.mirror_of || p.id]; if (s) out[p.id] = s; }
    else Object.assign(out, set);
    return out;
  });
  return { retopo_spacing: BASE_CM, retopo_scale: +$('rt-scale').value, retopo_topo: gameTopo(), retopo_pieces: per };
}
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
  // the per piece settings: gears on the pieces while the Retopo tab shows a quad game mesh
  pv.onGear = openMenu;
  pv.gearMarks = marks();
  const gears = R.active && quadTopology();
  if (pv.opts.gears !== gears) pv.setOption('gears', gears);
  if (R.menu) R.menu.el.hidden = !gears;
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
  const t = d && d.hdr.piece_topo, mixed = t && t.includes('body') && t.includes('quad');
  $('rt-summary').textContent = (bad.length ? `⚠ invalid quads on ${bad.join(', ')}: try another mesh size (⚙ on the piece). ` : '')
    + (mixed ? 'Body and quad pieces meet on unwelded seams.' : '');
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
    const prm = params(base), key = JSON.stringify(prm);
    const body = { ...base, ...prm };
    const t0 = performance.now();
    const r = await fetch('/api/retopo', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    const data = parse(await r.arrayBuffer());
    if (seq === R.seq && !R.again) {
      stopGame();                                       // the game cloth ran on the old game mesh
      R.data = data; R.req = base; R.stale = false; R.dataKey = key; R.dataParams = prm;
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
    menuInfo();                                         // the piece's quads in the new game mesh
  }
}

function schedule(delay) {
  clearTimeout(R.timer);
  R.timer = setTimeout(build, delay);
}

/** The game mesh settings changed: rebuild (now if the Retopo tab is open, else when it opens). */
function changed(delay) {
  if (!quadTopology() || JSON.stringify(params()) === R.dataKey) return;
  R.stale = true;
  if (wantQuad()) schedule(delay);
}

// ---- per piece settings menu (floating in the pattern view, stays until closed)
function marks() {
  const out = {};
  for (const [k, set] of Object.entries(R.pieces)) for (const id of Object.keys(set)) (out[k] ||= {})[id] = true;
  return out;
}

const menuPiece = () => {
  const pv = R.ctx.patternView(), m = R.menu;
  const g = pv && m && pv.garments.find((x) => x.key === m.gkey);
  return g ? { g, p: g.outline.pieces.find((x) => x.id === m.id) } : null;
};

function openMenu(gkey, id, ev) {
  const pv = R.ctx.patternView();
  if (!pv) return;
  if (!R.menu) {
    const el = document.createElement('div');
    el.className = 'rt-pmenu';
    el.innerHTML = `
      <div class="hd"><b class="nm"></b><button class="small x" title="close">✕</button></div>
      <div class="row"><select class="topo"></select></div>
      <div class="sl sz" title="target edge length of the quads (before the panel's scale)"><div class="sl-h"><span>Mesh size</span><span class="mono szv"></span></div>
        <input type="range" class="size" min="1" max="6" step="0.1"></div>
      <div class="sl rxs" title="more (> 1) or fewer (< 1) quads across the piece (pattern x)"><div class="sl-h"><span>Horizontal res.</span><span class="mono rxv"></span></div>
        <input type="range" class="rx" min="0.25" max="4" step="0.05"></div>
      <div class="sl rys" title="more (> 1) or fewer (< 1) quads along the piece (pattern y)"><div class="sl-h"><span>Vertical res.</span><span class="mono ryv"></span></div>
        <input type="range" class="ry" min="0.25" max="4" step="0.05"></div>
      <div class="mut small hint">Sewn edges share their vertex counts (the finer side wins), so neighbours follow along their seams. Double-click a slider: default.</div>
      <div class="ft"><button class="small reset" title="back to the panel's defaults">Reset</button><span class="mut small inf"></span></div>`;
    pv.box.appendChild(el);
    const q = (s) => el.querySelector(s);
    R.menu = { el, q };
    q('.x').onclick = closeMenu;
    q('.reset').onclick = () => setPiece(null);
    q('.topo').onchange = () => setPiece({ topo: q('.topo').value || undefined });
    q('.size').oninput = () => setPiece({ size: +q('.size').value });
    q('.rx').oninput = () => setPiece({ rx: +q('.rx').value });
    q('.ry').oninput = () => setPiece({ ry: +q('.ry').value });
    for (const c of ['.size', '.rx', '.ry']) q(c).ondblclick = () => setPiece({ [c.slice(1)]: undefined });   // back to default
    // drag by the header; keep inside the pattern view
    q('.hd').onpointerdown = (e) => {
      if (e.target.closest('button')) return;
      const x0 = e.clientX - el.offsetLeft, y0 = e.clientY - el.offsetTop;
      const mv = (m) => place(m.clientX - x0, m.clientY - y0);
      const up = () => { window.removeEventListener('pointermove', mv); window.removeEventListener('pointerup', up); };
      window.addEventListener('pointermove', mv); window.addEventListener('pointerup', up);
    };
    // the pattern view does not pan / zoom under the menu
    for (const t of ['pointerdown', 'wheel', 'dblclick']) el.addEventListener(t, (e) => e.stopPropagation());
  }
  R.menu.gkey = gkey; R.menu.id = id;
  R.menu.el.hidden = false;
  menuFill();
  const r = pv.box.getBoundingClientRect();
  place(ev.clientX - r.left + 14, ev.clientY - r.top - 10);   // next to the gear clicked
}

function place(x, y) {
  const el = R.menu.el, box = el.parentElement;
  el.style.left = Math.max(0, Math.min(x, box.clientWidth - el.offsetWidth)) + 'px';
  el.style.top = Math.max(0, Math.min(y, box.clientHeight - el.offsetHeight)) + 'px';
}

function closeMenu() {
  if (!R.menu) return;
  R.menu.el.hidden = true;
  R.menu.gkey = R.menu.id = null;
}

/** Menu controls from the piece's settings. */
function menuFill() {
  const m = R.menu;
  if (!m || !m.gkey) return;
  const mp = menuPiece();
  if (!mp || !mp.p) { closeMenu(); return; }
  const s = (R.pieces[m.gkey] || {})[m.id] || {}, q = m.q;
  q('.nm').textContent = mp.p.name;
  const dn = $('rt-topo').value === 'body' ? 'body topology' : 'quad planes';
  q('.topo').innerHTML = `<option value="">default (${dn})</option><option value="quad">Quad planes</option><option value="body">Body topology (SOMA quads)</option>`;
  q('.topo').value = s.topo || '';
  q('.size').value = s.size || BASE_CM;
  q('.rx').value = s.rx || 1;
  q('.ry').value = s.ry || 1;
  menuInfo();
}

/** Menu labels: the sizes after the scale, the piece's quads in the current game mesh. */
function menuInfo() {
  const m = R.menu;
  if (!m || !m.gkey) return;
  const s = (R.pieces[m.gkey] || {})[m.id] || {}, q = m.q, scale = +$('rt-scale').value;
  const body = (s.topo || gameTopo()) === 'body';
  for (const c of ['.sz', '.rxs', '.rys']) { q(c).classList.toggle('off', body); q(c).querySelector('input').disabled = body; }
  const size = (s.size || BASE_CM) * scale, rx = s.rx || 1, ry = s.ry || 1;
  q('.szv').textContent = `${(s.size || BASE_CM).toFixed(1)} cm${s.size ? '' : ' (default)'}` + (scale !== 1 ? ` → ${size.toFixed(1)}` : '');
  q('.rxv').textContent = `×${rx.toFixed(2)} · ${(size / rx).toFixed(1)} cm`;
  q('.ryv').textContent = `×${ry.toFixed(2)} · ${(size / ry).toFixed(1)} cm`;
  // quads of this piece (and its mirrors) in the shown game mesh
  let n = null;
  const d = R.data, mp = menuPiece();
  if (d && R.req && mp) {
    const gi = R.req.garments.findIndex((g) => gkeyOf(g) === m.gkey), lg = gi >= 0 && d.hdr.layout.garments[gi];
    if (lg) {
      const ids = new Set(mp.g.outline.pieces.filter((p) => (p.mirror_of || p.id) === m.id).map((p) => p.id));
      n = lg.pieces.filter((p) => ids.has(p.name)).reduce((a, p) => a + p.quad_count, 0);
    }
  }
  q('.inf').textContent = (n != null ? `${n.toLocaleString()} quads` : '') + (R.busy ? ' · rebuilding...' : '')
    + (mp && mp.g.outline.pieces.some((p) => p.mirror_of === m.id) ? ' · mirror too' : '');
}

/** Change the open menu's piece settings (null = all back to default); fields set to undefined go back to default. */
function setPiece(patch) {
  const m = R.menu;
  if (!m || !m.gkey) return;
  const set = (R.pieces[m.gkey] ||= {});
  const s = patch ? { ...(set[m.id] || {}), ...patch } : {};
  for (const k of Object.keys(s)) {
    if (s[k] === undefined || s[k] === '' || (k === 'size' && Math.abs(s[k] - BASE_CM) < 1e-6) || ((k === 'rx' || k === 'ry') && Math.abs(s[k] - 1) < 1e-6)) delete s[k];
  }
  if (Object.keys(s).length) set[m.id] = s; else delete set[m.id];
  if (!Object.keys(set).length) delete R.pieces[m.gkey];
  R.ctx.patternView()?.setGearMarks(marks());
  changed(patch && !('topo' in patch) ? 300 : 0);      // sliders: wait for the drag to settle
  // the controls follow when a field went back to its default; else only the labels
  if (!patch || 'topo' in patch || Object.values(patch).includes(undefined)) menuFill(); else menuInfo();
  document.dispatchEvent(new CustomEvent('tailor:changed', { detail: { what: 'retopo' } }));
}

export const Retopo = {
  state: R,                       // for the debug bridge (debug.js)
  /** Game mesh settings for the server (export): default topology, scale, per piece settings. */
  params: () => params(),
  /** Per piece settings, for the project file. */
  snapshot: () => structuredClone(R.pieces),
  restore(p) {
    R.pieces = p && typeof p === 'object' ? structuredClone(p) : {};
    R.ctx.patternView()?.setGearMarks(marks());
    menuFill();
    changed(0);
  },
  init(ctx) {
    R.ctx = ctx;
    const scaleUi = () => {
      const s = +$('rt-scale').value;
      $('rt-scaleval').textContent = `×${s.toFixed(2)} · ${(BASE_CM * s).toFixed(1)} cm`;
      menuInfo();
    };
    $('rt-scale').oninput = () => { scaleUi(); changed(300); };
    scaleUi();                                          // label of the browser-kept value on reload
    $('rt-build').onclick = () => schedule(0);
    $('rt-topo').onchange = () => {
      if (!quadTopology()) stopGame();
      applyView(); applyFlat(); menuFill();
      changed(0);
    };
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
      // the body topology is made on the recording's drape
      if (anyBody()) { R.stale = true; if (wantQuad()) schedule(0); }
      gameButtons();
    });
    document.addEventListener('tailor:tab', (e) => {
      R.tab = e.detail.tab;
      R.active = R.tab === 'retopo';
      if (!R.active) stopGame();                        // the game cloth is a Retopo tab view
      if (R.active) syncClips();
      // the body topology follows the drape, which may have moved since (Tailor tab)
      if (R.active && anyBody() && !R.live) R.stale = true;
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
