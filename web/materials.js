// Material tab: a material is a colour and, independently, a fabric texture (python/toile/fabric.py: procedural weave,
// knit and pile tiles) at a scale. Pick one, click pieces in the 2D pattern view to fill them (shift-click = the whole
// garment). Palettes: colour harmonies generated from a base colour, plus a few fixed sets. The fills show in 2D (tile
// over the colour) and on the 3D cloth (the tile repeated over the pattern uvs, tinted by the colour), are kept in
// localStorage and in the open project, and go into the .blend (Export tab).
// Bake: Blender packs the pieces into one atlas and bakes colour / normal / roughness (python/toile/bake.py); the result
// carries a transform per piece (pattern cm -> atlas uv), so the 3D view (sim or game mesh) and the export put the atlas
// on any mesh of those pieces. A bake is current while the materials, fills, decals (decals.js) and pieces are those it was
// made from.
import * as THREE from 'three';
import { Decals } from '/decals.js';

const $ = (id) => document.getElementById(id);
const STORE = 'toile-materials';

// ---- colour helpers (hex <-> hsl, 0..1)
function hexToRgb(h) { const n = parseInt(h.slice(1), 16); return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; }
function rgbToHex(c) { return '#' + c.map((x) => Math.round(Math.min(1, Math.max(0, x)) * 255).toString(16).padStart(2, '0')).join(''); }
function rgbToHsl([r, g, b]) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), l = (mx + mn) / 2, d = mx - mn;
  if (!d) return [0, 0, l];
  const s = d / (1 - Math.abs(2 * l - 1));
  const h = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return [((h * 60) + 360) % 360, s, l];
}
function hslToHex(h, s, l) {
  h = ((h % 360) + 360) % 360; s = Math.min(1, Math.max(0, s)); l = Math.min(0.95, Math.max(0.05, l));
  const c = (1 - Math.abs(2 * l - 1)) * s, x = c * (1 - Math.abs((h / 60) % 2 - 1)), m = l - c / 2;
  const [r, g, b] = h < 60 ? [c, x, 0] : h < 120 ? [x, c, 0] : h < 180 ? [0, c, x] : h < 240 ? [0, x, c] : h < 300 ? [x, 0, c] : [c, 0, x];
  return rgbToHex([r + m, g + m, b + m]);
}

// ---- palettes: [hue offset, lightness offset] per swatch around the base colour, or fixed colours
const HARMONIES = {
  complementary: { label: 'Complementary', steps: [[0, 0], [0, 0.18], [0, -0.15], [180, 0], [180, 0.18]] },
  analogous: { label: 'Analogous', steps: [[-30, 0], [-15, 0.08], [0, 0], [15, 0.08], [30, 0]] },
  triadic: { label: 'Triadic', steps: [[0, 0], [120, 0], [240, 0], [0, 0.2], [120, -0.15]] },
  split: { label: 'Split complementary', steps: [[0, 0], [150, 0], [210, 0], [0, 0.2], [150, -0.15]] },
  tetradic: { label: 'Tetradic (square)', steps: [[0, 0], [90, 0], [180, 0], [270, 0]] },
  mono: { label: 'Monochromatic', steps: [[0, -0.28], [0, -0.14], [0, 0], [0, 0.14], [0, 0.28]] },
  denim: { label: 'Denim & neutrals', fixed: ['#1f3a5f', '#3d5a80', '#e0d6c8', '#8a7f72', '#2b2b2b'] },
  earth: { label: 'Earth tones', fixed: ['#7a5230', '#a47148', '#d9b99b', '#5b6b3a', '#3e3a36'] },
  pastel: { label: 'Pastels', fixed: ['#f4c2c2', '#c9e4de', '#c6def1', '#f2e2b8', '#dbcdf0'] },
};

function palette(kind, base) {
  const p = HARMONIES[kind];
  if (p.fixed) return p.fixed.slice();
  const [h, s, l] = rgbToHsl(hexToRgb(base));
  return p.steps.map(([dh, dl]) => hslToHex(h + dh, s, l + dl));
}

// ---- state
const M = {
  ctx: null,
  mats: [],            // [{id, name, color: '#rrggbb', fabric: '' | fabric id, scale}]
  sel: null,           // selected material id
  assign: {},          // {garment key: {piece number: material id}}
  nextId: 1,
  active: false,
  fabrics: [],         // [{id, label, tile_cm, roughness, gain}] (GET /api/fabrics)
  bake: null,          // {id, size, transforms: [piece] -> [a,b,c,d,e,f] | null, sig, ms, cached, missing?}
  baking: false,
  bakeErr: '',
  gen: 0,              // bumped on every change: the bake signature cache
};

const norm = (m) => ({ ...m, fabric: m.fabric || '', scale: +m.scale > 0 ? +m.scale : 1 });

function save() {
  localStorage.setItem(STORE, JSON.stringify({ mats: M.mats, sel: M.sel, assign: M.assign, nextId: M.nextId,
    harmony: $('mt-harmony').value, base: $('mt-base').value, bake: M.bake, decals: Decals.snapshot() }));
}

function load() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE) || 'null');
    if (s && Array.isArray(s.mats)) {
      Object.assign(M, { mats: s.mats.map(norm), sel: s.sel, assign: s.assign || {}, nextId: s.nextId || s.mats.length + 1, bake: s.bake || null });
      Decals.restore(s.decals);
      if (s.harmony && HARMONIES[s.harmony]) $('mt-harmony').value = s.harmony;
      if (s.base) $('mt-base').value = s.base;
      return;
    }
  } catch { /* fresh start */ }
  usePalette();
}

const byId = (id) => M.mats.find((m) => m.id === id);
const fab = (id) => (id && M.fabrics.find((f) => f.id === id)) || null;
const tileUrl = (id, kind) => `/api/fabric/${id}/${kind}.png`;

function usePalette() {
  const cols = palette($('mt-harmony').value, $('mt-base').value);
  // keep the material ids in order (pieces keep their slot, get the new colour); extra materials beyond the palette go
  const keep = M.mats.slice(0, cols.length);
  M.mats = cols.map((c, i) => (keep[i] ? { ...keep[i], color: c } : { id: M.nextId++, name: `Material ${i + 1}`, color: c, fabric: '', scale: 1 }));
  const ids = new Set(M.mats.map((m) => m.id));
  for (const k in M.assign) for (const p in M.assign[k]) if (!ids.has(M.assign[k][p])) delete M.assign[k][p];
  if (!ids.has(M.sel)) M.sel = M.mats[0]?.id ?? null;
  changed();
}

// ---- textures (three.js): fabric tiles repeat, the baked atlas clamps; one texture per url for the page's lifetime
const TEX = new Map();
function texture(url, srgb, repeat) {
  let t = TEX.get(url);
  if (!t) {
    t = new THREE.TextureLoader().load(url, undefined, undefined, () => {
      // a bake whose files are gone (pruned, another machine): back to the tiled fabrics
      if (M.bake && url.startsWith(`/api/bake/${M.bake.id}/`) && !M.bake.missing) { M.bake.missing = true; changed(); }
    });
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.wrapS = t.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
    t.anisotropy = 8;
    TEX.set(url, t);
  }
  return t;
}

// ---- UI
function renderPreview() {
  $('mt-preview').innerHTML = palette($('mt-harmony').value, $('mt-base').value)
    .map((c) => `<span class="sw" style="background:${c}"></span>`).join('');
  $('mt-base').disabled = !!HARMONIES[$('mt-harmony').value].fixed;
}

function swatchStyle(b, m) {
  b.style.background = m.color;
  if (fab(m.fabric)) {
    b.style.backgroundImage = `url(${tileUrl(m.fabric, 'color')})`;
    b.style.backgroundSize = Math.round(10 * m.scale) + 'px';
    b.style.backgroundBlendMode = 'multiply';
  }
}

function renderList() {
  const box = $('mt-list');
  box.innerHTML = '';
  for (const m of M.mats) {
    const b = document.createElement('button');
    b.className = 'sw' + (m.id === M.sel ? ' on' : '');
    swatchStyle(b, m);
    b.title = m.name + (fab(m.fabric) ? ' · ' + fab(m.fabric).label : '');
    b.onclick = () => { M.sel = m.id; renderList(); save(); };
    box.appendChild(b);
  }
  const add = document.createElement('button');
  add.className = 'sw add';
  add.textContent = '+';
  add.title = 'new material';
  add.onclick = () => {
    const cur = byId(M.sel);
    const [h, s, l] = rgbToHsl(hexToRgb(cur?.color || '#888888'));
    const m = { id: M.nextId++, name: `Material ${M.mats.length + 1}`, color: hslToHex(h + 40, s, l), fabric: cur?.fabric || '', scale: cur?.scale || 1 };
    M.mats.push(m); M.sel = m.id; changed();
  };
  box.appendChild(add);
  const sel = byId(M.sel);
  $('mt-name').value = sel ? sel.name : '';
  $('mt-color').value = sel ? sel.color : '#888888';
  $('mt-fabric').value = sel && fab(sel.fabric) ? sel.fabric : '';
  $('mt-fscale').value = sel ? sel.scale : 1;
  for (const id of ['mt-name', 'mt-color', 'mt-del', 'mt-fabric']) $(id).disabled = !sel;
  $('mt-fscale').disabled = !sel || !fab(sel.fabric);
}

/** {garment key: {piece number: '#rrggbb' | {color, tex, size}}} of the assigned pieces (2D view) */
function fills() {
  const out = {};
  for (const k in M.assign) {
    for (const p in M.assign[k]) {
      const m = byId(M.assign[k][p]), f = m && fab(m.fabric);
      if (m) (out[k] ||= {})[p] = f ? { color: m.color, tex: tileUrl(f.id, 'color'), size: f.tile_cm * m.scale } : m.color;
    }
  }
  return out;
}

function changed() {
  M.gen++;
  renderList();
  renderBake();
  save();
  M.ctx.patternView()?.setFills(fills());
  document.dispatchEvent(new CustomEvent('tailor:materials'));
}

function garmentsShown() {
  // the garments of the pattern view: [{key, pieces}]
  const pv = M.ctx.patternView();
  return pv ? pv.garments.map((g) => ({ key: g.key, pieces: g.outline.pieces.length })) : [];
}

function pick(key, pieceNo, ev, pt) {
  if (!M.active || Decals.pick(key, pieceNo, pt) || M.sel == null) return;
  const a = (M.assign[key] ||= {});
  if (ev.shiftKey) {
    const g = garmentsShown().find((x) => x.key === key);
    for (let i = 0; i < (g ? g.pieces : 0); i++) a[i] = M.sel;
  } else if (ev.altKey || a[pieceNo] === M.sel) delete a[pieceNo];   // click again (or alt-click): clear
  else a[pieceNo] = M.sel;
  changed();
}

/** Per global piece of the built mesh `m`: its material (or null). */
function pieceMats(m) {
  const out = [];
  if (!m) return out;
  m.hdr.garments.forEach((g, gi) => {
    const s = m.slots[gi], key = s.slot + ':' + s.preset;
    g.pieces.forEach((_, pi) => {
      const id = M.assign[key] && M.assign[key][pi];
      out[g.piece_offset + pi] = (id != null && byId(id)) || null;
    });
  });
  return out;
}

// ---- bake
const sigCache = { m: null, gen: -1, sig: '' };
/** What a bake depends on: the cloth mesh (counts + a uv checksum), every piece's colour / fabric / scale, the decals. */
function bakeSig(m) {
  if (!m) return '';
  if (sigCache.m === m && sigCache.gen === M.gen) return sigCache.sig;
  let c = 0;
  for (let i = 0; i < m.uv.length; i++) c += m.uv[i] * ((i % 13) + 1);
  const pm = pieceMats(m).map((x) => (x ? [x.color, fab(x.fabric) ? x.fabric : '', fab(x.fabric) ? x.scale : 1] : null));
  const dc = Decals.forBake(m);                   // only when there are some: the bakes of older projects stay current
  Object.assign(sigCache, { m, gen: M.gen, sig: JSON.stringify([m.hdr.vcount, m.hdr.tcount, c.toFixed(2), pm, ...(dc.length ? [dc] : [])]) });
  return sigCache.sig;
}

const garmentData = () => (M.ctx.garmentData ? M.ctx.garmentData() : null);
function bakeCurrent() { const m = garmentData(); return !!(m && M.bake && !M.bake.missing && M.bake.sig === bakeSig(m)); }
function bakedView() { return bakeCurrent() && $('mt-bview').checked; }

function renderBake() {
  const s = $('mt-bstat'), m = garmentData();
  Decals.refreshNames();
  $('mt-bake').disabled = M.baking || !m;
  $('mt-bake').textContent = M.baking ? 'Baking...' : 'Bake textures';
  if (M.baking) s.textContent = 'Blender is packing the pieces and baking...';
  else if (M.bakeErr) s.textContent = M.bakeErr;
  else if (!m) s.textContent = 'build the garments first (Tailor tab)';
  else if (!M.bake) s.textContent = 'not baked: the 3D view repeats the fabric tiles; the export gets one material per colour';
  else if (M.bake.missing) s.textContent = 'the baked files are gone: bake again';
  else if (!bakeCurrent()) s.textContent = 'the materials, decals or pieces changed since the bake: bake again';
  else s.textContent = `baked ${M.bake.size} px` + (M.bake.cached ? ' (unchanged)' : ` in ${(M.bake.ms / 1000).toFixed(1)} s`) + ': the export uses it';
}

async function bake() {
  const m = garmentData();
  if (!m || M.baking) return;
  const sig = bakeSig(m), ex = Materials.forExport(m);
  M.baking = true; M.bakeErr = '';
  renderBake();
  try {
    const r = await fetch('/api/bake', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        uv: Array.from(m.uv, (x) => Math.round(x * 1e4) / 1e4), tris: Array.from(m.tris), pid: Array.from(m.pid),
        size: +$('mt-bsize').value, materials: ex.materials, piece_materials: ex.piece_materials,
        decals: Decals.forBake(m),
      }),
    });
    if (!r.ok) {
      let t = await r.text();
      try { t = JSON.parse(t).detail || t; } catch { /* plain text */ }
      throw new Error(t);
    }
    const res = await r.json();
    M.bake = { id: res.id, size: res.size, transforms: res.transforms, sig, ms: res.ms, cached: res.cached };
  } catch (e) {
    M.bakeErr = 'bake failed: ' + e.message;
  }
  M.baking = false;
  changed();
}

// ---- 3D: the cloth meshes in their materials
function disposeDressed(ud) {
  for (const mt of ud.dressed || []) mt.dispose();
  ud.dressed = [];
}

/** A material like the mesh's own (side, polygon offset, vertex colours) with maps. */
function derived(ud, set) {
  const mt = ud.plainMat.clone();
  Object.assign(mt, set);
  ud.dressed.push(mt);
  return mt;
}

/** Helper pieces (clear straps, `piece_helper`: simulated, not exported) look like clear plastic, whatever the view. */
function helperMat(ud) {
  const mt = derived(ud, { map: null, normalMap: null, roughnessMap: null, vertexColors: false, color: new THREE.Color(0.72, 0.86, 1),
    roughness: 0.15, metalness: 0, transparent: true, opacity: 0.3, depthWrite: false });
  mt.userData.helper = true;                      // the "transparent garments" toggle leaves it alone
  return mt;
}

/** Per global piece of the built mesh `m`: true for a helper piece. */
function helperPieces(m) {
  const out = [];
  if (m) for (const g of m.hdr.garments) g.pieces.forEach((_, pi) => { out[g.piece_offset + pi] = !!(g.piece_helper && g.piece_helper[pi]); });
  return out;
}

/** Index + groups of `g` with its triangles sorted by key (keys[t] = material index); returns the group count. */
function groupTris(g, base, T, keys, nKeys) {
  const order = Array.from({ length: T }, (_, t) => t).sort((p, q) => keys[p] - keys[q]);
  const idx = new Uint32Array(T * 3);
  order.forEach((t, j) => { for (let c = 0; c < 3; c++) idx[3 * j + c] = base ? base.array[3 * t + c] : 3 * t + c; });
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  let start = 0;
  for (let k = 0; k < nKeys; k++) {
    let cnt = 0;
    while (start / 3 + cnt < T && keys[order[start / 3 + cnt]] === k) cnt++;
    if (cnt) g.addGroup(start, cnt * 3, k);
    start += cnt * 3;
  }
}

export const Materials = {
  state: M,
  init(ctx) {
    M.ctx = ctx;
    const hs = $('mt-harmony');
    hs.innerHTML = Object.entries(HARMONIES).map(([k, p]) => `<option value="${k}">${p.label}</option>`).join('');
    hs.value = 'complementary';
    $('mt-fabric').innerHTML = '<option value="">plain (no texture)</option>';
    load();
    renderPreview();
    hs.onchange = () => { renderPreview(); save(); };
    $('mt-base').oninput = renderPreview;
    $('mt-apply').onclick = usePalette;
    $('mt-name').oninput = () => { const m = byId(M.sel); if (m) { m.name = $('mt-name').value; save(); renderList(); } };
    $('mt-color').oninput = () => { const m = byId(M.sel); if (m) { m.color = $('mt-color').value; changed(); } };
    $('mt-fabric').onchange = () => { const m = byId(M.sel); if (m) { m.fabric = $('mt-fabric').value; changed(); } };
    $('mt-fscale').onchange = () => {
      const m = byId(M.sel), v = +$('mt-fscale').value;
      if (m && v > 0) { m.scale = Math.min(8, Math.max(0.25, v)); changed(); }
    };
    $('mt-del').onclick = () => {
      M.mats = M.mats.filter((m) => m.id !== M.sel);
      for (const k in M.assign) for (const p in M.assign[k]) if (M.assign[k][p] === M.sel) delete M.assign[k][p];
      M.sel = M.mats[0]?.id ?? null;
      changed();
    };
    $('mt-fillall').onclick = () => {
      if (M.sel == null) return;
      for (const g of garmentsShown()) { const a = (M.assign[g.key] ||= {}); for (let i = 0; i < g.pieces; i++) a[i] = M.sel; }
      changed();
    };
    $('mt-clear').onclick = () => { M.assign = {}; changed(); };
    $('mt-bake').onclick = bake;
    $('mt-bview').onchange = changed;
    Decals.init({ patternView: ctx.patternView, changed });
    renderList();
    renderBake();
    document.addEventListener('tailor:tab', (e) => {
      M.active = e.detail.tab === 'material';
      const pv = M.ctx.patternView();
      if (pv) { pv.onPick = pick; pv.setPicking(M.active); }
      Decals.setActive(M.active);
    });
    // the pattern view exists once the garments module is up
    const pv = M.ctx.patternView();
    if (pv) { pv.onPick = pick; pv.setFills(fills()); }
    fetch('/api/fabrics').then((r) => r.json()).then((d) => {
      M.fabrics = d.fabrics || [];
      $('mt-fabric').innerHTML = '<option value="">plain (no texture)</option>' +
        M.fabrics.map((f) => `<option value="${f.id}">${f.label}</option>`).join('');
      changed();
    }).catch(() => { /* no fabrics: colours only */ });
  },
  /** Project file (project.js): the materials, the pieces they fill, the bake. */
  snapshot() {
    return { mats: M.mats, sel: M.sel, assign: M.assign, nextId: M.nextId, harmony: $('mt-harmony').value, base: $('mt-base').value, bake: M.bake, decals: Decals.snapshot() };
  },
  /** Decals on the built garments (they are exported only through the bake). */
  decalCount: () => Decals.forBake(garmentData()).length,
  restore(s) {
    if (!s || !Array.isArray(s.mats)) return;
    Object.assign(M, { mats: structuredClone(s.mats).map(norm), sel: s.sel, assign: structuredClone(s.assign || {}), nextId: s.nextId || s.mats.length + 1,
      bake: s.bake ? structuredClone(s.bake) : null, bakeErr: '' });
    if (s.harmony && HARMONIES[s.harmony]) $('mt-harmony').value = s.harmony;
    if (s.base) $('mt-base').value = s.base;
    Decals.restore(s.decals);
    renderPreview();
    changed();
  },
  /** sRGB colour [r, g, b] (0..1) of a piece, or null when it has no material. */
  colorOf(key, pieceNo) {
    const id = M.assign[key] && M.assign[key][pieceNo];
    const m = id != null ? byId(id) : null;
    return m ? hexToRgb(m.color) : null;
  },
  /** The 3D view shows the baked atlas (it already holds the colours: the vertex colours go white). */
  baked: bakedView,
  /**
   * Puts the materials on a cloth mesh: `src` = {uv: pattern cm per source vertex, pid: global piece per source vertex,
   * vmap: source vertex per geometry vertex (non-indexed meshes) or null}. Baked view: the atlas through the bake's
   * piece transforms, one material. Else: per fabric a material repeating its tile (uv = pattern cm / tile cm), the
   * triangles grouped by fabric; the vertex colours tint it. `undress` puts the mesh's own material back.
   */
  dress(mesh, src) {
    const g = mesh.geometry, ud = mesh.userData;
    if (!ud.plainMat) { ud.plainMat = mesh.material; ud.baseIndex = g.index; ud.dressed = []; }
    disposeDressed(ud);
    renderBake();
    const n = g.attributes.position.count, vmap = src.vmap, pid = src.pid, uv = src.uv;
    let ua = g.attributes.uv;
    if (!ua || ua.count !== n) { ua = new THREE.BufferAttribute(new Float32Array(n * 2), 2); g.setAttribute('uv', ua); }
    const a = ua.array;
    g.setIndex(ud.baseIndex);
    g.clearGroups();
    const base = ud.baseIndex, T = (base ? base.count : n) / 3;
    const helper = helperPieces(garmentData());
    const pieceOfTri = (t) => { const c = base ? base.array[3 * t] : 3 * t; return pid[vmap ? vmap[c] : c]; };
    if (bakedView()) {
      const TR = M.bake.transforms, url = `/api/bake/${M.bake.id}/`;
      for (let i = 0; i < n; i++) {
        const s = vmap ? vmap[i] : i, t = TR[pid[s]], x = uv[2 * s], y = uv[2 * s + 1];
        a[2 * i] = t ? t[0] * x + t[1] * y + t[2] : 0;
        a[2 * i + 1] = t ? t[3] * x + t[4] * y + t[5] : 0;
      }
      const bakeMat = derived(ud, {
        map: texture(url + 'color.png', true, false), normalMap: texture(url + 'normal.png', false, false),
        roughnessMap: texture(url + 'rough.png', false, false), roughness: 1,
      });
      if (!helper.some(Boolean)) mesh.material = bakeMat;
      else {
        const keys = new Uint16Array(T);
        for (let t = 0; t < T; t++) keys[t] = helper[pieceOfTri(t)] ? 1 : 0;
        groupTris(g, base, T, keys, 2);
        mesh.material = [bakeMat, helperMat(ud)];
      }
    } else {
      const pm = pieceMats(garmentData()).map((x) => (x && fab(x.fabric) ? x : null));
      for (let i = 0; i < n; i++) {
        const s = vmap ? vmap[i] : i, x = pm[pid[s]], k = x ? 1 / (fab(x.fabric).tile_cm * x.scale) : 0;
        a[2 * i] = uv[2 * s] * k; a[2 * i + 1] = uv[2 * s + 1] * k;
      }
      // triangles grouped by fabric ('' = plain, '#helper' = the helper pieces)
      const keyOf = new Map([['', 0]]), keys = new Uint16Array(T);
      for (let t = 0; t < T; t++) {
        const p = pieceOfTri(t), x = pm[p], f = helper[p] ? '#helper' : x ? x.fabric : '';
        if (!keyOf.has(f)) keyOf.set(f, keyOf.size);
        keys[t] = keyOf.get(f);
      }
      if (keyOf.size === 1 && !keyOf.has('#helper')) mesh.material = ud.plainMat;
      else {
        groupTris(g, base, T, keys, keyOf.size);
        mesh.material = [...keyOf.keys()].map((id) => {
          if (id === '#helper') return helperMat(ud);
          const f = fab(id);
          if (!f) return derived(ud, {});
          return derived(ud, {
            map: texture(tileUrl(id, 'color'), true, true), normalMap: texture(tileUrl(id, 'normal'), false, true),
            roughness: f.roughness, color: new THREE.Color(f.gain, f.gain, f.gain),
          });
        });
      }
    }
    ua.needsUpdate = true;
  },
  undress(mesh) {
    const g = mesh.geometry, ud = mesh.userData;
    if (!ud.plainMat) return;
    disposeDressed(ud);
    mesh.material = ud.plainMat;
    g.setIndex(ud.baseIndex);
    g.clearGroups();
  },
  /** For the export: the materials (colour, fabric, scale), per global piece of the built mesh `m` an index into them
   *  (or null), and the bake while it is current. */
  forExport(m) {
    const list = M.mats.map((x) => ({ name: x.name, color: hexToRgb(x.color), fabric: fab(x.fabric) ? x.fabric : '', scale: x.scale }));
    const pieceMats = [];
    if (m) {
      m.hdr.garments.forEach((g, gi) => {
        const s = m.slots[gi], key = s.slot + ':' + s.preset;
        g.pieces.forEach((_, pi) => {
          const id = M.assign[key] && M.assign[key][pi];
          const i = M.mats.findIndex((x) => x.id === id);
          pieceMats[g.piece_offset + pi] = i >= 0 ? i : null;
        });
      });
    }
    const bk = m && bakeCurrent() ? { id: M.bake.id, transforms: M.bake.transforms } : null;
    return { materials: list, piece_materials: pieceMats, bake: bk };
  },
};
