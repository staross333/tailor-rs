// Material tab: a material is a colour (for now). Pick one, click pieces in the 2D pattern view to fill them (shift-click =
// the whole garment). Palettes: colour harmonies generated from a base colour, plus a few fixed sets. The fills show in 2D
// and on the 3D cloth, are kept in localStorage and in the open project, and go into the .blend (Export tab) as one material per colour.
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
  mats: [],            // [{id, name, color: '#rrggbb'}]
  sel: null,           // selected material id
  assign: {},          // {garment key: {piece number: material id}}
  nextId: 1,
  active: false,
};

function save() {
  localStorage.setItem(STORE, JSON.stringify({ mats: M.mats, sel: M.sel, assign: M.assign, nextId: M.nextId,
    harmony: $('mt-harmony').value, base: $('mt-base').value }));
}

function load() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE) || 'null');
    if (s && Array.isArray(s.mats)) {
      Object.assign(M, { mats: s.mats, sel: s.sel, assign: s.assign || {}, nextId: s.nextId || s.mats.length + 1 });
      if (s.harmony && HARMONIES[s.harmony]) $('mt-harmony').value = s.harmony;
      if (s.base) $('mt-base').value = s.base;
      return;
    }
  } catch { /* fresh start */ }
  usePalette();
}

const byId = (id) => M.mats.find((m) => m.id === id);

function usePalette() {
  const cols = palette($('mt-harmony').value, $('mt-base').value);
  // keep the material ids in order (pieces keep their slot, get the new colour); extra materials beyond the palette go
  const keep = M.mats.slice(0, cols.length);
  M.mats = cols.map((c, i) => (keep[i] ? { ...keep[i], color: c } : { id: M.nextId++, name: `Material ${i + 1}`, color: c }));
  const ids = new Set(M.mats.map((m) => m.id));
  for (const k in M.assign) for (const p in M.assign[k]) if (!ids.has(M.assign[k][p])) delete M.assign[k][p];
  if (!ids.has(M.sel)) M.sel = M.mats[0]?.id ?? null;
  changed();
}

// ---- UI
function renderPreview() {
  $('mt-preview').innerHTML = palette($('mt-harmony').value, $('mt-base').value)
    .map((c) => `<span class="sw" style="background:${c}"></span>`).join('');
  $('mt-base').disabled = !!HARMONIES[$('mt-harmony').value].fixed;
}

function renderList() {
  const box = $('mt-list');
  box.innerHTML = '';
  for (const m of M.mats) {
    const b = document.createElement('button');
    b.className = 'sw' + (m.id === M.sel ? ' on' : '');
    b.style.background = m.color;
    b.title = m.name;
    b.onclick = () => { M.sel = m.id; renderList(); save(); };
    box.appendChild(b);
  }
  const add = document.createElement('button');
  add.className = 'sw add';
  add.textContent = '+';
  add.title = 'new material';
  add.onclick = () => {
    const base = byId(M.sel)?.color || '#888888';
    const [h, s, l] = rgbToHsl(hexToRgb(base));
    const m = { id: M.nextId++, name: `Material ${M.mats.length + 1}`, color: hslToHex(h + 40, s, l) };
    M.mats.push(m); M.sel = m.id; changed();
  };
  box.appendChild(add);
  const sel = byId(M.sel);
  $('mt-name').value = sel ? sel.name : '';
  $('mt-color').value = sel ? sel.color : '#888888';
  for (const id of ['mt-name', 'mt-color', 'mt-del']) $(id).disabled = !sel;
}

/** {garment key: {piece number: '#rrggbb'}} of the assigned pieces */
function fills() {
  const out = {};
  for (const k in M.assign) {
    for (const p in M.assign[k]) {
      const m = byId(M.assign[k][p]);
      if (m) (out[k] ||= {})[p] = m.color;
    }
  }
  return out;
}

function changed() {
  renderList();
  save();
  M.ctx.patternView()?.setFills(fills());
  document.dispatchEvent(new CustomEvent('tailor:materials'));
}

function garmentsShown() {
  // the garments of the pattern view: [{key, pieces}]
  const pv = M.ctx.patternView();
  return pv ? pv.garments.map((g) => ({ key: g.key, pieces: g.outline.pieces.length })) : [];
}

function pick(key, pieceNo, ev) {
  if (!M.active || M.sel == null) return;
  const a = (M.assign[key] ||= {});
  if (ev.shiftKey) {
    const g = garmentsShown().find((x) => x.key === key);
    for (let i = 0; i < (g ? g.pieces : 0); i++) a[i] = M.sel;
  } else if (ev.altKey || a[pieceNo] === M.sel) delete a[pieceNo];   // click again (or alt-click): clear
  else a[pieceNo] = M.sel;
  changed();
}

export const Materials = {
  state: M,
  init(ctx) {
    M.ctx = ctx;
    const hs = $('mt-harmony');
    hs.innerHTML = Object.entries(HARMONIES).map(([k, p]) => `<option value="${k}">${p.label}</option>`).join('');
    hs.value = 'complementary';
    load();
    renderPreview();
    hs.onchange = () => { renderPreview(); save(); };
    $('mt-base').oninput = renderPreview;
    $('mt-apply').onclick = usePalette;
    $('mt-name').oninput = () => { const m = byId(M.sel); if (m) { m.name = $('mt-name').value; save(); renderList(); } };
    $('mt-color').oninput = () => { const m = byId(M.sel); if (m) { m.color = $('mt-color').value; changed(); } };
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
    renderList();
    document.addEventListener('tailor:tab', (e) => {
      M.active = e.detail.tab === 'material';
      const pv = M.ctx.patternView();
      if (pv) { pv.onPick = pick; pv.setPicking(M.active); }
    });
    // the pattern view exists once the garments module is up
    const pv = M.ctx.patternView();
    if (pv) { pv.onPick = pick; pv.setFills(fills()); }
  },
  /** Project file (project.js): the materials and the pieces they fill. */
  snapshot() {
    return { mats: M.mats, sel: M.sel, assign: M.assign, nextId: M.nextId, harmony: $('mt-harmony').value, base: $('mt-base').value };
  },
  restore(s) {
    if (!s || !Array.isArray(s.mats)) return;
    Object.assign(M, { mats: structuredClone(s.mats), sel: s.sel, assign: structuredClone(s.assign || {}), nextId: s.nextId || s.mats.length + 1 });
    if (s.harmony && HARMONIES[s.harmony]) $('mt-harmony').value = s.harmony;
    if (s.base) $('mt-base').value = s.base;
    renderPreview();
    changed();
  },
  /** sRGB colour [r, g, b] (0..1) of a piece, or null when it has no material. */
  colorOf(key, pieceNo) {
    const id = M.assign[key] && M.assign[key][pieceNo];
    const m = id != null ? byId(id) : null;
    return m ? hexToRgb(m.color) : null;
  },
  /** For the export: the materials and, per global piece of the built mesh `m`, an index into them (or null). */
  forExport(m) {
    const list = M.mats.map((x) => ({ name: x.name, color: hexToRgb(x.color) }));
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
    return { materials: list, piece_materials: pieceMats };
  },
};
