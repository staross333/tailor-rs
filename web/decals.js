// Material tab, Decals: images of data/decals (python/toile/decals.py) printed on the pattern pieces. Pick an image, click
// a piece: the decal lands there; in the pattern view drag it, its corners (size) or its knob (rotation), or type the
// numbers here. A decal belongs to one piece, placed in pattern cm, and is cut at the piece's outline. The pattern is
// drawn as seen from outside the garment, so what reads right there reads right on the body. Decals show in 3D and in the
// export through the bake (materials.js), which prints them into the atlas.
const $ = (id) => document.getElementById(id);

const D = {
  ctx: null,           // {patternView(), changed()}
  list: [],            // [{id, img: file name, key: garment key, piece: piece number, x, y: centre (cm), w (cm), ar: height / width,
                       //   rot: degrees counterclockwise, opacity 0..1, flip}] in paint order
  sel: null,           // selected decal id
  arm: null,           // image to place with the next click on a piece
  images: [],          // file names
  dir: '',
  err: '',
};

const url = (name) => '/api/decal/' + encodeURIComponent(name);
const byId = (id) => D.list.find((d) => d.id === id) || null;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const label = (name) => name.replace(/\.[^.]+$/, '');

function norm(d) {
  return {
    id: d.id, img: String(d.img), key: d.key, piece: +d.piece, x: +d.x, y: +d.y, w: clamp(+d.w || 10, 0.5, 300), ar: +d.ar > 0 ? +d.ar : 1,
    rot: +d.rot || 0, opacity: d.opacity == null ? 1 : clamp(+d.opacity, 0, 1), flip: !!d.flip,
  };
}

const pieceOf = (key, piece) => D.ctx.patternView()?.garments.find((g) => g.key === key)?.outline.pieces[piece] || null;

function syncView() {
  const pv = D.ctx.patternView();
  if (!pv) return;
  pv.placing = D.arm != null;
  pv.svg.classList.toggle('placing', pv.placing);
  pv.setDecals(D.list.map((d) => ({ ...d, url: url(d.img) })), D.sel);
}

function render() {
  const lib = $('mt-dlib');
  lib.innerHTML = '';
  for (const name of D.images) {
    const b = document.createElement('button');
    b.className = 'dcl' + (name === D.arm ? ' on' : '');
    b.title = label(name);
    b.style.backgroundImage = `url("${url(name)}")`;
    b.onclick = () => { D.arm = D.arm === name ? null : name; D.sel = null; render(); syncView(); };
    lib.appendChild(b);
  }
  $('mt-dhint').textContent = D.err || (!D.images.length ? `no images: put .png files in ${D.dir || 'data/decals'}`
    : D.arm ? 'Now click a piece in the pattern (Esc to cancel).'
      : 'Pick an image, then click a piece in the pattern. Shows in 3D once baked.');
  const box = $('mt-dlist');
  box.innerHTML = '';
  for (const d of D.list) {
    const p = pieceOf(d.key, d.piece), b = document.createElement('button');
    b.className = 'small ghost' + (d.id === D.sel ? ' on' : '');
    b.textContent = `${label(d.img)} · ${p ? p.name : 'garment not in the list'}`;
    b.onclick = () => select(d.id);
    box.appendChild(b);
  }
  const s = byId(D.sel);
  $('mt-dedit').hidden = !s;
  if (!s) return;
  for (const [id, v] of [['mt-dw', s.w.toFixed(1)], ['mt-drot', Math.round(s.rot)], ['mt-dop', Math.round(s.opacity * 100)]]) {
    if (document.activeElement !== $(id)) $(id).value = v;
  }
  $('mt-dflip').checked = s.flip;
}

function changed() { render(); syncView(); D.ctx.changed(); }

function select(id) {
  D.sel = id; D.arm = null;
  render();
  syncView();
}

function patch(id, p) {
  const i = D.list.findIndex((d) => d.id === id);
  if (i < 0) return;
  D.list[i] = norm({ ...D.list[i], ...p });
  changed();
}

function remove(id) {
  D.list = D.list.filter((d) => d.id !== id);
  if (D.sel === id) D.sel = null;
  changed();
}

async function place(name, key, piece, pt) {
  D.arm = null;
  const im = new Image();
  im.src = url(name);
  try { await im.decode(); } catch { D.err = 'cannot read ' + name; render(); syncView(); return; }
  D.err = '';
  const b = pieceOf(key, piece)?.bbox, ar = im.naturalHeight / im.naturalWidth;
  // starts at 60 % of the piece (25 cm at most)
  const w = b ? Math.min(25, 0.6 * (b[2] - b[0]), 0.6 * (b[3] - b[1]) / ar) : 15;
  const d = norm({ id: 1 + Math.max(0, ...D.list.map((x) => x.id)), img: name, key, piece, x: pt[0], y: pt[1], w, ar });
  D.list.push(d);
  D.sel = d.id;
  changed();
}

async function refresh() {
  try {
    const r = await fetch('/api/decals');
    if (!r.ok) throw new Error('restart the server (older than the page)');
    const d = await r.json();
    Object.assign(D, { images: d.decals, dir: d.dir, err: '' });
  } catch (e) { D.err = 'decals: ' + e.message; }
  render();
}

export const Decals = {
  state: D,
  init(ctx) {
    D.ctx = ctx;
    const num = (id, f) => { $(id).onchange = () => { const v = parseFloat($(id).value); if (D.sel != null && Number.isFinite(v)) patch(D.sel, f(v)); }; };
    num('mt-dw', (v) => ({ w: v }));
    num('mt-drot', (v) => ({ rot: v }));
    num('mt-dop', (v) => ({ opacity: v / 100 }));
    $('mt-dflip').onchange = () => { if (D.sel != null) patch(D.sel, { flip: $('mt-dflip').checked }); };
    $('mt-ddel').onclick = () => { if (D.sel != null) remove(D.sel); };
    document.addEventListener('keydown', (e) => {
      if ($('tab-material').hidden || e.target.closest?.('input, select, textarea')) return;
      if (e.key === 'Escape' && (D.arm || D.sel != null)) select(null);
      else if ((e.key === 'Delete' || e.key === 'Backspace') && D.sel != null) { e.preventDefault(); remove(D.sel); }
    });
    const pv = D.ctx.patternView();
    if (pv) { pv.onDecal = patch; pv.onDecalSelect = select; }
    render();
    syncView();
    refresh();
  },
  /** Material tab shown / left: the folder is read again, the handles go away when leaving. */
  setActive(on) {
    if (on) refresh();
    else if (D.arm || D.sel != null) select(null);
  },
  /** The garments shown changed (piece names). */
  refreshNames() { if (D.ctx) render(); },
  /** A click on a piece at pattern point pt; true when it was for the decals (placing one, or leaving the selected one). */
  pick(key, piece, pt) {
    if (D.arm) { place(D.arm, key, piece, pt); return true; }
    if (D.sel != null) { select(null); return true; }
    return false;
  },
  /** The decals on the pieces of the built mesh `m`, for the bake: {img, piece: global piece, x, y, w, h, rot, opacity, flip}. */
  forBake(m) {
    const off = new Map();
    if (m) m.hdr.garments.forEach((g, gi) => off.set(m.slots[gi].slot + ':' + m.slots[gi].preset, g));
    return D.list.filter((d) => off.has(d.key) && d.piece < off.get(d.key).pieces.length).map((d) => ({
      img: d.img, piece: off.get(d.key).piece_offset + d.piece, x: d.x, y: d.y, w: d.w, h: d.w * d.ar, rot: d.rot, opacity: d.opacity, flip: d.flip,
    }));
  },
  snapshot: () => D.list,
  restore(list) {
    D.list = (Array.isArray(list) ? structuredClone(list) : []).filter((d) => d && d.img).map(norm);
    D.sel = D.arm = null;
    if (D.ctx) { render(); syncView(); }
  },
};
