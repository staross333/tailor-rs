// 2D pattern view: SVG, pan (drag) / zoom (wheel), pieces shelf-packed per garment.
// Data = the `outline` of /api/pattern (see crates/tailor-pattern/src/outline.rs). Pattern space is cm, y up.
//
// Edit mode (setEditing): the control points of the outlines get handles. Drag a point, or drag an edge to move
// it whole (Shift = straight horizontal / vertical); double-click an edge to add a curve point; double-click or
// right-click a curve point (or select it + Delete) to remove it. Corners can be moved but not removed (they split
// the edges the seams refer to). Mirrored pieces edit their source. The edits are handed to `onEdit` as the
// piece's new edit record (crates/tailor-pattern/src/edits.rs); the owner regenerates the pattern.

const NS = 'http://www.w3.org/2000/svg';
const GAP = 6, GARMENT_GAP = 16, SHELF_W = 260, TITLE_H = 7;
const HUES = [210, 35, 130, 300];
const SAMPLES = 10;   // Catmull-Rom samples per control segment (as PieceOut / poly2d::catmull_rom)
const HANDLE = 4;     // handle half size, screen px

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

function polyMid(pts) {
  // point + tangent at half the arc length
  let tot = 0;
  for (let i = 1; i < pts.length; i++) tot += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  let s = tot / 2;
  for (let i = 1; i < pts.length; i++) {
    const dx = pts[i][0] - pts[i - 1][0], dy = pts[i][1] - pts[i - 1][1], l = Math.hypot(dx, dy);
    if (s <= l || i === pts.length - 1) {
      const t = l > 1e-9 ? Math.min(1, s / l) : 0;
      return { x: pts[i - 1][0] + dx * t, y: pts[i - 1][1] + dy * t, tx: l > 1e-9 ? dx / l : 1, ty: l > 1e-9 ? dy / l : 0 };
    }
    s -= l;
  }
  return { x: pts[0][0], y: pts[0][1], tx: 1, ty: 0 };
}

// ------------------------------------------------------------------------------------------------ outline geometry
// Same curves as the Rust side (model.rs edge_polyline, poly2d::catmull_rom), for the live preview while dragging.
function catmullRom(c) {
  const n = c.length;
  if (n <= 2) return c.slice();
  const res = [];
  for (let i = 0; i < n - 1; i++) {
    const p0 = i === 0 ? [2 * c[0][0] - c[1][0], 2 * c[0][1] - c[1][1]] : c[i - 1];
    const p1 = c[i], p2 = c[i + 1];
    const p3 = i + 2 < n ? c[i + 2] : [2 * c[n - 1][0] - c[n - 2][0], 2 * c[n - 1][1] - c[n - 2][1]];
    for (let k = 0; k < SAMPLES; k++) {
      const t = k / SAMPLES, t2 = t * t, t3 = t2 * t;
      const f = (a, b, cc, d) => 0.5 * (2 * b + (-a + cc) * t + (2 * a - 5 * b + 4 * cc - d) * t2 + (-a + 3 * b - 3 * cc + d) * t3);
      res.push([f(p0[0], p1[0], p2[0], p3[0]), f(p0[1], p1[1], p2[1], p3[1])]);
    }
  }
  res.push(c[n - 1]);
  return res;
}

const plen = (pl) => { let s = 0; for (let i = 1; i < pl.length; i++) s += Math.hypot(pl[i][0] - pl[i - 1][0], pl[i][1] - pl[i - 1][1]); return s; };

/** Control point indices of every edge: [[corner k, ..., corner k+1]] (the last index wraps to the first corner). */
function edgeCtrl(control) {
  const n = control.length;
  let cs = [];
  for (let i = 0; i < n; i++) if (control[i].corner) cs.push(i);
  if (!cs.length) cs = [0];
  return cs.map((a, k) => {
    const b = cs[(k + 1) % cs.length], ids = [a];
    let i = a;
    do { i = (i + 1) % n; ids.push(i); } while (i !== b);
    return ids;
  });
}

/** PieceOut-like {polygon, edges} of control points [{p: [x, y], corner}]. */
function outlineOf(control) {
  const polygon = [], edges = [];
  edgeCtrl(control).forEach((ids, k) => {
    const pl = catmullRom(ids.map((i) => control[i].p));
    const start = polygon.length;
    for (let i = 0; i < pl.length - 1; i++) polygon.push(pl[i]);
    edges.push({ index: k, start, end: polygon.length, length: plen(pl) });
  });
  return { polygon, edges };
}

const asXY = (p) => (Array.isArray(p) ? p : [p.x, p.y]);

export class PatternView {
  constructor(container) {
    this.box = container;
    this.seamEls = new Map();   // hover can fire before the first _render
    this._seamData = {};
    this.fills = {};            // {garment key: {piece number: css colour}} (Material tab)
    this.decals = [];           // see setDecals (Material tab)
    this.selDecal = null;       // id of the decal with the frame and handles
    this.placing = false;       // the next click places a decal: the ones already there do not catch it
    this.onDecal = null;        // (decal id, {x, y, w, rot, key, piece}) after a decal was dragged
    this.onDecalSelect = null;  // (decal id) on a click on a decal
    this.onPick = null;         // (garment key, piece number, event, [x, y] pattern cm) on a click on a piece while picking
    this.onEdit = null;         // (garment key, piece id, edit record or null) after a shape edit (edit mode)
    this.onUndo = null;         // Ctrl+Z in edit mode
    this.onSelect = null;       // (garment key, piece id) | (null) when the edit selection changes
    this.editing = false;
    this.anchors = new Map();   // 'garment key|piece id' -> [ax, ay]: pieces stay put while being edited
    this.sel = null;            // {gkey, src piece id, k: source control index or -1}
    this.svg = el('svg', { class: 'pat-svg' }, container);
    const defs = this.defs = el('defs', {}, this.svg);
    this.fabricPats = new Map();  // 'url|size' -> pattern id (Material tab fabrics)
    const g1 = el('pattern', { id: 'grid10', width: 10, height: 10, patternUnits: 'userSpaceOnUse' }, defs);
    el('path', { d: 'M10 0H0V10', class: 'pat-g1', fill: 'none', stroke: '#2a2e37', 'stroke-width': 0.08 }, g1);
    const g5 = el('pattern', { id: 'grid50', width: 50, height: 50, patternUnits: 'userSpaceOnUse' }, defs);
    el('path', { d: 'M50 0H0V50', class: 'pat-g5', fill: 'none', stroke: '#3a3f4a', 'stroke-width': 0.18 }, g5);
    this.world = el('g', { id: 'pat-world' }, this.svg);
    this.gridG = el('g', {}, this.world);
    el('rect', { x: -400, y: -400, width: 1600, height: 1600, fill: 'url(#grid10)' }, this.gridG);
    el('rect', { x: -400, y: -400, width: 1600, height: 1600, fill: 'url(#grid50)' }, this.gridG);
    this.content = el('g', {}, this.world);
    this.handleG = el('g', { class: 'pat-handles' }, this.svg);   // screen space: constant handle size
    this.handles = new Map();   // piece key 'gi|pieceNo' -> [{el, x, y}] (world coordinates)
    this.gearG = el('g', { class: 'pat-gears' }, this.svg);       // screen space: per piece settings buttons
    this.decalG = el('g', {}, this.svg);                          // screen space: frame + handles of the selected decal
    this.gears = [];            // [{el, x, y}] (world coordinates)
    this.onGear = null;         // (garment key, source piece id, event) on a click on a piece's gear (gears option on)
    this.gearMarks = {};        // {garment key: {source piece id: true}}: pieces with their own settings (gear lit)
    this.hud = el('g', { class: 'pat-hud' }, this.svg);
    this.scaleLine = el('line', { stroke: '#e6e8ec', 'stroke-width': 2 }, this.hud);
    this.scaleTickA = el('line', { stroke: '#e6e8ec', 'stroke-width': 2 }, this.hud);
    this.scaleTickB = el('line', { stroke: '#e6e8ec', 'stroke-width': 2 }, this.hud);
    this.scaleText = el('text', { fill: '#e6e8ec', 'font-size': 11 }, this.hud);
    this.scaleText.textContent = '10 cm';
    this.tip = document.createElement('div');
    this.tip.className = 'pat-tip';
    this.tip.hidden = true;
    container.appendChild(this.tip);

    this.k = 4; this.px = 20; this.py = 20;
    this.opts = { edges: true, seams: true, grid: true, mesh: false, retopo: false, gears: false };
    this.garments = [];
    this.userMoved = false;
    this.lastKey = '';
    this._bind();
    this._applyView();
    new ResizeObserver(() => this._applyView()).observe(container);
  }

  setOption(name, on) {
    this.opts[name] = on;
    if (name === 'grid') this.gridG.style.display = on ? '' : 'none';
    else this._render();
  }

  /**
   * Triangulated meshes (M3) keyed like the garments: {key: {uv: Float32Array (x,y per vertex, cm), tris: Uint32Array,
   * byPiece: [Uint32Array of triangle numbers per piece (outline order)]}}. Drawn when the "mesh" option is on.
   */
  setMeshes(meshes) {
    this.meshes = meshes || {};
    if (!this.drag || !this.drag.moved) this._render();
  }

  /**
   * Retopo quad layouts (M6) keyed like the garments: {key: {uv: Float32Array (cm), quads: Uint32Array (4 per quad, local
   * vertex ids), patch: Uint32Array per quad, byPiece: [Uint32Array of quad numbers per piece]}}. Drawn when the
   * "retopo" option is on (coloured by patch).
   */
  setRetopo(maps) {
    this.retopos = maps || {};
    if (this.opts.retopo) this._render();
  }

  /** Lit gears: {garment key: {source piece id: true}} (pieces with settings of their own). */
  setGearMarks(marks) {
    this.gearMarks = marks || {};
    if (this.opts.gears) this._render();
  }

  /** Piece fills: {garment key: {piece number (outline order): css colour | {color, tex: tile image url, size: tile cm}}}. */
  setFills(fills) {
    this.fills = fills || {};
    this._render();
  }

  /** Decals: [{id, url, key: garment key, piece: piece number, x, y: centre (pattern cm), w (cm), ar: height / width, rot
   *  (degrees counterclockwise), opacity, flip}], in paint order, cut at the piece outline; sel = id with the handles. */
  setDecals(list, sel) {
    this.decals = list || [];
    this.selDecal = sel ?? null;
    this._render();
  }

  _decalTransform(d, ax, ay) {
    return `translate(${(ax + d.x).toFixed(3)} ${(ay - d.y).toFixed(3)}) rotate(${(-d.rot).toFixed(2)}) scale(${d.flip ? -d.w : d.w} ${d.w})`;
  }

  /** Piece the decal is on (an entry of this.pieces), or null. */
  _decalPiece(d) {
    for (const info of this.pieces.values()) if (info.ctx.g.key === d.key && info.pieceNo === d.piece) return info;
    return null;
  }

  /** Frame, corner (size) and knob (rotation) handles of the selected decal, at its place on the screen. */
  _decalFrame() {
    const G = this.decalG;
    while (G.firstChild) G.removeChild(G.firstChild);
    const d = this.selDecal == null || !this.pieces ? null : this.decals.find((x) => x.id === this.selDecal);
    const info = d && this._decalPiece(d);
    if (!info) return;
    const cx = this.px + this.k * (info.ax + d.x), cy = this.py + this.k * (info.ay - d.y);
    const g = el('g', { transform: `translate(${cx.toFixed(1)} ${cy.toFixed(1)}) rotate(${(-d.rot).toFixed(2)})` }, G);
    const w = this.k * d.w / 2, h = w * d.ar;
    el('path', { class: 'pat-dframe', d: `M${-w} ${-h}H${w}V${h}H${-w}ZM0 ${-h}V${-h - 22}` }, g);
    for (const [x, y] of [[-w, -h], [w, -h], [w, h], [-w, h]]) el('rect', { class: 'pat-dh', 'data-dh': 'size', x: x - 5, y: y - 5, width: 10, height: 10 }, g);
    el('circle', { class: 'pat-dh rot', 'data-dh': 'rot', cx: 0, cy: -h - 22, r: 6 }, g);
  }

  /** Drags a decal: d = the drag state {decal, start (its values), mode: 'move' | 'size' | 'rot', w0: world point}. */
  _dragDecal(d, ev) {
    const c = d.decal, s = d.start, info = this._decalPiece(c);
    if (!info) return;
    const w = this._world(ev), C = [info.ax + s.x, info.ay - s.y];
    if (d.mode === 'move') {
      c.x = s.x + w[0] - d.w0[0]; c.y = s.y - (w[1] - d.w0[1]);
    } else if (d.mode === 'size') {
      const r0 = Math.hypot(d.w0[0] - C[0], d.w0[1] - C[1]), r = Math.hypot(w[0] - C[0], w[1] - C[1]);
      c.w = Math.min(300, Math.max(0.5, s.w * r / Math.max(r0, 1e-6)));
    } else {
      let a = Math.atan2(C[1] - w[1], w[0] - C[0]) * 180 / Math.PI - 90;
      if (ev.shiftKey) a = Math.round(a / 15) * 15;
      c.rot = ((a + 540) % 360) - 180;
    }
    const node = info.node.querySelector(`[data-decal="${c.id}"]`);
    if (node) node.setAttribute('transform', this._decalTransform(c, info.ax, info.ay));
    this._decalFrame();
  }

  /** End of a decal drag: a decal dropped on another piece (the pointer is over it, not over its own) moves there. */
  _dropDecal(d, ev) {
    const c = d.decal, p = { x: c.x, y: c.y, w: c.w, rot: c.rot, key: c.key, piece: c.piece };
    const own = this._decalPiece(c);
    if (d.mode === 'move' && own) {
      const under = document.elementsFromPoint(ev.clientX, ev.clientY).filter((e) => e.classList.contains('pat-fill'))
        .map((e) => [...this.pieces.values()].find((i) => i.node === e.parentNode)).filter(Boolean);
      if (under.length && !under.includes(own)) {
        const to = under[0];
        Object.assign(p, { key: to.ctx.g.key, piece: to.pieceNo, x: own.ax + c.x - to.ax, y: c.y - own.ay + to.ay });
      }
    }
    this.onDecal?.(c.id, p);
  }

  /** id of an SVG pattern repeating the tile image `url` every `size` cm (world units, y up like the pieces). */
  _fabricPattern(url, size) {
    const k = url + '|' + size;
    let id = this.fabricPats.get(k);
    if (!id) {
      id = 'fab' + this.fabricPats.size;
      this.fabricPats.set(k, id);
      const p = el('pattern', { id, width: size, height: size, patternUnits: 'userSpaceOnUse', patternTransform: 'scale(1,-1)' }, this.defs);
      el('image', { href: url, width: size, height: size, preserveAspectRatio: 'none' }, p);
    }
    return id;
  }

  /** Picking mode (Material tab): a click (not a drag) on a piece calls onPick(key, pieceNo, event). */
  setPicking(on) {
    this.picking = !!on;
    this.svg.classList.toggle('picking', this.picking);
  }

  /** Edit mode: control point handles, drag points / edges (see the header). Pieces keep their place meanwhile. */
  setEditing(on) {
    this.editing = !!on;
    this.svg.classList.toggle('editing', this.editing);
    this.anchors.clear();
    this._select(null);
    this._render();
  }

  /**
   * garments: [{key, label, slot, outline, validation, ctrlSrc?, edits?}]. ctrlSrc / edits (edit mode): the pattern
   * result's `ctrl_src` and the garment's current edit records {piece id: {moves, del, ins}}.
   */
  setGarments(list) {
    this.garments = list;
    const key = list.map((g) => g.key).join('|');
    if (key !== this.lastKey) this.anchors.clear();
    this._render();
    if (key !== this.lastKey || (!this.userMoved && !this.editing)) { this.lastKey = key; this.fit(); }
  }

  fit() {
    const b = this.extent;
    const r = this.svg.getBoundingClientRect();
    if (!b || r.width < 10) return;
    const pad = 24;
    this.k = Math.max(0.2, Math.min((r.width - 2 * pad) / (b.w || 1), (r.height - 2 * pad) / (b.h || 1)));
    this.px = (r.width - b.w * this.k) / 2 - b.x * this.k;
    this.py = (r.height - b.h * this.k) / 2 - b.y * this.k;
    this.userMoved = false;
    this._applyView();
  }

  // ---------------------------------------------------------------------------------------------- layout + drawing
  _layout() {
    let y = 0, maxX = 0;
    const out = [];
    for (const g of this.garments) {
      const title = { y, g };
      y += TITLE_H;
      let x = 0, rowH = 0;
      const placed = [];
      for (const p of g.outline.pieces) {
        const w = p.bbox[2] - p.bbox[0], h = p.bbox[3] - p.bbox[1];
        if (x > 0 && x + w > SHELF_W) { x = 0; y += rowH + GAP; rowH = 0; }
        // piece point q is drawn at [ax + q.x, ay - q.y]; in edit mode the first placement sticks
        const ak = g.key + '|' + p.id;
        let a = this.editing ? this.anchors.get(ak) : null;
        if (!a) { a = [x - p.bbox[0], y + p.bbox[3]]; if (this.editing) this.anchors.set(ak, a); }
        placed.push({ p, ax: a[0], ay: a[1] });
        x += w + GAP; rowH = Math.max(rowH, h); maxX = Math.max(maxX, x - GAP);
      }
      y += rowH + GARMENT_GAP;
      out.push({ title, placed });
    }
    this.extent = { x: -2, y: -2, w: Math.max(maxX, 10) + 4, h: Math.max(y - GARMENT_GAP, 10) + 4 };
    return out;
  }

  _render() {
    const c = this.content;
    while (c.firstChild) c.removeChild(c.firstChild);
    while (this.handleG.firstChild) this.handleG.removeChild(this.handleG.firstChild);
    while (this.gearG.firstChild) this.gearG.removeChild(this.gearG.firstChild);
    this.handles = new Map();
    this.gears = [];
    this.pieces = new Map();
    this.seamEls = new Map();
    this._seamData = {};
    const lay = this._layout();
    lay.forEach((row, gi) => this._drawGarment(c, row, gi));
    this._applyView();
  }

  _drawGarment(parent, row, gi) {
    const g = row.title.g, hue = HUES[gi % HUES.length];
    const grp = el('g', {}, parent);
    const v = g.validation;
    const t = el('text', { x: 0, y: row.title.y + 4, class: 'pat-title', fill: `hsl(${hue} 70% 75%)` }, grp);
    t.textContent = `${g.label}   ${v.ok ? '✓ valid' : '✗ ' + v.issues.length + ' issue(s)'}   seam diff max ${v.max_seam_diff_pct.toFixed(2)}%` +
      (v.max_gather_diff_pct > 0 ? ` (eased ${v.max_gather_diff_pct.toFixed(1)}%)` : '');
    const seams = g.outline.seams;
    // (piece, edge) -> seam index
    const edgeSeam = new Map();
    seams.forEach((s, i) => { edgeSeam.set(s.a + ':' + s.ea, i); edgeSeam.set(s.b + ':' + s.eb, i); });
    const ctx = { g, gi, hue, seams, edgeSeam, grp };
    row.placed.forEach(({ p, ax, ay }, pieceNo) => {
      const info = { ctx, p, pieceNo, ax, ay, node: null };
      this.pieces.set(gi + '|' + pieceNo, info);
      this._drawPiece(info, p, false);
    });
    seams.forEach((s, i) => { this._seamData[gi + ':' + i] = s; });
  }

  /** Draws piece `p` (the outline's, or a preview while dragging) of `info`; returns its group. */
  _drawPiece(info, p, preview) {
    const { ctx, pieceNo, ax, ay } = info, { g, gi, hue, seams, edgeSeam } = ctx;
    const T = (q) => { const [x, y] = asXY(q); return [ax + x, ay - y]; };
    const poly = p.polygon.map(T);
    const pg = el('g', { class: 'pat-piece', 'data-piece': g.key + '|' + pieceNo });
    if (info.node && info.node.parentNode === ctx.grp) ctx.grp.replaceChild(pg, info.node); else ctx.grp.appendChild(pg);
    info.node = pg;
    const f = this.fills[g.key] && this.fills[g.key][pieceNo];     // material (Material tab): colour, fabric tile
    const mat = f && (typeof f === 'string' ? { color: f } : f);
    const points = poly.map((q) => q[0].toFixed(3) + ',' + q[1].toFixed(3)).join(' ');
    el('polygon', {
      points, fill: mat ? mat.color : `hsl(${hue} 55% 60% / 0.20)`, 'fill-opacity': mat ? 0.9 : 1, stroke: 'none', class: 'pat-fill',
    }, pg);
    if (mat && mat.tex) {
      el('polygon', {
        points, fill: `url(#${this._fabricPattern(mat.tex, mat.size)})`, stroke: 'none', 'pointer-events': 'none',
        style: 'mix-blend-mode:multiply',
      }, pg);
    }
    const decals = this.decals.filter((d) => d.key === g.key && d.piece === pieceNo);
    if (decals.length) {
      const id = `pat-clip-${gi}-${pieceNo}`;
      el('polygon', { points }, el('clipPath', { id }, pg));
      const dg = el('g', { 'clip-path': `url(#${id})` }, pg);
      for (const d of decals) {
        el('image', {
          href: d.url, x: -0.5, y: -d.ar / 2, width: 1, height: d.ar, preserveAspectRatio: 'none', opacity: d.opacity, class: 'pat-decal',
          'data-decal': d.id, transform: this._decalTransform(d, ax, ay),
        }, dg);
      }
    }
    const mesh = !preview && this.opts.mesh && this.meshes ? this.meshes[g.key] : null;
    if (mesh && mesh.byPiece[pieceNo]) {
      // triangulated mesh of the piece (same transform as the outline): one path of closed triangles
      const { uv, tris } = mesh, ids = mesh.byPiece[pieceNo];
      const d = [];
      for (let k = 0; k < ids.length; k++) {
        const t = ids[k] * 3;
        for (let c = 0; c < 3; c++) {
          const v = tris[t + c];
          d.push((c ? 'L' : 'M') + (ax + uv[2 * v]).toFixed(2) + ' ' + (ay - uv[2 * v + 1]).toFixed(2));
        }
        d.push('Z');
      }
      el('path', {
        d: d.join(''), fill: 'none', stroke: `hsl(${hue} 40% 78% / 0.55)`, 'stroke-width': 0.6, 'vector-effect': 'non-scaling-stroke',
        'stroke-linejoin': 'round', 'pointer-events': 'none',
      }, pg);
    }
    const rq = !preview && this.opts.retopo && this.retopos ? this.retopos[g.key] : null;
    if (rq && rq.byPiece[pieceNo]) {
      // retopo quad layout of the piece, one filled path per patch (colour = patch), same transform as the outline
      const { uv, quads, patch } = rq, ids = rq.byPiece[pieceNo], byPatch = new Map();
      for (let k = 0; k < ids.length; k++) {
        const q = ids[k], pa = patch[q];
        let d = byPatch.get(pa);
        if (d === undefined) byPatch.set(pa, d = []);
        for (let c = 0; c < 4; c++) {
          const v = quads[4 * q + c];
          d.push((c ? 'L' : 'M') + (ax + uv[2 * v]).toFixed(2) + ' ' + (ay - uv[2 * v + 1]).toFixed(2));
        }
        d.push('Z');
      }
      for (const [pa, d] of byPatch) {
        el('path', {
          d: d.join(''), fill: `hsl(${((pa * 0.618) % 1) * 360} 65% 65% / 0.8)`, stroke: '#1b1e25', 'stroke-width': 0.8,
          'vector-effect': 'non-scaling-stroke', 'stroke-linejoin': 'round', 'pointer-events': 'none',
        }, pg);
      }
    }
    // fold lines (not moved by shape edits)
    for (const f of p.folds) {
      el('polyline', {
        points: f.pts.map((q) => T(q).map((n) => n.toFixed(3)).join(',')).join(' '), fill: 'none',
        stroke: f.gated ? '#ffd27a' : '#f4f4f4', 'stroke-width': 1.1, 'stroke-dasharray': '5 4', 'vector-effect': 'non-scaling-stroke', opacity: 0.85,
      }, pg);
    }
    const n = poly.length;
    const editable = this.editing && this._editTarget(info, p);
    for (const e of p.edges) {
      const pts = [];
      for (let i = e.start; i <= e.end; i++) pts.push(poly[i % n]);
      const pd = pts.map((q) => q[0].toFixed(3) + ',' + q[1].toFixed(3)).join(' ');
      const si = edgeSeam.get(p.id + ':' + e.index);
      el('polyline', {
        points: pd, fill: 'none', 'stroke-linejoin': 'round', 'vector-effect': 'non-scaling-stroke',
        stroke: `hsl(${hue} 45% ${e.index % 2 ? 42 : 66}%)`, 'stroke-width': 1.6,
      }, pg);
      const seamOn = si !== undefined && this.opts.seams;
      if (seamOn) {
        const s = seams[si];
        const col = `hsl(${seamHue(si)} 85% 62%)`;
        const hl = el('polyline', {
          points: pd, fill: 'none', 'vector-effect': 'non-scaling-stroke', stroke: col, 'stroke-width': 3.4, opacity: 0.9,
          'stroke-linecap': 'round', 'stroke-dasharray': s.tack ? '2 5' : '', class: 'pat-seam', 'data-seam': gi + ':' + si,
        }, pg);
        this._regSeam(gi + ':' + si, hl);
      }
      if (seamOn || editable) {
        // wide invisible hit line: seam hover, and in edit mode grab / double-click the edge
        const hit = el('polyline', { points: pd, fill: 'none', 'vector-effect': 'non-scaling-stroke', stroke: 'transparent', 'stroke-width': 12 }, pg);
        if (seamOn) hit.setAttribute('data-seam', gi + ':' + si);
        if (editable) { hit.setAttribute('data-edge', gi + '|' + pieceNo + '|' + e.index); hit.classList.add('pat-edgehit'); }
      }
      // labels: edge index inside, seam number outside (pattern-space offsets, then flipped)
      const mid = polyMid(pts);
      // pts are in screen-like space (y down): a y-up CCW outline is clockwise on screen and its outward normal is (-ty, tx)
      const nx = -mid.ty, ny = mid.tx;
      if (this.opts.edges) {
        const lb = el('text', { x: (mid.x - nx * 2.0).toFixed(2), y: (mid.y - ny * 2.0).toFixed(2), class: 'pat-lbl pat-edge', 'text-anchor': 'middle', 'dominant-baseline': 'middle' }, pg);
        lb.textContent = String(e.index);
      }
      if (seamOn) {
        const lb = el('text', {
          x: (mid.x + nx * 2.6).toFixed(2), y: (mid.y + ny * 2.6).toFixed(2), class: 'pat-lbl pat-seamno', 'text-anchor': 'middle', 'dominant-baseline': 'middle',
          fill: `hsl(${seamHue(si)} 85% 68%)`, 'data-seam': gi + ':' + si,
        }, pg);
        lb.textContent = 'S' + si;
        this._regSeam(gi + ':' + si, lb);
      }
    }
    const b = p.bbox;
    const nm = el('text', { x: ax + (b[0] + b[2]) / 2, y: ay - (b[1] + b[3]) / 2, class: 'pat-name', 'text-anchor': 'middle', 'dominant-baseline': 'middle' }, pg);
    const pe = g.edits && g.edits[p.mirror_of || p.id];
    nm.textContent = p.name + (p.mirror_of ? ' (mirror)' : '') + (pe ? ' *' : '');
    if (editable) this._drawHandles(info, p);
    if (!preview && this.opts.gears && this.onGear) {
      // settings button at the top right corner of the piece (a mirror shares its source's settings)
      const src = p.mirror_of || p.id, lit = !!(this.gearMarks[g.key] && this.gearMarks[g.key][src]);
      const gr = el('g', { class: 'pat-gear' + (lit ? ' lit' : ''), 'data-gear': g.key + '|' + src }, this.gearG);
      el('circle', { r: 9 }, gr);
      const tx = el('text', { 'text-anchor': 'middle', 'dominant-baseline': 'central' }, gr);
      tx.textContent = '⚙';
      const ti = el('title', {}, gr);
      ti.textContent = `${p.name}: game mesh settings` + (p.mirror_of ? ` (shared with ${p.mirror_of})` : '') + (lit ? ' (own settings)' : '');
      const gear = { el: gr, x: ax + b[2], y: ay - b[3] };
      this.gears.push(gear);
      this._placeGear(gear);
    }
    return pg;
  }

  _drawHandles(info, p) {
    const key = info.ctx.gi + '|' + info.pieceNo;
    for (const h of this.handles.get(key) || []) h.el.remove();
    const tg = this._editTarget(info, p), list = [];
    p.control.forEach((c, k) => {
      const [x, y] = asXY(c.p);
      const sk = tg.map(k);
      const selected = this.sel && this.sel.gkey === info.ctx.g.key && this.sel.id === tg.id && this.sel.k === sk;
      const attrs = { class: 'pat-h' + (c.corner ? ' corner' : '') + (selected ? ' sel' : ''), 'data-h': key + '|' + k };
      const h = c.corner ? el('rect', { ...attrs, width: 2 * HANDLE, height: 2 * HANDLE }, this.handleG)
        : el('circle', { ...attrs, r: HANDLE }, this.handleG);
      list.push({ el: h, x: info.ax + x, y: info.ay - y, corner: c.corner });
    });
    this.handles.set(key, list);
    this._placeHandles(list);
  }

  _placeHandles(list) {
    for (const h of list) {
      const sx = this.px + this.k * h.x, sy = this.py + this.k * h.y;
      if (h.corner) { h.el.setAttribute('x', sx - HANDLE); h.el.setAttribute('y', sy - HANDLE); }
      else { h.el.setAttribute('cx', sx); h.el.setAttribute('cy', sy); }
    }
  }

  _placeGear(gr) {
    gr.el.setAttribute('transform', `translate(${(this.px + this.k * gr.x - 4).toFixed(1)} ${(this.py + this.k * gr.y + 4).toFixed(1)})`);
  }

  _regSeam(key, node) {
    if (!this.seamEls.has(key)) this.seamEls.set(key, []);
    this.seamEls.get(key).push(node);
  }

  _hover(key, ev) {
    for (const [k, nodes] of this.seamEls) for (const nd of nodes) nd.classList.toggle('hl', k === key);
    if (!key) { this.tip.hidden = true; return; }
    const s = this._seamData[key];
    if (!s) return;
    this._tip(ev, `<b>seam S${s.index}</b>${s.tack ? ' (tack)' : ''}${s.gather ? ' (eased)' : ''}<br>` +
      `${s.a} e${s.ea}: <b>${s.len_a.toFixed(2)}</b> cm<br>${s.b} e${s.eb}: <b>${s.len_b.toFixed(2)}</b> cm<br>` +
      `diff ${s.diff_cm.toFixed(2)} cm (${s.diff_pct.toFixed(2)}%)`);
  }

  _tip(ev, html) {
    const r = this.box.getBoundingClientRect();
    this.tip.hidden = false;
    this.tip.style.left = Math.min(ev.clientX - r.left + 14, r.width - 250) + 'px';
    this.tip.style.top = Math.min(ev.clientY - r.top + 14, r.height - 70) + 'px';
    this.tip.innerHTML = html;
  }

  // ---------------------------------------------------------------------------------------------- editing
  /**
   * What an edit of piece `p` changes: the source piece (a mirror edits its source) with its edit info, and the
   * mapping of p's control indices / x direction onto the source. null when the piece cannot be edited.
   */
  _editTarget(info, p) {
    const g = info.ctx.g, id = p.mirror_of || p.id;
    const ei = g.ctrlSrc && g.ctrlSrc[id];
    if (!ei || !this.onEdit) return null;
    const N = p.control.length, flip = !!p.mirror_of && !p.same_side;
    return { g, id, ei, sx: flip ? -1 : 1, map: (k) => (flip ? (N - k) % N : k) };
  }

  _select(sel) {
    this.sel = sel;
    for (const [key, list] of this.handles) {
      const info = this.pieces.get(key);
      const tg = info && this._editTarget(info, info.p);
      list.forEach((h, k) => h.el.classList.toggle('sel', !!(sel && tg && sel.gkey === tg.g.key && sel.id === tg.id && sel.k === tg.map(k))));
    }
    if (this.onSelect) this.onSelect(sel ? sel.gkey : null, sel ? sel.id : null);
  }

  /** Pieces drawn from source `id` of garment row gi (the source and its mirrors): [[pieceKey, info]]. */
  _family(gi, id) {
    const out = [];
    for (const [key, info] of this.pieces) if (info.ctx.gi === gi && (info.p.id === id || info.p.mirror_of === id)) out.push([key, info]);
    return out;
  }

  /** Live preview of moving source control points `set` by `d` (source piece space): redraws the family. */
  _preview(gi, tg, set, d) {
    const lens = new Map();
    for (const [, info] of this._family(gi, tg.id)) {
      const t = this._editTarget(info, info.p);
      const control = info.p.control.map((c, k) => {
        const [x, y] = asXY(c.p);
        return set.has(t.map(k)) ? { p: [x + t.sx * d[0], y + d[1]], corner: c.corner } : { p: [x, y], corner: c.corner };
      });
      const o = outlineOf(control);
      const pv = { ...info.p, control, polygon: o.polygon, edges: o.edges };
      this._drawPiece(info, pv, true);
      for (const e of o.edges) lens.set(info.p.id + ':' + e.index, e.length);
    }
    return lens;
  }

  /** Tip text while dragging: the lengths of the seams touching the changed edges. */
  _dragTip(ev, gi, lens) {
    const seams = this.garments[gi].outline.seams, rows = [];
    for (const s of seams) {
      const ka = s.a + ':' + s.ea, kb = s.b + ':' + s.eb;
      if (!lens.has(ka) && !lens.has(kb)) continue;
      const la = lens.get(ka) ?? s.len_a, lb = lens.get(kb) ?? s.len_b;
      if (Math.abs(la - s.len_a) < 1e-4 && Math.abs(lb - s.len_b) < 1e-4) continue;
      const pct = Math.abs(la - lb) / Math.max(la, lb, 1e-6) * 100;
      rows.push(`S${s.index}: <b>${la.toFixed(2)}</b> / <b>${lb.toFixed(2)}</b> cm (${pct.toFixed(1)}%${s.gather ? ', eased' : ''})`);
    }
    if (rows.length) this._tip(ev, rows.join('<br>')); else this.tip.hidden = true;
  }

  /** Edit record of source piece `tg.id` after moving its control points `set` by `d` (everything else stays put). */
  _moveEdit(tg, set, d) {
    const pe = structuredClone((tg.g.edits && tg.g.edits[tg.id]) || {});
    pe.moves ||= {}; pe.del ||= []; pe.ins ||= [];
    const { src, base } = tg.ei, n = base.length, dm = new Map();
    for (const k of set) {
      const c = src[k];
      if (c === undefined || c < 0) continue;
      const m = pe.moves[c] || [0, 0];
      pe.moves[c] = [m[0] + d[0], m[1] + d[1]];
      dm.set(c, d);
    }
    // an insert sits between two generated points: undo what their moves did to it, unless it was dragged itself
    pe.ins.forEach((s, j) => {
      const da = dm.get(s.after) || [0, 0], db = dm.get((s.after + 1) % n) || [0, 0];
      const want = set.has(src.indexOf(-j - 1)) ? d : [0, 0];
      const off = s.off || [0, 0];
      s.off = [off[0] + want[0] - ((1 - s.u) * da[0] + s.u * db[0]), off[1] + want[1] - ((1 - s.u) * da[1] + s.u * db[1])];
    });
    for (const c in pe.moves) if (Math.hypot(pe.moves[c][0], pe.moves[c][1]) < 1e-5) delete pe.moves[c];
    return pe;
  }

  /** Edit record with a new curve point at q (source space) between source control points a and a + 1. */
  _insertEdit(tg, a, q) {
    const pe = structuredClone((tg.g.edits && tg.g.edits[tg.id]) || {});
    pe.moves ||= {}; pe.del ||= []; pe.ins ||= [];
    const { src, base } = tg.ei, N = src.length, n = base.length;
    const ca = src[a], cb = src[(a + 1) % N];
    const after = ca >= 0 ? ca : pe.ins[-ca - 1].after;
    const ulo = ca >= 0 ? 0 : pe.ins[-ca - 1].u;
    const uhi = cb < 0 && pe.ins[-cb - 1].after === after ? pe.ins[-cb - 1].u : 1;
    const A = base[after], B = base[(after + 1) % n];
    const dx = B[0] - A[0], dy = B[1] - A[1], l2 = dx * dx + dy * dy;
    let u = l2 > 1e-12 ? ((q[0] - A[0]) * dx + (q[1] - A[1]) * dy) / l2 : 0.5;
    const eps = Math.min(1e-3, (uhi - ulo) / 4);
    u = uhi - ulo > 2e-6 ? Math.min(uhi - eps, Math.max(ulo + eps, u)) : (ulo + uhi) / 2;
    pe.ins.push({ after, u, off: [q[0] - (A[0] + u * dx), q[1] - (A[1] + u * dy)] });
    return pe;
  }

  /** Edit record without source control point k (null when it is a corner). */
  _deleteEdit(tg, k, control) {
    if (control[k].corner) return null;
    const pe = structuredClone((tg.g.edits && tg.g.edits[tg.id]) || {});
    pe.moves ||= {}; pe.del ||= []; pe.ins ||= [];
    const c = tg.ei.src[k];
    if (c >= 0) { if (!pe.del.includes(c)) pe.del.push(c); } else pe.ins.splice(-c - 1, 1);
    return pe;
  }

  _commit(tg, pe) {
    const empty = !Object.keys(pe.moves || {}).length && !(pe.del || []).length && !(pe.ins || []).length;
    this.onEdit(tg.g.key, tg.id, empty ? null : pe);
  }

  /** Source control index + target of handle 'gi|pieceNo|k'. */
  _handleRef(attr) {
    const [gi, pn, k] = attr.split('|').map(Number);
    const info = this.pieces.get(gi + '|' + pn);
    const tg = info && this._editTarget(info, info.p);
    return tg ? { gi, info, tg, k, sk: tg.map(k) } : null;
  }

  /** Source control segment (a, a + 1) of edge 'gi|pieceNo|e' nearest to world point w, and the point on it (source space). */
  _edgeRef(attr, w) {
    const [gi, pn, e] = attr.split('|').map(Number);
    const info = this.pieces.get(gi + '|' + pn);
    const tg = info && this._editTarget(info, info.p);
    if (!tg) return null;
    const p = info.p, edge = p.edges[e], poly = p.polygon, n = poly.length;
    const q = [w[0] - info.ax, info.ay - w[1]];   // piece space
    let best = Infinity, bi = edge.start, bp = q;
    for (let i = edge.start; i < edge.end; i++) {
      const A = asXY(poly[i]), B = asXY(poly[(i + 1) % n]);
      const dx = B[0] - A[0], dy = B[1] - A[1], l2 = dx * dx + dy * dy;
      const t = l2 > 1e-12 ? Math.max(0, Math.min(1, ((q[0] - A[0]) * dx + (q[1] - A[1]) * dy) / l2)) : 0;
      const P = [A[0] + t * dx, A[1] + t * dy], dd = Math.hypot(P[0] - q[0], P[1] - q[1]);
      if (dd < best) { best = dd; bi = i; bp = P; }
    }
    const ids = edgeCtrl(p.control)[e];
    const j = ids.length <= 2 ? 0 : Math.min(ids.length - 2, Math.floor((bi - edge.start) / SAMPLES));
    // displayed segment (ids[j], ids[j+1]); on a flipped mirror it runs backwards on the source
    const ka = ids[j], kb = ids[j + 1];
    const a = tg.sx < 0 ? tg.map(kb) : tg.map(ka);
    return { gi, info, tg, a, q: [tg.sx * bp[0], bp[1]], ids, e };
  }

  /** World point (pattern-view coordinates, y down) under a pointer event. */
  _world(ev) {
    const r = this.svg.getBoundingClientRect();
    return [(ev.clientX - r.left - this.px) / this.k, (ev.clientY - r.top - this.py) / this.k];
  }

  // ---------------------------------------------------------------------------------------------- pan / zoom
  _applyView() {
    this.world.setAttribute('transform', `translate(${this.px} ${this.py}) scale(${this.k})`);
    this.svg.style.setProperty('--k', this.k);
    for (const list of this.handles.values()) this._placeHandles(list);
    for (const gr of this.gears || []) this._placeGear(gr);
    this._decalFrame();
    const r = this.svg.getBoundingClientRect();
    const x0 = 16, y0 = r.height - 20, len = 10 * this.k;
    this.scaleLine.setAttribute('x1', x0); this.scaleLine.setAttribute('x2', x0 + len);
    this.scaleLine.setAttribute('y1', y0); this.scaleLine.setAttribute('y2', y0);
    for (const [t, x] of [[this.scaleTickA, x0], [this.scaleTickB, x0 + len]]) {
      t.setAttribute('x1', x); t.setAttribute('x2', x); t.setAttribute('y1', y0 - 4); t.setAttribute('y2', y0 + 4);
    }
    this.scaleText.setAttribute('x', x0); this.scaleText.setAttribute('y', y0 - 8);
  }

  _bind() {
    const svg = this.svg;
    svg.addEventListener('wheel', (ev) => {
      ev.preventDefault();
      const r = svg.getBoundingClientRect();
      const mx = ev.clientX - r.left, my = ev.clientY - r.top;
      const f = Math.exp(-ev.deltaY * 0.0015);
      const k2 = Math.min(60, Math.max(0.2, this.k * f));
      this.px = mx - (mx - this.px) * (k2 / this.k);
      this.py = my - (my - this.py) * (k2 / this.k);
      this.k = k2; this.userMoved = true;
      this._applyView();
    }, { passive: false });
    svg.addEventListener('pointerdown', (ev) => {
      if (ev.button !== 0) return;
      const gear = ev.target.closest ? ev.target.closest('[data-gear]') : null;
      if (gear && this.onGear) {
        const a = gear.getAttribute('data-gear'), i = a.lastIndexOf('|');
        this.onGear(a.slice(0, i), a.slice(i + 1), ev);
        return;
      }
      this._downTarget = ev.target;   // pointer capture retargets click / dblclick to the svg
      const pc =ev.target.closest ? ev.target.closest('[data-piece]') : null;
      const d = { x: ev.clientX, y: ev.clientY, px: this.px, py: this.py, piece: pc ? pc.getAttribute('data-piece') : null, moved: false };
      if (this.editing) {
        const h = ev.target.closest('[data-h]'), eg = h ? null : ev.target.closest('[data-edge]');
        if (h) {
          const ref = this._handleRef(h.getAttribute('data-h'));
          if (ref) {
            Object.assign(d, { kind: 'pt', ref, set: new Set([ref.sk]) });
            this._select({ gkey: ref.tg.g.key, id: ref.tg.id, k: ref.sk });
          }
        } else if (eg) {
          const ref = this._edgeRef(eg.getAttribute('data-edge'), this._world(ev));
          if (ref) {
            Object.assign(d, { kind: 'edge', ref, set: new Set(ref.ids.map((k) => ref.tg.map(k))) });
            this._select({ gkey: ref.tg.g.key, id: ref.tg.id, k: -1 });
          }
        }
      } else if (this.picking && !this.placing) {
        const h = ev.target.closest('[data-dh]'), c = h ? null : ev.target.closest('[data-decal]');
        const id = h ? this.selDecal : c ? +c.getAttribute('data-decal') : null;
        const decal = id == null ? null : this.decals.find((x) => x.id === id);
        if (decal) {
          Object.assign(d, { decal, start: { ...decal }, mode: h ? h.getAttribute('data-dh') : 'move', w0: this._world(ev) });
          if (this.selDecal !== id) { this.selDecal = id; this._decalFrame(); }
        }
      }
      this.drag = d;
      svg.setPointerCapture(ev.pointerId);
    });
    svg.addEventListener('pointermove', (ev) => {
      const d = this.drag;
      if (d) {
        const sx = ev.clientX - d.x, sy = ev.clientY - d.y;
        if (!d.moved && Math.hypot(sx, sy) < 3) return;
        d.moved = true;
        if (d.decal) { this._dragDecal(d, ev); return; }
        if (d.kind) {
          // screen delta -> pattern cm (y up); Shift keeps the dominant axis only; mirrors move their source mirrored
          let dx = sx / this.k, dy = -sy / this.k;
          if (ev.shiftKey) { if (Math.abs(dx) > Math.abs(dy)) dy = 0; else dx = 0; }
          d.delta = [d.ref.tg.sx * dx, dy];
          const lens = this._preview(d.ref.gi, d.ref.tg, d.set, d.delta);
          this._dragTip(ev, d.ref.gi, lens);
          return;
        }
        this.px = d.px + sx; this.py = d.py + sy;
        this.userMoved = true; this._applyView();
        return;
      }
      const t = ev.target.closest ? ev.target.closest('[data-seam]') : null;
      this._hover(t ? t.getAttribute('data-seam') : null, ev);
    });
    const end = () => { this.drag = null; };
    svg.addEventListener('pointerup', (ev) => {
      const d = this.drag;
      if (d && d.decal) {
        if (d.moved) this._dropDecal(d, ev);
        this.onDecalSelect?.(d.decal.id);
      } else if (d && d.kind && d.moved && d.delta) {
        this.tip.hidden = true;
        this._commit(d.ref.tg, this._moveEdit(d.ref.tg, d.set, d.delta));
      } else if (d && this.editing && !d.kind && !d.moved && this.sel) {
        this._select(null);   // a click on empty space / a piece body drops the selection
      } else if (d && this.picking && d.piece && this.onPick && !d.moved && Math.hypot(ev.clientX - d.x, ev.clientY - d.y) < 4) {
        // a click (moved < 4 px) on a piece while picking: fill it
        const i = d.piece.lastIndexOf('|'), key = d.piece.slice(0, i), no = +d.piece.slice(i + 1);
        const info = this._decalPiece({ key, piece: no }), w = this._world(ev);
        this.onPick(key, no, ev, info ? [w[0] - info.ax, info.ay - w[1]] : [0, 0]);
      } else if (d && this.picking && !d.moved && this.selDecal != null) this.onDecalSelect?.(null);   // empty space: deselect
      end();
    });
    svg.addEventListener('pointercancel', () => {
      const d = this.drag;
      if (d && d.decal) Object.assign(d.decal, d.start);
      if (d && (d.kind || d.decal) && d.moved) this._render();   // drop the preview
      end();
    });
    svg.addEventListener('pointerleave', () => { if (!this.drag) this._hover(null); });
    svg.addEventListener('dblclick', (ev) => {
      const tgt = this._downTarget && this._downTarget.isConnected ? this._downTarget : ev.target;
      if (this.editing && tgt.closest) {
        const h = tgt.closest('[data-h]'), eg = h ? null : tgt.closest('[data-edge]');
        if (h) { this._deleteAt(h.getAttribute('data-h')); return; }
        if (eg) {
          const ref = this._edgeRef(eg.getAttribute('data-edge'), this._world(ev));
          if (ref) this._commit(ref.tg, this._insertEdit(ref.tg, ref.a, ref.q));
          return;
        }
      }
      this.fit();
    });
    svg.addEventListener('contextmenu', (ev) => {
      const h = this.editing && ev.target.closest('[data-h]');
      if (h) { ev.preventDefault(); this._deleteAt(h.getAttribute('data-h')); }
    });
    window.addEventListener('keydown', (ev) => {
      if (!this.editing || ev.target.closest('input, select, textarea') || !this.box.offsetParent) return;
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'z') { ev.preventDefault(); if (this.onUndo) this.onUndo(); return; }
      if ((ev.key === 'Delete' || ev.key === 'Backspace') && this.sel && this.sel.k >= 0) {
        ev.preventDefault();
        for (const [key, info] of this.pieces) {
          const tg = this._editTarget(info, info.p);
          if (tg && tg.g.key === this.sel.gkey && tg.id === this.sel.id && !info.p.mirror_of) {
            this._deleteAt(key + '|' + this.sel.k);
            return;
          }
        }
      }
      if (ev.key === 'Escape') this._select(null);
    });
  }

  _deleteAt(attr) {
    const ref = this._handleRef(attr);
    if (!ref) return;
    const src = this._family(ref.gi, ref.tg.id).find(([, i]) => !i.p.mirror_of);
    const control = src ? src[1].p.control : ref.info.p.control;
    const pe = this._deleteEdit(ref.tg, ref.sk, control);
    if (!pe) { this._flash('corners split the seamed edges: they can be moved, not removed'); return; }
    this._select({ gkey: ref.tg.g.key, id: ref.tg.id, k: -1 });
    this._commit(ref.tg, pe);
  }

  _flash(text) {
    const r = this.box.getBoundingClientRect();
    this.tip.hidden = false;
    this.tip.style.left = '12px'; this.tip.style.top = (r.height - 70) + 'px';
    this.tip.textContent = text;
    clearTimeout(this._flashT);
    this._flashT = setTimeout(() => { this.tip.hidden = true; }, 2500);
  }
}

const seamHue = (i) => (i * 137.5 + 20) % 360;
