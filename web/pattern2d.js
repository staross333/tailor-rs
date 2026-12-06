// 2D pattern view: SVG, pan (drag) / zoom (wheel), pieces shelf-packed per garment.
// Data = the `outline` of /api/pattern (see crates/tailor-pattern/src/outline.rs). Pattern space is cm, y up.

const NS = 'http://www.w3.org/2000/svg';
const GAP = 6, GARMENT_GAP = 16, SHELF_W = 260, TITLE_H = 7;
const HUES = [210, 35, 130, 300];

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

export class PatternView {
  constructor(container) {
    this.box = container;
    this.seamEls = new Map();   // hover can fire before the first _render
    this._seamData = {};
    this.svg = el('svg', { class: 'pat-svg' }, container);
    const defs = el('defs', {}, this.svg);
    const g1 = el('pattern', { id: 'grid10', width: 10, height: 10, patternUnits: 'userSpaceOnUse' }, defs);
    el('path', { d: 'M10 0H0V10', class: 'pat-g1', fill: 'none', stroke: '#2a2e37', 'stroke-width': 0.08 }, g1);
    const g5 = el('pattern', { id: 'grid50', width: 50, height: 50, patternUnits: 'userSpaceOnUse' }, defs);
    el('path', { d: 'M50 0H0V50', class: 'pat-g5', fill: 'none', stroke: '#3a3f4a', 'stroke-width': 0.18 }, g5);
    this.world = el('g', { id: 'pat-world' }, this.svg);
    this.gridG = el('g', {}, this.world);
    el('rect', { x: -400, y: -400, width: 1600, height: 1600, fill: 'url(#grid10)' }, this.gridG);
    el('rect', { x: -400, y: -400, width: 1600, height: 1600, fill: 'url(#grid50)' }, this.gridG);
    this.content = el('g', {}, this.world);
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
    this.opts = { edges: true, seams: true, grid: true, mesh: false, retopo: false };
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
    this._render();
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

  /** garments: [{key, label, slot, outline, validation}] */
  setGarments(list) {
    this.garments = list;
    const key = list.map((g) => g.key).join('|');
    this._render();
    if (key !== this.lastKey || !this.userMoved) { this.lastKey = key; this.fit(); }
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
        placed.push({ p, ox: x, oy: y });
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
    this.seamEls = new Map();
    this._seamData = {};
    const lay = this._layout();
    lay.forEach((row, gi) => this._drawGarment(c, row, gi));
  }

  _drawGarment(parent, row, gi) {
    const g = row.title.g, hue = HUES[gi % HUES.length];
    const grp = el('g', {}, parent);
    const v = g.validation;
    const t = el('text', { x: 0, y: row.title.y + 4, class: 'pat-title', fill: `hsl(${hue} 70% 75%)` }, grp);
    t.textContent = `${g.label}   ${v.ok ? '✓ valid' : '✗ ' + v.issues.length + ' issue(s)'}   seam diff max ${v.max_seam_diff_pct.toFixed(2)}%` +
      (v.max_gather_diff_pct > 0 ? ` (eased ${v.max_gather_diff_pct.toFixed(1)}%)` : '');
    const seams = g.outline.seams;
    const seamHue = (i) => (i * 137.5 + 20) % 360;
    // (piece, edge) -> seam index
    const edgeSeam = new Map();
    seams.forEach((s, i) => { edgeSeam.set(s.a + ':' + s.ea, i); edgeSeam.set(s.b + ':' + s.eb, i); });

    const mesh = this.opts.mesh && this.meshes ? this.meshes[g.key] : null;
    let pieceNo = -1;
    for (const { p, ox, oy } of row.placed) {
      pieceNo++;
      const minx = p.bbox[0], maxy = p.bbox[3];
      const T = (q) => [ox + (q[0] - minx), oy + (maxy - q[1])];
      const poly = p.polygon.map(T);
      const pg = el('g', { class: 'pat-piece' }, grp);
      el('polygon', {
        points: poly.map((q) => q[0].toFixed(3) + ',' + q[1].toFixed(3)).join(' '),
        fill: `hsl(${hue} 55% 60% / 0.20)`, stroke: 'none',
      }, pg);
      if (mesh && mesh.byPiece[pieceNo]) {
        // triangulated mesh of the piece (same transform as the outline): one path of closed triangles
        const { uv, tris } = mesh, ids = mesh.byPiece[pieceNo];
        const d = [];
        for (let k = 0; k < ids.length; k++) {
          const t = ids[k] * 3;
          for (let c = 0; c < 3; c++) {
            const v = tris[t + c];
            d.push((c ? 'L' : 'M') + (ox + uv[2 * v] - minx).toFixed(2) + ' ' + (oy + maxy - uv[2 * v + 1]).toFixed(2));
          }
          d.push('Z');
        }
        el('path', {
          d: d.join(''), fill: 'none', stroke: `hsl(${hue} 40% 78% / 0.55)`, 'stroke-width': 0.6, 'vector-effect': 'non-scaling-stroke',
          'stroke-linejoin': 'round', 'pointer-events': 'none',
        }, pg);
      }
      const rq = this.opts.retopo && this.retopos ? this.retopos[g.key] : null;
      if (rq && rq.byPiece[pieceNo]) {
        // retopo quad layout of the piece, one filled path per patch (colour = patch), same transform as the outline
        const { uv, quads, patch } = rq, ids = rq.byPiece[pieceNo], byPatch = new Map();
        for (let k = 0; k < ids.length; k++) {
          const q = ids[k], pa = patch[q];
          let d = byPatch.get(pa);
          if (d === undefined) byPatch.set(pa, d = []);
          for (let c = 0; c < 4; c++) {
            const v = quads[4 * q + c];
            d.push((c ? 'L' : 'M') + (ox + uv[2 * v] - minx).toFixed(2) + ' ' + (oy + maxy - uv[2 * v + 1]).toFixed(2));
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
      // fold lines
      for (const f of p.folds) {
        el('polyline', {
          points: f.pts.map((q) => T(q).map((n) => n.toFixed(3)).join(',')).join(' '), fill: 'none',
          stroke: f.gated ? '#ffd27a' : '#f4f4f4', 'stroke-width': 1.1, 'stroke-dasharray': '5 4', 'vector-effect': 'non-scaling-stroke', opacity: 0.85,
        }, pg);
      }
      const n = poly.length;
      for (const e of p.edges) {
        const pts = [];
        for (let i = e.start; i <= e.end; i++) pts.push(poly[i % n]);
        const pd = pts.map((q) => q[0].toFixed(3) + ',' + q[1].toFixed(3)).join(' ');
        const si = edgeSeam.get(p.id + ':' + e.index);
        el('polyline', {
          points: pd, fill: 'none', 'stroke-linejoin': 'round', 'vector-effect': 'non-scaling-stroke',
          stroke: `hsl(${hue} 45% ${e.index % 2 ? 42 : 66}%)`, 'stroke-width': 1.6,
        }, pg);
        if (si !== undefined && this.opts.seams) {
          const s = seams[si];
          const col = `hsl(${seamHue(si)} 85% 62%)`;
          const hl = el('polyline', {
            points: pd, fill: 'none', 'vector-effect': 'non-scaling-stroke', stroke: col, 'stroke-width': 3.4, opacity: 0.9,
            'stroke-linecap': 'round', 'stroke-dasharray': s.tack ? '2 5' : '', class: 'pat-seam', 'data-seam': gi + ':' + si,
          }, pg);
          this._regSeam(gi + ':' + si, hl);
          el('polyline', {
            points: pd, fill: 'none', 'vector-effect': 'non-scaling-stroke', stroke: 'transparent', 'stroke-width': 12, 'data-seam': gi + ':' + si,
          }, pg);
        }
        // labels: edge index inside, seam number outside (pattern-space offsets, then flipped)
        const mid = polyMid(pts);
        // pts are in screen-like space (y down): a y-up CCW outline is clockwise on screen and its outward normal is (-ty, tx)
        const nx = -mid.ty, ny = mid.tx;
        if (this.opts.edges) {
          const lb = el('text', { x: (mid.x - nx * 2.0).toFixed(2), y: (mid.y - ny * 2.0).toFixed(2), class: 'pat-lbl pat-edge', 'text-anchor': 'middle', 'dominant-baseline': 'middle' }, pg);
          lb.textContent = String(e.index);
        }
        if (si !== undefined && this.opts.seams) {
          const lb = el('text', {
            x: (mid.x + nx * 2.6).toFixed(2), y: (mid.y + ny * 2.6).toFixed(2), class: 'pat-lbl pat-seamno', 'text-anchor': 'middle', 'dominant-baseline': 'middle',
            fill: `hsl(${seamHue(si)} 85% 68%)`, 'data-seam': gi + ':' + si,
          }, pg);
          lb.textContent = 'S' + si;
          this._regSeam(gi + ':' + si, lb);
        }
      }
      const b = el('text', { x: ox + (p.bbox[2] - p.bbox[0]) / 2, y: oy + (p.bbox[3] - p.bbox[1]) / 2, class: 'pat-name', 'text-anchor': 'middle', 'dominant-baseline': 'middle' }, pg);
      b.textContent = p.name + (p.mirror_of ? ' (mirror)' : '');
    }
    this._seamData = this._seamData || {};
    seams.forEach((s, i) => { this._seamData[gi + ':' + i] = s; });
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
    const r = this.box.getBoundingClientRect();
    this.tip.hidden = false;
    this.tip.style.left = Math.min(ev.clientX - r.left + 14, r.width - 250) + 'px';
    this.tip.style.top = Math.min(ev.clientY - r.top + 14, r.height - 70) + 'px';
    this.tip.innerHTML = `<b>seam S${s.index}</b>${s.tack ? ' (tack)' : ''}${s.gather ? ' (eased)' : ''}<br>` +
      `${s.a} e${s.ea}: <b>${s.len_a.toFixed(2)}</b> cm<br>${s.b} e${s.eb}: <b>${s.len_b.toFixed(2)}</b> cm<br>` +
      `diff ${s.diff_cm.toFixed(2)} cm (${s.diff_pct.toFixed(2)}%)`;
  }

  // ---------------------------------------------------------------------------------------------- pan / zoom
  _applyView() {
    this.world.setAttribute('transform', `translate(${this.px} ${this.py}) scale(${this.k})`);
    this.svg.style.setProperty('--k', this.k);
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
    let drag = null;
    svg.addEventListener('pointerdown', (ev) => {
      drag = { x: ev.clientX, y: ev.clientY, px: this.px, py: this.py };
      svg.setPointerCapture(ev.pointerId);
    });
    svg.addEventListener('pointermove', (ev) => {
      if (drag) {
        this.px = drag.px + ev.clientX - drag.x; this.py = drag.py + ev.clientY - drag.y;
        this.userMoved = true; this._applyView();
        return;
      }
      const t = ev.target.closest ? ev.target.closest('[data-seam]') : null;
      this._hover(t ? t.getAttribute('data-seam') : null, ev);
    });
    const end = () => { drag = null; };
    svg.addEventListener('pointerup', end);
    svg.addEventListener('pointercancel', end);
    svg.addEventListener('pointerleave', () => this._hover(null));
    svg.addEventListener('dblclick', () => this.fit());
  }
}
