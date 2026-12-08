// Agent view (agent.html): renders one try of POST /api/agent/try (view=true) as a strip of panes, then sets
// window.agentReady + window.agentSize (or window.agentError) for the screenshot driver (scripts/garment.py).
import * as THREE from 'three';

const q = new URLSearchParams(location.search);
const H = +(q.get('h') || 560);
const PW = Math.round(H * 0.56);                      // 3D pane width
const PATW = Math.round(H * 1.1);                     // pattern pane width
const views = (q.get('views') || 'front,side,back,pattern').split(',');
const strainOn = q.get('strain') === '1';
const SEAM_COLORS = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6', '#9a6324', '#469990', '#800000', '#808000', '#000075'];
let totalW = 0;

function pane(label, w) {
  const d = document.createElement('div');
  d.className = 'pane';
  d.style.width = w + 'px'; d.style.height = H + 'px';
  const s = document.createElement('span'); s.textContent = label;
  document.getElementById('row').appendChild(d);
  totalW += w + 1;
  return { d, s };
}

function strainRgb(s) {                               // 0 -> grey-blue, 4 % -> yellow, >= 10 % -> red
  const t = Math.min(1, Math.max(0, s / 0.10));
  return t < 0.4 ? [0.55 + t, 0.6 + t * 0.8, 0.75 - t] : [1, 0.92 - (t - 0.4) * 1.4, 0.35 - (t - 0.4) * 0.5];
}

function scene3d(sc) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xffffff);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8a8a, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  scene.add(sun);
  const geo = (pos, tris) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setIndex(tris);
    g.computeVertexNormals();
    return g;
  };
  scene.add(new THREE.Mesh(geo(sc.body.pos, sc.body.tris), new THREE.MeshStandardMaterial({ color: 0xd9c3ad, roughness: 0.8 })));
  const cg = geo(sc.cloth.pos, sc.cloth.tris);
  const n = sc.cloth.gid.length, col = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const c = strainOn ? strainRgb(sc.cloth.strain[i]) : sc.cloth.colors[sc.cloth.gid[i]];
    col.set([c[0], c[1], c[2]], i * 3);
  }
  cg.setAttribute('color', new THREE.BufferAttribute(col, 3));
  // helper pieces (clear straps): their triangles in a second group, see-through
  const hv = sc.cloth.helper || [], tr = sc.cloth.tris, solid = [], clear = [];
  for (let t = 0; t < tr.length; t += 3) (hv[tr[t]] ? clear : solid).push(tr[t], tr[t + 1], tr[t + 2]);
  cg.setIndex([...solid, ...clear]);
  cg.addGroup(0, solid.length, 0);
  cg.addGroup(solid.length, clear.length, 1);
  scene.add(new THREE.Mesh(cg, [
    new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9, side: THREE.DoubleSide }),
    new THREE.MeshStandardMaterial({ color: 0x8fc8ff, roughness: 0.15, transparent: true, opacity: 0.45, depthWrite: false, side: THREE.DoubleSide }),
  ]));
  // landmark levels: faint lines across the view (bust, waist, hip, knee)
  const lm = new THREE.LineBasicMaterial({ color: 0x9999cc, transparent: true, opacity: 0.5 });
  for (const k of ['bust', 'waist', 'hip', 'knee_L']) {
    const y = sc.levels[k];
    if (y === undefined) continue;
    const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-1, y, 0), new THREE.Vector3(1, y, 0)]);
    const a = new THREE.Line(g, lm), b = new THREE.Line(g, lm);
    b.rotation.y = Math.PI / 2;
    scene.add(a, b);
  }
  cg.computeBoundingBox();
  return { scene, sun, box: cg.boundingBox };
}

function render3d(sc, list) {
  const { scene, sun, box } = scene3d(sc);
  const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
  const half = Math.max(size.y * 0.62, Math.max(size.x, size.z) * 0.62 * H / PW, 0.15);
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1);
  renderer.setSize(PW, H);
  const dirs = { front: [0, 0, 1], side: [1, 0, 0], back: [0, 0, -1], left: [-1, 0, 0] };
  for (const v of list) {
    const p = pane(v, PW);
    const cam = new THREE.OrthographicCamera(-half * PW / H, half * PW / H, half, -half, 0.01, 10);
    const d = dirs[v];
    cam.position.set(c.x + d[0] * 3, c.y + 0.05, c.z + d[2] * 3);
    cam.lookAt(c.x, c.y, c.z);
    sun.position.set(cam.position.x + 1, cam.position.y + 2, cam.position.z);
    renderer.render(scene, cam);
    const img = document.createElement('img');
    img.src = renderer.domElement.toDataURL('image/png');
    img.width = PW; img.height = H;
    p.d.appendChild(img); p.d.appendChild(p.s);
  }
  renderer.dispose();
}

function edgeMids(piece) {
  // edge k = corner k -> corner k + 1 through the smooth points between them (crates/tailor-pattern/src/model.rs)
  const pts = piece.control, corners = [];
  pts.forEach((p, i) => { if (p.corner) corners.push(i); });
  if (!corners.length) corners.push(0);
  return corners.map((a, k) => {
    const b = corners[(k + 1) % corners.length];
    const run = [];
    for (let i = a; ; i = (i + 1) % pts.length) { run.push(pts[i].p); if (i === b || run.length > pts.length) break; }
    if (run.length > 2) return run[Math.floor(run.length / 2)];
    return [(run[0][0] + run[run.length - 1][0]) / 2, (run[0][1] + run[run.length - 1][1]) / 2];
  });
}

/** Shelf packing of boxes {w, h} into rows of width W (gap g): sets x, y; returns the total height. */
function pack(items, W, g) {
  let x = 0, y = 0, rowH = 0;
  for (const it of items) {
    if (x > 0 && x + it.w > W) { x = 0; y += rowH + g; rowH = 0; }
    it.x = x; it.y = y; x += it.w + g; rowH = Math.max(rowH, it.h);
  }
  return y + rowH;
}

function renderPattern(sc) {
  const p = pane('pattern: edge numbers, seams share a colour (dashed = gathered)', PATW);
  const cv = document.createElement('canvas');
  cv.width = PATW; cv.height = H;
  p.d.appendChild(cv); p.d.appendChild(p.s);
  const ctx = cv.getContext('2d');
  // every piece in its own box (pattern cm), packed in rows; the row width giving the largest scale wins
  const items = [];
  sc.patterns.forEach((pat, gi) => {
    for (const pc of pat.outline.pieces) {
      const xs = pc.polygon.map((v) => v[0]), ys = pc.polygon.map((v) => v[1]);
      const x0 = Math.min(...xs), y0 = Math.min(...ys);
      items.push({ gi, pc, x0, y0, w: Math.max(...xs) - x0, h: Math.max(...ys) - y0 });
    }
  });
  items.sort((a, b) => b.h - a.h);
  const m = 24, top = 30, G = 6, aw = PATW - 2 * m, ah = H - top - m - 14;
  const maxW = Math.max(...items.map((i) => i.w)), sumW = items.reduce((s, i) => s + i.w + G, 0);
  let best = null;
  for (let k = 0; k <= 24; k++) {
    const W = maxW + (sumW - maxW) * k / 24;
    const hh = pack(items, W, G);
    const realW = Math.max(...items.map((i) => i.x + i.w));
    const s = Math.min(aw / realW, ah / hh);
    if (!best || s > best.s) best = { W, s };
  }
  pack(items, best.W, G);
  const s = best.s;
  const at = new Map();                             // "gi|piece id" -> item
  for (const it of items) at.set(it.gi + '|' + it.pc.id, it);
  const X = (it, x) => m + (it.x + x - it.x0) * s;
  const Y = (it, y) => top + (it.y + it.h - (y - it.y0)) * s;   // y up in pattern space
  const path = (it, poly) => {
    ctx.beginPath();
    poly.forEach(([x, y], i) => (i ? ctx.lineTo(X(it, x), Y(it, y)) : ctx.moveTo(X(it, x), Y(it, y))));
  };
  ctx.lineJoin = 'round';
  for (const it of items) {
    const col = sc.patterns[it.gi].outline.color || [0.8, 0.8, 0.8];
    path(it, it.pc.polygon);
    ctx.closePath();
    ctx.fillStyle = `rgba(${col.map((c) => Math.round(c * 255)).join(',')},0.35)`;
    ctx.fill();
    ctx.strokeStyle = '#333'; ctx.lineWidth = 1; ctx.setLineDash(it.pc.mirror_of ? [4, 3] : []);
    ctx.stroke();
  }
  let seamNo = 0;
  sc.patterns.forEach((pat, gi) => {
    for (const sm of pat.outline.seams) {
      ctx.strokeStyle = SEAM_COLORS[seamNo++ % SEAM_COLORS.length];
      ctx.lineWidth = 3; ctx.setLineDash(sm.gather ? [5, 3] : []);
      for (const [pid, poly] of [[sm.a, sm.poly_a], [sm.b, sm.poly_b]]) {
        const it = at.get(gi + '|' + pid);
        if (it && poly) { path(it, poly); ctx.stroke(); }
      }
    }
  });
  ctx.setLineDash([]);
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  for (const it of items) {
    ctx.font = '11px system-ui';
    edgeMids(it.pc).forEach(([x, y], k) => {
      const px = X(it, x), py = Y(it, y);
      ctx.fillStyle = 'rgba(255,255,255,0.85)'; ctx.fillRect(px - 7, py - 7, 14, 14);
      ctx.fillStyle = '#000'; ctx.fillText(String(k), px, py);
    });
    ctx.font = 'bold 12px system-ui'; ctx.fillStyle = '#222';
    const thin = it.h * s < 30;                     // bands, cuffs: name above the piece, clear of the edge numbers
    ctx.fillText(it.pc.id + (it.pc.mirror_of ? ' (mirror)' : ''), X(it, it.x0 + it.w / 2),
      thin ? Y(it, it.y0 + it.h) - 12 : Y(it, it.y0 + it.h / 2));
  }
  ctx.textAlign = 'left'; ctx.font = '11px system-ui'; ctx.fillStyle = '#555';
  ctx.fillText(sc.patterns.map((pt) => pt.label).join(' + '), m, H - 8);
  ctx.fillRect(PATW - m - 10 * s, 22, 10 * s, 2);
  ctx.fillText('10 cm', PATW - m - 10 * s, 32);
}

async function main() {
  const t = q.get('t');
  const r = await fetch('/api/agent/scene/' + encodeURIComponent(t));
  if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
  const sc = await r.json();
  const v3 = views.filter((v) => v !== 'pattern');
  if (v3.length) render3d(sc, v3);
  if (views.includes('pattern')) renderPattern(sc);
  window.agentSize = [totalW, H];
  window.agentReady = true;
}

main().catch((e) => { document.getElementById('err').textContent = String(e.stack || e); window.agentError = String(e); });
