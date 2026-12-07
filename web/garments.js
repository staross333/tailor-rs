// Garments section of the Tailor tab: slot dropdowns, schema-generated sliders, live re-generation, fit to body,
// the 2D pattern view and the M2 checks.
import { PatternView } from '/pattern2d.js';

const $ = (id) => document.getElementById(id);
const SLOTS = [['top', 'Top'], ['bottom', 'Bottom'], ['feet', 'Feet']];
const DEBOUNCE_MS = 50;

const st = {
  presets: [], schema: {}, job: null,
  slots: Object.fromEntries(SLOTS.map(([k]) => [k, {
    preset: '', params: {}, defaults: {}, result: null, fit: null, tight: false, busy: false, pending: null, timer: 0, ui: null,
    edits: {},   // manual shape edits of the 2D view: {piece id: {moves, del, ins}} (crates/tailor-pattern/src/edits.rs)
  }])),
};
let view = null;
const undo = [];   // [{slot, preset, edits}] states before each shape edit
let editSel = null;   // {slot, id}: the piece selected in the 2D editor

// M3 mesh state: build / arrange on the server (debounced), result handed to the 3D view (`Garments.onMesh`) and 2D view
const mesh = { spacing: 1.2, style: 'grid', auto: true, busy: false, again: false, timer: 0, seq: 0, last: null, checkKey: '' };

// milestone checks (CHECKS.md): kept in window.tailorChecks, read them in the browser console
function chk(id, state, text) {
  const all = (window.tailorChecks ||= {});
  all[id] = { ok: state, text: text || all[id]?.text || '' };
}

async function api(path, body) {
  const r = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined);
  if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
  return r.json();
}

// ------------------------------------------------------------------------------------------------ UI
function availablePresets(slot) {
  return st.presets.filter((p) => p.slot === slot);
}

function fillSelect(slot) {
  const s = st.slots[slot], sel = s.ui.sel;
  const list = availablePresets(slot);
  if (s.preset && !list.some((p) => p.id === s.preset)) { s.preset = ''; s.result = null; s.fit = null; }
  sel.innerHTML = '<option value="">(none)</option>' + list.map((p) =>
    `<option value="${p.id}">${p.label}${p.body ? ' (' + p.body + ')' : ''}</option>`).join('');
  sel.value = s.preset;
  renderBody(slot);
}

function buildSlots() {
  const root = $('slots');
  root.innerHTML = '';
  for (const [slot, label] of SLOTS) {
    const d = document.createElement('div');
    d.className = 'slot';
    d.innerHTML = `
      <div class="row"><b style="flex:0 0 56px">${label}</b><select class="sel" style="flex:1;min-width:0"></select></div>
      <div class="slot-body" hidden>
        <div class="row">
          <button class="small fit">Fit to body</button>
          <label class="tightl" hidden style="flex:0 0 auto"><input type="checkbox" class="tight"> tight</label>
          <button class="small reset">Reset</button>
        </div>
        <div class="mut small status"></div>
        <details class="sizes"><summary class="small">Sizes</summary>
          <div class="sliders"></div>
          <details><summary class="mut small">more parameters</summary><div class="sliders adv"></div></details>
        </details>
      </div>`;
    root.appendChild(d);
    const s = st.slots[slot];
    s.ui = {
      root: d, sel: d.querySelector('.sel'), body: d.querySelector('.slot-body'), status: d.querySelector('.status'),
      sliders: d.querySelector('.sliders:not(.adv)'), adv: d.querySelector('.adv'), fit: d.querySelector('.fit'),
      reset: d.querySelector('.reset'), tight: d.querySelector('.tight'), tightl: d.querySelector('.tightl'),
    };
    s.ui.sel.onchange = () => choose(slot, s.ui.sel.value);
    s.ui.fit.onclick = () => regen(slot, { fit: true });
    s.ui.reset.onclick = () => { s.params = { ...s.defaults }; s.fit = null; syncSliders(slot); regen(slot); };
    s.ui.tight.onchange = () => { s.tight = s.ui.tight.checked; };
  }
}

async function choose(slot, id) {
  const s = st.slots[slot];
  s.preset = id; s.result = null; s.fit = null; s.edits = {};
  for (let i = undo.length - 1; i >= 0; i--) if (undo[i].slot === slot) undo.splice(i, 1);
  if (id) {
    if (!st.schema[id]) st.schema[id] = await api('/api/schema/' + id);
    s.defaults = { ...st.schema[id].defaults };
    s.params = { ...s.defaults };
  }
  renderBody(slot);
  if (id) regen(slot); else refreshView();
}

function renderBody(slot) {
  const s = st.slots[slot], u = s.ui;
  u.body.hidden = !s.preset;
  u.sel.value = s.preset;
  if (!s.preset) return;
  const sc = st.schema[s.preset];
  u.sliders.innerHTML = ''; u.adv.innerHTML = '';
  u.tightl.hidden = s.preset !== 'shirt';
  u.fit.disabled = !st.job;
  u.fit.title = st.job ? '' : 'load a body first';
  for (const d of sc.params) {
    const row = document.createElement('div');
    row.className = 'sl';
    row.innerHTML = `<div class="sl-h"><span>${d.label}</span><span class="mono val"></span></div>` +
      `<input type="range" min="${d.min}" max="${d.max}" step="${d.step}">`;
    const inp = row.querySelector('input'), val = row.querySelector('.val');
    const show = () => { val.textContent = `${(+s.params[d.name]).toFixed(d.step < 0.5 ? 1 : (d.step < 1 ? 1 : 0))}${d.unit ? ' ' + d.unit : ''}`; };
    inp.value = s.params[d.name];
    show();
    inp.oninput = () => {
      s.params[d.name] = +inp.value; s.fit = null; show();
      clearTimeout(s.timer);
      s.timer = setTimeout(() => regen(slot), DEBOUNCE_MS);
    };
    row._sync = () => { inp.value = s.params[d.name]; show(); };
    (d.advanced ? u.adv : u.sliders).appendChild(row);
  }
  u.adv.parentElement.hidden = !sc.params.some((d) => d.advanced);
}

function syncSliders(slot) {
  const u = st.slots[slot].ui;
  for (const r of u.root.querySelectorAll('.sl')) r._sync();
}

// ------------------------------------------------------------------------------------------------ generation
async function regen(slot, opts = {}) {
  const s = st.slots[slot];
  if (!s.preset) { refreshView(); return; }
  if (s.busy) { s.pending = { ...(s.pending || {}), ...opts }; return; }
  s.busy = true;
  let o = opts;
  try {
    do {
      s.pending = null;
      const preset = s.preset;
      const req = { preset, params: s.params, job: st.job || null, fit: !!(o.fit && st.job), tight: s.tight, edits: editsOf(s) };
      let res;
      try { res = await api('/api/pattern', req); } catch (e) { s.ui.status.textContent = 'error: ' + e; break; }
      if (preset !== s.preset) { o = {}; continue; }
      s.result = res;
      if (res.fit) { s.params = { ...res.fit.params }; s.fit = res.fit; syncSliders(slot); }
      showStatus(slot);
      refreshView();
      document.dispatchEvent(new CustomEvent('tailor:changed', { detail: { what: 'garments' } }));   // project autosave
      o = s.pending || {};
    } while (s.pending);
  } finally { s.busy = false; }
}

function showStatus(slot) {
  const s = st.slots[slot], r = s.result;
  if (!r) { s.ui.status.textContent = ''; return; }
  const v = r.validation, f = r.frame;
  let t = (v.ok ? '✓ valid' : '✗ ' + v.issues.join('; ')) + ` · ${r.outline.pieces.length} pieces, ${r.outline.seams.length} seams · seam diff max ${v.max_seam_diff_pct.toFixed(2)}%` +
    (v.max_gather_diff_pct > 0 ? ` (eased ${v.max_gather_diff_pct.toFixed(1)}%)` : '');
  t += st.job ? ` · frame from body: underarm ${f.underarm_y.toFixed(1)}, shoulder ${f.shoulder_x.toFixed(1)}/${f.shoulder_y.toFixed(1)}, neck ${f.neck_y.toFixed(1)} cm`
    : ' · dress-form frame (load a body to draft on its landmarks)';
  if (s.fit) t += ` · fitted: ${s.fit.report || 'nothing to fit'}`;
  const ne = Object.keys(s.edits).length;
  if (ne) t += ` · shape edited by hand (${ne} piece${ne > 1 ? 's' : ''})`;
  s.ui.status.textContent = t;
}

function refreshView() {
  const list = [];
  for (const [slot, label] of SLOTS) {
    const s = st.slots[slot];
    if (s.result) {
      list.push({
        key: slot + ':' + s.preset, label: `${label}: ${s.result.label}`, slot, outline: s.result.outline, validation: s.result.validation,
        ctrlSrc: s.result.ctrl_src, edits: s.edits,
      });
    }
  }
  view.setGarments(list);
  $('pat-info').textContent = list.length ? '' : 'pick a garment in the Tailor tab';
  syncEditBar();
  if (mesh.auto) scheduleMesh(300);
}

// ------------------------------------------------------------------------------------------------ shape edits
const editsOf = (s) => (Object.keys(s.edits).length ? s.edits : null);

function setEdits(slot, edits) {
  const s = st.slots[slot];
  undo.push({ slot, preset: s.preset, edits: structuredClone(s.edits) });
  if (undo.length > 200) undo.shift();
  s.edits = edits;
  regen(slot);
}

function onEdit(key, pieceId, pe) {
  const slot = key.slice(0, key.indexOf(':')), s = st.slots[slot];
  const e = structuredClone(s.edits);
  if (pe) e[pieceId] = pe; else delete e[pieceId];
  setEdits(slot, e);
}

function undoEdit() {
  const u = undo.pop();
  if (!u) return;
  const s = st.slots[u.slot];
  if (s.preset !== u.preset) return;
  s.edits = u.edits;
  regen(u.slot);
}

function syncEditBar() {
  const any = SLOTS.some(([k]) => Object.keys(st.slots[k].edits).length);
  $('pat-undo').disabled = !undo.length;
  $('pat-reset-all').disabled = !any;
  $('pat-reset-piece').disabled = !(editSel && st.slots[editSel.slot].edits[editSel.id]);
}

// ------------------------------------------------------------------------------------------------ M3 mesh + arrange
function scheduleMesh(delay = 0) {
  clearTimeout(mesh.timer);
  mesh.timer = setTimeout(buildMesh, delay);
}

function meshRequest() {
  const gs = [];
  for (const [slot] of SLOTS) {
    const s = st.slots[slot];
    // the params on screen (already fitted when "Fit to body" was used), so 2D and 3D show the same garment
    if (s.preset && s.result) gs.push({ preset: s.preset, params: s.params, fit: false, slot, edits: editsOf(s) });
  }
  return { job: st.job, garments: gs, spacing: mesh.spacing, style: mesh.style, layering: true, figure: null };
}

function parseMesh(buf) {
  const dv = new DataView(buf);
  const hlen = dv.getUint32(0, true);
  const hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  let off = 4 + hlen; // the header is padded: every array below is 4-aligned except the last (bytes)
  const V = hdr.vcount, T = hdr.tcount, S = hdr.scount;
  const take = (Type, n, size) => { const a = new Type(buf, off, n); off += n * size; return a; };
  const pos = take(Float32Array, V * 3, 4);
  const tris = take(Uint32Array, T * 3, 4);
  const pid = take(Uint32Array, V, 4);
  const uv = take(Float32Array, V * 2, 4);
  const seams = take(Uint32Array, S * 2, 4);
  const gid = new Uint8Array(buf, off, V);
  return { hdr, pos, tris, pid, uv, seams, gid };
}

/** Per garment local uv / triangles grouped by piece, for the 2D view. */
function meshes2d(m, slots) {
  const out = {};
  m.hdr.garments.forEach((info, gi) => {
    const vo = info.vertex_offset, vc = info.vertex_count;
    const uv = m.uv.subarray(vo * 2, (vo + vc) * 2);
    const tg = m.tris.subarray(info.tri_offset * 3, (info.tri_offset + info.tri_count) * 3);
    const tris = new Uint32Array(tg.length);
    const lists = info.pieces.map(() => []);
    for (let t = 0; t < info.tri_count; t++) {
      for (let c = 0; c < 3; c++) tris[3 * t + c] = tg[3 * t + c] - vo;
      lists[m.pid[tg[3 * t]] - info.piece_offset].push(t);
    }
    out[slots[gi].slot + ':' + slots[gi].preset] = { uv, tris, byPiece: lists.map((l) => Uint32Array.from(l)) };
  });
  return out;
}

async function buildMesh() {
  if (mesh.busy) { mesh.again = true; return; }
  const info = $('meshinfo');
  $('meshinfo-more').textContent = '';
  if (!st.job) { info.textContent = 'load a body to build and arrange the garment meshes'; return; }
  const req = meshRequest();
  if (!req.garments.length) { info.textContent = 'no garment selected'; if (Garments.onMesh) Garments.onMesh(null); view.setMeshes({}); return; }
  mesh.busy = true; mesh.again = false;
  const seq = ++mesh.seq;
  info.textContent = 'building...';
  try {
    const r = await fetch('/api/garments', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(req) });
    if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
    const m = parseMesh(await r.arrayBuffer());
    if (seq === mesh.seq && !mesh.again) {
      m.slots = req.garments;
      m.req = req;
      mesh.last = m;
      view.setMeshes(meshes2d(m, req.garments));
      if (Garments.onMesh) Garments.onMesh(m);
      showMeshInfo(m);
    }
  } catch (e) {
    info.textContent = 'mesh error: ' + e;
    for (const k of ['m3pen', 'm3gap', 'm3strain', 'm3time']) chk(k, false);
  } finally {
    mesh.busy = false;
    if (mesh.again) scheduleMesh(0);
  }
}

function showMeshInfo(m) {
  const h = m.hdr, t = h.timing;
  const gs = h.stats.garments;
  const tot = gs.reduce((a, g) => ({ p: a.p + g.mesh.particles, t: a.t + g.mesh.triangles, s: a.s + g.mesh.seam_pairs }), { p: 0, t: 0, s: 0 });
  $('meshinfo').textContent = `${tot.p.toLocaleString()} vertices · ${tot.t.toLocaleString()} triangles`;
  // the rest stays one click away (debugging)
  $('meshinfo-more').textContent = `${tot.s} seam pairs · build ${t.build_ms.toFixed(0)} ms, arrange ${t.arrange_ms.toFixed(0)} ms ` +
    `(figure ${h.figure}; body shape ${t.shape_ms < 2 ? 'cached' : t.shape_ms.toFixed(0) + ' ms'}; ${h.shape_info.report})` +
    gs.map((g) => `\n${g.id}: ${g.mesh.particles.toLocaleString()} vertices, ${g.mesh.triangles.toLocaleString()} triangles, ` +
      `${g.mesh.seam_pairs} seam pairs, min angle ${g.mesh.min_angle_deg.toFixed(1)} deg`).join('');
  const names = gs.map((g) => g.id).join(' + ');
  const a = gs.map((g) => g.arrange);
  const pen = Math.max(...a.map((x) => x.penetration_frac ?? 0)), penN = a.reduce((s, x) => s + (x.penetration_count ?? 0), 0);
  const gap = Math.max(...a.map((x) => x.seam_gap_max_cm)), gapMean = a.reduce((s, x) => s + x.seam_gap_mean_cm, 0) / a.length;
  const sm = a.reduce((s, x) => s + x.strain_mean_pct, 0) / a.length, sx = Math.max(...a.map((x) => x.strain_max_pct));
  const minAng = Math.min(...gs.map((g) => g.mesh.min_angle_deg));
  const paired = gs.every((g) => g.mesh.seams_fully_paired);
  const unp = gs.reduce((s, g) => s + g.mesh.seams_unpaired_samples, 0);
  chk('m3pen', pen < 0.005, `initial body penetration (${names}): ${(pen * 100).toFixed(2)}% of the vertices (${penN} particles) inside the SDF (expect ~0)`);
  chk('m3gap', gap < 40, `initial seam gap (${names}): max ${gap.toFixed(1)} cm, mean ${gapMean.toFixed(1)} cm (the solver zips them shut)`);
  chk('m3strain', sm < 15, `initial strain of the arranged pieces: mean ${sm.toFixed(2)}%, max ${sx.toFixed(1)}% (edge length vs rest)`);
  chk('m3time', t.build_ms + t.arrange_ms < 1500, `build + arrange: ${(t.build_ms + t.arrange_ms).toFixed(0)} ms (mesh ${t.build_ms.toFixed(0)}, arrange ${t.arrange_ms.toFixed(0)}; total request ${t.total_ms.toFixed(0)} ms)`);
  chk('m3angle', minAng > 10 && paired, `this mesh: min triangle angle ${minAng.toFixed(1)} deg, ${paired ? 'all seams paired' : 'UNPAIRED seams'}` + (unp ? ` (${unp} tack samples share a particle)` : ''));
}

async function runM3() {
  for (const k of ['m3count', 'm3angle', 'm3pen', 'm3gap', 'm3strain', 'm3time']) chk(k, null);
  try {
    const c = await api('/api/m3check' + (st.job ? '?job=' + encodeURIComponent(st.job) : ''));
    const n = c.presets.length;
    const w = c.presets.find((p) => p.id === 'pleated');
    chk('m3count', c.fixtures_found > 0 && c.fixtures_ok === c.fixtures_found,
      `counts vs Unity fixtures (1.2 cm, Grid): ${c.fixtures_ok}/${c.fixtures_found} presets identical (particles, triangles, edges, bend hinges, seam pairs), max rel. deviation ${(c.max_rel_dev * 100).toFixed(2)}%` +
      (w ? ` · e.g. pleated ${w.particles} particles / ${w.triangles} tris` : ''));
    chk('m3angle', c.min_angle_deg > 10 && c.all_seams_paired,
      `all ${n} presets: min triangle angle ${c.min_angle_deg.toFixed(1)} deg (Unity 13.2), every seam paired: ${c.all_seams_paired ? 'yes' : 'NO'}`);
  } catch (e) {
    chk('m3count', false, 'M3 check failed: ' + e);
  }
}

// ------------------------------------------------------------------------------------------------ M2 checks
async function runM2() {
  for (const k of ['m2valid', 'm2seam', 'm2fix', 'm2fit']) chk(k, null);
  try {
    const c = await api('/api/m2check' + (st.job ? '?job=' + encodeURIComponent(st.job) : ''));
    const n = c.presets.length;
    chk('m2valid', c.all_valid, `all ${n} presets valid at defaults (closed, CCW, no self-intersection)` +
      (c.all_valid ? '' : ': ' + c.presets.filter((p) => !p.valid).map((p) => p.id).join(', ')));
    chk('m2seam', c.max_seam_diff_pct < 1, `seam mismatch max ${c.max_seam_diff_pct.toFixed(2)}% (< 1%); intentional ease/gather ` +
      `(sleeve caps, cuffs) up to ${c.max_gather_diff_pct.toFixed(1)}%`);
    if (c.fixtures_found === 0) chk('m2fix', null, 'Unity fixtures: no fixtures found');
    else chk('m2fix', c.fixtures_ok === c.fixtures_found, `Unity fixtures: ${c.fixtures_ok}/${c.fixtures_found} presets match, max deviation ${c.max_fixture_dev_cm.toExponential(1)} cm (< 1e-3)`);
    if (!st.job) chk('m2fit', null, 'fit params for the loaded body (load a body)');
    else {
      const u = c.fit_used, f = c.frame;
      chk('m2fit', !!(c.fitted_valid && c.frame_sane),
        `fit for ${st.job}: bust ${u.bust} / waist ${u.waist} / hip ${u.hip} cm, hip depth ${u.waist_to_hip}; frame underarm ${f.underarm_y.toFixed(1)}, ` +
        `shoulder ${f.shoulder_x.toFixed(1)}/${f.shoulder_y.toFixed(1)}, neck ${f.neck_y.toFixed(1)} cm; fitted garments ${c.fitted_valid ? 'valid' : 'INVALID'}`);
    }
  } catch (e) {
    for (const k of ['m2valid', 'm2seam', 'm2fix', 'm2fit']) chk(k, false, 'M2 check failed: ' + e);
  }
}

// ------------------------------------------------------------------------------------------------ public
export const Garments = {
  async init() {
    view = new PatternView($('pat-box'));
    $('pat-fit').onclick = () => view.fit();
    for (const [id, opt] of [['pat-edges', 'edges'], ['pat-seams', 'seams'], ['pat-grid', 'grid'], ['pat-mesh', 'mesh']]) {
      $(id).onchange = () => view.setOption(opt, $(id).checked);
    }
    // shape editing (2D view)
    view.onEdit = onEdit;
    view.onUndo = undoEdit;
    view.onSelect = (key, id) => { editSel = key ? { slot: key.slice(0, key.indexOf(':')), id } : null; syncEditBar(); };
    // shape editing belongs to the Tailor tab: elsewhere the toggle is hidden and editing is off
    let tailorTab = true;
    const syncEditing = () => {
      const on = tailorTab && $('pat-edit').checked;
      $('pat-edit-lbl').hidden = !tailorTab;
      $('pat-editbar').hidden = !on;
      view.setEditing(on);
    };
    $('pat-edit').onchange = syncEditing;
    document.addEventListener('tailor:tab', (e) => { tailorTab = e.detail.tab === 'tailor'; syncEditing(); });
    $('pat-undo').onclick = undoEdit;
    $('pat-reset-piece').onclick = () => {
      if (!editSel) return;
      const e = structuredClone(st.slots[editSel.slot].edits);
      delete e[editSel.id];
      setEdits(editSel.slot, e);
    };
    $('pat-reset-all').onclick = () => {
      for (const [k] of SLOTS) if (Object.keys(st.slots[k].edits).length) setEdits(k, {});
    };
    // mesh section
    $('mesh-sp').oninput = () => {
      mesh.spacing = +$('mesh-sp').value; $('mesh-spval').textContent = mesh.spacing.toFixed(1) + ' cm';
      if (mesh.auto) scheduleMesh(300);
    };
    $('mesh-style').onchange = () => { mesh.style = $('mesh-style').value; if (mesh.auto) scheduleMesh(0); };
    $('mesh-auto').onchange = () => { mesh.auto = $('mesh-auto').checked; if (mesh.auto) scheduleMesh(0); };
    $('mesh-build').onclick = () => scheduleMesh(0);
    buildSlots();
    try {
      st.presets = (await api('/api/presets')).presets;
    } catch (e) { $('pat-info').textContent = 'presets: ' + e; return; }
    for (const [k] of SLOTS) fillSelect(k);
    await choose('top', 'shirt');
    await choose('bottom', 'skirt');
    runM2();
    runM3();
  },
  /** A body was loaded (job id): drafts follow its landmarks, Fit becomes available. */
  setJob(job) {
    st.job = job;
    for (const [k] of SLOTS) { if (st.slots[k].preset) { renderBody(k); st.slots[k].fit = null; regen(k); } }
    runM2();
    runM3();
    scheduleMesh(400);
  },
  /** Project file (project.js): per slot {preset, params, tight, edits} or null. */
  snapshot() {
    const out = {};
    for (const [k] of SLOTS) {
      const s = st.slots[k];
      out[k] = s.preset ? { preset: s.preset, params: { ...s.params }, tight: s.tight, edits: structuredClone(s.edits) } : null;
    }
    return out;
  },
  /** Put the garments of a project back (a snapshot()); unknown presets are left empty. */
  async restore(saved) {
    undo.length = 0;
    editSel = null;
    for (const [k] of SLOTS) {
      const s = st.slots[k], g = saved && saved[k];
      const id = g && st.presets.some((p) => p.id === g.preset) ? g.preset : '';
      s.preset = id; s.result = null; s.fit = null; s.edits = {}; s.tight = false;
      if (id) {
        if (!st.schema[id]) st.schema[id] = await api('/api/schema/' + id);
        s.defaults = { ...st.schema[id].defaults };
        s.params = { ...s.defaults, ...(g.params || {}) };
        s.tight = !!g.tight;
        s.edits = g.edits || {};
      }
      s.ui.tight.checked = s.tight;
      renderBody(k);
    }
    refreshView();
    await Promise.all(SLOTS.map(([k]) => regen(k)));
  },
  /** Set by app.js: called with the parsed mesh (see parseMesh) or null. */
  onMesh: null,
  /** The request of the last built + arranged mesh (what the simulation is initialised with), or null. */
  request() { return mesh.last ? mesh.last.req : null; },
  /** The 2D pattern view (retopo.js draws its flat layout in it). */
  patternView() { return view; },
};
