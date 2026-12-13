// Projects section of the Tailor tab: everything set up for one dressed body is kept in <projects folder>/<name>/ on the
// server (python/toile/projects.py): project.json = body, garments (sizes, shape edits), materials and the settings of every
// tab; sim.npz / rec.npz = the drape and its recording (written by the simulation worker). Once a project is open (Open or
// Save), changes are saved by themselves; its folder is the default export path.
const $ = (id) => document.getElementById(id);
const LAST = 'toile-project';
const AUTOSAVE_MS = 1500;

// settings saved as they are on the page (value / checked), restored in this order with their input / change events
const SETTINGS = [
  'mesh-sp', 'mesh-style', 'mesh-auto',
  'sim-sub', 'sim-auto', 'sim-bend', 'sim-fric', 'sim-grav', 'sim-slow', 'sim-self', 'sim-gpu',
  'rec-sec',
  'rt-topo', 'rt-scale', 'rt-flat', 'rt-view', 'rt-fullskin', 'rt-lo', 'rt-hi', 'rt-maxd', 'rt-wcol', 'rt-hidebody', 'rt-hidem', 'rt-clip', 'rt-inplace',
  'ex-mesh', 'ex-body', 'ex-hide', 'ex-base', 'ex-lods', 'ex-rig', 'ex-clip', 'ex-inplace', 'ex-cloth', 'ex-path',
];
const CLIP_COPIES = ['rt-clip', 'ex-clip'];       // filled from the Animation clip list on demand

const P = {
  ctx: null, root: '', list: [],
  cur: null,               // the open project {name, dir}
  restoring: false,        // opening a project: its own changes are not saved back
  timer: 0, busy: false, again: false, simWanted: false,
};

async function api(url, body) {
  const r = await fetch(url, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
  if (!r.ok) {
    let t = await r.text();
    try { t = JSON.parse(t).detail || t; } catch { /* plain text */ }
    throw new Error(t);
  }
  return r.json();
}

const info = (t) => { $('proj-info').textContent = t; };
const clock = () => new Date().toTimeString().slice(0, 5);

// ------------------------------------------------------------------------------------------------ list
async function refreshList(select) {
  try {
    const d = await api('/api/projects');
    P.root = d.root; P.list = d.projects;
  } catch (e) { info('projects: ' + e.message); return; }
  const sel = $('proj-list');
  sel.innerHTML = P.list.length ? '' : '<option value="">(no projects yet)</option>';
  for (const p of P.list) {
    const o = document.createElement('option');
    o.value = p.name;
    const when = new Date(p.modified * 1000).toLocaleDateString();
    o.textContent = `${p.name} · ${p.garments.join(' + ') || 'no garment'}${p.rec ? ' · recorded' : p.sim ? ' · draped' : ''} · ${when}`;
    o.title = `body ${p.job}${p.scan_name ? ' (' + p.scan_name + ')' : ''}`;
    sel.appendChild(o);
  }
  const want = select || (P.cur && P.cur.name) || localStorage.getItem(LAST);
  if (want && P.list.some((p) => p.name === want)) sel.value = want;
  $('proj-open').disabled = !P.list.length;
  $('proj-root').textContent = `folder: ${P.root}`;
}

// ------------------------------------------------------------------------------------------------ save
function snapshot() {
  const settings = {};
  for (const id of SETTINGS) {
    const el = $(id);
    if (el) settings[id] = el.type === 'checkbox' ? el.checked : el.value;
  }
  if (settings['ex-path'] === P.lastAutoPath) settings['ex-path'] = '';   // the project's own path: follows its folder / name
  const jobOpt = $('jobs').selectedOptions[0];
  return {
    version: 1,
    job: P.ctx.job() || $('jobs').value || null,
    scan_name: jobOpt ? jobOpt.dataset.scan || '' : '',
    garments: P.ctx.Garments.snapshot(),
    materials: P.ctx.Materials.snapshot(),
    animation: { clip: $('clip').value, in_place: $('inplace').checked },
    retopo: P.ctx.Retopo.snapshot(),          // per piece game mesh settings (Retopo tab, pattern view menus)
    settings,
  };
}

/** Save the open project now: project.json, then the drape (+ recording) when there is a simulation. */
async function saveNow(withSim = true) {
  if (!P.cur) return;
  if (P.busy) { P.again = true; P.simWanted ||= withSim; return; }
  P.busy = true;
  clearTimeout(P.timer);
  try {
    const r = await api('/api/projects/' + encodeURIComponent(P.cur.name), snapshot());
    P.cur.dir = r.dir;
    localStorage.setItem(LAST, P.cur.name);
    const simSent = withSim && P.ctx.Sim.saveState(P.cur.name);
    info(`${P.cur.name}: saved ${clock()}` + (simSent ? ', saving the drape...' : ''));
  } catch (e) {
    info('save failed: ' + e.message);
  } finally {
    P.busy = false;
    if (P.again) { const s = P.simWanted; P.again = P.simWanted = false; saveNow(s); }
  }
}

function scheduleSave(withSim) {
  if (!P.cur || P.restoring) return;
  P.simWanted ||= withSim;
  clearTimeout(P.timer);
  P.timer = setTimeout(() => { const s = P.simWanted; P.simWanted = false; saveNow(s); }, AUTOSAVE_MS);
}

async function saveAs() {
  const name = ($('proj-name').value || $('proj-name').placeholder).trim();
  if (!name) { info('give the project a name'); return; }
  P.cur = { name, dir: '' };
  clearTimeout(P.timer);
  while (P.busy) await new Promise((r) => setTimeout(r, 50));     // an autosave of the previous project is being written
  await saveNow(true);
  await refreshList(name);
  setExportPath(false);
}

// the export goes into the project folder unless another path was typed
function setExportPath(force) {
  const cur = $('ex-path').value.trim(), def = P.ctx.Export.defaultPath();
  const auto = !cur || /[\\/]toile\.blend$/i.test(cur) || P.lastAutoPath === cur || cur === def;
  if (force || auto) {
    $('ex-path').value = def;
    P.lastAutoPath = $('ex-path').value;
  }
}

// ------------------------------------------------------------------------------------------------ open
function setValue(id, v) {
  const el = $(id);
  if (!el || v == null) return;
  if (CLIP_COPIES.includes(id) && v && ![...el.options].some((o) => o.value === v)) {
    const first = el.options[0] ? el.options[0].textContent : '';
    el.innerHTML = $('clip').innerHTML;
    if (el.options[0]) el.options[0].textContent = first;
  }
  if (el.type === 'checkbox') {
    if (el.checked === !!v) return;
    el.checked = !!v;
  } else {
    if (el.value === String(v)) return;
    el.value = v;
  }
  el.dispatchEvent(new Event(el.type === 'range' || el.type === 'text' || el.type === 'number' ? 'input' : 'change'));
  if (el.type === 'text') el.dispatchEvent(new Event('change'));
}

async function open(name) {
  if (!name) return;
  info(`opening ${name}...`);
  let p;
  try { p = await api('/api/projects/' + encodeURIComponent(name)); } catch (e) { info('open failed: ' + e.message); return; }
  clearTimeout(P.timer);
  P.restoring = true;
  try {
    await P.ctx.ready;
    P.cur = { name, dir: p.dir };
    $('proj-name').value = name;
    localStorage.setItem(LAST, name);
    P.ctx.Sim.restoreFrom(name);              // the drape goes on the first simulation of the project's garments
    // the body first (the garments draft on it)
    let bodyNote = '';
    if (p.job) {
      if (![...$('jobs').options].some((o) => o.value === p.job)) bodyNote = ` · body ${p.job} not found in the somax-char jobs (set its path)`;
      else if (P.ctx.job() !== p.job) {
        $('jobs').value = p.job;
        if (!(await P.ctx.loadBody())) bodyNote = ` · body ${p.job} failed to load`;
      }
    }
    const s = p.settings || {};
    // older projects: a game mesh size in cm (2.5 = scale 1)
    if (s['rt-scale'] == null && s['rt-sp'] != null) s['rt-scale'] = Math.min(2, Math.max(0.5, +s['rt-sp'] / 2.5)).toFixed(2);
    P.ctx.Retopo.restore(p.retopo);
    for (const id of SETTINGS) if (id !== 'ex-path') setValue(id, s[id]);
    P.ctx.Materials.restore(p.materials);
    await P.ctx.Garments.restore(p.garments);
    const a = p.animation || {};
    if (a.clip != null && [...$('clip').options].some((o) => o.value === a.clip)) {
      $('inplace').checked = a.in_place !== false;
      setValue('clip', a.clip);
    }
    $('ex-path').value = s['ex-path'] || '';
    setExportPath(!s['ex-path']);
    info(`${name}: opened` + (p.saved ? ` (saved ${p.saved.replace('T', ' ').slice(0, 16)})` : '') + bodyNote);
  } finally {
    // the regenerations / mesh build of the opening settle first
    setTimeout(() => { P.restoring = false; }, 1500);
  }
}

// ------------------------------------------------------------------------------------------------ public
export const Project = {
  state: P,
  init(ctx) {
    P.ctx = ctx;
    $('proj-open').onclick = () => open($('proj-list').value);
    $('proj-list').ondblclick = () => open($('proj-list').value);
    $('proj-save').onclick = saveAs;
    $('proj-name').onkeydown = (e) => { if (e.key === 'Enter') saveAs(); };
    // a name to start from: the body's job id
    $('jobs').addEventListener('change', () => { if (!P.cur) $('proj-name').placeholder = $('jobs').value || 'project name'; });
    ctx.ready.then(() => { if (!P.cur) $('proj-name').placeholder = $('jobs').value || 'project name'; });
    // autosave: anything changed in the side panel or the pattern, the materials, the drape / recording
    const onUi = (e) => { if (e.target && e.target.id !== 'proj-name' && e.target.id !== 'proj-list' && e.target.id !== 'somax-input') scheduleSave(false); };
    $('side').addEventListener('change', onUi);
    $('side').addEventListener('input', onUi);
    document.addEventListener('tailor:changed', (e) => scheduleSave(e.detail && e.detail.what === 'sim'));
    document.addEventListener('tailor:materials', () => scheduleSave(false));
    document.addEventListener('tailor:simsaved', (e) => {
      const m = e.detail;
      if (!P.cur || m.project !== P.cur.name) return;
      info(m.error ? `${m.project}: drape not saved (${m.error})`
        : `${m.project}: saved ${clock()} with the drape` + (m.rec_frames ? ` and its recording (${m.rec_frames} frames)` : ''));
      if (m.wrote_rec || !m.error) refreshList();
    });
    document.addEventListener('tailor:simrestored', (e) => {
      const r = e.detail;
      if (!P.cur) return;
      if (r.ok) info(`${P.cur.name}: drape restored (${r.phase})` + (r.rec_frames ? `, recording of ${r.rec_frames} frames` : ''));
    });
    refreshList();
  },
  /** The open project {name, dir} or null (export path). */
  current() { return P.cur && P.cur.dir ? P.cur : null; },
  open,
  save: () => saveNow(true),
};
