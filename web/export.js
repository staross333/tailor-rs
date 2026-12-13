// Export tab: the dressed character as a .blend. The simulation worker gathers the drape, rig, clip and recording; Blender
// (found by the server, or the path the user gives here) writes the file. See python/toile/export.py.
const $ = (id) => document.getElementById(id);
const STORE = 'toile-export';
const CHECKS = ['ex-body', 'ex-hide', 'ex-base', 'ex-lods', 'ex-rig', 'ex-inplace'];

const E = { ctx: null, blender: null, defaultDir: '', rec: null, last: null, busy: false, timer: 0 };

const simcmd = (detail) => document.dispatchEvent(new CustomEvent('tailor:simcmd', { detail }));

async function api(url, body) {
  const r = await fetch(url, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
  if (!r.ok) {
    let t = await r.text();
    try { t = JSON.parse(t).detail || t; } catch { /* plain text */ }
    throw new Error(t);
  }
  return r.json();
}

function showBlender() {
  const b = E.blender;
  const ok = b && b.path;
  $('ex-blender').textContent = !b ? 'looking for Blender...' : ok ? b.version.replace(/ \(hash.*$/, '') : 'Blender not found: give the path to blender.exe';
  $('ex-blender').title = ok ? b.path : '';
  $('ex-bpath-row').hidden = !!ok && !E.editPath;
  $('ex-bchange').hidden = !ok || E.editPath;
  if (ok && !$('ex-bpath').value) $('ex-bpath').value = b.path;
  buttons();
}

async function findBlender() {
  try {
    E.blender = await api('/api/blender');
    E.defaultDir = E.blender.default_dir;
    if (!$('ex-path').value) $('ex-path').value = defaultPath();
  } catch (e) { E.blender = { path: null }; $('ex-blender').textContent = 'error: ' + e.message; return; }
  showBlender();
}

async function setBlender() {
  $('ex-blender').textContent = 'checking...';
  try {
    E.blender = await api('/api/blender', { path: $('ex-bpath').value });
    E.editPath = false;
  } catch (e) {
    showBlender();
    $('ex-blender').textContent = e.message;
    return;
  }
  showBlender();
}

function defaultPath() {
  const p = E.ctx.project && E.ctx.project();       // the open project: its folder, named after it
  if (p) return p.dir + (p.dir.includes('\\') ? '\\' : '/') + p.name + '.blend';
  const req = E.ctx.request();
  const name = req ? req.garments.map((g) => g.preset).join('_') : 'toile';
  const sep = E.defaultDir.includes('\\') ? '\\' : '/';
  return E.defaultDir + sep + name + '.blend';
}

function syncClips() {
  const src = $('clip'), dst = $('ex-clip');
  if (dst.options.length !== src.options.length) {
    const v = dst.value;
    dst.innerHTML = src.innerHTML;
    dst.options[0].textContent = '(none)';
    dst.value = v;
  }
}

function buttons() {
  const rig = $('ex-rig').checked, body = $('ex-body').checked, game = $('ex-mesh').value === 'game';
  $('ex-hide').disabled = !body || !game;
  $('ex-lods').disabled = !body || !$('ex-base').checked;
  $('ex-clip').disabled = !rig;
  $('ex-inplace').disabled = !rig || !$('ex-clip').value;
  $('ex-cloth').disabled = !rig || !$('ex-clip').value;
  $('ex-go').disabled = E.busy || !(E.blender && E.blender.path) || !E.ctx.request();
  // a hint for what is about to be used (the server checks it again)
  let hint = '';
  if (!E.ctx.request()) hint = 'build the garments first (Tailor tab)';
  else if (rig && $('ex-clip').value && $('ex-cloth').value === 'baked') {
    const r = E.rec, want = $('ex-clip').value, ip = $('ex-inplace').checked;
    if (!r || r.clip !== want || r.inPlace !== ip) hint = `baked cloth needs a recording of ${want}${ip ? ' (in place)' : ''} (Animate tab)`;
    else hint = `${r.frames} recorded frames`;
  } else if (game && body && $('ex-hide').checked && !E.ctx.skinned()) hint = 'body kept whole until the game mesh is skinned (Retopo tab)';
  if (!hint && E.ctx.request()) hint = E.ctx.materials().bake ? 'cloth textures: the baked atlas (Material tab)'
    : E.ctx.decals() ? 'the decals are left out until the textures are baked (Material tab)' : 'cloth textures: tiled fabrics (not baked)';
  $('ex-info').textContent = hint;
}

function savePrefs() {
  const p = {};
  for (const id of ['ex-mesh', 'ex-cloth', 'ex-path']) p[id] = $(id).value;
  for (const id of CHECKS) p[id] = $(id).checked;
  localStorage.setItem(STORE, JSON.stringify(p));
}

function loadPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem(STORE) || '{}');
    for (const id of ['ex-mesh', 'ex-cloth', 'ex-path']) if (p[id] != null) $(id).value = p[id];
    for (const id of CHECKS) if (p[id] != null) $(id).checked = p[id];
  } catch { /* defaults */ }
}

function doExport() {
  if (!$('ex-path').value.trim()) $('ex-path').value = defaultPath();
  savePrefs();
  E.busy = true;
  $('ex-after').hidden = true;
  $('ex-status').textContent = 'gathering...';
  buttons();
  const rig = $('ex-rig').checked, clip = rig ? $('ex-clip').value : '';
  simcmd({
    cmd: 'export', path: $('ex-path').value.trim(), mesh: $('ex-mesh').value, ...E.ctx.retopo(),
    body: $('ex-body').checked, hide_body: $('ex-hide').checked, hide_margin_cm: +$('rt-hidem').value, base: $('ex-base').checked, keep_lods: $('ex-lods').checked, rig, clip, in_place: $('ex-inplace').checked,
    baked: !!clip && $('ex-cloth').value === 'baked', ...E.ctx.materials(),
  });
  // no answer at all = the server is older than the page
  clearTimeout(E.timer);
  E.timer = setTimeout(() => { if (E.busy && $('ex-status').textContent === 'gathering...') onExport({ error: 'no answer from the server: restart it if it is older than the page' }); }, 30000);
}

function onExport(m) {
  if (m.state === 'running') { $('ex-status').textContent = 'Blender is writing the file...'; return; }
  clearTimeout(E.timer);
  E.busy = false;
  if (m.error || m.state === 'error') {
    $('ex-status').textContent = (m.error || m.message || '').replace(/^export: /, '');
  } else if (m.state === 'done') {
    E.last = m.path;
    $('ex-status').textContent = `saved ${m.path.split(/[\\/]/).pop()} (${(m.ms / 1000).toFixed(1)} s)` +
      (m.warnings && m.warnings.length ? ' · ' + m.warnings.join(' · ') : '');
    $('ex-status').title = m.path;
    $('ex-after').hidden = false;
  }
  buttons();
}

export const Export = {
  state: E,
  defaultPath,
  init(ctx) {
    E.ctx = ctx;
    loadPrefs();
    for (const id of ['ex-mesh', 'ex-clip', 'ex-cloth', ...CHECKS]) $(id).addEventListener('change', () => { buttons(); savePrefs(); });
    $('ex-path').onchange = savePrefs;
    $('ex-clip').onmousedown = syncClips;
    $('ex-bset').onclick = setBlender;
    $('ex-bpath').onkeydown = (e) => { if (e.key === 'Enter') setBlender(); };
    $('ex-bchange').onclick = () => { E.editPath = true; showBlender(); };
    $('ex-go').onclick = doExport;
    $('ex-open').onclick = () => api('/api/export/open', { path: E.last }).catch((e) => { $('ex-status').textContent = e.message; });
    $('ex-reveal').onclick = () => api('/api/export/reveal', { path: E.last }).catch((e) => { $('ex-status').textContent = e.message; });
    document.addEventListener('tailor:export', (e) => onExport(e.detail));
    document.addEventListener('tailor:recorded', (e) => {
      E.rec = e.detail;                                 // null = no recording (reset / a new one starting)
      if (E.rec) { syncClips(); $('ex-clip').value = E.rec.clip; $('ex-inplace').checked = E.rec.inPlace; }
      buttons();
    });
    document.addEventListener('tailor:tab', (e) => {
      if (e.detail.tab !== 'export') return;
      syncClips();
      if (!E.blender) findBlender();
      buttons();
    });
    buttons();
  },
};
