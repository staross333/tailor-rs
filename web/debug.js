// Debug bridge: lets the dev tools on the server (GET/POST /api/debug/..., see python/toile/debug.py) look into this
// page: screenshot of the 3D view, UI state (visible inputs / buttons / info lines), console log, and JS evaluation with
// the app objects. The page keeps a websocket to /ws/debug open (reconnects after a server restart).

const LOG_MAX = 400;
const logs = [];
let T = null;                    // app context: {THREE, scene, camera, renderer, controls, ...}
let ws = null;

// ---------- console capture ----------
function fmt(a) {
  if (a instanceof Error) return a.stack || String(a);
  if (typeof a === 'string') return a;
  try { return JSON.stringify(safe(a, 3)); } catch { return String(a); }
}
function push(level, args) {
  logs.push({ t: performance.now() / 1000, level, msg: args.map(fmt).join(' ').slice(0, 2000) });
  if (logs.length > LOG_MAX) logs.splice(0, logs.length - LOG_MAX);
}
for (const level of ['log', 'info', 'warn', 'error']) {
  const orig = console[level].bind(console);
  console[level] = (...args) => { push(level, args); orig(...args); };
}
window.addEventListener('error', (e) => push('error', [`${e.message} (${e.filename}:${e.lineno})`]));
window.addEventListener('unhandledrejection', (e) => push('error', ['unhandled rejection:', e.reason]));
// the app's own messages (errors of the sim / skin / game land in these events, not always in the console)
for (const ev of ['tailor:game', 'tailor:skin']) {
  document.addEventListener(ev, (e) => { if (e.detail && (e.detail.type === 'error' || e.detail.state === 'error')) push('app', [ev, e.detail]); });
}

// ---------- JSON-safe conversion (typed arrays, three.js vectors, cycles, depth) ----------
const ARR_MAX = 20000;
function safe(v, depth = 4, seen = new WeakSet()) {
  if (v === null || v === undefined) return v ?? null;
  const t = typeof v;
  if (t === 'number') return Number.isFinite(v) ? v : String(v);
  if (t === 'string' || t === 'boolean') return v;
  if (t === 'bigint') return String(v);
  if (t === 'function') return `[function ${v.name || ''}]`;
  if (ArrayBuffer.isView(v)) {
    const a = Array.from(v.length > ARR_MAX ? v.subarray(0, ARR_MAX) : v);
    return v.length > ARR_MAX ? { truncated: v.length, head: a } : a;
  }
  if (v.isVector2 || v.isVector3 || v.isVector4 || v.isQuaternion || v.isColor || v.isEuler) return v.toArray();
  if (v.isMatrix4 || v.isMatrix3) return v.toArray();
  if (v instanceof Element) return `<${v.tagName.toLowerCase()}${v.id ? '#' + v.id : ''}>`;
  if (seen.has(v)) return '[cycle]';
  if (depth <= 0) return Array.isArray(v) ? `[array ${v.length}]` : `[${v.constructor?.name || 'object'}]`;
  seen.add(v);
  if (Array.isArray(v)) {
    const out = v.slice(0, ARR_MAX).map((x) => safe(x, depth - 1, seen));
    return v.length > ARR_MAX ? { truncated: v.length, head: out } : out;
  }
  if (v instanceof Map) return Object.fromEntries([...v].map(([k, x]) => [String(k), safe(x, depth - 1, seen)]));
  if (v instanceof Set) return [...v].map((x) => safe(x, depth - 1, seen));
  const out = {};
  for (const k of Object.keys(v)) out[k] = safe(v[k], depth - 1, seen);
  return out;
}

// ---------- operations ----------
const visible = (el) => el.offsetParent !== null || el.getClientRects().length > 0;

function uiState() {
  const tab = document.querySelector('[data-tab].on')?.dataset.tab || null;
  const inputs = [...document.querySelectorAll('input, select, textarea')].filter(visible).map((el) => {
    const label = el.closest('label')?.textContent.trim().slice(0, 80) || (el.id && document.querySelector(`label[for="${el.id}"]`)?.textContent.trim()) || '';
    const o = { id: el.id || null, type: el.type, label, disabled: el.disabled };
    if (el.type === 'checkbox' || el.type === 'radio') o.checked = el.checked;
    else o.value = el.value;
    if (el.tagName === 'SELECT') o.options = [...el.options].map((x) => x.value).slice(0, 50);
    return o;
  });
  const buttons = [...document.querySelectorAll('button')].filter(visible)
    .map((b) => ({ id: b.id || null, text: b.textContent.trim(), disabled: b.disabled, on: b.classList.contains('on') }));
  // text that the app writes (info / status lines): leaf elements with an id and some text
  const texts = [...document.querySelectorAll('[id]')]
    .filter((el) => visible(el) && !/^(INPUT|SELECT|TEXTAREA|BUTTON|OPTION|CANVAS|SCRIPT)$/.test(el.tagName) && el.textContent.trim()
      && !el.querySelector('input, select, button'))
    .map((el) => ({ id: el.id, text: el.textContent.trim().replace(/\s+/g, ' ').slice(0, 500) }));
  const c = T?.camera, ctl = T?.controls;
  return {
    url: location.href, tab, inputs, buttons, texts,
    camera: c ? { position: c.position.toArray(), target: ctl?.target.toArray(), fov: c.fov } : null,
    view: T ? { width: T.renderer.domElement.width, height: T.renderer.domElement.height } : null,
    checks: safe(window.tailorChecks || {}, 3),
  };
}

function shot(o) {
  const { renderer, scene, camera, controls } = T;
  const keep = { pos: camera.position.clone(), target: controls.target.clone() };
  if (o.camera) {                                   // temporary camera: {position:[x,y,z], target:[x,y,z]}
    if (o.camera.position) camera.position.fromArray(o.camera.position);
    if (o.camera.target) controls.target.fromArray(o.camera.target);
    camera.lookAt(controls.target);
  }
  // render now and read in the same task: works without preserveDrawingBuffer
  renderer.render(scene, camera);
  const png = renderer.domElement.toDataURL('image/png');
  if (o.camera && !o.keep_camera) {
    camera.position.copy(keep.pos); controls.target.copy(keep.target); controls.update();
  } else if (o.camera) controls.update();
  return { png, width: renderer.domElement.width, height: renderer.domElement.height };
}

const AsyncFunction = (async () => {}).constructor;
async function evaluate(code) {
  let fn;
  try { fn = new AsyncFunction('T', `return (${code}\n);`); }  // an expression...
  catch { fn = new AsyncFunction('T', code); }                // ... or statements with an explicit return
  return safe(await fn(T), 6);
}

async function run(m) {
  switch (m.op) {
    case 'eval': return evaluate(m.code);
    case 'shot': return shot(m);
    case 'ui': return uiState();
    case 'logs': {
      const out = logs.slice(-(m.n || 100));
      if (m.clear) logs.length = 0;
      return out;
    }
    default: throw new Error(`unknown op ${m.op}`);
  }
}

// ---------- connection (only when the server runs with TOILE_DEBUG=1) ----------
async function start() {
  try { if ((await (await fetch('/api/info')).json()).debug) connect(); } catch { /* server down: the app reports it */ }
}
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws/debug`);
  ws.onopen = () => ws.send(JSON.stringify({ hello: { url: location.href, ua: navigator.userAgent, focused: document.hasFocus() } }));
  ws.onmessage = async (ev) => {
    const m = JSON.parse(ev.data);
    let reply;
    try { reply = { id: m.id, ok: true, result: await run(m) }; }
    catch (e) { reply = { id: m.id, ok: false, error: e?.stack || String(e) }; }
    let txt;
    try { txt = JSON.stringify(reply); } catch (e) { txt = JSON.stringify({ id: m.id, ok: false, error: `unserialisable result: ${e}` }); }
    if (ws.readyState === WebSocket.OPEN) ws.send(txt);
  };
  ws.onclose = () => setTimeout(connect, 2000);
}
const focus = () => { if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ focus: true })); };
window.addEventListener('focus', focus);
document.addEventListener('visibilitychange', () => { if (!document.hidden) focus(); });

export const Debug = {
  init(ctx) { T = ctx; window.tailorDebug = { T, logs, uiState }; start(); },
  log: push,
};
