// Drawing only: every number comes from the Python server.
import { $, nav, sliders, showValues, fromUrl, tabs, serverError, report } from './common.js';

nav('A2');
sliders('pose', [['yaw', 'Yaw', -90, 90, 1, 25, '°'], ['pitch', 'Pitch', -40, 40, 1, 0, '°'], ['roll', 'Roll', -30, 30, 1, 0, '°'], ['distance', 'Distance', 40, 100, 1, 60, ' cm']]);
sliders('dist', [['sigma', 'Noise', 0, 4, 0.25, 1, ' px']]);
fromUrl();
const V = [['pixel', 'Pixels', '#3987e5', []], ['pixel_hartley', 'Pixels + Hartley', '#d95926', [8, 3]], ['calibrated', 'K removed', '#199e70', [2, 3]], ['calibrated_hartley', 'K removed + Hartley', '#c98500', [10, 3, 2, 3]]]
  .map(([id, name, color, dash]) => ({ id, name, color, dash }));
const key = v => `<svg class="key" viewBox="0 0 20 8" aria-hidden="true"><line x1="0" y1="4" x2="20" y2="4" stroke="${v.color}" stroke-width="3" stroke-dasharray="${v.dash.join(' ')}"/></svg>`;
$('heads').innerHTML = V.map(v => `<div class="head"><b>${key(v)}${v.name}</b><canvas id="c_${v.id}"></canvas><p id="e_${v.id}"></p></div>`).join('');
const deg = e => (e >= 0.01 ? e.toFixed(2) : e.toExponential(1)) + '°';
const num = e => (e >= 1e4 || e < 0.01 ? e.toExponential(1) : e.toPrecision(3));

const model = await (await fetch('/api/model')).json();
const edges = [...new Set(model.faces.flatMap(([a, b, c]) => [[a, b], [b, c], [c, a]].map(e => e.sort((x, y) => x - y).join())))].map(e => e.split(',').map(Number));
function context(c) {
  const d = devicePixelRatio, w = c.clientWidth, h = c.clientHeight;
  c.width = w * d; c.height = h * d;
  const g = c.getContext('2d'); g.scale(d, d);
  return [g, w, h];
}
let data;
function faces() {
  // Same window on the image for all versions, centered on the observed points.
  const xs = data.observed.map(p => p[0]), ys = data.observed.map(p => p[1]);
  const lo = [Math.min(...xs), Math.min(...ys)], hi = [Math.max(...xs), Math.max(...ys)];
  const half = Math.max(hi[0] - lo[0], hi[1] - lo[1]) * 0.95, mid = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2 + half * 0.25];
  for (const v of data.variants) {
    const [g, w, h] = context($('c_' + v.id)), s = h / (2 * half);
    const at = p => [w / 2 + (p[0] - mid[0]) * s, h / 2 + (p[1] - mid[1]) * s];
    if (v.mesh2d) {
      g.strokeStyle = V.find(m => m.id === v.id).color; g.globalAlpha = 0.5; g.lineWidth = 1; g.beginPath();
      for (const [a, b] of edges) { g.moveTo(...at(v.mesh2d[a])); g.lineTo(...at(v.mesh2d[b])); }
      g.stroke(); g.globalAlpha = 1;
    } else { g.fillStyle = '#b3bbc6'; g.font = '14px "Schibsted Grotesk", system-ui'; g.textAlign = 'center'; g.fillText('Face behind the camera', w / 2, h / 2); }
    g.fillStyle = '#e9e7df';
    for (const p of data.observed) { g.beginPath(); g.arc(...at(p), 2, 0, 7); g.fill(); }
    $('e_' + v.id).textContent = deg(v.rotation_error);
  }
}
function singular() {
  const [g, w, h] = context($('sv')), L = 58, R = 12, T = 10, B = 40;
  const top = Math.max(...data.variants.map(v => Math.log10(v.singular_values[0]))), lo = -17, span = top + 0.5 - lo;
  const X = i => L + (w - L - R) * i / 11, Y = e => T + (h - T - B) * (top + 0.5 - Math.max(lo, Math.log10(e || 1e-17))) / span;
  g.font = '13px "Schibsted Grotesk", system-ui'; g.textBaseline = 'middle';
  for (let p = Math.floor(top / 4) * 4; p >= lo; p -= 4) {
    g.strokeStyle = '#2b3545'; g.beginPath(); g.moveTo(L, Y(10 ** p)); g.lineTo(w - R, Y(10 ** p)); g.stroke();
    g.fillStyle = '#b3bbc6'; g.textAlign = 'right'; g.fillText('1e' + p, L - 10, Y(10 ** p));
  }
  g.textAlign = 'center';
  for (let i = 0; i < 12; i++) g.fillText(i + 1, X(i), h - B + 16);
  g.fillText('Index', (L + w - R) / 2, h - 8);
  for (const v of data.variants) {
    const m = V.find(x => x.id === v.id);
    g.strokeStyle = g.fillStyle = m.color; g.lineWidth = 2; g.setLineDash(m.dash); g.beginPath();
    v.singular_values.forEach((s, i) => i ? g.lineTo(X(i), Y(s)) : g.moveTo(X(i), Y(s))); g.stroke(); g.setLineDash([]);
    v.singular_values.forEach((s, i) => { g.beginPath(); g.arc(X(i), Y(s), 3, 0, 7); g.fill(); });
  }
}
const draw = () => { faces(); singular(); };
let last = 0;
async function update() {
  showValues();
  const q = new URLSearchParams();
  for (const id of ['yaw', 'pitch', 'roll', 'distance', 'sigma', 'subset', 'seed']) q.set(id, $(id).value);
  const me = ++last;
  try {
    const r = await fetch('/api/a2?' + q);
    if (!r.ok) throw new Error('Check the parameters: the seed must be a whole number, 0 or more.');
    const d = await r.json();
    if (me !== last) return;
    data = d; $('err').textContent = '';
    $('tab').innerHTML = d.variants.map(v => `<tr><td>${key(V.find(m => m.id === v.id))}${V.find(m => m.id === v.id).name}</td><td>${num(v.kappa)}</td><td>${deg(v.rotation_error)}</td><td>${num(100 * v.translation_error)}%</td></tr>`).join('');
    if (!$('explore').hidden) draw();
  } catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
async function results() {
  const csv = async f => { const r = await fetch('/results/A2/' + f); if (!r.ok) throw 0; const [h, ...l] = (await r.text()).trim().split(/\r?\n/).map(x => x.split(',')); return l.map(x => Object.fromEntries(h.map((k, i) => [k, x[i]]))); };
  const pts = { small: 6, medium: 30, large: 100 }, name = id => { const v = V.find(m => m.id === id); return v ? key(v) + v.name : 'OpenCV SQPnP (reference)'; };
  try {
    const s = await csv('summary.csv'), z = await csv('noise_free.csv');
    $('r1').innerHTML = s.filter(x => +x.sigma === 1).map(x => `<tr><td>${pts[x.subset]}</td><td>${name(x.variant)}</td><td>${x.kappa_median === 'nan' ? '–' : num(+x.kappa_median)}</td><td>${deg(+x.rot_median)}</td><td>${(100 * x.failures).toFixed(1)}%</td><td>${x.better_than_pixel === '' ? '–' : Math.round(100 * x.better_than_pixel) + '%'}</td></tr>`).join('');
    $('r2').innerHTML = z.filter(x => x.svd === 'LAPACK').map(l => { const o = z.find(x => x.svd !== 'LAPACK' && x.subset === l.subset && x.variant === l.variant); return `<tr><td>${pts[l.subset]}</td><td>${name(l.variant)}</td><td>${deg(+o.rot_median)}</td><td>${deg(+l.rot_median)}</td></tr>`; }).join('');
    await report('A2');
    $('fig').src = '/results/A2/noise_dark.png';
  } catch { $('nofig').hidden = false; $('fig').hidden = true; }
}
document.querySelectorAll('aside input, aside select').forEach(e => e.addEventListener('input', update));
addEventListener('resize', () => { if (data && !$('explore').hidden) draw(); });
tabs(() => { if (data) draw(); });
results();
await update();
document.fonts.ready.then(() => { if (data && !$('explore').hidden) draw(); });
