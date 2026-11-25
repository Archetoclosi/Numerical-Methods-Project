// Drawing only: every number comes from the Python server.
import { $, nav, sliders, showValues, fromUrl, tabs, serverError, report } from './common.js';

nav('A3');
sliders('s_collinear', [['log_width', 'Width, power of ten', -8, 0, 0.5, -3, '']]);
sliders('s_telephoto', [['log_distance', 'Distance in cm, power of ten', 1.6, 8, 0.2, 1.8, ''], ['depth', 'Relief of the face', 0, 1, 0.1, 0, '']]);
sliders('common', [['start', 'Starting error', 0.5, 10, 0.5, 2, '°'], ['sigma', 'Noise', 0, 4, 0.25, 0, ' px']]);
fromUrl();
const V = [['cholesky', 'Cholesky', '#3987e5', []], ['qr', 'Householder QR', '#d95926', [8, 3]], ['svd', 'Jacobi SVD', '#199e70', [2, 3]]]
  .map(([id, name, color, dash]) => ({ id, name, color, dash }));
const key = v => `<svg class="key" viewBox="0 0 20 8" aria-hidden="true"><line x1="0" y1="4" x2="20" y2="4" stroke="${v.color}" stroke-width="3" stroke-dasharray="${v.dash.join(' ')}"/></svg>`;
const num = e => (e >= 1e4 || e < 0.01 ? e.toExponential(1) : e.toPrecision(3));
let data;
function draw() {
  $('bars').innerHTML = V.map(v => {
    const e = data.methods.find(m => m.id === v.id).error;
    const d = e === null ? 0 : Math.max(0, Math.min(16, -Math.log10(Math.max(e, 1e-16))));
    return `<div class="bar"><span>${key(v)}${v.name}</span><div class="track"><i style="width:${d / 16 * 100}%;background:${v.color}"></i></div><b>${e === null ? 'breaks down' : d.toFixed(1)}</b></div>`;
  }).join('');
  const c = $('img'); if (!c.clientWidth) return;
  const r = devicePixelRatio, s = c.clientWidth / data.width;
  c.width = c.clientWidth * r; c.height = c.clientHeight * r;
  const g = c.getContext('2d'); g.scale(r * s, r * s); g.fillStyle = '#e9e7df';
  for (const [x, y] of data.observed) { g.beginPath(); g.arc(x, y, 2.5 / s, 0, 7); g.fill(); }
}
let last = 0;
async function update() {
  showValues();
  const line = $('family').value === 'collinear';
  $('s_collinear').hidden = !line; $('s_telephoto').hidden = line;
  $('hint').textContent = line
    ? 'The narrower the face, the less the rotation about the line shows in the image. Both condition numbers grow, and Cholesky loses digits twice as fast.'
    : 'The condition number of J grows with the distance only because rotation and translation have different units. The scaled one does not, and no method loses digits.';
  const q = new URLSearchParams();
  for (const id of ['family', 'log_width', 'log_distance', 'depth', 'start', 'sigma', 'subset', 'seed']) q.set(id, $(id).value);
  const me = ++last;
  try {
    const r = await fetch('/api/a3?' + q);
    if (!r.ok) throw new Error('Check the parameters: the seed must be a whole number, 0 or more.');
    const d = await r.json();
    if (me !== last) return;
    data = d; $('err').textContent = '';
    $('k').textContent = num(d.kappa); $('ks').textContent = num(d.kappa_scaled); $('rr').textContent = num(d.residual_ratio);
    draw();
  } catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
async function results() {
  const csv = async f => { const r = await fetch('/results/A3/' + f); if (!r.ok) throw 0; const [h, ...l] = (await r.text()).trim().split(/\r?\n/).map(x => x.split(',')); return l.map(x => Object.fromEntries(h.map((k, i) => [k, x[i]]))); };
  try {
    const s = await csv('summary.csv'), t = await csv('times.csv');
    const name = id => { const v = V.find(m => m.id === id); return key(v) + v.name; };
    $('r1').innerHTML = s.filter(x => x.family === 'poses').map(x => `<tr><td>${+x.level} px</td><td>${name(x.method)}</td><td>${num(+x.kappa)}</td><td>${num(+x.kappa_scaled)}</td><td>${num(+x.error)}</td></tr>`).join('');
    $('r2').innerHTML = V.map(v => `<tr><td>${name(v.id)}</td>${['12', '60', '200'].map(n => `<td>${t.find(x => x.rows === n && x.method === v.id).microseconds} µs</td>`).join('')}</tr>`).join('');
    $('fig').src = '/results/A3/errors_dark.png';
    await report('A3');
  } catch { $('nofig').hidden = false; $('fig').hidden = true; }
}
document.querySelectorAll('aside input, aside select').forEach(e => e.addEventListener('input', update));
addEventListener('resize', () => { if (data && !$('explore').hidden) draw(); });
tabs(() => { if (data) draw(); });
results();
await update();
