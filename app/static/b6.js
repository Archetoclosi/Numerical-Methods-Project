import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, context } from './common.js';
nav('B6');
sliders('prob', [['n', 'Samples N', 16, 16384, 16, 1024, ''], ['sigma', 'Noise on the angle', 0.05, 4, 0.05, 0.4, '°']]);
fromUrl();
let data;
function draw() {
  if (!data || $('explore').hidden) return;
  const [g, w, h] = context($('hist')), L = 48, R = 12, T = 8, B = 38, e = data.edges, m = Math.max(...data.hist);
  const X = v => L + (w - L - R) * (v - e[0]) / (e[e.length - 1] - e[0]), Y = c => h - B - (h - T - B) * c / m;
  g.fillStyle = '#3987e5'; data.hist.forEach((c, i) => g.fillRect(X(e[i]) + 1, Y(c), X(e[i + 1]) - X(e[i]) - 2, h - B - Y(c)));
  g.fillStyle = '#b3bbc6'; g.textAlign = 'center'; for (let i = 0; i <= 5; i++) { const v = e[0] + (e[e.length - 1] - e[0]) * i / 5; g.fillText(v.toFixed(2), X(v), h - B + 14); }
  g.fillText('D/T (%)', (L + w - R) / 2, h - 8);
  for (const [v, c] of [[100 * data.reference, '#e9e7df'], [100 * data.estimate, '#d95926']]) { g.strokeStyle = c; g.lineWidth = 2; g.beginPath(); g.moveTo(X(v), T); g.lineTo(X(v), h - B); g.stroke(); }
  $('f_e').textContent = (100 * data.estimate).toFixed(4) + '%'; $('f_r').textContent = (100 * data.reference).toFixed(4) + '%';
  $('f_x').textContent = (100 * (data.estimate - data.reference)).toExponential(1) + ' points'; $('f_s').textContent = (100 * data.sd).toFixed(3) + ' points';
  $('f_0').textContent = (100 * data.noise_free).toFixed(2) + '%'; $('f_d').textContent = data.dimension;
}
let last = 0, wait;
async function update() {
  showValues(); const q = new URLSearchParams(); for (const id of ['kind', 'n', 'sigma', 'seed']) q.set(id, $(id).value);
  const me = ++last;
  try { const r = await fetch('/api/b6?' + q); if (!r.ok) throw new Error('Check the parameters.'); const d = await r.json(); if (me !== last) return; data = d; $('err').textContent = ''; draw(); }
  catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
document.querySelectorAll('aside input, aside select').forEach(e => e.addEventListener('input', () => { showValues(); clearTimeout(wait); wait = setTimeout(update, 200); }));
addEventListener('resize', draw); tabs(draw); autoResults('B6'); await update(); document.fonts.ready.then(draw);
