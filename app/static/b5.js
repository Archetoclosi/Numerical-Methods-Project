import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, lineChart } from './common.js';
nav('B5');
sliders('prob', [['sigma', 'Noise', 0, 4, 0.1, 0.4, '°'], ['lost', 'Chance of losing the head when turned', 0, 0.5, 0.01, 0.15, '']]);
fromUrl();
let data;
const NAMES = { trapezoid: 'Trapezoid, no gaps', simpson: 'Simpson, no gaps', romberg: 'Romberg on the spline, no gaps', adaptive: 'Adaptive Simpson on the spline, no gaps', 'gaps ignore': 'Gaps ignored', 'gaps linear': 'Gaps filled linearly', 'gaps away': 'Gaps counted as looking away' };
function draw() {
  if (!data || $('explore').hidden) return;
  lineChart($('chart'), { x: data.t, xlabel: 'Time (s)', log: false, series: [{ y: data.truth, color: '#e9e7df', width: 1 }, { y: data.x, color: '#3987e5' }] });
  lineChart($('away'), { x: data.t, xlabel: 'Time (s)', log: false, lo: 0, hi: 1, series: [{ y: data.away, color: '#d95926' }] });
  $('tab').innerHTML = `<tr><td>Truth</td><td>${(100 * data.true_rate).toFixed(2)}%</td><td>–</td></tr>` + Object.entries(data.rates).map(([k, v]) => `<tr><td>${NAMES[k]}</td><td>${(100 * v).toFixed(2)}%</td><td>${(100 * (v - data.true_rate)).toFixed(2)} points</td></tr>`).join('');
}
let last = 0, wait;
async function update() {
  showValues(); const q = new URLSearchParams(); for (const id of ['sigma', 'lost', 'seed']) q.set(id, $(id).value);
  const me = ++last;
  try { const r = await fetch('/api/b5?' + q); if (!r.ok) throw new Error('Check the parameters.'); const d = await r.json(); if (me !== last) return; data = d; $('err').textContent = ''; draw(); }
  catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
document.querySelectorAll('aside input').forEach(e => e.addEventListener('input', () => { showValues(); clearTimeout(wait); wait = setTimeout(update, 150); }));
addEventListener('resize', draw); tabs(draw); autoResults('B5'); await update(); document.fonts.ready.then(draw);
