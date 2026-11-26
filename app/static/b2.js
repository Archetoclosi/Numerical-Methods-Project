// Drawing only: every number comes from the Python server.
import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, lineChart, key } from './common.js';
nav('B2');
sliders('prob', [['n', 'Unknowns', 6, 400, 1, 100, ''], ['omega', 'SOR omega', 0.5, 1.9, 0.01, 1.07, '']]);
fromUrl();
const V = [['jacobi', 'Jacobi', '#d95926', [8, 3]], ['gauss_seidel', 'Gauss-Seidel', '#199e70', [2, 3]], ['sor', 'SOR', '#c98500', [10, 3, 2, 3]]].map(([id, name, color, dash]) => ({ id, name, color, dash }));
$('legend').innerHTML = V.map(v => `<span>${key(v)}${v.name}</span>`).join('');
const num = v => v === null ? '–' : v.toFixed(3);
let data;
function draw() {
  if (!data || $('explore').hidden) return;
  const pts = data.tt.map(() => null);
  lineChart($('spline'), { x: data.tt, xlabel: 'Time (s)', log: false, series: [{ y: data.spline, color: '#3987e5' }] });
  const N = Math.max(...Object.values(data.residuals).map(r => r.length)), x = Array.from({ length: N }, (_, i) => i + 1);
  const ref = r => ({ y: x.map(k => r ** k), color: '#8d98a8', width: 1 });
  lineChart($('res'), { x, xlabel: 'Iteration', lo: -16, hi: 0, series: [ref(0.5), ref(1 / 3), ref(0.25), ...V.map(v => ({ y: data.residuals[v.id], ...v }))] });
  $('f_rj').textContent = num(data.rho_jacobi); $('f_g').textContent = num(data.gershgorin); $('f_rg').textContent = num(data.rho_jacobi ** 2);
  $('f_b').textContent = num(data.gs_bound); $('f_w').textContent = num(data.young); $('f_rs').textContent = num(data.rho_sor_numpy);
}
let last = 0, wait;
async function update() {
  showValues();
  const q = new URLSearchParams();
  for (const id of ['nodes', 'ends', 'n', 'omega', 'seed']) q.set(id, $(id).value);
  const me = ++last;
  try { const r = await fetch('/api/b2?' + q); if (!r.ok) throw new Error('Check the parameters.'); const d = await r.json(); if (me !== last) return; data = d; $('err').textContent = ''; draw(); }
  catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
document.querySelectorAll('aside input, aside select').forEach(e => e.addEventListener('input', () => { showValues(); clearTimeout(wait); wait = setTimeout(update, 120); }));
addEventListener('resize', draw); tabs(draw); autoResults('B2'); await update(); document.fonts.ready.then(draw);
