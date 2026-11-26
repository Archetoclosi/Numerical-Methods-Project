// Drawing only: every number comes from the Python server.
import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, lineChart, key } from './common.js';
nav('B4');
sliders('ode', [['tau', 'Time constant tau', 0.01, 1, 0.002, 0.092, ' s']]);
sliders('fit', [['width', 'Window', 0.15, 2, 0.05, 0.4, ' s'], ['degree', 'Degree', 1, 4, 1, 2, '']]);
sliders('sig', [['sigma', 'Noise', 0, 4, 0.1, 0.4, '°']]);
fromUrl();
const V = [['explicit Euler', '#d95926', [8, 3]], ['implicit Euler', '#3987e5', []], ['Heun', '#199e70', [2, 3]], ['RK4', '#c98500', [10, 3, 2, 3]], ['AB2', '#d55181', [4, 2]],
  ['exact, held input', '#9085e9', [8, 3]], ['exact, linear input', '#e9e7df', []], ['fixed alpha', '#8d98a8', [1, 2]], ['smoothing', '#ff8a78', []]].map(([id, color, dash]) => ({ id, name: id === 'smoothing' ? 'Local polynomial fit' : id === 'fixed alpha' ? 'Stored EMA, alpha 0.5' : id, color, dash }));
const on = new Set(['explicit Euler', 'exact, linear input', 'fixed alpha', 'smoothing']);
$('sel').innerHTML = V.map(v => `<label class="c"><input type="checkbox" data-m="${v.id}" ${on.has(v.id) ? 'checked' : ''}>${key(v)}${v.name}</label>`).join('');
let data;
function draw() {
  if (!data || $('explore').hidden) return;
  const show = V.filter(v => on.has(v.id));
  $('legend').innerHTML = `<span><svg class="key" viewBox="0 0 20 8"><circle cx="10" cy="4" r="3" fill="#3987e5"/></svg>Samples</span>` + show.map(v => `<span>${key(v)}${v.name}</span>`).join('');
  lineChart($('chart'), { x: data.t, xlabel: 'Time (s)', log: false, series: [{ y: data.truth, color: '#e9e7df', width: 1 }, { y: data.x, color: '#3987e5', width: 0.8 }, ...show.map(v => ({ y: data.y[v.id], ...v }))] });
  $('tab').innerHTML = V.map(v => { const s = data.stats[v.id]; return `<tr><td>${key(v)}${v.name}</td><td>${s.rmse === null ? '–' : s.rmse.toFixed(2) + '°'}</td><td>${s.delay === null ? '–' : Math.round(1000 * s.delay) + ' ms'}</td></tr>`; }).join('');
  $('hnote').textContent = `Typical step here: h/tau = ${data.h_over_tau.toFixed(2)} (marked). Above 1 a method amplifies errors at every step.`;
  lineChart($('stab'), { x: data.z, xlabel: 'h / tau', log: false, lo: 0, hi: 3, marker: data.h_over_tau, series: V.filter(v => data.R[v.id]).map(v => ({ y: data.R[v.id].map(r => Math.min(r, 3)), ...v })) });
}
let last = 0, wait;
async function update() {
  showValues();
  const q = new URLSearchParams(); for (const id of ['tau', 'width', 'degree', 'sigma', 'seed']) q.set(id, $(id).value);
  for (const id of ['hole', 'restart', 'causal']) q.set(id, $(id).checked);
  const me = ++last;
  try { const r = await fetch('/api/b4?' + q); if (!r.ok) throw new Error('Check the parameters.'); const d = await r.json(); if (me !== last) return; data = d; $('err').textContent = ''; draw(); }
  catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
document.querySelectorAll('aside input:not([data-m]), aside select').forEach(e => e.addEventListener('input', () => { showValues(); clearTimeout(wait); wait = setTimeout(update, 150); }));
document.querySelectorAll('[data-m]').forEach(e => e.addEventListener('input', () => { e.checked ? on.add(e.dataset.m) : on.delete(e.dataset.m); draw(); }));
addEventListener('resize', draw); tabs(draw);
const pick = s => `<div class="tabs" style="margin-bottom:16px;width:max-content">${['B4a', 'B4b'].map(k => `<button data-r="${k}" aria-pressed="${k === s}">${k === 'B4a' ? 'Exponential filter as an ODE' : 'Local polynomial fits'}</button>`).join('')}</div>`;
async function showResults(s) { await autoResults(s, pick(s)); document.querySelectorAll('[data-r]').forEach(e => e.onclick = () => showResults(e.dataset.r)); }
showResults('B4a');
await update(); document.fonts.ready.then(draw);
