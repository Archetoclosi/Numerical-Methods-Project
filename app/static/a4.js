// Drawing only: every number comes from the Python server.
import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, SOLVERS as V, key, deg, meshEdges, windowOn, drawFace, lineChart } from './common.js';

nav('A4');
sliders('prob', [['start', 'Starting error', 1, 170, 1, 30, '°'], ['yaw', 'True yaw', -75, 75, 1, 25, '°'], ['distance', 'Distance', 40, 100, 1, 60, ' cm'], ['sigma', 'Noise', 0, 4, 0.5, 0, ' px'], ['outliers', 'Outliers', 0, 0.5, 0.05, 0, '%']]);
fromUrl();
const short = { fr: 'CG-FR', pr: 'CG-PR', adam: 'ADAM', gn: 'GN', lm: 'LM', gd: 'GD' }, on = new Set(V.map(v => v.id));
$('heads').innerHTML = V.map(v => `<div class="head" id="h_${v.id}"><b>${key(v)}${short[v.id]}</b><canvas id="c_${v.id}"></canvas><p id="e_${v.id}"></p></div>`).join('');
$('sel').innerHTML = V.map(v => `<label class="c"><input type="checkbox" checked data-solver="${v.id}">${key(v)}${v.name}</label>`).join('');
const edges = await meshEdges();
const OUT = { converged: 'Converged', max_iter: 'Iteration limit', diverged: 'Diverged', stalled: 'Stalled' };
let data, geo;
function draw() {
  if (!data || $('explore').hidden) return;
  const k = +$('k').value, span = +$('span').value, what = $('what').value, win = windowOn(data.observed);
  $('kout').textContent = 'Iteration ' + k;
  $('ctitle').textContent = $('what').selectedOptions[0].textContent + ', log scale';
  for (const s of data.solvers) {
    const v = V.find(m => m.id === s.id), j = Math.min(k, s.frames.length - 1), e = s.error[Math.min(k, s.error.length - 1)];
    $('h_' + s.id).classList.toggle('off', !on.has(s.id));
    drawFace($('c_' + s.id), edges, s.frames[j], data.observed, data.outlier, win, v.color);
    $('e_' + s.id).textContent = s.frames[j] ? deg(e) : s.status === 'diverged' ? 'diverged' : deg(e);
  }
  const x = Array.from({ length: span + 1 }, (_, i) => i);
  geo = lineChart($('chart'), { x, xlabel: 'Iteration', marker: k, lo: what === 'error' ? -14 : what === 'grad' ? -12 : null,
    series: data.solvers.filter(s => on.has(s.id)).map(s => ({ y: s[what].slice(0, span + 1), ...V.find(m => m.id === s.id) })) });
}
let last = 0, timer;
async function update() {
  showValues();
  const q = new URLSearchParams();
  for (const id of ['start', 'yaw', 'distance', 'sigma', 'outliers', 'subset', 'seed']) q.set(id, $(id).value);
  const me = ++last;
  try {
    const r = await fetch('/api/a4?' + q);
    if (!r.ok) throw new Error('Check the parameters: the seed must be a whole number, 0 or more.');
    const d = await r.json();
    if (me !== last) return;
    data = d; $('err').textContent = '';
    $('tab').innerHTML = d.solvers.map(s => { const v = V.find(m => m.id === s.id); return `<tr><td>${key(v)}${v.name}</td><td>${OUT[s.status]}</td><td>${s.iterations}</td><td>${s.n_f}</td><td>${s.n_j}</td><td>${deg(s.final_error)}</td></tr>`; }).join('');
    draw();
  } catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
let wait;
document.querySelectorAll('aside input:not([data-solver]), aside select').forEach(e => e.addEventListener('input', () => {
  if (e.id === 'what' || e.id === 'span') return draw();
  showValues(); clearTimeout(wait); wait = setTimeout(update, 120);
}));
document.querySelectorAll('[data-solver]').forEach(e => e.addEventListener('input', () => { e.checked ? on.add(e.dataset.solver) : on.delete(e.dataset.solver); draw(); }));
$('k').addEventListener('input', draw);
const stop = () => { clearInterval(timer); timer = null; $('play').textContent = 'Play'; };
$('play').onclick = () => {
  if (timer) return stop();
  if (+$('k').value >= 60) $('k').value = 0;
  $('play').textContent = 'Pause';
  timer = setInterval(() => { $('k').value = +$('k').value + 1; draw(); if (+$('k').value >= 60) stop(); }, 160);
};
$('chart').onclick = ev => { if (geo) { $('k').value = Math.round(geo.invert(ev.offsetX)); draw(); } };
addEventListener('resize', draw);
tabs(draw);
autoResults('A4');
await update();
document.fonts.ready.then(draw);
