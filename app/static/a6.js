// Drawing only: every number comes from the Python server.
import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, key, lineChart } from './common.js';

nav('A6');
sliders('prob', [['speed', 'Peak speed', 10, 600, 10, 60, '°/s'], ['sigma', 'Noise', 0, 4, 0.5, 1, ' px']]);
fromUrl();
const V = [['dlt', 'DLT', '#3987e5', []], ['warm', 'Previous pose', '#d95926', [8, 3]], ['fixed', 'Fixed frontal pose', '#199e70', [2, 3]]].map(([id, name, color, dash]) => ({ id, name, color, dash }));
let data;
function draw() {
  if (!data || $('explore').hidden) return;
  lineChart($('yaw'), { x: data.t, xlabel: 'Time (s)', log: false, lo: -45, hi: 45, series: [{ y: data.yaw, color: '#e9e7df' }] });
  lineChart($('it'), { x: data.t, xlabel: 'Time (s)', log: false, lo: 0, series: data.starts.map(s => ({ y: s.iterations, ...V.find(v => v.id === s.id) })) });
  $('tab').innerHTML = data.starts.map(s => { const v = V.find(m => m.id === s.id); return `<tr><td>${key(v)}${v.name}</td><td>${s.mean.toFixed(2)}</td><td>${s.max}</td><td>${s.failures}</td></tr>`; }).join('');
}
let last = 0, wait;
async function update() {
  showValues();
  const q = new URLSearchParams();
  for (const id of ['speed', 'sigma', 'subset', 'seed']) q.set(id, $(id).value);
  q.set('gap', $('gap').checked);
  const me = ++last;
  try {
    const r = await fetch('/api/a6?' + q);
    if (!r.ok) throw new Error('Check the parameters: the seed must be a whole number, 0 or more.');
    const d = await r.json();
    if (me !== last) return;
    data = d; $('err').textContent = ''; draw();
  } catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
document.querySelectorAll('aside input, aside select').forEach(e => e.addEventListener('input', () => { showValues(); clearTimeout(wait); wait = setTimeout(update, 150); }));
addEventListener('resize', draw);
tabs(draw);
autoResults('A6');
await update();
document.fonts.ready.then(draw);
