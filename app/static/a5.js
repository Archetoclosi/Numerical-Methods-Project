// Drawing only: every number comes from the Python server.
import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, key, deg, meshEdges, windowOn, context } from './common.js';

nav('A5');
sliders('prob', [['outliers', 'Outliers', 0, 0.5, 0.05, 0.2, '%'], ['yaw', 'True yaw', -75, 75, 1, 20, '°'], ['sigma', 'Noise', 0, 4, 0.5, 1, ' px'], ['start', 'Starting error', 0, 60, 1, 10, '°']]);
fromUrl();
const V = [['ls', 'Least squares', '#3987e5', []], ['huber', 'Huber', '#d95926', [8, 3]], ['tukey', 'Tukey', '#199e70', [2, 3]]].map(([id, name, color, dash]) => ({ id, name, color, dash }));
$('heads').innerHTML = V.map(v => `<div class="head"><b>${key(v)}${v.name}</b><canvas id="c_${v.id}"></canvas><p id="e_${v.id}"></p></div>`).join('');
$('weights').innerHTML = V.map(v => `<div class="wrow"><span>${key(v)}${v.name}</span><canvas id="w_${v.id}" role="img" aria-label="Weights of the landmarks, ${v.name}"></canvas></div>`).join('');
const edges = await meshEdges();
let data;
function draw() {
  if (!data || $('explore').hidden) return;
  const good = data.observed.filter((_, i) => !data.outlier[i]), win = windowOn(good.length > 2 ? good : data.observed);
  const order = [...data.outlier.keys()].sort((a, b) => data.outlier[b] - data.outlier[a]);
  for (const l of data.losses) {
    const v = V.find(m => m.id === l.id);
    const [g, w, h] = context($('c_' + l.id)), s = Math.min(w, h) / (2.4 * win.half), at = p => [w / 2 + (p[0] - win.x) * s, h / 2 + (p[1] - win.y) * s];
    if (l.mesh2d) {
      g.strokeStyle = v.color; g.globalAlpha = 0.45; g.beginPath();
      for (const [a, b] of edges) { g.moveTo(...at(l.mesh2d[a])); g.lineTo(...at(l.mesh2d[b])); }
      g.stroke();
    }
    data.observed.forEach((p, i) => { g.globalAlpha = 0.2 + 0.8 * l.weights[i]; g.fillStyle = data.outlier[i] ? '#ff8a78' : '#e9e7df'; g.beginPath(); g.arc(...at(p), 3.2, 0, 7); g.fill(); });
    g.globalAlpha = 1;
    $('e_' + l.id).textContent = deg(l.error) + ' error';
    const [b, bw, bh] = context($('w_' + l.id)), n = order.length, cw = bw / n;
    order.forEach((i, k) => { b.fillStyle = data.outlier[i] ? '#ff8a78' : '#b3bbc6'; const t = Math.max(1, (bh - 2) * l.weights[i]); b.fillRect(k * cw + 1, bh - t, Math.max(1, cw - 2), t); });
  }
  $('tab').innerHTML = data.losses.map(l => { const v = V.find(m => m.id === l.id); return `<tr><td>${key(v)}${v.name}</td><td>${deg(l.error)}</td><td>${l.scale.toFixed(2)} px</td><td>${l.passes}</td><td>${l.iterations}</td></tr>`; }).join('');
}
let last = 0;
async function update() {
  showValues();
  const q = new URLSearchParams();
  for (const id of ['outliers', 'yaw', 'sigma', 'start', 'mode', 'subset', 'seed']) q.set(id, $(id).value);
  const me = ++last;
  try {
    const r = await fetch('/api/a5?' + q);
    if (!r.ok) throw new Error('Check the parameters: the seed must be a whole number, 0 or more.');
    const d = await r.json();
    if (me !== last) return;
    data = d; $('err').textContent = ''; draw();
  } catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
document.querySelectorAll('aside input, aside select').forEach(e => e.addEventListener('input', update));
addEventListener('resize', draw);
tabs(draw);
autoResults('A5');
await update();
document.fonts.ready.then(draw);
