// Drawing only: every number comes from the Python server.
import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, context, key } from './common.js';
nav('B3');
sliders('prob', [['duration', 'Gap', 0.05, 5, 0.05, 0.7, ' s'], ['sigma', 'Noise', 0, 4, 0.1, 0.4, '°']]);
fromUrl();
const V = [['hold', 'Hold last value', '#8d98a8', [1, 2]], ['linear', 'Linear', '#9085e9', [8, 3]], ['cubic', 'Cubic, 2+2', '#3987e5', []], ['quintic', 'Degree 5, 3+3', '#d95926', [6, 3]],
  ['septic', 'Degree 7, 4+4', '#c98500', [10, 3, 2, 3]], ['natural spline', 'Natural spline', '#199e70', [2, 3]], ['not-a-knot spline', 'Not-a-knot spline', '#d55181', [4, 2]]].map(([id, name, color, dash]) => ({ id, name, color, dash }));
const on = new Set(['linear', 'cubic', 'septic', 'natural spline']);
$('sel').innerHTML = V.map(v => `<label class="c"><input type="checkbox" data-m="${v.id}" ${on.has(v.id) ? 'checked' : ''}>${key(v)}${v.name}</label>`).join('');
let data;
function draw() {
  if (!data || $('explore').hidden) return;
  const [g, w, h] = context($('chart')), L = 52, R = 12, T = 8, B = 38, t0 = data.tt[0], t1 = data.tt[data.tt.length - 1];
  const all = [...data.truth, ...data.x.filter(v => v !== null), ...data.removed.filter(v => v !== null)];
  let a = Math.min(...all), b = Math.max(...all); const pad = (b - a) * 0.15 + 1; a -= pad; b += pad;
  const X = s => L + (w - L - R) * (s - t0) / (t1 - t0), Y = v => T + (h - T - B) * (b - Math.max(a, Math.min(b, v))) / (b - a);
  const gi = data.removed.map((v, i) => v !== null ? i : -1).filter(i => i >= 0);
  g.fillStyle = '#2b3545'; g.fillRect(X(data.t[gi[0] - 1]), T, X(data.t[gi[gi.length - 1] + 1]) - X(data.t[gi[0] - 1]), h - T - B);
  g.fillStyle = '#b3bbc6'; g.textAlign = 'right';
  for (let i = 0; i <= 4; i++) { const v = a + (b - a) * i / 4; g.fillText(v.toFixed(0), L - 8, Y(v)); }
  g.textAlign = 'center'; for (let i = 0; i <= 5; i++) { const s = t0 + (t1 - t0) * i / 5; g.fillText(s.toFixed(1), X(s), h - B + 14); } g.fillText('Time (s)', (L + w - R) / 2, h - 8);
  g.strokeStyle = '#e9e7df'; g.lineWidth = 1.5; g.beginPath(); data.tt.forEach((s, i) => i ? g.lineTo(X(s), Y(data.truth[i])) : g.moveTo(X(s), Y(data.truth[i]))); g.stroke();
  for (const v of V) {
    if (!on.has(v.id)) continue;
    const ys = data.methods[v.id].values, idx = [gi[0] - 1, ...gi, gi[gi.length - 1] + 1];
    g.strokeStyle = v.color; g.lineWidth = 2; g.setLineDash(v.dash); g.beginPath();
    idx.forEach((i, k) => { const y = ys[i] ?? data.x[i]; k ? g.lineTo(X(data.t[i]), Y(y)) : g.moveTo(X(data.t[i]), Y(y)); }); g.stroke(); g.setLineDash([]);
  }
  data.t.forEach((s, i) => { if (data.x[i] !== null) { g.fillStyle = '#3987e5'; g.beginPath(); g.arc(X(s), Y(data.x[i]), 2.5, 0, 7); g.fill(); }
    if (data.removed[i] !== null) { g.strokeStyle = '#8d98a8'; g.beginPath(); g.arc(X(s), Y(data.removed[i]), 3, 0, 7); g.stroke(); } });
  $('legend').innerHTML = `<span><svg class="key" viewBox="0 0 20 8"><line x1="0" y1="4" x2="20" y2="4" stroke="#e9e7df" stroke-width="3"/></svg>Truth</span><span><svg class="key" viewBox="0 0 20 8"><circle cx="10" cy="4" r="3" fill="#3987e5"/></svg>Samples used</span><span><svg class="key" viewBox="0 0 20 8"><circle cx="10" cy="4" r="3" fill="none" stroke="#8d98a8"/></svg>Samples removed</span>`;
  $('tab').innerHTML = V.map(v => `<tr><td>${key(v)}${v.name}</td><td>${data.methods[v.id].rmse.toFixed(2)}°</td></tr>`).join('');
}
let last = 0, wait;
async function update() {
  showValues();
  const q = new URLSearchParams(); for (const id of ['duration', 'sigma', 'seed']) q.set(id, $(id).value);
  const me = ++last;
  try { const r = await fetch('/api/b3?' + q); if (!r.ok) throw new Error('Check the parameters.'); const d = await r.json(); if (me !== last) return; data = d; $('err').textContent = ''; draw(); }
  catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
document.querySelectorAll('aside input:not([data-m])').forEach(e => e.addEventListener('input', () => { showValues(); clearTimeout(wait); wait = setTimeout(update, 120); }));
document.querySelectorAll('[data-m]').forEach(e => e.addEventListener('input', () => { e.checked ? on.add(e.dataset.m) : on.delete(e.dataset.m); draw(); }));
addEventListener('resize', draw); tabs(draw); autoResults('B3'); await update(); document.fonts.ready.then(draw);
