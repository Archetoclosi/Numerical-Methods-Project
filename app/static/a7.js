// Drawing only: every number comes from the Python server.
import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, deg, meshEdges, windowOn, drawFace, lineChart, context } from './common.js';

nav('A7');
sliders('prob', [['yaw', 'Yaw', -90, 90, 1, 40, '°'], ['distance', 'Distance', 40, 100, 1, 60, ' cm'], ['sigma', 'Noise', 0, 4, 0.5, 1, ' px'], ['outliers', 'Outliers', 0, 0.5, 0.05, 0, '%']]);
fromUrl();
const edges = await meshEdges();
const num = e => (e >= 1e4 || Math.abs(e) < 0.001 ? e.toExponential(1) : e.toPrecision(3));
let data;
function calibration() {
  const [g, w, h] = context($('cal')), L = 46, B = 40, T = 8, R = 8;
  const top = Math.max(0.1, ...data.errors, ...data.predicted) * 1.1, s = Math.min((w - L - R), (h - T - B)) / top;
  const X = v => L + v * s, Y = v => h - B - v * s;
  g.strokeStyle = '#435066'; g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(top), Y(top)); g.stroke();
  g.strokeStyle = '#2b3545'; g.strokeRect(X(0), Y(top), top * s, top * s);
  g.fillStyle = '#b3bbc6'; g.textAlign = 'center';
  for (let i = 0; i <= 4; i++) { const v = top * i / 4; g.fillText(v.toPrecision(2), X(v), h - B + 14); g.textAlign = 'right'; g.fillText(v.toPrecision(2), L - 6, Y(v)); g.textAlign = 'center'; }
  g.fillText('Predicted error (deg)', X(top / 2), h - 8);
  g.save(); g.translate(9, Y(top / 2)); g.rotate(-Math.PI / 2); g.fillText('Actual error (deg)', 0, 0); g.restore();
  g.fillStyle = '#3987e5';
  data.errors.forEach((e, i) => { g.beginPath(); g.arc(X(data.predicted[i]), Y(e), 3, 0, 7); g.fill(); });
}
function draw() {
  if (!data || $('explore').hidden) return;
  if (!data.enough) { $('err').textContent = 'Fewer than 4 landmarks are visible: no pose can be computed.'; return; }
  drawFace($('img'), edges, data.mesh2d, data.observed, data.outlier, windowOn(data.observed), '#3987e5');
  calibration();
  $('f_e').textContent = deg(data.error); $('f_c').textContent = deg(data.scores.covariance);
  $('f_k').textContent = num(data.scores.kappa_scaled); $('f_r').textContent = num(data.scores.kappa_raw);
  $('f_w').textContent = data.eye.toFixed(4); $('f_n').textContent = data.n;
  $('f_l').textContent = num(data.lambda_min); $('f_i').textContent = data.iterations; $('f_g').textContent = num(data.gershgorin);
  const pick = k => data.sweep.map(s => s ? s[k] : null), what = $('what').value;
  const S = { covariance: [[pick('covariance'), '#3987e5', [], 'Predicted'], [pick('error'), '#d95926', [8, 3], 'Actual, one run per yaw']],
    kappa: [[pick('kappa_scaled'), '#199e70', [], 'Scaled kappa'], [pick('kappa_raw'), '#c98500', [10, 3, 2, 3], 'Raw kappa']],
    eye: [[pick('eye'), '#d55181', [], 'Eye half width; the current threshold is 0.01']] }[what];
  $('legend').innerHTML = S.map(([, c, d, n]) => `<svg class="key" viewBox="0 0 20 8"><line x1="0" y1="4" x2="20" y2="4" stroke="${c}" stroke-width="3" stroke-dasharray="${d.join(' ')}"/></svg>${n}`).join(' &nbsp; ');
  lineChart($('sweep'), { x: data.yaws, xlabel: 'Yaw (deg)', log: what === 'kappa', lo: what === 'kappa' ? null : 0, marker: +$('yaw').value, series: S.map(([y, color, dash]) => ({ y, color, dash })) });
}
let last = 0, wait;
async function update() {
  showValues();
  const q = new URLSearchParams();
  for (const id of ['yaw', 'distance', 'sigma', 'outliers', 'subset', 'seed']) q.set(id, $(id).value);
  q.set('only_visible', $('only_visible').checked);
  const me = ++last;
  try {
    const r = await fetch('/api/a7?' + q);
    if (!r.ok) throw new Error('Check the parameters: the seed must be a whole number, 0 or more.');
    const d = await r.json();
    if (me !== last) return;
    data = d; $('err').textContent = ''; draw();
  } catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
document.querySelectorAll('aside input, aside select').forEach(e => e.addEventListener('input', () => { if (e.id === 'what') return draw(); showValues(); clearTimeout(wait); wait = setTimeout(update, 150); }));
addEventListener('resize', draw);
tabs(draw);
autoResults('A7');
await update();
document.fonts.ready.then(draw);
