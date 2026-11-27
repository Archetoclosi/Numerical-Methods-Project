// Drawing only: every number comes from the Python server.
import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, context } from './common.js';

nav('B1');
sliders('common', [['duration', 'Window', 5, 60, 5, 30, ' s']]);
sliders('syn', [['sigma', 'Noise', 0, 4, 0.1, 0.4, '°'], ['gap_rate', 'Gaps per second', 0, 1, 0.05, 0.1, ''], ['max_gap', 'Longest gap', 0.1, 10, 0.1, 1, ' s']]);
sliders('sig', [['session', 'Session', 0, 96, 1, 0, ''], ['start', 'Start', 0, 120, 1, 0, ' s']]);
fromUrl();
let data;
const COLORS = { measured: '#3987e5', truth: '#e9e7df', stored: '#d95926' };
function plot(canvas, series, bands) {
  const [g, w, h] = context(canvas), L = 52, R = 12, T = 8, B = 38, t = data.t;
  const v = series.flatMap(s => s.y).filter(x => x !== null);
  let a = Math.min(...v), b = Math.max(...v); const pad = (b - a) * 0.08 || 1; a -= pad; b += pad;
  const X = x => L + (w - L - R) * (x - t[0]) / (t[t.length - 1] - t[0]), Y = y => T + (h - T - B) * (b - y) / (b - a);
  g.fillStyle = '#2b3545';
  for (const [p, q] of bands) g.fillRect(X(p), T, Math.max(1, X(q) - X(p)), h - T - B);
  g.fillStyle = '#b3bbc6'; g.textAlign = 'right';
  for (let i = 0; i <= 4; i++) { const y = a + (b - a) * i / 4; g.strokeStyle = '#2b3545'; g.beginPath(); g.moveTo(L, Y(y)); g.lineTo(w - R, Y(y)); g.stroke(); g.fillText((Math.round(y * 10) / 10 || 0).toFixed(b - a < 10 ? 1 : 0), L - 8, Y(y)); }
  g.textAlign = 'center';
  for (let i = 0; i <= 6; i++) { const x = t[0] + (t[t.length - 1] - t[0]) * i / 6; g.fillText(x.toFixed(0), X(x), h - B + 14); }
  g.fillText('Time (s)', (L + w - R) / 2, h - 8);
  for (const s of series) {
    g.strokeStyle = s.color; g.lineWidth = s.width ?? 1.5; g.setLineDash(s.dash ?? []); g.beginPath(); let pen = false;
    s.y.forEach((y, i) => { if (y === null) { pen = false; return; } pen ? g.lineTo(X(t[i]), Y(y)) : g.moveTo(X(t[i]), Y(y)); pen = true; });
    g.stroke(); g.setLineDash([]);
  }
}
function draw() {
  if (!data?.t || $('explore').hidden) return;
  const bands = []; let open = null;
  data.x.forEach((y, i) => { if (y === null && open === null) open = data.t[Math.max(0, i - 1)]; if (y !== null && open !== null) { bands.push([open, data.t[i]]); open = null; } });
  if (open !== null) bands.push([open, data.t[data.t.length - 1]]);
  const series = [{ y: data.x, color: COLORS.measured }];
  if (data.truth) series.push({ y: data.truth, color: COLORS.truth, width: 2 });
  if (data.stored) series.push({ y: data.stored, color: COLORS.stored, width: 2, dash: [8, 3] });
  plot($('chart'), series, bands);
  plot($('dt'), [{ y: [null, ...data.t.slice(1).map((x, i) => 1000 * (x - data.t[i]))], color: COLORS.measured }], []);
  const item = (c, n, d = '') => `<span><svg class="key" viewBox="0 0 20 8"><line x1="0" y1="4" x2="20" y2="4" stroke="${c}" stroke-width="3" stroke-dasharray="${d}"/></svg>${n}</span>`;
  $('legend').innerHTML = data.truth ? item(COLORS.measured, 'Measured') + item(COLORS.truth, 'Truth') : item(COLORS.measured, 'Before the EMA, recovered') + item(COLORS.stored, 'As stored, after the EMA', '8 3');
  const d = data.t.slice(1).map((x, i) => x - data.t[i]).sort((p, q) => p - q);
  $('f_n').textContent = data.t.length; $('f_m').textContent = (100 * data.missing).toFixed(1) + '%'; $('f_d').textContent = (1000 * d[d.length >> 1]).toFixed(0) + ' ms';
  $('f_l').textContent = data.labels ? 'Scenarios in view: ' + [...new Set(data.labels)].join(', ') : '';
}
let last = 0, wait;
async function update() {
  showValues();
  const syn = $('source').value === 'synthetic';
  $('syn').hidden = !syn; $('seedbox').hidden = !syn; $('sig').hidden = syn;
  const q = new URLSearchParams();
  for (const id of ['source', 'duration', 'sigma', 'gap_rate', 'max_gap', 'session', 'start', 'seed']) q.set(id, $(id).value);
  const me = ++last;
  try {
    const r = await fetch('/api/b1?' + q);
    if (!r.ok) throw new Error('Check the parameters: the seed must be a whole number, 0 or more.');
    const d = await r.json();
    if (me !== last) return;
    if (d.private_off) throw new Error('Private sessions are off. Start the server with NMPROJ_PRIVATE=1 to explore them on this computer; never on a shared screen.');
    if (d.missing_data) throw new Error('The Sigillum sessions are not on this computer. Write their folder in sigillum_path.txt or set SIGILLUM_RESULTS.');
    if (d.unreadable) throw new Error(`The ${d.unreadable}.`);
    if (d.empty) throw new Error(`This session has ${d.length.toFixed(0)} s: choose an earlier start.`);
    data = d; $('err').textContent = ''; draw();
  } catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
document.querySelectorAll('aside input, aside select').forEach(e => e.addEventListener('input', () => { showValues(); clearTimeout(wait); wait = setTimeout(update, 120); }));
addEventListener('resize', draw);
tabs(draw);
autoResults('B1');
await update();
document.fonts.ready.then(draw);
