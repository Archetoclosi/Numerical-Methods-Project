// Shared page shell: navigation, tabs, sliders. No math here.
export const $ = id => document.getElementById(id);
const A = ['Projection', 'Linear start', 'Inner step', 'Solvers', 'Outliers', 'Warm start', 'Reliability', 'Recordings'];
const B = ['Signal', 'Spline system', 'Gaps', 'Filters', 'Distraction index', 'Monte Carlo', 'Sessions', 'Gaze'];
const PAGES = { A1: './', A2: 'a2.html', A3: 'a3.html', A4: 'a4.html', A5: 'a5.html', A6: 'a6.html', A7: 'a7.html', A8: 'a8.html', B1: 'b1.html', B2: 'b2.html', B3: 'b3.html', B4: 'b4.html', B5: 'b5.html', B6: 'b6.html', B7: 'b7.html', B8: 'b8.html' };
export function nav(current) {
  for (const [id, p, t] of [['na', 'A', A], ['nb', 'B', B]])
    $(id).innerHTML = t.map((x, i) => {
      const k = p + (i + 1), body = `<span>${k}</span>${x}`;
      return `<li ${k === current ? 'aria-current="page"' : ''}>${PAGES[k] ? `<a href="${PAGES[k]}">${body}</a>` : body}</li>`;
    }).join('');
}
export const unit = {};
export function sliders(box, list) {
  $(box).innerHTML = list.map(([id, name, lo, hi, st, v, u]) => {
    unit[id] = u;
    return `<label class="r"><span>${name}<output id="o_${id}"></output></span><input type="range" id="${id}" min="${lo}" max="${hi}" step="${st}" value="${v}"></label>`;
  }).join('');
}
export function showValues() {
  for (const id in unit) $('o_' + id).textContent = (unit[id] === '%' ? Math.round($(id).value * 100) : $(id).value) + unit[id];
}
// Parameters can be set from the URL, for example ?yaw=60&sigma=1
export function fromUrl() {
  for (const [k, v] of new URLSearchParams(location.search)) {
    const e = $(k);
    if (e?.matches('aside input, aside select')) e.type === 'checkbox' ? e.checked = v === 'true' : e.value = v;
  }
}
export function tabs(onExplore) {
  const tab = r => {
    $('results').hidden = !r; $('explore').hidden = r;
    document.querySelector('.app').classList.toggle('plain', r); // the sliders do not act on saved results
    $('te').setAttribute('aria-pressed', !r); $('tr').setAttribute('aria-pressed', r);
    if (!r) onExplore();
  };
  $('te').onclick = () => tab(false); $('tr').onclick = () => tab(true);
  if (location.hash === '#saved') tab(true);
}
export const serverError = e => e instanceof TypeError ? 'The server is not answering. Start it with: uvicorn app.server:app' : e.message;
// Prediction and verdict, saved by the experiment itself.
export async function report(step) {
  const r = await fetch(`/results/${step}/report.json`);
  if (!r.ok) return;
  const d = await r.json();
  $('meta').textContent = `Saved experiment, run on ${d.date}. Trials per case: ${d.trials}. Random seed: ${d.seed}.`;
  $('report').innerHTML = '<div><h2></h2><p></p></div><div><h2>Verdict</h2><p></p></div>';
  const [p, v] = $('report').querySelectorAll('p');
  $('report').querySelector('h2').textContent = d.predicted_in_advance ? 'Prediction, from the diary' : 'Expectation';
  p.textContent = d.prediction;
  if (d.disclosure) { const q = document.createElement('p'); q.className = 'note'; q.textContent = 'Disclosure: ' + d.disclosure; p.after(q); }
  if (d.valid) {
    const ul = document.createElement('ul');
    for (const c of d.claims) { const li = document.createElement('li'); li.textContent = c; ul.append(li); }
    v.replaceWith(ul);
    if (d.recommendation) { const h = document.createElement('h2'), q = document.createElement('p'); h.className = 'gap'; h.textContent = 'Recommendation, an opinion'; q.textContent = d.recommendation; ul.after(h, q); }
  }
  else { v.className = 'err'; v.textContent = 'The saved verdict no longer matches the data and must be rewritten: ' + d.failed.join(' '); }
}

// Results tab built from report.json: figures, tables, prediction, verdict.
export async function autoResults(step, before = '') {
  const r = await fetch(`/results/${step}/report.json`);
  if (!r.ok) { $('results').innerHTML = `<p class="note">No saved experiment yet. Run: python -m nmproj run ${step}</p>`; return; }
  const d = await r.json(), esc = s => s.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]);
  $('results').innerHTML = before + '<p class="note" id="meta"></p><div class="pv first" id="report"></div>' +
    d.figures.map(f => `<h2 class="gap">${esc(f.title)}</h2><p class="note">${esc(f.note)}</p><img class="figure" src="/results/${step}/${f.file}" alt="${esc(f.title)}">`).join('') +
    d.tables.map(t => `<h2 class="gap">${esc(t.title)}</h2><p class="note">${esc(t.note)}</p><div class="scroll"><table><thead><tr>${t.columns.map(c => `<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${t.rows.map(x => `<tr>${x.map(c => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`).join('');
  await report(step);
}
// Drawing helpers shared by the Explore pages.
export function context(c) {
  const d = devicePixelRatio, w = c.clientWidth, h = c.clientHeight;
  c.width = w * d; c.height = h * d;
  const g = c.getContext('2d'); g.scale(d, d);
  g.font = '13px "Schibsted Grotesk", system-ui'; g.textBaseline = 'middle';
  return [g, w, h];
}
export const SOLVERS = [['gn', 'Gauss-Newton', '#3987e5', []], ['lm', 'Levenberg-Marquardt', '#d95926', [8, 3]], ['gd', 'Gradient descent', '#199e70', [2, 3]], ['fr', 'CG Fletcher-Reeves', '#c98500', [10, 3, 2, 3]], ['pr', 'CG Polak-Ribière', '#d55181', [5, 4]], ['adam', 'ADAM', '#9085e9', [14, 4]]]
  .map(([id, name, color, dash]) => ({ id, name, color, dash }));
export const key = v => `<svg class="key" viewBox="0 0 20 8" aria-hidden="true"><line x1="0" y1="4" x2="20" y2="4" stroke="${v.color}" stroke-width="3" stroke-dasharray="${v.dash.join(' ')}"/></svg>`;
export const deg = e => e === null ? '–' : (e >= 0.01 ? e.toFixed(2) : e.toExponential(0)) + '°';
export async function meshEdges() {
  const m = await (await fetch('/api/model')).json();
  return [...new Set(m.faces.flatMap(([a, b, c]) => [[a, b], [b, c], [c, a]].map(e => e.sort((x, y) => x - y).join())))].map(e => e.split(',').map(Number));
}
// A window on the image that contains the points, with room for the chin.
export function windowOn(points) {
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const half = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * 0.95;
  return { half, x: (Math.min(...xs) + Math.max(...xs)) / 2, y: (Math.min(...ys) + Math.max(...ys)) / 2 + half * 0.25 };
}
export function drawFace(canvas, edges, mesh, observed, outlier, win, color) {
  const [g, w, h] = context(canvas), s = Math.min(w, h) / (2 * win.half);
  const at = p => [w / 2 + (p[0] - win.x) * s, h / 2 + (p[1] - win.y) * s];
  if (mesh) {
    g.strokeStyle = color; g.globalAlpha = 0.5; g.beginPath();
    for (const [a, b] of edges) { g.moveTo(...at(mesh[a])); g.lineTo(...at(mesh[b])); }
    g.stroke(); g.globalAlpha = 1;
  }
  observed.forEach((p, i) => { g.fillStyle = outlier?.[i] ? '#ff8a78' : '#e9e7df'; g.beginPath(); g.arc(...at(p), outlier?.[i] ? 3 : 2, 0, 7); g.fill(); });
  if (!mesh) { g.fillStyle = '#b3bbc6'; g.textAlign = 'center'; g.fillText('No valid pose', w / 2, 14); }
}
// Line chart, log y by default. series: [{y, color, dash}], x: shared values.
export function lineChart(canvas, { x, series, xlabel, marker = null, log = true, lo = null, hi = null, dots = false }) {
  const [g, w, h] = context(canvas), L = 62, R = 14, T = 10, B = 42;
  const f = log ? v => Math.log10(Math.max(v, 1e-16)) : v => v;
  const vals = series.flatMap(s => s.y).filter(v => v !== null && Number.isFinite(v)).map(f);
  if (!vals.length) return null;
  let a = lo ?? Math.min(...vals), b = hi ?? Math.max(...vals);
  if (log) { a = Math.floor(a); b = Math.ceil(b); }
  if (b - a < 1e-9) b = a + 1;
  const X = v => L + (w - L - R) * (v - x[0]) / (x[x.length - 1] - x[0] || 1), Y = v => T + (h - T - B) * (b - f(v)) / (b - a);
  const n = log ? Math.max(1, Math.ceil((b - a) / 6)) : (b - a) / 5;
  for (let t = a; t <= b + 1e-9; t += n) {
    const yy = T + (h - T - B) * (b - t) / (b - a);
    g.strokeStyle = '#2b3545'; g.beginPath(); g.moveTo(L, yy); g.lineTo(w - R, yy); g.stroke();
    g.fillStyle = '#b3bbc6'; g.textAlign = 'right'; g.fillText(log ? '1e' + t : +t.toPrecision(3), L - 8, yy);
  }
  g.textAlign = 'center';
  for (let i = 0; i <= 6; i++) { const v = x[0] + (x[x.length - 1] - x[0]) * i / 6; g.fillText(+v.toFixed(1), X(v), h - B + 16); }
  g.fillText(xlabel, (L + w - R) / 2, h - 8);
  if (marker !== null) { g.strokeStyle = '#8d98a8'; g.beginPath(); g.moveTo(X(marker), T); g.lineTo(X(marker), h - B); g.stroke(); }
  for (const s of series) {
    g.strokeStyle = g.fillStyle = s.color; g.lineWidth = s.width ?? 2; g.setLineDash(s.dash ?? []); g.beginPath();
    let pen = false;
    s.y.forEach((v, i) => { if (v === null || v === undefined || i >= x.length) { pen = false; return; } pen ? g.lineTo(X(x[i]), Y(v)) : g.moveTo(X(x[i]), Y(v)); pen = true; });
    g.stroke(); g.setLineDash([]);
    if (dots) s.y.forEach((v, i) => { if (v !== null) { g.beginPath(); g.arc(X(x[i]), Y(v), 3, 0, 7); g.fill(); } });
  }
  return { X, invert: px => x[0] + (px - L) / (w - L - R) * (x[x.length - 1] - x[0]) };
}
