import { $, nav, sliders, showValues, fromUrl, tabs, serverError, autoResults, context } from './common.js';
nav('B7');
sliders('prob', [['session', 'Session', 0, 96, 1, 0, '']]);
fromUrl();
const LAB = { safe: '#2b4a3a', distracted: '#4a2b2b', photographing: '#3a3550', multi_viewer: '#4a4530', none: null, unknown: null };
let data;
function draw() {
  if (!data?.t || $('explore').hidden) return;
  const [g, w, h] = context($('chart')), L = 48, R = 12, T = 8, B = 38, t = data.t, a = -60, b = 60;
  const X = s => L + (w - L - R) * (s - t[0]) / (t[t.length - 1] - t[0]), Y = v => T + (h - T - B) * (b - Math.max(a, Math.min(b, v))) / (b - a);
  data.labels.forEach((l, i) => { if (LAB[l] && i) { g.fillStyle = LAB[l]; g.fillRect(X(t[i - 1]), T, X(t[i]) - X(t[i - 1]) + 1, h - T - B); } });
  for (const v of [-20, 20]) { g.strokeStyle = '#8d98a8'; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(w - R, Y(v)); g.stroke(); g.setLineDash([]); }
  g.fillStyle = '#b3bbc6'; g.textAlign = 'right'; for (const v of [-60, -20, 0, 20, 60]) g.fillText(v, L - 8, Y(v));
  g.textAlign = 'center'; for (let i = 0; i <= 6; i++) { const s = t[0] + (t[t.length - 1] - t[0]) * i / 6; g.fillText(s.toFixed(0), X(s), h - B + 14); } g.fillText('Time (s)', (L + w - R) / 2, h - 8);
  for (const [k, c] of [['yaw', '#3987e5'], ['pitch', '#c98500']]) { g.strokeStyle = c; g.lineWidth = 1; g.beginPath(); let pen = false; data[k].forEach((v, i) => { if (v === null) { pen = false; return; } pen ? g.lineTo(X(t[i]), Y(v)) : g.moveTo(X(t[i]), Y(v)); pen = true; }); g.stroke(); }
  $('legend').innerHTML = `<span><svg class="key" viewBox="0 0 20 8"><line x1="0" y1="4" x2="20" y2="4" stroke="#3987e5" stroke-width="3"/></svg>Yaw</span><span><svg class="key" viewBox="0 0 20 8"><line x1="0" y1="4" x2="20" y2="4" stroke="#c98500" stroke-width="3"/></svg>Pitch minus its median</span><span><svg class="key" viewBox="0 0 20 8"><rect width="20" height="8" fill="#2b4a3a"/></svg>safe</span><span><svg class="key" viewBox="0 0 20 8"><rect width="20" height="8" fill="#4a2b2b"/></svg>distracted</span><span>Dashed: ±20°</span>`;
  const pc = v => v === null ? '–' : (100 * v).toFixed(1) + '%';
  $('tab').innerHTML = data.runs.map(r => `<tr><td>${r.start.toFixed(0)}–${r.end.toFixed(0)} s</td><td>${r.label}</td>${['a', 'b', 'c', 'd', 'e'].map(k => `<td>${pc(r[k])}</td>`).join('')}</tr>`).join('') || '<tr><td colspan="7">No safe or distracted run of at least 5 s in this segment.</td></tr>';
}
let last = 0, wait;
async function update() {
  showValues(); const q = new URLSearchParams({ session: $('session').value });
  const me = ++last;
  try {
    const r = await fetch('/api/b7?' + q); const d = await r.json(); if (me !== last) return;
    if (d.private_off) throw new Error('Private sessions are off. Start the server with NMPROJ_PRIVATE=1 to explore them on this computer; never on a shared screen.');
    if (d.missing_data) throw new Error('The Sigillum sessions are not on this computer. Write their folder in sigillum_path.txt or set SIGILLUM_RESULTS.');
    if (d.unreadable) throw new Error(`The ${d.unreadable}.`);
    data = d; $('err').textContent = ''; draw();
  } catch (e) { if (me === last) $('err').textContent = serverError(e); }
}
document.querySelectorAll('aside input').forEach(e => e.addEventListener('input', () => { showValues(); clearTimeout(wait); wait = setTimeout(update, 150); }));
addEventListener('resize', draw); tabs(draw); autoResults('B7'); await update(); document.fonts.ready.then(draw);
