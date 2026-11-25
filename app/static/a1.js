// Drawing only: every number comes from the Python server.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

import { $, nav, sliders as build, showValues, fromUrl, tabs, serverError } from './common.js';

nav('A1');
const sliders = {
  pose: [['yaw', 'Yaw', -90, 90, 1, 25, '°'], ['pitch', 'Pitch', -40, 40, 1, 0, '°'], ['roll', 'Roll', -30, 30, 1, 0, '°'], ['distance', 'Distance', 40, 100, 1, 60, ' cm']],
  dist: [['sigma', 'Noise', 0, 4, 0.5, 0, ' px'], ['outliers', 'Outliers', 0, 0.5, 0.05, 0, '%']],
};
for (const [box, list] of Object.entries(sliders)) build(box, list);
fromUrl();

const model = await (await fetch('/api/model')).json();
const edges = [...new Set(model.faces.flatMap(([a, b, c]) => [[a, b], [b, c], [c, a]].map(e => e.sort((x, y) => x - y).join())))].map(e => e.split(',').map(Number));

const renderer = new THREE.WebGLRenderer({ canvas: $('c3'), antialias: true });
renderer.setClearColor(0x131924);
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(32, 4 / 3, 1, 500);
const face = new THREE.Group(); scene.add(face);
const mesh = new THREE.BufferGeometry();
mesh.setIndex(model.faces.flat());
// Filled face in the background color hides the far side of the wireframe.
face.add(new THREE.Mesh(mesh, new THREE.MeshBasicMaterial({ color: 0x131924, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2 })));
const wire = new THREE.BufferGeometry(); wire.setIndex(edges.flat());
face.add(new THREE.LineSegments(wire, new THREE.LineBasicMaterial({ color: 0x66758c })));
const pts = new THREE.BufferGeometry();
const dots = new THREE.PointsMaterial({ color: 0xe9e7df, size: 5 * devicePixelRatio, sizeAttenuation: false });
// Pull the dots slightly towards the viewer so the surface does not cut them.
dots.onBeforeCompile = s => { s.vertexShader = s.vertexShader.replace('#include <project_vertex>', '#include <project_vertex>\ngl_Position.z -= 0.004 * gl_Position.w;'); };
face.add(new THREE.Points(pts, dots));
const PLANE = 18; // where the image plane is drawn, in cm from the camera
const lines = (color, opacity) => {
  const g = new THREE.BufferGeometry();
  face.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity })));
  return g;
};
const rays = lines(0xe9e7df, 0.22), frustum = lines(0x9cc4f5, 0.9);
const pixels = new THREE.BufferGeometry(), badPixels = new THREE.BufferGeometry();
for (const [g, color] of [[pixels, 0xe9e7df], [badPixels, 0xff8a78]]) {
  const m = dots.clone(); m.color.set(color); m.size = 3 * devicePixelRatio;
  face.add(new THREE.Points(g, m));
}
cam.position.set(102, 50, 20);
const orbit = new OrbitControls(cam, $('c3')); orbit.enablePan = false;
orbit.target.set(0, 0, -44); orbit.maxDistance = 220; orbit.update();
const render = () => {
  const c = $('c3'); if (!c.clientWidth) return;
  renderer.setPixelRatio(devicePixelRatio); renderer.setSize(c.clientWidth, c.clientHeight, false);
  renderer.render(scene, cam);
};
orbit.addEventListener('change', render);

let data;
function draw3() {
  // OpenCV frame to Three.js frame: flip y and z. The camera is at the origin.
  const set = (g, list) => {
    g.setAttribute('position', new THREE.Float32BufferAttribute(list.flatMap(([x, y, z]) => [x, -y, -z]), 3));
    g.computeBoundingSphere();
  };
  // A pixel as a 3D point on the drawn image plane.
  const onPlane = ([u, v]) => [(u - data.center[0]) * PLANE / data.focal, (v - data.center[1]) * PLANE / data.focal, PLANE];
  const o = [0, 0, 0];
  set(mesh, data.pose_vertices); set(wire, data.pose_vertices); set(pts, data.points3d);
  set(rays, data.points3d.flatMap(p => [p, o]));
  set(pixels, data.observed.filter((_, i) => !data.outlier[i]).map(onPlane));
  set(badPixels, data.observed.filter((_, i) => data.outlier[i]).map(onPlane));
  const c = [[0, 0], [data.width, 0], [data.width, data.height], [0, data.height]].map(onPlane);
  set(frustum, c.flatMap((p, i) => [p, c[(i + 1) % 4], o, p]));
  render();
}
function draw2() {
  const c = $('c2'); if (!c.clientWidth) return;
  const d = devicePixelRatio, s = c.clientWidth / data.width;
  c.width = c.clientWidth * d; c.height = c.clientHeight * d;
  const g = c.getContext('2d'); g.scale(d * s, d * s);
  g.strokeStyle = '#435066'; g.lineWidth = 1 / s; g.beginPath();
  for (const [a, b] of edges) { g.moveTo(...data.mesh2d[a]); g.lineTo(...data.mesh2d[b]); }
  g.stroke();
  data.observed.forEach(([x, y], i) => {
    if (data.outlier[i]) {
      g.strokeStyle = '#ff8a78'; g.lineWidth = 1 / s; g.beginPath(); g.moveTo(...data.exact[i]); g.lineTo(x, y); g.stroke();
      const q = 5 / s; g.lineWidth = 2 / s; g.beginPath(); g.moveTo(x - q, y - q); g.lineTo(x + q, y + q); g.moveTo(x + q, y - q); g.lineTo(x - q, y + q); g.stroke();
    } else { g.fillStyle = '#e9e7df'; g.beginPath(); g.arc(x, y, 3 / s, 0, 7); g.fill(); }
  });
}
let last = 0;
async function update() {
  const q = new URLSearchParams();
  for (const id of ['yaw', 'pitch', 'roll', 'distance', 'sigma', 'outliers', 'mode', 'subset', 'seed']) q.set(id, $(id).value);
  q.set('only_visible', $('only_visible').checked);
  showValues();
  const me = ++last;
  try {
    const r = await fetch('/api/a1?' + q);
    if (me !== last) return;
    if (!r.ok) throw new Error('Check the parameters: the seed must be a whole number, 0 or more.');
    const d = await r.json();
    if (me !== last) return;
    data = d; $('err').textContent = '';
    $('n').textContent = d.n; $('m').textContent = 2 * d.n;
    $('cost').textContent = d.cost < 1e-12 ? '0' : d.cost.toFixed(1);
    $('w').textContent = d.theta.slice(0, 3).map(v => v.toFixed(3)).join(', ');
    draw3(); draw2();
  } catch (e) {
    if (me === last) $('err').textContent = serverError(e);
  }
}
document.querySelectorAll('aside input, aside select').forEach(e => e.addEventListener('input', update));
$('fig').onerror = () => { $('fig').hidden = true; $('nofig').hidden = false; };
$('fig').src = '/results/A1/jacobian_check_dark.png';
addEventListener('resize', () => { if (data) { render(); draw2(); } });
await update();
document.fonts.ready.then(() => document.body.dataset.ready = '1');
tabs(() => { if (data) { draw3(); draw2(); } });
