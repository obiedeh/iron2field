/**
 * Interactive 3D replay of a recorded iron2field episode.
 *
 * Recorded: arm and house poses, joint angles, swing, bucket fill, delivery, spill, clearance,
 * guard braking, and where the worker stood. Drawn: the machine and truck bodies,
 * cylinders, terrain, soil grains and light. The boom, stick and bucket are built
 * at the simulator's link lengths and placed on the recorded joints every frame.
 * Everything on screen is a function of episode time, so scrubbing is exact.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const V = (...a) => new THREE.Vector3(...a);
const UP = V(0, 0, 1), WARN = 0.5;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smooth = x => { x = clamp(x, 0, 1); return x * x * (3 - 2 * x); };
/** Repeatable pseudo-random number in 0..1 for two integers. */
const rnd = (a, b = 0) => { const s = Math.sin(a * 127.1 + b * 311.7 + 7.3) * 43758.5453; return s - Math.floor(s); };
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const fetchJson = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); };

/* ---------- small building kit ---------- */
const std = (color, roughness = 0.6, metalness = 0.05, more = {}) => new THREE.MeshStandardMaterial({ color, roughness, metalness, ...more });
const MAT = {
  body: std(0x1f5f8b, 0.42, 0.1), arm: std(0xd9dad4, 0.45, 0.1), dark: std(0x24262a, 0.75, 0.2), steel: std(0x5b5e61, 0.5, 0.6), chrome: std(0xdfe3e6, 0.12, 0.95),
  worn: std(0x6b5f52, 0.7, 0.45), rubber: std(0x191a1b, 0.92), glass: new THREE.MeshPhysicalMaterial({ color: 0x1b2a33, roughness: 0.05, metalness: 0.1, clearcoat: 1, transparent: true, opacity: 0.72 }),
  truck: std(0xe6e3da, 0.45, 0.1), bed: std(0xa8482b, 0.6, 0.2), light: new THREE.MeshStandardMaterial({ color: 0xfff3d6, emissive: 0x554a33 }),
  vest: std(0xff6a13, 0.8), tape: std(0xf3f3e8, 0.5, 0, { emissive: 0x333328 }), cloth: std(0x27364f, 0.9), skin: std(0x8a5a3c, 0.7), helmet: std(0xf7f7f2, 0.35), boot: std(0x3a2a1e, 0.9),
};
const add = (parent, geo, mat, x = 0, y = 0, z = 0) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = m.receiveShadow = true; parent.add(m); return m; };
/** Box with softened edges, centred, sized along x, y, z. */
function block(w, d, h, r = 0.05) {
  r = Math.min(r, w / 2.2, h / 2.2, d / 2.2); const s = new THREE.Shape(), a = w / 2 - r, b = h / 2 - r;
  s.moveTo(-a, -b); s.lineTo(a, -b); s.lineTo(a, b); s.lineTo(-a, b); s.closePath();
  return new THREE.ExtrudeGeometry(s, { depth: d - 2 * r, bevelSize: r, bevelThickness: r, bevelSegments: 2, curveSegments: 4 }).translate(0, 0, -(d - 2 * r) / 2).rotateX(Math.PI / 2);
}
/** Side profile in x and z, extruded across y. */
function plate(points, width, bevel = 0.025) {
  const s = new THREE.Shape(points.map(p => new THREE.Vector2(...p)));
  return new THREE.ExtrudeGeometry(s, { depth: width - 2 * bevel, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 2 }).translate(0, 0, -(width - 2 * bevel) / 2).rotateX(Math.PI / 2);
}
const pin = (r, w) => new THREE.CylinderGeometry(r, r, w, 24);
const rod = (r, l) => new THREE.CylinderGeometry(r, r, l, 20);
/** Place a unit-height cylinder between two points. */
function span(mesh, a, b, length = a.distanceTo(b)) { const d = b.clone().sub(a).normalize(); mesh.quaternion.setFromUnitVectors(V(0, 1, 0), d); mesh.scale.y = length; mesh.position.copy(a).addScaledVector(d, length / 2); }

/* ---------- machine ---------- */
function excavator(scene, geo) {
  const G = {};
  const tracks = new THREE.Group(); scene.add(tracks);
  for (const y of [-1.2, 1.2]) {
    const loop = []; const L = 1.85, R = 0.43; for (let i = 0; i <= 16; i++) { const a = -Math.PI / 2 + Math.PI * i / 16; loop.push([L + R * Math.cos(a), 0.45 + R * Math.sin(a)]); } for (let i = 0; i <= 16; i++) { const a = Math.PI / 2 + Math.PI * i / 16; loop.push([-L + R * Math.cos(a), 0.45 + R * Math.sin(a)]); }
    add(tracks, plate(loop.map(([x, z]) => [x * 0.985, 0.45 + (z - 0.45) * 0.9]), 0.5), MAT.dark, 0, y, 0);
    const n = 52, per = 4 * L + 2 * Math.PI * R, shoes = new THREE.InstancedMesh(block(0.185, 0.62, 0.07, 0.015), MAT.worn, n * 1); shoes.castShadow = shoes.receiveShadow = true; const m = new THREE.Matrix4(), q = new THREE.Quaternion();
    for (let i = 0; i < n; i++) { let s = per * i / n, x, z, a; if (s < 2 * L) { x = -L + s; z = 0.45 - R; a = 0; } else if ((s -= 2 * L) < Math.PI * R) { a = s / R; x = L + R * Math.sin(a); z = 0.45 - R * Math.cos(a); } else if ((s -= Math.PI * R) < 2 * L) { x = L - s; z = 0.45 + R; a = Math.PI; } else { a = Math.PI + (s - 2 * L) / R; x = -L + R * Math.sin(a); z = 0.45 - R * Math.cos(a); }
      m.compose(V(x, y, z), q.setFromAxisAngle(V(0, 1, 0), -a), V(1, 1, 1)); shoes.setMatrixAt(i, m); } tracks.add(shoes);
    for (const x of [-1.85, 1.85]) { add(tracks, pin(0.33, 0.54), MAT.steel, x, y, 0.45); add(tracks, pin(0.13, 0.6), MAT.dark, x, y, 0.45); } for (let i = -3; i <= 3; i++) add(tracks, pin(0.12, 0.56), MAT.steel, i * 0.45, y, 0.2);
  }
  add(tracks, block(2.6, 1.9, 0.4, 0.08), MAT.dark, 0, 0, 0.62); add(tracks, pin(0.72, 0.28).rotateX(Math.PI / 2), MAT.steel, 0, 0, 0.94);

  const house = G.house = new THREE.Group(); scene.add(house);
  add(house, block(3.6, 2.5, 0.24, 0.05), MAT.dark, -0.7, 0, 1.18);
  add(house, plate([[-2.35, 1.28], [-0.35, 1.28], [-0.35, 2.2], [-2.1, 2.2], [-2.35, 2.0]], 2.46, 0.05), MAT.body);
  add(house, block(1.15, 0.72, 0.62, 0.06), MAT.body, 0.35, -0.86, 1.6); add(house, block(0.9, 0.6, 0.05, 0.01), MAT.dark, 0.35, -0.86, 1.94);
  { const c = []; for (let i = 0; i <= 14; i++) { const a = Math.PI / 2 + Math.PI * i / 14; c.push(new THREE.Vector2(-2.2 + 0.72 * Math.cos(a), 1.25 * Math.sin(a))); } const s = new THREE.Shape(c); add(house, new THREE.ExtrudeGeometry(s, { depth: 0.82, bevelSize: 0.05, bevelThickness: 0.05, bevelSegments: 3 }), MAT.dark, 0, 0, 1.22); }
  for (let i = 0; i < 6; i++) for (const y of [-1.245, 1.245]) add(house, block(0.62, 0.02, 0.045, 0.008), MAT.dark, -1.5, y, 1.62 + i * 0.075);
  add(house, rod(0.055, 0.55).rotateX(Math.PI / 2), MAT.steel, -1.7, -0.7, 2.42); add(house, block(0.9, 0.9, 0.08, 0.02), MAT.dark, -1.2, 0.2, 2.24);
  for (const y of [-1.15]) { for (const x of [-1.9, -1.1, -0.4]) add(house, rod(0.02, 0.55).rotateX(Math.PI / 2), MAT.steel, x, y, 2.45); add(house, rod(0.02, 1.52).rotateZ(Math.PI / 2), MAT.steel, -1.15, y, 2.72); }
  const cab = new THREE.Group(); cab.position.set(0.42, 0.8, 1.3); house.add(cab);
  const side = [[-0.72, 0], [0.62, 0], [0.76, 0.55], [0.52, 1.62], [-0.72, 1.62]]; add(cab, plate(side.map(([x, z]) => [x * 0.96, 0.05 + z * 0.95]), 0.86, 0.02), MAT.glass).castShadow = false; add(cab, plate([[-0.74, 0], [0.63, 0], [0.74, 0.42], [-0.74, 0.42]], 0.92, 0.03), MAT.body); add(cab, block(1.36, 0.96, 0.09, 0.03), MAT.body, -0.1, 0, 1.63);
  for (const y of [-0.44, 0.44]) { const bar = (a, b) => { const m = add(cab, new THREE.CylinderGeometry(0.032, 0.032, 1, 10), MAT.dark); span(m, V(a[0], y, a[1]), V(b[0], y, b[1])); }; bar([-0.72, 0.4], [-0.72, 1.6]); bar([0.75, 0.45], [0.52, 1.6]); bar([-0.08, 0.4], [-0.08, 1.6]); }
  add(cab, block(0.42, 0.45, 0.14, 0.05), MAT.dark, -0.28, 0, 0.5); add(cab, block(0.13, 0.45, 0.62, 0.05), MAT.dark, -0.5, 0, 0.82); for (const y of [-0.3, 0.3]) add(cab, block(0.09, 0.15, 0.1, 0.02), MAT.light, 0.56, y, 1.72);
  for (const y of [-0.34, 0.34]) add(house, plate([[-0.25, 1.28], [1.35, 1.28], [1.3, 1.5], [0.72, 2.16], [0.3, 2.16]], 0.07, 0.01), MAT.body, 0, y, 0);
  add(house, pin(0.13, 0.86), MAT.steel, 0.5, 0, 2.0);

  const L1 = geo.boom_length, L2 = geo.stick_length, L3 = geo.bucket_length;
  const boom = G.boom = new THREE.Group(), stick = G.stick = new THREE.Group(), bucket = G.bucket = new THREE.Group(); scene.add(boom, stick, bucket);
  { const mid = u => 1.12 * Math.sin(Math.PI * Math.pow(u, 0.82)), half = u => 0.2 + 0.2 * Math.sin(Math.PI * clamp(u * 0.9 + 0.08, 0, 1)), top = [], low = [];
    for (let i = 0; i <= 26; i++) { const u = i / 26; top.push([u * L1, mid(u) + half(u)]); low.unshift([u * L1, mid(u) - half(u)]); } add(boom, plate([...top, ...low], 0.44, 0.03), MAT.arm);
    G.boomLug = [2.35, mid(2.35 / L1) - 0.18]; G.stickLug = [2.7, mid(2.7 / L1) + 0.5]; add(boom, plate([[2.45, 1.2], [2.95, 1.2], [2.8, G.stickLug[1] + 0.09], [2.6, G.stickLug[1] + 0.09]], 0.2, 0.01), MAT.arm); add(boom, pin(0.1, 1.0), MAT.steel, G.boomLug[0], 0, G.boomLug[1]);
    for (const y of [-0.31, 0.31]) add(boom, plate([[L1 - 0.6, -0.02], [L1 - 0.55, 0.42], [L1 + 0.05, 0.2], [L1 + 0.16, 0], [L1 + 0.05, -0.16]], 0.1, 0.01), MAT.arm, 0, y, 0);
    add(boom, pin(0.2, 0.62), MAT.arm); add(boom, pin(0.12, 0.8), MAT.steel, L1, 0, 0);
    for (const y of [-0.1, 0.02, 0.12]) { const c = new THREE.CatmullRomCurve3([0.08, 0.3, 0.55, 0.8, 0.95].map(u => V(u * L1, y, mid(u) + half(u) + 0.06))); add(boom, new THREE.TubeGeometry(c, 40, 0.022, 8), MAT.rubber); } }
  { G.tail = [-0.82, 0.2]; add(stick, plate([[-0.92, 0.1], [-0.86, 0.32], [0.1, 0.36], [L2 - 0.1, 0.16], [L2 + 0.14, 0], [L2 - 0.1, -0.15], [0.05, -0.22], [-0.25, -0.12]], 0.36, 0.03), MAT.arm); add(stick, pin(0.09, 0.56), MAT.steel, G.tail[0], 0, G.tail[1]); G.lug = [0.32, 0.56]; add(stick, plate([[0.05, 0.3], [0.62, 0.3], [0.42, 0.64], [0.22, 0.64]], 0.18, 0.01), MAT.arm); add(stick, pin(0.08, 0.7), MAT.steel, L2, 0, 0); G.rocker = [L2 - 0.46, 0.02]; add(stick, pin(0.07, 0.62), MAT.steel, G.rocker[0], 0, G.rocker[1]); }
  { const shell = [[-0.1, 0.06], [-0.06, 0.42], [0.2, 0.72], [0.6, 0.83], [1.0, 0.68], [1.24, 0.4], [L3 - 0.1, 0.05]], inner = [[L3 - 0.13, 0], [1.17, 0.35], [0.95, 0.6], [0.6, 0.74], [0.24, 0.64], [0.02, 0.38], [0.0, 0.04]];
    add(bucket, plate([...shell, ...inner], 1.04, 0.012), MAT.worn); for (const y of [-0.51, 0.51]) add(bucket, plate([...shell, [0.0, 0]], 0.045, 0.008), MAT.worn, 0, y, 0);
    for (let i = -2; i <= 2; i++) add(bucket, plate([[L3 - 0.24, 0.12], [L3, 0], [L3 - 0.26, -0.02]], 0.12, 0.008), MAT.steel, 0, i * 0.225, 0);
    G.horn = [-0.13, 0.36]; for (const y of [-0.2, 0.2]) add(bucket, plate([[-0.1, -0.1], [0.12, -0.08], [0.3, 0.72], [0.05, 0.6], [-0.23, 0.42], [-0.2, 0.28]], 0.06, 0.008), MAT.worn, 0, y, 0);
    G.soil = add(bucket, heap(0.52, 0.47, 0.36, 3), soilMat(), 0.62, 0, 0.33); }
  const cyl = (r, x) => { const b = add(scene, new THREE.CylinderGeometry(r, r, 1, 24), MAT.dark), s = add(scene, new THREE.CylinderGeometry(r * 0.55, r * 0.55, 1, 20), MAT.chrome); return { b, s, x }; };
  G.cyl = { boomL: cyl(0.095, 1.42), boomR: cyl(0.095, 1.42), stick: cyl(0.1, 1.75), bucket: cyl(0.085, 1.45) };
  G.links = [0, 1, 2, 3].map(() => add(scene, block(0.1, 0.05, 1, 0.01), MAT.arm));

  const m = new THREE.Matrix4();
  /** Set a link's frame: x along the link, y sideways, z its outer side. */
  const frame = (g, a, b, lat) => { const x = b.clone().sub(a).normalize(), z = x.clone().cross(lat); m.makeBasis(x, lat, z).setPosition(a); g.matrixAutoUpdate = false; g.matrix.copy(m); g.matrixWorldNeedsUpdate = true; };
  const on = (g, [x, z], y = 0) => V(x, y, z).applyMatrix4(g.matrix);
  /** Move the machine to recorded joint points p[0..3] and swing angle. */
  G.pose = (p, swing, fill) => {
    const lat = V(-Math.sin(swing), Math.cos(swing), 0); house.matrixAutoUpdate = false; house.matrix.makeRotationZ(swing); house.matrixWorldNeedsUpdate = true;
    frame(boom, p[0], p[1], lat); frame(stick, p[1], p[2], lat); frame(bucket, p[2], p[3], lat);
    const ram = (c, a, b) => { span(c.s, a, b); span(c.b, a, b, Math.min(c.x, a.distanceTo(b) - 0.12)); };
    ram(G.cyl.boomL, on(house, [1.16, 1.42], 0.44), on(boom, G.boomLug, 0.44)); ram(G.cyl.boomR, on(house, [1.16, 1.42], -0.44), on(boom, G.boomLug, -0.44)); ram(G.cyl.stick, on(boom, G.stickLug), on(stick, G.tail));
    // bucket linkage: rocker on the stick and a link to the bucket horn, solved as two circles
    const A = on(stick, G.rocker), H = on(bucket, G.horn), d = H.clone().sub(A), D = clamp(d.length(), 0.12, 1.02), u = d.normalize(), R1 = 0.5, R2 = 0.55, k = (D * D + R1 * R1 - R2 * R2) / (2 * D), h = Math.sqrt(Math.max(0, R1 * R1 - k * k)), n = u.clone().cross(lat), J = A.clone().addScaledVector(u, k).addScaledVector(n, h);
    ram(G.cyl.bucket, on(stick, G.lug), J);
    G.links.forEach((l, i) => { const y = lat.clone().multiplyScalar(i % 2 ? 0.26 : -0.26), a = (i < 2 ? A : H).clone().add(y), b = J.clone().add(y), z = b.clone().sub(a), len = z.length(); z.normalize(); l.quaternion.setFromRotationMatrix(m.makeBasis(lat.clone().cross(z), lat, z)); l.scale.set(1, 1, len + 0.1); l.position.copy(a).lerp(b, 0.5); });
    const f = Math.cbrt(clamp(fill, 0, 1)); G.soil.visible = fill > 0.02; G.soil.scale.set(f, f, -f);
  };
  return G;
}

/* ---------- soil ---------- */
let soilMaterial;
function soilMat() { return soilMaterial ||= std(0x5e4531, 1, 0, { map: dirt('#7a5c41', 90, 3), side: THREE.DoubleSide }); }
/** Lumpy half-ellipsoid with its base at z = 0. */
function heap(a, b, c, seed) {
  const g = new THREE.SphereGeometry(1, 40, 14, 0, Math.PI * 2, 0, Math.PI / 2).rotateX(Math.PI / 2), p = g.attributes.position;
  for (let i = 0; i < p.count; i++) { const x = p.getX(i), y = p.getY(i), z = p.getZ(i), k = 1 + 0.07 * Math.sin(x * 7 + seed) * Math.cos(y * 6 - seed) + 0.035 * Math.sin(x * 19 + y * 23 + seed); p.setXYZ(i, x * a * k, y * b * k, Math.pow(Math.max(z, 0), 1.25) * c * k); }
  g.computeVertexNormals(); return g;
}
/** Tiling dirt texture: base colour with mottling, clods and stones. */
function dirt(base, repeat, seed) {
  const c = document.createElement('canvas'); c.width = c.height = 512; const x = c.getContext('2d'); x.fillStyle = base; x.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 2600; i++) { const s = i < 160 ? 40 + rnd(i, seed) * 60 : 1 + rnd(i, seed) * 5, a = i < 160 ? 0.05 : 0.22, l = rnd(i, seed + 1) > 0.5; x.fillStyle = l ? `rgba(226,205,172,${a})` : `rgba(44,30,20,${a})`; const px = rnd(i, seed + 2) * 512, py = rnd(i, seed + 3) * 512; for (const ox of [-512, 0, 512]) for (const oy of [-512, 0, 512]) { if (px + ox < -s || px + ox > 512 + s || py + oy < -s || py + oy > 512 + s) continue; x.beginPath(); x.ellipse(px + ox, py + oy, s, s * (0.5 + rnd(i, seed + 4) * 0.5), i, 0, 7); x.fill(); } }
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(repeat / 90, repeat / 90); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}

/* ---------- truck: local x runs from tail to cab, y across ---------- */
function truck(scene, site) {
  const g = new THREE.Group(); g.rotation.z = site.truck_angle; scene.add(g);
  const [r0, r1] = site.truck_radius, L = r1 - r0, c = (r0 + r1) / 2, W = (r0 + r1) * Math.sin(site.truck_half_angle), H = site.truck_height;
  add(g, block(L + 3.3, 0.9, 0.28, 0.04), MAT.dark, c + 1.6, 0, 0.98); const floor = H - 1.0;
  add(g, block(L, W, 0.12, 0.02), MAT.bed, c, 0, floor); for (const s of [-1, 1]) { add(g, block(L, 0.08, 1.0, 0.02), MAT.bed, c, s * W / 2, H - 0.5); add(g, block(L + 0.1, 0.16, 0.12, 0.03), MAT.bed, c, s * W / 2, H); for (let i = 0; i <= 5; i++) add(g, block(0.1, 0.1, 0.95, 0.02), MAT.bed, r0 + 0.1 + i * (L - 0.2) / 5, s * (W / 2 + 0.07), H - 0.52); }
  add(g, block(0.1, W, 1.35, 0.02), MAT.bed, r1, 0, H - 0.35); add(g, block(0.09, W, 0.85, 0.02), MAT.bed, r0, 0, H - 0.6); add(g, block(0.9, W, 0.08, 0.02), MAT.bed, r1 + 0.42, 0, H + 0.34);
  const x = r1 + 1.45; add(g, plate([[-0.95, 0.85], [0.95, 0.85], [1.0, 1.75], [0.82, 2.75], [-0.95, 2.75]], W * 0.98, 0.06), MAT.truck, x, 0, 0); add(g, plate([[0.955, 1.8], [1.05, 1.8], [0.88, 2.62], [0.79, 2.62]], W * 0.86, 0.01), MAT.glass, x, 0, 0);
  for (const s of [-1, 1]) { add(g, plate([[-0.1, 1.8], [0.76, 1.8], [0.64, 2.58], [-0.1, 2.58]], 0.03, 0.005), MAT.glass, x, s * (W * 0.49 + 0.012), 0); add(g, block(0.05, 0.26, 0.17, 0.02), MAT.light, x + 1.02, s * W * 0.36, 1.18); add(g, block(0.08, 0.2, 0.42, 0.03), MAT.dark, x + 0.8, s * (W / 2 + 0.2), 2.2); }
  add(g, block(0.1, W * 0.55, 0.42, 0.02), MAT.dark, x + 1.0, 0, 1.42); add(g, block(0.22, W, 0.28, 0.05), MAT.dark, x + 1.02, 0, 0.8);
  for (const wx of [r0 + 0.62, r0 + 1.86, r1 + 1.75]) for (const s of [-1, 1]) { const w = add(g, new THREE.TorusGeometry(0.36, 0.17, 14, 36).rotateX(Math.PI / 2).scale(1, 1.25, 1), MAT.rubber, wx, s * (W / 2 - 0.16), 0.53); add(g, pin(0.3, 0.26), MAT.steel, wx, w.position.y, 0.53); add(g, pin(0.1, 0.34), MAT.dark, wx, w.position.y, 0.53); }
  const pile = add(g, heap(L * 0.46, W * 0.45, 1, 5), soilMat(), c, 0, floor + 0.07); pile.visible = false;
  return { g, pile, floor, W, r0, r1 };
}

/* ---------- worker ---------- */
function worker(scene, [x, y], height) {
  const g = new THREE.Group(); g.position.set(x, y, 0); g.rotation.z = Math.atan2(-y, -x); g.scale.setScalar(height / 1.86); scene.add(g);
  const limb = (r0, r1, a, b, mat, parent = g) => { const m = add(parent, new THREE.CapsuleGeometry(1, 1, 6, 14), mat), l = a.distanceTo(b); m.geometry = new THREE.CylinderGeometry(r1, r0, l, 16); m.quaternion.setFromUnitVectors(V(0, 1, 0), b.clone().sub(a).normalize()); m.position.copy(a).lerp(b, 0.5); return m; };
  for (const s of [-1, 1]) { add(g, block(0.29, 0.11, 0.11, 0.04), MAT.boot, 0.05, s * 0.115, 0.055); limb(0.062, 0.08, V(0, s * 0.115, 0.1), V(0.015, s * 0.11, 0.5), MAT.cloth); limb(0.08, 0.1, V(0.015, s * 0.11, 0.48), V(0, s * 0.09, 0.93), MAT.cloth); }
  const top = new THREE.Group(); top.position.z = 0.92; g.add(top); const torso = add(top, new THREE.CylinderGeometry(0.2, 0.165, 0.56, 24).rotateX(Math.PI / 2).scale(0.68, 1, 1), MAT.vest, 0, 0, 0.28); torso.castShadow = true;
  add(top, new THREE.SphereGeometry(0.2, 20, 12).scale(0.68, 1, 0.45), MAT.vest, 0, 0, 0.55); for (const z of [0.12, 0.3]) add(top, new THREE.CylinderGeometry(0.193, 0.188, 0.045, 24).rotateX(Math.PI / 2).scale(0.7, 1, 1), MAT.tape, 0, 0, z);
  add(top, new THREE.CylinderGeometry(0.05, 0.055, 0.12, 14).rotateX(Math.PI / 2), MAT.skin, 0, 0, 0.66); add(top, new THREE.SphereGeometry(0.105, 22, 16).scale(1, 0.86, 1.15), MAT.skin, 0.01, 0, 0.79); add(top, new THREE.SphereGeometry(0.135, 24, 12, 0, 7, 0, Math.PI / 2).rotateX(Math.PI / 2).scale(1.08, 0.95, 0.95), MAT.helmet, 0, 0, 0.82); add(top, new THREE.CylinderGeometry(0.155, 0.155, 0.014, 24).rotateX(Math.PI / 2).scale(1.12, 0.92, 1), MAT.helmet, 0.03, 0, 0.822);
  for (const s of [-1, 1]) { const e = V(0.02, s * 0.29, 0.26), h = V(s > 0 ? 0.2 : 0.06, s * 0.27, s > 0 ? 0.32 : 0.02); limb(0.05, 0.062, e, V(0, s * 0.225, 0.52), MAT.vest, top); limb(0.036, 0.048, h, e, MAT.cloth, top); add(top, new THREE.SphereGeometry(0.048, 12, 10), MAT.skin, h.x, h.y, h.z); }
  return { g, top };
}

/* ---------- ground with an open pit where the bucket really goes ---------- */
function terrain(scene, episodes, site) {
  let r0 = 99, r1 = 0, deep = 0;
  for (const e of episodes) for (const j of e.joints) if (j[11] < 0) { const r = Math.hypot(j[9], j[10]); r0 = Math.min(r0, r); r1 = Math.max(r1, r); deep = Math.min(deep, j[11]); }
  r0 -= 0.75; r1 += 0.7; const half = Math.min(1.5, r1 * Math.sin(site.dig_half_angle) + 0.3), depth = Math.max(1.5, -deep + 0.2), inset = 0.5;
  const rim = [], N = 44; for (let i = 0; i < N; i++) { const a = i / N * Math.PI * 2, k = Math.pow(Math.pow(Math.abs(Math.cos(a)), 5) + Math.pow(Math.abs(Math.sin(a)), 5), -0.2), w = 1 + 0.025 * Math.sin(a * 7) + 0.02 * Math.sin(a * 13 + 1); rim.push([(r0 + r1) / 2 + (r1 - r0) / 2 * k * Math.cos(a) * w, half * k * Math.sin(a) * w]); }
  const ground = new THREE.Shape(); ground.absarc(0, 0, 30, 0, Math.PI * 2); ground.holes.push(new THREE.Path(rim.map(p => new THREE.Vector2(...p)))); const map = dirt('#a58a68', 22, 11), mat = std(0xffffff, 1, 0, { map }), g = new THREE.ShapeGeometry(ground, 64), uv = g.attributes.uv; for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * 0.9, uv.getY(i) * 0.9); add(scene, g, mat).castShadow = false;
  const pos = [], uvs = [], idx = [], rings = [[0, 0], [0.12, 0.35], [0.4, 0.9], [inset, 1]], cx = (r0 + r1) / 2; rings.forEach(([s, z], k) => rim.forEach(([x, y], i) => { const n = k ? 0.05 * (rnd(i, k) - 0.5) : 0; pos.push(cx + (x - cx) * (1 - s * 0.55) + n, y * (1 - s * 0.6) + n, -depth * z); uvs.push(i / N * 5, z * 1.4); })); for (let k = 0; k < 3; k++) for (let i = 0; i < N; i++) { const a = k * N + i, b = k * N + (i + 1) % N; idx.push(a, a + N, b, b, a + N, b + N); }
  const c = pos.length / 3; pos.push(cx, 0, -depth - 0.03); uvs.push(0.5, 0.5); for (let i = 0; i < N; i++) idx.push(3 * N + i, c, 3 * N + (i + 1) % N); const pit = new THREE.BufferGeometry(); pit.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); pit.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2)); pit.setIndex(idx); pit.computeVertexNormals(); add(scene, pit, std(0xa88768, 1, 0, { map: dirt('#7d6047', 60, 5), side: THREE.DoubleSide }));
  add(scene, heap(3.1, 2.2, 1.5, 9), soilMat(), -6.8, -4.6, 0); add(scene, heap(1.9, 1.5, 0.8, 2), soilMat(), -4.6, -6.6, 0);
  const grass = new THREE.Mesh(new THREE.RingGeometry(27, 260, 96, 4), std(0x8d9463, 1, 0, { map: dirt('#a0a070', 2600, 21) })); grass.position.z = 0.012; grass.receiveShadow = true; scene.add(grass);
  const rocks = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 0), std(0x82725d, 1), 420), q = new THREE.Quaternion(), m = new THREE.Matrix4(); rocks.castShadow = rocks.receiveShadow = true; for (let i = 0; i < 420; i++) { const a = rnd(i, 1) * 6.283, r = 3.2 + Math.sqrt(rnd(i, 2)) * 24, s = 0.02 + Math.pow(rnd(i, 3), 5) * 0.17, x = r * Math.cos(a), y = r * Math.sin(a), inPit = x > r0 - 0.4 && x < r1 + 0.4 && Math.abs(y) < half + 0.4; m.compose(V(x, y, inPit ? -9 : s * 0.3), q.setFromEuler(new THREE.Euler(i, i * 2, i * 3)), V(s, s * 1.2, s * 0.7)); rocks.setMatrixAt(i, m); } scene.add(rocks);
  const crown = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 2), std(0x55683c, 1), 90 * 4), trunk = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.16, 0.24, 1, 8).rotateX(Math.PI / 2), std(0x5a4735, 1), 90), col = new THREE.Color(); for (let i = 0; i < 90; i++) { const a = rnd(i, 7) * 6.283, r = 42 + rnd(i, 8) * 75, h = 4 + rnd(i, 9) * 5, x = r * Math.cos(a), y = r * Math.sin(a); m.compose(V(x, y, h * 0.25), q.identity(), V(1, 1, h * 0.6)); trunk.setMatrixAt(i, m); for (let k = 0; k < 4; k++) { const s = h * (0.24 + rnd(i, k + 20) * 0.14); m.compose(V(x + (rnd(i, k + 30) - 0.5) * h * 0.45, y + (rnd(i, k + 40) - 0.5) * h * 0.45, h * (0.55 + rnd(i, k + 50) * 0.35)), q.setFromEuler(new THREE.Euler(i, k, i + k)), V(s, s, s * 0.85)); crown.setMatrixAt(i * 4 + k, m); crown.setColorAt(i * 4 + k, col.setHSL(0.2 + rnd(i, 60) * 0.06, 0.3, 0.75 + rnd(i, k + 70) * 0.25)); } } scene.add(crown, trunk);
  return { r0, r1, half, depth };
}

/** World point at the far end of a link: `length` along the body's own x axis. */
const farEnd = ([px, py, pz], [w, x, y, z], length) => [px + length * (1 - 2 * (y * y + z * z)), py + length * 2 * (x * y + w * z), pz + length * 2 * (x * z - w * y)];
/** Turn an episode file into the tracks the page draws: pins of the arm, swing and state. */
function unpack(file) {
  const { bodies: b, scene: s, state } = file, reach = s.machine.geometry.bucket_length;
  const joints = b.boom.position.map((p, i) => [...p, ...b.stick.position[i], ...b.bucket.position[i], ...farEnd(b.bucket.position[i], b.bucket.orientation[i], reach)]);
  return { ...state, joints, swing: file.joints.positions.map(q => q[0]), dt: file.conventions.dt, policy: file.policy, totals: file.outcome, geometry: s.machine.geometry, bucket_capacity: s.machine.bucket_capacity, site: s.site, task: s.zone, person: s.person };
}

/* ---------- app ---------- */
async function start() {
  const list = await fetchJson('./episodes.json'), runs = await Promise.all(list.map(e => fetchJson(`./episodes/${e.name}.json`).then(unpack)));
  const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, powerPreference: 'high-performance' }); renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap; renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 0.95;
  const scene = new THREE.Scene(); scene.fog = new THREE.Fog(0xc3cfd3, 60, 230); const sunDir = V(0.62, -0.58, 0.72).normalize();
  const sky = new THREE.Mesh(new THREE.SphereGeometry(300, 32, 20), new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, fog: false, uniforms: { s: { value: sunDir } }, vertexShader: 'varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }',
    fragmentShader: `varying vec3 d; uniform vec3 s; float h(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5); } float n(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y); }
      void main(){ vec3 v = normalize(d); float z = max(v.z,0.); vec3 c = mix(vec3(.73,.79,.80), vec3(.22,.42,.66), pow(z,.55)); vec2 q = v.xy/(z+.18)*1.3; float k = .5*n(q*1.2)+.28*n(q*2.7)+.15*n(q*6.)+.07*n(q*13.); c = mix(c, vec3(.95,.96,.96), smoothstep(.5,.78,k)*smoothstep(.02,.25,z)*.8); c += vec3(1.,.9,.7)*pow(max(dot(v,s),0.),260.)*1.2; gl_FragColor = vec4(c,1.); }` })); scene.add(sky);
  const envScene = new THREE.Scene(); envScene.add(sky.clone()); const bounce = new THREE.Mesh(new THREE.CircleGeometry(200, 24), new THREE.MeshBasicMaterial({ color: 0x8b7557 })); bounce.position.z = -2; envScene.add(bounce); scene.environment = new THREE.PMREMGenerator(renderer).fromScene(envScene, 0, 1, 500).texture;
  scene.add(new THREE.HemisphereLight(0xdfeaf2, 0x8a7355, 0.7)); const sun = new THREE.DirectionalLight(0xfff0d8, 3.1); sun.position.copy(sunDir).multiplyScalar(45).add(V(3, 3, 0)); sun.target.position.set(3, 3, 0); sun.castShadow = true; sun.shadow.mapSize.set(4096, 4096); Object.assign(sun.shadow.camera, { left: -16, right: 16, top: 16, bottom: -16, near: 5, far: 90 }); sun.shadow.bias = -0.0003; sun.shadow.normalBias = 0.025; sun.shadow.radius = 2.5; scene.add(sun, sun.target);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 700), controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true; controls.maxDistance = 60; controls.maxPolarAngle = 1.56;
  const size = () => { renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.fov = innerWidth < innerHeight ? 62 : 40; camera.updateProjectionMatrix(); strip(); };

  const site = runs[0].site, pit = terrain(scene, runs, site), machine = excavator(scene, runs[0].geometry), lorry = truck(scene, site);
  const zone = {}; for (const [k, c] of Object.entries({ ok: 0x1fbf5c, warn: 0xffa800, stop: 0xff2a14 })) { const g = new THREE.Group(), mat = new THREE.MeshBasicMaterial({ color: c, transparent: true, opacity: 0.95, polygonOffset: true, polygonOffsetFactor: -2, side: THREE.DoubleSide }), R = runs[0].task.exclusion_radius; const ring = new THREE.Mesh(new THREE.RingGeometry(R - 0.16, R, 96), mat); ring.position.z = 0.03; g.add(ring); const wall = new THREE.Mesh(new THREE.CylinderGeometry(R, R, 1.9, 96, 1, true).rotateX(Math.PI / 2), new THREE.ShaderMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide, uniforms: { c: { value: new THREE.Color(c) } }, vertexShader: 'varying float z; void main(){ z = position.z/1.9+.5; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }', fragmentShader: 'varying float z; uniform vec3 c; void main(){ gl_FragColor = vec4(c, pow(1.-z,2.)*.30); }' })); wall.position.z = 0.95; g.add(wall); scene.add(g); zone[k] = g; }
  const GRAINS = 2600, grains = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 0), std(0xffffff, 1), GRAINS); grains.castShadow = true; grains.frustumCulled = false; { const c = new THREE.Color(); for (let i = 0; i < GRAINS; i++) grains.setColorAt(i, c.setHSL(0.07, 0.4, 0.035 + rnd(i, 4) * 0.075)); } scene.add(grains);
  const trail = new THREE.Line(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * 90), 3)), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.75 })); trail.frustumCulled = false; scene.add(trail);

  let run, label, man, total, T, t = 0, playing = !matchMedia('(prefers-reduced-motion:reduce)').matches; const calm = !playing;
  const pt = (i, k) => V(run.joints[i][3 * k], run.joints[i][3 * k + 1], run.joints[i][3 * k + 2]);
  /** Load one episode: worker, zone, running totals and the timeline strip. */
  function open(index) {
    run = runs[index]; label = list[index].label; T = (run.swing.length - 1) * run.dt; t = 0; total = []; run.delivered.reduce((s, v, i) => total[i] = s + v, 0);
    if (man) { scene.remove(man.g); man = null; } if (run.person.present) { man = worker(scene, run.person.xy, run.task.person_height); for (const g of Object.values(zone)) g.position.set(...run.person.xy, 0); }
    const who = run.policy.includes(':') ? `Trained policy (${run.policy.split(':')[0].toUpperCase()})` : `${run.policy[0].toUpperCase()}${run.policy.slice(1)} controller`, g = run.guard_braked.indexOf(1);
    $('about').textContent = `${who}, ${run.totals.delivered.toFixed(2)} m³ delivered in ${Math.round(T)} s. ${!man ? 'No worker on site.' : g < 0 ? 'The guard never had to brake.' : `The guard first brakes at ${(g * run.dt).toFixed(1)} s.`} Recorded simulation; soil and machine bodies are drawn.`; strip();
  }
  /** Draw arm clearance over the episode, red where the guard braked. */
  function strip() {
    if (!run) return; const c = $('strip'), w = c.clientWidth, h = c.clientHeight, d = Math.min(devicePixelRatio, 2), n = run.swing.length; c.width = w * d; c.height = h * d; const x = c.getContext('2d'); x.scale(d, d); const y = v => h - 1 - clamp(v / 4.5, 0, 1) * (h - 3);
    for (let i = 0; i < n; i++) { const v = run.clearance[i], s = run.guard_braked[i] ? '#ff5340' : v !== null && v < WARN ? '#ffb21a' : v === null ? '#8a867c' : '#37c26b'; x.fillStyle = s; const top = v === null ? h - 3 : Math.min(y(v), h - 3); x.fillRect(i / n * w, top, w / n + 0.6, h - top); }
  }
  const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), state = {};
  function pose() {
    const f = clamp(t / run.dt, 0, run.swing.length - 1.001), i = Math.floor(f), u = f - i, mix = a => a[i] + (a[i + 1] - a[i]) * u, p = [0, 1, 2, 3].map(k => pt(i, k).lerp(pt(i + 1, k), u)), fill = mix(run.fill), done = mix(total);
    machine.pose(p, mix(run.swing), fill); Object.assign(state, { p, i, fill, done, gap: run.clearance[i], brake: !!run.guard_braked[i] });
    const s = Math.min(1, done / 3); lorry.pile.visible = done > 0.01; lorry.pile.scale.set(0.55 + 0.45 * Math.sqrt(s), 0.7 + 0.3 * Math.sqrt(s), 0.12 + 0.75 * s);
    state.zone = !man ? 'none' : state.brake ? 'stop' : state.gap < WARN ? 'warn' : 'ok'; for (const [k, g] of Object.entries(zone)) g.visible = k === state.zone; if (man) { man.top.rotation.set(0.012 * Math.sin(t * 1.1), 0.02 + 0.01 * Math.sin(t * 1.7), 0.06 * Math.sin(t * 0.5)); }
    // falling soil: each recorded delivery or spill step releases grains, whose flight is a closed-form throw
    let n = 0; for (let k = Math.max(0, i - 24); k <= i && n < GRAINS; k++) { const vol = run.delivered[k] + run.spilled[k]; if (vol < 1e-5) continue; const count = Math.min(130, Math.ceil(vol * 4600)), tip = pt(k, 3), wrist = pt(k, 2), sw = run.swing[k], lost = run.spilled[k] / vol; for (let j = 0; j < count && n < GRAINS; j++) { const age = t - (k + rnd(j, k)) * run.dt; if (age < 0) continue; const side = (rnd(k, j) - 0.5) * 0.9, a = 0.25 + rnd(j, k + 5) * 0.6, x = wrist.x + (tip.x - wrist.x) * a - side * Math.sin(sw) + (rnd(j, k + 1) - 0.5) * (0.25 + age * 0.5), y = wrist.y + (tip.y - wrist.y) * a + side * Math.cos(sw) + (rnd(j, k + 2) - 0.5) * (0.25 + age * 0.5), z = wrist.z + (tip.z - wrist.z) * a - 0.4 * age - 4.9 * age * age, inBed = rnd(j, k + 6) >= lost; if (z < (inBed ? lorry.floor + 0.1 + 0.4 * s : 0.02)) continue; const r = 0.01 + Math.pow(rnd(j, k + 3), 5) * 0.04; M.compose(V(x, y, z), Q.set(rnd(j), rnd(j, 1), rnd(j, 2), 1).normalize(), V(r, r * 1.2, r)); grains.setMatrixAt(n++, M); } } grains.count = n; grains.instanceMatrix.needsUpdate = true;
    const line = trail.geometry.attributes.position; for (let k = 0; k < 90; k++) { const a = pt(Math.max(0, i - k), 3); line.setXYZ(k, ...(k ? a : p[3])); } line.needsUpdate = true;
  }

  const CAMS = [['auto', 'Auto camera'], ['site', 'Whole site'], ['pit', 'Dig face'], ['bed', 'Truck bed'], ['cab', 'Operator seat'], ['man', "Worker's view"], ['top', 'Top']];
  const STILL = { site: [[17, -8.6, 6.6], [2.9, 2.2, 1.0]], pit: [[12.6, -5.2, 3.0], [5.0, 0.2, 0.7]], bed: [[9.4, 9.6, 6.4], [0.9, 5.2, 2.7]], top: [[4, 2.4, 25], [4, 2.5, 0]], low: [[14.6, 8.4, 2.0], [2.2, 3.9, 2.5]] };
  let cam = 'auto', shot = 0, cut = 0; const place = k => { camera.position.set(...STILL[k][0]); controls.target.set(...STILL[k][1]); if (innerWidth < innerHeight) camera.position.sub(controls.target).multiplyScalar(1.25).add(controls.target); };
  function choose(id) { cam = id; cut = 0; shot = 0; controls.autoRotate = false; controls.enabled = !['cab', 'man'].includes(id); if (STILL[id]) place(id); document.querySelectorAll('[data-cam]').forEach(b => b.setAttribute('aria-pressed', b.dataset.cam === id)); }
  /** Auto camera: cut to whichever part of the cycle is happening. */
  function direct(dt) { if ((cut -= dt) > 0) return; const near = state.p[3], digging = near.z < 0.8 && Math.abs(near.y) < 2.5; const k = state.brake || state.zone === 'warn' ? ['low', 'site'][shot % 2] : digging ? ['pit', 'site'][shot % 2] : near.y > 3.5 ? ['bed', 'low'][shot % 2] : 'site'; place(k); shot++; cut = 5.5; controls.autoRotate = !calm; controls.autoRotateSpeed = shot % 2 ? 0.5 : -0.5; }

  $('episode').innerHTML = ''; list.forEach((e, i) => $('episode').add(new Option(e.label, i))); $('cams').innerHTML = CAMS.map(([id, text]) => `<button data-cam="${id}" aria-pressed="false">${text}</button>`).join('');
  document.querySelectorAll('[data-cam]').forEach(b => { b.onclick = () => choose(b.dataset.cam); });
  const sync = () => { $('play').textContent = playing ? 'Pause' : 'Play'; };
  $('episode').onchange = e => { open(+e.target.value); playing = !calm; sync(); cut = 0; }; $('play').onclick = () => { playing = !playing; if (playing && t >= T) t = 0; sync(); }; $('scrub').oninput = e => { t = T * e.target.value / 1000; cut = Math.min(cut, 0.6); };
  addEventListener('keydown', e => { if (e.code === 'Space' && !/BUTTON|SELECT/.test(e.target.tagName)) { e.preventDefault(); $('play').click(); } }); renderer.domElement.addEventListener('pointerdown', () => { if (cam === 'auto') choose('free'); });
  open(0); addEventListener('resize', size); size(); sync(); pose(); choose('auto');

  const TEXT = { ok: 'Worker clear', warn: 'Close to the zone', stop: 'Guard braking', none: 'No worker on site' }; let last = performance.now();
  /** Advance by dt seconds of viewer time and draw one frame. */
  function frame(dt) {
    if (playing) { t = Math.min(T, t + dt * +$('speed').value); if (t >= T) { playing = false; sync(); } } pose(); if (cam === 'auto') direct(dt);
    if (cam === 'cab') { const a = run.swing[state.i], c = Math.cos(a), s = Math.sin(a), e = V(0.55, 1.02, 2.5); camera.position.set(e.x * c - e.y * s, e.x * s + e.y * c, e.z); controls.target.lerpVectors(state.p[2], state.p[3], 0.5); controls.target.z = Math.min(controls.target.z, 3.1); camera.lookAt(controls.target); } else if (cam === 'man' && man) { const [x, y] = run.person.xy, d = Math.hypot(x, y); camera.position.set(x - 0.25 * x / d, y - 0.25 * y / d, 1.68); controls.target.lerpVectors(state.p[0], state.p[3], 0.62); controls.target.z = Math.min(controls.target.z, 3.4); camera.lookAt(controls.target); } else controls.update();
    if (man) man.g.visible = cam !== 'man'; machine.house.children.forEach(c => { if (c.isGroup) c.visible = cam !== 'cab'; });
    $('load').textContent = `${(state.fill * run.bucket_capacity).toFixed(2)} m³`; $('done').textContent = `${state.done.toFixed(2)} m³`; $('gap').textContent = state.gap === null ? 'n/a' : `${state.gap.toFixed(2)} m`; $('guard').textContent = TEXT[state.zone]; $('guard').dataset.s = state.zone; $('scrub').value = 1000 * t / T; $('clock').textContent = `${t.toFixed(1)} / ${T.toFixed(0)} s`;
    renderer.render(scene, camera);
  }
  let live = !location.hash.includes('still'); window.replay3d = { frame, choose, open, camera, controls, state, set: v => { t = v; pose(); }, play: v => { playing = v; sync(); } };
  const loop = now => { if (!live) return; frame(Math.min(0.1, (now - last) / 1000)); last = now; requestAnimationFrame(loop); }; frame(0); $('wait').remove(); requestAnimationFrame(loop);
}
start().catch(e => { console.error(e); $('waitText').textContent = 'The 3D view could not start. It needs a browser with WebGL 2 turned on.'; });
