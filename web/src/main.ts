import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import "./style.css";
import { MANNEQUIN, type Prim, yawAt } from "./body.ts";
import { buildTopology, mergeMeshes, type ClothMesh, type Topology } from "./mesh.ts";
import { FABRICS, makeScarf, makeCape, makeSkirt, type GarmentId } from "./garments.ts";
import { parseWeights, DEFAULT_PARAMS, NedoCPU, rotY, type NedoWeights } from "./nedo-core.ts";
import { NedoGPU } from "./nedo-gpu.ts";
import { makeNecklace } from "./jewelry.ts";

// ---------------------------------------------------------------- config & i18n
const qs = new URLSearchParams(location.search);
const QUALITY = qs.get("q") === "low" ? 1.6 : 1;
const SELFTEST = qs.has("selftest");
const FORCE_NO_GPU = qs.has("nogpu");
let lang: "zh" | "en" = qs.get("lang") === "en" ? "en" : "zh";
const T = {
  title: { zh: "NeDO 虚拟试穿", en: "NeDO Virtual Try-on" },
  sub: { zh: "神经网络布料求解器 · 浏览器 WebGPU 实时运行", en: "Learned cloth solver running live on WebGPU" },
  garment: { zh: "服装", en: "Garment" }, fabric: { zh: "面料", en: "Fabric" }, colour: { zh: "颜色", en: "Colour" },
  iters: { zh: "每步迭代次数", en: "Iterations per step" }, controls: { zh: "控制", en: "Controls" },
  scarf: { zh: "丝巾", en: "Scarf" }, cape: { zh: "披肩", en: "Cape" }, skirt: { zh: "半身裙", en: "Skirt" }, "scarf+skirt": { zh: "丝巾+裙", en: "Scarf+Skirt" },
  silk: { zh: "真丝", en: "Silk" }, cotton: { zh: "棉", en: "Cotton" }, velvet: { zh: "丝绒", en: "Velvet" },
  turn: { zh: "转动", en: "Turn" }, pull: { zh: "拖拽布料", en: "Pull cloth" }, reset: { zh: "重置", en: "Reset" }, close: { zh: "项链特写", en: "Close-up" },
  view: { zh: "查看商品 →", en: "View product →" }, sample: { zh: "示例价格，仅作演示", en: "Sample prices for demo only" },
  hide: { zh: "收起", en: "Hide" }, show: { zh: "展开", en: "Show" },
  noGpuT: { zh: "此浏览器不支持 WebGPU", en: "WebGPU is not available" },
  noGpuB: { zh: "布料模拟需要 WebGPU。请使用最新版 Chrome / Edge（桌面或 Android），或 iOS 26+ 的 Safari。下面显示的是静态预览。", en: "The cloth simulation needs WebGPU. Please use a recent Chrome / Edge (desktop or Android) or Safari on iOS 26+. Showing a static preview." },
  hint: { zh: "拖动布料可拉扯 · 拖动空白处旋转视角", en: "Drag the cloth to pull it · drag elsewhere to orbit" },
};
const t = (k: keyof typeof T) => T[k][lang];

const PRODUCTS: Record<string, { zh: string; en: string; matZh: string; matEn: string; price: string }> = {
  scarf: { zh: "真丝斜纹印花围巾", en: "Silk Twill Print Scarf", matZh: "140 × 14 cm · 可选面料", matEn: "140 × 14 cm · fabric options", price: "A$ 189" },
  cape: { zh: "垂坠感披肩", en: "Draped Shoulder Cape", matZh: "开襟 · 可选面料", matEn: "Open front · fabric options", price: "A$ 329" },
  skirt: { zh: "A 字中长半身裙", en: "A-line Midi Skirt", matZh: "高腰 · 可选面料", matEn: "High waist · fabric options", price: "A$ 159" },
  pendant: { zh: "蓝宝石吊坠项链", en: "Sapphire Pendant Necklace", matZh: "18K 玫瑰金链 · 水滴形蓝宝石", matEn: "18K rose gold chain · pear-cut sapphire", price: "A$ 5,600" },
};
const COLOURS = [
  { id: "ivory", hex: "#efe4cf", motif: "#1d2f6b" }, { id: "sapphire", hex: "#24408f", motif: "#e9d3a4" },
  { id: "burgundy", hex: "#7a1f3d", motif: "#f0c9a0" }, { id: "emerald", hex: "#1f5a4a", motif: "#e8d9b0" },
  { id: "blush", hex: "#d9a39a", motif: "#7a2b3a" }, { id: "noir", hex: "#1d1d22", motif: "#c9a86a" },
];

// ---------------------------------------------------------------- renderer / scene
const app = document.getElementById("app")!;
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
const mobile = matchMedia("(max-width: 760px)").matches || /Android|iPhone|iPad/.test(navigator.userAgent);
renderer.setPixelRatio(Math.min(devicePixelRatio, mobile ? 1.75 : 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.92;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
app.appendChild(renderer.domElement);

const scene = new THREE.Scene();
{
  const c = document.createElement("canvas"); c.width = 16; c.height = 256;
  const g = c.getContext("2d")!; const grd = g.createLinearGradient(0, 0, 0, 256);
  grd.addColorStop(0, "#3a332b"); grd.addColorStop(0.55, "#221e19"); grd.addColorStop(1, "#110f0c");
  g.fillStyle = grd; g.fillRect(0, 0, 16, 256);
  const bg = new THREE.CanvasTexture(c); bg.colorSpace = THREE.SRGBColorSpace; scene.background = bg;
}
const pmrem = new THREE.PMREMGenerator(renderer);
const env = pmrem.fromScene(new RoomEnvironment(), 0.03).texture;
scene.environment = env;
scene.environmentIntensity = 0.55;

const camera = new THREE.PerspectiveCamera(mobile ? 42 : 35, innerWidth / innerHeight, 0.02, 50);
camera.position.set(0.6, 1.5, 1.35);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1.3, 0);
controls.enableDamping = true; controls.minDistance = 0.3; controls.maxDistance = 5; controls.maxPolarAngle = Math.PI * 0.55;

scene.add(new THREE.HemisphereLight("#fff4e6", "#2a2018", 0.45));
const key = new THREE.SpotLight("#fff1dd", 26, 0, Math.PI / 7, 0.45, 1.6);
key.position.set(1.4, 3.2, 2.2); key.target.position.set(0, 1.0, 0);
key.castShadow = true; key.shadow.mapSize.set(mobile ? 1024 : 2048, mobile ? 1024 : 2048);
key.shadow.bias = -0.0004; key.shadow.normalBias = 0.015; key.shadow.camera.near = 1; key.shadow.camera.far = 7;
scene.add(key, key.target);
const rim = new THREE.DirectionalLight("#bcd0ff", 1.3); rim.position.set(-2, 2.4, -2.2); scene.add(rim);
const fill = new THREE.DirectionalLight("#ffe2c4", 0.5); fill.position.set(-1.5, 1.2, 2); scene.add(fill);

// floor + podium
const floor = new THREE.Mesh(new THREE.CircleGeometry(6, 64), new THREE.MeshStandardMaterial({ color: "#2a241d", roughness: 0.85 }));
floor.rotation.x = -Math.PI / 2; floor.position.y = -0.06; floor.receiveShadow = true; scene.add(floor);
const podium = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.58, 0.06, 64), new THREE.MeshPhysicalMaterial({ color: "#d8cdbd", roughness: 0.35, clearcoat: 0.6, clearcoatRoughness: 0.25 }));
podium.position.y = -0.03; podium.receiveShadow = true; podium.castShadow = true; scene.add(podium);

// ---------------------------------------------------------------- mannequin
function roundConeGeometry(p: Prim): THREE.BufferGeometry {
  const A = new THREE.Vector3(...p.a), B = new THREE.Vector3(...p.b), L = A.distanceTo(B);
  let g: THREE.BufferGeometry;
  if (L < 1e-6) { g = new THREE.SphereGeometry(p.ra, 40, 24); g.translate(A.x, A.y, A.z); return g; }
  const phi = Math.asin(Math.max(-1, Math.min(1, (p.ra - p.rb) / L)));
  const pts: THREE.Vector2[] = [];
  for (let i = 0; i <= 14; i++) { const a = -Math.PI / 2 + ((phi + Math.PI / 2) * i) / 14; pts.push(new THREE.Vector2(p.ra * Math.cos(a), p.ra * Math.sin(a))); }
  for (let i = 0; i <= 14; i++) { const a = phi + ((Math.PI / 2 - phi) * i) / 14; pts.push(new THREE.Vector2(p.rb * Math.cos(a), L + p.rb * Math.sin(a))); }
  pts[0].x = 0; pts[pts.length - 1].x = 0;
  g = new THREE.LatheGeometry(pts, 48);
  const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), B.clone().sub(A).normalize());
  g.applyQuaternion(q); g.translate(A.x, A.y, A.z);
  return g;
}
const bodyGroup = new THREE.Group();
scene.add(bodyGroup);
const mannequinMat = new THREE.MeshPhysicalMaterial({ color: "#cfc5b6", roughness: 0.5, clearcoat: 0.35, clearcoatRoughness: 0.4, sheen: 0.2 });
for (const p of MANNEQUIN) {
  const m = new THREE.Mesh(roundConeGeometry(p), mannequinMat);
  m.castShadow = true; m.receiveShadow = true; bodyGroup.add(m);
}
const necklace = makeNecklace(env);
bodyGroup.add(necklace.group);
const PRIMS: Prim[] = [...MANNEQUIN, ...necklace.prims];

// ---------------------------------------------------------------- fabrics / materials
const texLoader = new THREE.TextureLoader();
const base = import.meta.env.BASE_URL;
const loadTex = (name: string, tile: number, srgb = false) => {
  const tx = texLoader.load(`${base}textures/${name}`);
  tx.wrapS = tx.wrapT = THREE.RepeatWrapping; tx.repeat.set(1 / tile, 1 / tile); tx.anisotropy = 8;
  if (srgb) tx.colorSpace = THREE.SRGBColorSpace;
  return tx;
};
const FAB_TEX = {
  silk: { normal: loadTex("silk_normal.jpg", 0.035), rough: loadTex("silk_rough.jpg", 0.035) },
  cotton: { normal: loadTex("cotton_normal.jpg", 0.05), rough: loadTex("cotton_rough.jpg", 0.05) },
  velvet: { normal: loadTex("velvet_normal.jpg", 0.16), rough: loadTex("velvet_rough.jpg", 0.16) },
};
function printTexture(colour: { hex: string; motif: string }): THREE.Texture {
  // procedural silk-scarf print (lattice of rhombi + dots), tiles every 12 cm
  const c = document.createElement("canvas"); c.width = c.height = 256;
  const g = c.getContext("2d")!;
  g.fillStyle = colour.hex; g.fillRect(0, 0, 256, 256);
  g.strokeStyle = colour.motif; g.globalAlpha = 0.55; g.lineWidth = 3;
  g.beginPath(); g.moveTo(128, 8); g.lineTo(248, 128); g.lineTo(128, 248); g.lineTo(8, 128); g.closePath(); g.stroke();
  g.globalAlpha = 0.35; g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(128, 40); g.lineTo(216, 128); g.lineTo(128, 216); g.lineTo(40, 128); g.closePath(); g.stroke();
  g.globalAlpha = 0.8; g.fillStyle = colour.motif;
  for (const [x, y, r] of [[128, 128, 14], [0, 0, 9], [256, 0, 9], [0, 256, 9], [256, 256, 9], [128, 0, 5], [0, 128, 5], [256, 128, 5], [128, 256, 5]]) { g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill(); }
  g.globalAlpha = 0.9; g.fillStyle = "#d9b27c";
  for (const [x, y] of [[128, 128], [64, 64], [192, 64], [64, 192], [192, 192]]) { g.beginPath(); g.arc(x, y, 3.5, 0, Math.PI * 2); g.fill(); }
  const tx = new THREE.CanvasTexture(c);
  tx.colorSpace = THREE.SRGBColorSpace; tx.wrapS = tx.wrapT = THREE.RepeatWrapping; tx.repeat.set(1 / 0.07, 1 / 0.07); tx.anisotropy = 8;
  return tx;
}
function fabricMaterial(fab: string, colour: (typeof COLOURS)[number], printed: boolean): THREE.MeshPhysicalMaterial {
  const tx = FAB_TEX[fab as keyof typeof FAB_TEX];
  const col = new THREE.Color(colour.hex);
  const m = new THREE.MeshPhysicalMaterial({ side: THREE.DoubleSide, normalMap: tx.normal, roughnessMap: tx.rough });
  if (fab === "silk") {
    Object.assign(m, { roughness: 0.38, sheen: 0.7, sheenRoughness: 0.28, anisotropy: 0.55, specularIntensity: 0.9 });
    m.normalScale.set(0.25, 0.25); m.sheenColor = col.clone().lerp(new THREE.Color("#ffffff"), 0.55);
    if (printed) { m.map = printTexture(colour); m.color.set("#ffffff"); } else m.color.copy(col);
  } else if (fab === "cotton") {
    Object.assign(m, { roughness: 0.95, sheen: 0.25, sheenRoughness: 0.8 });
    m.normalScale.set(0.7, 0.7); m.sheenColor = new THREE.Color("#ffffff"); m.color.copy(col);
    if (printed) { m.map = printTexture(colour); m.color.set("#ffffff"); }
  } else {
    Object.assign(m, { roughness: 0.9, sheen: 1.0, sheenRoughness: 0.42, envMapIntensity: 0.6 });
    m.normalScale.set(0.35, 0.35); m.color.copy(col).multiplyScalar(0.75); m.sheenColor = col.clone().lerp(new THREE.Color("#ffffff"), 0.35);
  }
  return m;
}

// ---------------------------------------------------------------- state
const ui = { garment: "scarf" as GarmentId, fabric: "silk", colour: COLOURS[2], iterations: Number(qs.get("iters")) || DEFAULT_PARAMS.iterations, turning: true, pull: true, closeup: false };
if (qs.get("garment")) ui.garment = qs.get("garment") as GarmentId;
if (qs.get("fabric") && FABRICS[qs.get("fabric")!]) ui.fabric = qs.get("fabric")!;
if (qs.get("colour")) ui.colour = COLOURS.find((c) => c.id === qs.get("colour")) ?? ui.colour;
const prm = { ...DEFAULT_PARAMS, iterations: ui.iterations };

let weights: NedoWeights | null = null;
let device: GPUDevice | null = null;
let gpuError = "";
let sim: NedoGPU | null = null;
let cloth: { mesh: ClothMesh; topo: Topology; obj: THREE.Mesh; pinLocal: Float32Array; basePinned: Uint8Array } | null = null;
let simTime = 0, phase = 0, yawNow = 0, stepsTotal = 0, busy = false, generation = 0;
let stepsPerFrame = 2, lastStepMs = 0;
const drag = { v: -1, target: new THREE.Vector3(), plane: new THREE.Plane() };

function buildGarment(id: GarmentId): ClothMesh {
  const q = QUALITY;
  if (id === "scarf") return mergeMeshes([{ name: "scarf", mesh: makeScarf(0.02 * q) }]);
  if (id === "cape") return mergeMeshes([{ name: "cape", mesh: makeCape(0.028 * q) }]);
  if (id === "skirt") return mergeMeshes([{ name: "skirt", mesh: makeSkirt(0.03 * q) }]);
  return mergeMeshes([{ name: "scarf", mesh: makeScarf(0.022 * q) }, { name: "skirt", mesh: makeSkirt(0.034 * q) }]);
}

function setupGarment() {
  generation++;
  if (cloth) { scene.remove(cloth.obj); cloth.obj.geometry.dispose(); }
  sim?.destroy(); sim = null;
  const mesh = buildGarment(ui.garment);
  const topo = buildTopology(mesh);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(mesh.init.slice(), 3).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute("uv", new THREE.BufferAttribute(mesh.uv, 2));
  geo.setIndex(new THREE.BufferAttribute(mesh.faces, 1));
  geo.computeVertexNormals();
  const obj = new THREE.Mesh(geo, fabricMaterial(ui.fabric, ui.colour, ui.garment.startsWith("scarf")));
  obj.castShadow = true; obj.receiveShadow = true;
  scene.add(obj);
  cloth = { mesh, topo, obj, pinLocal: mesh.init.slice(), basePinned: mesh.pinned.slice() };
  simTime = 0; phase = 0; yawNow = 0; stepsTotal = 0; drag.v = -1;
  bodyGroup.rotation.y = 0;
  if (device && weights) {
    sim = new NedoGPU(device, weights, topo, PRIMS, FABRICS[ui.fabric], prm, mesh.init, mesh.pinned);
  }
  frameCamera();
  renderCard();
}

function applyMaterial() {
  if (!cloth) return;
  (cloth.obj.material as THREE.Material).dispose();
  cloth.obj.material = fabricMaterial(ui.fabric, ui.colour, ui.garment.startsWith("scarf"));
  sim?.setFabric(FABRICS[ui.fabric]);
}

function frameCamera() {
  const sk = ui.garment === "skirt" || ui.garment === "scarf+skirt";
  const far = mobile ? 1.3 : 1;
  if (ui.closeup) { controls.target.set(0, 1.4, 0.08); camera.position.set(0.12, 1.45, 0.08 + 0.55 * far); }
  else if (ui.garment === "cape") { controls.target.set(0, 1.15, 0); camera.position.set(1.45, 1.55, -1.1 * far); }
  else if (sk) { controls.target.set(0, 1.0, 0); camera.position.set(1.0, 1.35, 2.5 * far); }
  else { controls.target.set(0, 1.27, 0); camera.position.set(0.62, 1.5, 1.7 * far); }
}

// ---------------------------------------------------------------- simulation loop
function updatePinTargets(yawN: number) {
  if (!sim || !cloth) return;
  const c = Math.cos(yawN), s = Math.sin(yawN), P = cloth.pinLocal, T = sim.pinTarget;
  for (let v = 0; v < cloth.topo.n; v++) {
    if (v === drag.v) {
      const cur = new THREE.Vector3(T[4 * v], T[4 * v + 1], T[4 * v + 2]);
      const d = drag.target.clone().sub(cur); const L = d.length(), maxStep = 0.012;
      if (L > maxStep) d.multiplyScalar(maxStep / L);
      cur.add(d); T.set([cur.x, cur.y, cur.z], 4 * v);
    } else if (cloth.basePinned[v]) {
      const w = rotY([P[3 * v], P[3 * v + 1], P[3 * v + 2]], c, s); T.set(w, 4 * v);
    }
  }
}

async function simFrame() {
  if (!sim || !cloth || busy) return;
  busy = true;
  const gen = generation, s = sim;
  const t0 = performance.now();
  let yawN = yawNow;
  for (let k = 0; k < stepsPerFrame; k++) {
    const yawC = yawAt(phase, simTime);
    if (ui.turning) phase += (prm.dt * 2 * Math.PI) / 7;
    simTime += prm.dt;
    yawN = yawAt(phase, simTime);
    updatePinTargets(yawN);
    s.step(yawC, yawN, ui.iterations);
    stepsTotal++;
  }
  const pos = await s.readPositions();
  if (gen === generation && pos && cloth) {
    const dt = performance.now() - t0;
    lastStepMs = dt / stepsPerFrame;
    const budget = 22;
    stepsPerFrame = Math.max(1, Math.min(Number(qs.get("steps")) || 5, Math.round(budget / Math.max(lastStepMs, 0.1))));
    const attr = cloth.obj.geometry.attributes.position as THREE.BufferAttribute;
    for (let v = 0; v < cloth.topo.n; v++) attr.setXYZ(v, pos[4 * v], pos[4 * v + 1], pos[4 * v + 2]);
    attr.needsUpdate = true;
    cloth.obj.geometry.computeVertexNormals();
    cloth.obj.geometry.computeBoundingSphere();
    yawNow = yawN; bodyGroup.rotation.y = yawN;
  }
  busy = false;
}

// ---------------------------------------------------------------- pull interaction
const ray = new THREE.Raycaster();
const ndc = new THREE.Vector2();
function setNdc(e: PointerEvent) { const r = renderer.domElement.getBoundingClientRect(); ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); }
renderer.domElement.addEventListener("pointerdown", (e) => {
  if (!ui.pull || !cloth || !sim) return;
  setNdc(e); ray.setFromCamera(ndc, camera);
  const hit = ray.intersectObject(cloth.obj, false)[0];
  if (!hit || !hit.face) return;
  const attr = cloth.obj.geometry.attributes.position as THREE.BufferAttribute;
  let best = -1, bd = 1e9;
  for (const v of [hit.face.a, hit.face.b, hit.face.c]) {
    if (cloth.basePinned[v]) continue;
    const d = new THREE.Vector3().fromBufferAttribute(attr, v).distanceTo(hit.point);
    if (d < bd) { bd = d; best = v; }
  }
  if (best < 0) return;
  controls.enabled = false;
  drag.v = best;
  const p = new THREE.Vector3().fromBufferAttribute(attr, best);
  sim.pinTarget.set([p.x, p.y, p.z], 4 * best);
  drag.target.copy(hit.point);
  drag.plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()).negate(), hit.point);
  sim.setPinned(best, true);
  renderer.domElement.setPointerCapture(e.pointerId);
});
renderer.domElement.addEventListener("pointermove", (e) => {
  if (drag.v < 0) return;
  setNdc(e); ray.setFromCamera(ndc, camera);
  ray.ray.intersectPlane(drag.plane, drag.target);
});
const endDrag = () => { if (drag.v >= 0 && sim) sim.setPinned(drag.v, false); drag.v = -1; controls.enabled = true; };
renderer.domElement.addEventListener("pointerup", endDrag);
renderer.domElement.addEventListener("pointercancel", endDrag);

// ---------------------------------------------------------------- UI
const hud = document.createElement("div"); hud.className = "hud"; document.body.appendChild(hud);
const panel = document.createElement("div"); panel.className = "panel"; document.body.appendChild(panel);
const card = document.createElement("div"); card.className = "card"; document.body.appendChild(card);
const foot = document.createElement("div"); foot.className = "foot"; document.body.appendChild(foot);
const overlay = document.createElement("div"); overlay.className = "overlay"; overlay.hidden = true; document.body.appendChild(overlay);

function renderPanel() {
  const seg = (items: string[], cur: string, act: string) => items.map((k) => `<button data-${act}="${k}" class="${k === cur ? "on" : ""}">${t(k as keyof typeof T)}</button>`).join("");
  panel.innerHTML = `
    <button class="toggle-panel" data-act="collapse">${panel.classList.contains("collapsed") ? t("show") : t("hide")}</button>
    <h1>${t("title")}</h1><div class="sub">${t("sub")}</div>
    <div class="group"><label>${t("garment")}</label><div class="seg">${seg(["scarf", "cape", "skirt", "scarf+skirt"], ui.garment, "garment")}</div></div>
    <div class="group"><label>${t("fabric")}</label><div class="seg">${seg(["silk", "cotton", "velvet"], ui.fabric, "fabric")}</div></div>
    <div class="group"><label>${t("colour")}</label><div class="swatches">${COLOURS.map((c) => `<button data-colour="${c.id}" class="${c.id === ui.colour.id ? "on" : ""}" style="background:${c.hex}" title="${c.id}"></button>`).join("")}</div></div>
    <div class="group"><label>${t("iters")}: <b id="itv">${ui.iterations}</b></label><input id="iters" type="range" min="4" max="30" step="1" value="${ui.iterations}"></div>
    <div class="group"><label>${t("controls")}</label><div class="row">
      <button data-act="turn" class="${ui.turning ? "on" : ""}">${ui.turning ? "❚❚" : "▶"} ${t("turn")}</button>
      <button data-act="pull" class="${ui.pull ? "on" : ""}">✋ ${t("pull")}</button>
      <button data-act="close" class="${ui.closeup ? "on" : ""}">💎 ${t("close")}</button>
      <button data-act="reset">↺ ${t("reset")}</button>
      <button data-act="lang">${lang === "zh" ? "EN" : "中文"}</button>
    </div><div class="sub" style="margin:8px 0 0">${t("hint")}</div></div>`;
  panel.querySelector<HTMLInputElement>("#iters")!.oninput = (e) => { ui.iterations = Number((e.target as HTMLInputElement).value); panel.querySelector("#itv")!.textContent = String(ui.iterations); };
}
panel.addEventListener("click", (e) => {
  const b = (e.target as HTMLElement).closest("button"); if (!b) return;
  if (b.dataset.garment) { ui.garment = b.dataset.garment as GarmentId; setupGarment(); }
  else if (b.dataset.fabric) { ui.fabric = b.dataset.fabric; applyMaterial(); }
  else if (b.dataset.colour) { ui.colour = COLOURS.find((c) => c.id === b.dataset.colour)!; applyMaterial(); }
  else if (b.dataset.act === "turn") ui.turning = !ui.turning;
  else if (b.dataset.act === "pull") ui.pull = !ui.pull;
  else if (b.dataset.act === "close") { ui.closeup = !ui.closeup; frameCamera(); }
  else if (b.dataset.act === "reset") setupGarment();
  else if (b.dataset.act === "lang") { lang = lang === "zh" ? "en" : "zh"; document.documentElement.lang = lang === "zh" ? "zh-CN" : "en"; renderCard(); renderFoot(); showFallback(); }
  else if (b.dataset.act === "collapse") panel.classList.toggle("collapsed");
  renderPanel();
});
function renderCard() {
  const g = ui.garment === "scarf+skirt" ? ["scarf", "skirt"] : [ui.garment];
  const items = [...g, "pendant"].map((k) => PRODUCTS[k]);
  card.innerHTML = items.map((p) => `<div class="item"><div><div class="name">${lang === "zh" ? p.zh : p.en}</div><div class="mat">${lang === "zh" ? p.matZh : p.matEn}</div></div><div class="price">${p.price}</div></div>`).join("") +
    `<a class="cta" href="#">${t("view")}</a><div class="note">${t("sample")}</div>`;
}
function renderFoot() {
  foot.innerHTML = `Solver: <a href="https://github.com/zhojyu/nedo" target="_blank" rel="noopener">NeDO</a> (Zhou, Zhou, Cao, Macklin, Chen · Apache-2.0) ported to WebGPU · fabric maps <a href="https://ambientcg.com" target="_blank" rel="noopener">ambientCG</a> CC0`;
}
function showFallback() {
  if (!gpuError) { overlay.hidden = true; return; }
  overlay.hidden = false;
  overlay.innerHTML = `<div class="box"><h2>⚠️ ${t("noGpuT")}</h2><div>${t("noGpuB")}</div><div style="opacity:.6;font-size:11px;margin-top:6px">${gpuError}</div></div>`;
}

// ---------------------------------------------------------------- HUD / loop
let frames = 0, fps = 0, lastFpsT = performance.now(), lastSimT = 0, lastSteps = 0, realtime = 0;
function renderHud() {
  const n = cloth?.topo.n ?? 0, f = cloth?.topo.f ?? 0;
  const solver = sim ? `<span class="badge">NeDO · WebGPU</span>` : `<span class="badge" style="background:#7a3b2b">${lang === "zh" ? "静态预览" : "static preview"}</span>`;
  hud.innerHTML = `${solver}<br>FPS <b>${fps.toFixed(0)}</b> · ${lang === "zh" ? "步/帧" : "steps/frame"} <b>${stepsPerFrame}</b><br>` +
    `${lang === "zh" ? "每步" : "step"} <b>${lastStepMs.toFixed(1)} ms</b> · ${lang === "zh" ? "迭代" : "iters"} <b>${ui.iterations}</b><br>` +
    `${lang === "zh" ? "顶点" : "verts"} <b>${n}</b> · ${lang === "zh" ? "三角形" : "tris"} <b>${f}</b><br>` +
    `${lang === "zh" ? "实时比" : "realtime"} <b>×${realtime.toFixed(2)}</b> · t <b>${simTime.toFixed(2)} s</b>`;
}
function loop() {
  requestAnimationFrame(loop);
  void simFrame();
  controls.update();
  renderer.render(scene, camera);
  frames++;
  const now = performance.now();
  if (now - lastFpsT > 500) {
    fps = (frames * 1000) / (now - lastFpsT); realtime = (simTime - lastSimT) / ((now - lastFpsT) / 1000);
    frames = 0; lastFpsT = now; lastSimT = simTime; lastSteps = stepsTotal; renderHud();
  }
  (window as any).__nedo = { simTime, stepsTotal, stepsPerFrame, lastStepMs, fps, gpu: !!sim, gpuError, verts: cloth?.topo.n, garment: ui.garment };
}
addEventListener("resize", () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });

// ---------------------------------------------------------------- boot
async function initGPU() {
  if (FORCE_NO_GPU) throw new Error("WebGPU disabled by ?nogpu");
  if (!("gpu" in navigator)) throw new Error("navigator.gpu missing");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("no WebGPU adapter");
  const dev = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024) } });
  dev.lost.then((i) => { gpuError = "device lost: " + i.message; sim = null; showFallback(); });
  dev.addEventListener("uncapturederror", (e) => console.error("WebGPU error", (e as GPUUncapturedErrorEvent).error.message));
  return dev;
}
async function selfTest() {
  if (!device || !weights || !cloth) return;
  const its = Number(qs.get("its")) || 3;
  const g = new NedoGPU(device, weights, cloth.topo, PRIMS, FABRICS[ui.fabric], { ...prm }, cloth.mesh.init, cloth.mesh.pinned);
  g.step(0, 0, its);
  const gp = (await g.readPositions())!;
  const stats = await g.readStats();
  const cpu = new NedoCPU(weights, cloth.topo, PRIMS, FABRICS[ui.fabric], { ...prm, iterations: its }, cloth.mesh.init, cloth.mesh.pinned);
  const t0 = performance.now(); cpu.step(0, 0); const cpuMs = performance.now() - t0;
  let maxDiff = 0, maxMove = 0;
  for (let v = 0; v < cloth.topo.n; v++) for (let c = 0; c < 3; c++) {
    maxDiff = Math.max(maxDiff, Math.abs(gp[4 * v + c] - cpu.pos[3 * v + c]));
    maxMove = Math.max(maxMove, Math.abs(cpu.pos[3 * v + c] - cloth.mesh.init[3 * v + c]));
  }
  const res = { gpuRms: stats[0], cpuRms: cpu.lastRms, maxDiff, maxMove, gpuLogScale: Array.from(stats.slice(1, 4)), cpuLogScale: cpu.logScale, cpuMs, verts: cloth.topo.n, iterations: its };
  console.log("NeDO selftest", JSON.stringify(res));
  (window as any).__selftest = res;
}
async function boot() {
  renderPanel(); renderFoot();
  try {
    const [bin, man] = await Promise.all([fetch(`${base}nedo-weights.bin`).then((r) => r.arrayBuffer()), fetch(`${base}nedo-weights.json`).then((r) => r.json())]);
    weights = parseWeights(bin, man);
  } catch (e) { gpuError = "weights: " + (e as Error).message; }
  try { if (weights) device = await initGPU(); } catch (e) { gpuError = (e as Error).message; }
  setupGarment();
  showFallback(); renderHud();
  if (SELFTEST && device) await selfTest();
  loop();
}
boot();
