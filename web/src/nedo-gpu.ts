/**
 * WebGPU (WGSL compute) port of NeDO inference. One step =
 *   prepare (inertial target, body contact planes, projected candidate)
 *   + K x [ elem grads -> vertex grads -> free_rms -> encoder -> graph block + heads -> scale controller -> apply ]
 *   + finish (velocity update).
 * Same math as nedo-core.ts (CPU reference), which is checked against the upstream PyTorch forward pass.
 */
import { type Prim, packPrims, FD_H } from "./body.ts";
import type { Fabric, Topology } from "./mesh.ts";
import { type NedoWeights, type SimParams, stretchCoeffs, WIDTH, HIDDEN } from "./nedo-core.ts";

const WG = 64;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const wb = (q: GPUQueue, b: GPUBuffer, off: number, d: ArrayBufferView | ArrayBuffer, ...r: number[]) => (q.writeBuffer as any).call(q, b, off, d, ...r);
const MAXP = 96;

export class NedoGPU {
  device: GPUDevice; topo: Topology; n: number;
  stateBuf!: GPUBuffer; netBuf!: GPUBuffer; meshBuf!: GPUBuffer; weightBuf!: GPUBuffer; paramBuf!: GPUBuffer; primBuf!: GPUBuffer;
  staging: GPUBuffer[] = []; stagingBusy: boolean[] = [];
  pipes: Record<string, GPUComputePipeline> = {}; bind!: GPUBindGroup;
  S: Record<string, number> = {}; M: Record<string, number> = {};
  pinned: Uint8Array; pinTarget: Float32Array; vstatic: Float32Array;
  fab: Fabric; prm: SimParams; prims: Prim[];

  constructor(device: GPUDevice, W: NedoWeights, topo: Topology, prims: Prim[], fab: Fabric, prm: SimParams, init: Float32Array, pinned: Uint8Array) {
    this.device = device; this.topo = topo; this.n = topo.n; this.fab = fab; this.prm = prm; this.prims = prims;
    if (prims.length > MAXP) throw new Error("too many body primitives");
    const n = topo.n, F = topo.f, H = topo.h;
    // ---- state buffer (vec4 slots) ----
    const slots = ["POS", "VEL", "INERT", "CAND", "GRAD", "LG", "LU", "DIR", "BP0", "BP1", "BN0", "BN1", "BD0", "BD1", "PINT", "VS"];
    slots.forEach((k, i) => (this.S[k] = i * n));
    this.S.EG = slots.length * n;
    const stateLen = this.S.EG + 3 * F + 4 * H;
    this.stateBuf = device.createBuffer({ size: stateLen * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    // ---- mesh buffer (u32, floats bitcast) ----
    const parts: [string, ArrayLike<number>, boolean][] = [
      ["FACES", Uint32Array.from({ length: 4 * F }, (_, i) => (i % 4 === 3 ? 0 : topo.faces[3 * Math.floor(i / 4) + (i % 4)])), false],
      ["DM", topo.dmInv, true], ["AREA", topo.area, true], ["HINGES", topo.hinges, false], ["HW", new Float32Array(H), true],
      ["INCP", topo.incPtr, false], ["INCI", topo.incIdx, false], ["NBP", topo.nbrPtr, false], ["NBI", topo.nbrIdx, false],
    ];
    let off = 0; for (const [k, a] of parts) { this.M[k] = off; off += Math.max(1, a.length); }
    const mesh = new Uint32Array(off), meshF = new Float32Array(mesh.buffer);
    for (const [k, a, isF] of parts) (isF ? meshF : mesh).set(a as ArrayLike<number>, this.M[k]);
    this.meshBuf = device.createBuffer({ size: mesh.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    wb(device.queue, this.meshBuf, 0, mesh);
    // ---- network scratch: [stats 16 | H | NB | OUT] ----
    this.netBuf = device.createBuffer({ size: (16 + 3 * WIDTH * n) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.weightBuf = device.createBuffer({ size: W.data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    wb(device.queue, this.weightBuf, 0, W.data);
    this.paramBuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.primBuf = device.createBuffer({ size: MAXP * 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    wb(device.queue, this.primBuf, 0, packPrims(prims));
    for (let i = 0; i < 2; i++) { this.staging.push(device.createBuffer({ size: n * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })); this.stagingBusy.push(false); }

    this.pinned = Uint8Array.from(pinned);
    this.pinTarget = new Float32Array(4 * n);
    this.vstatic = new Float32Array(4 * n);
    this.reset(init, W.initialScale);
    this.setFabric(fab);

    const module = device.createShaderModule({ code: this.wgsl(W) });
    const layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
    ] });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    for (const e of ["k_prepare", "k_elem", "k_vgrad", "k_rms", "k_encode", "k_block", "k_scale", "k_apply", "k_finish"])
      this.pipes[e] = device.createComputePipeline({ layout: pl, compute: { module, entryPoint: e } });
    this.bind = device.createBindGroup({ layout, entries: [this.paramBuf, this.primBuf, this.weightBuf, this.meshBuf, this.stateBuf, this.netBuf].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  }

  reset(init: Float32Array, initialScale = 1e-4) {
    const n = this.n, z = new Float32Array(4 * n), p = new Float32Array(4 * n);
    for (let v = 0; v < n; v++) p.set([init[3 * v], init[3 * v + 1], init[3 * v + 2], 0], 4 * v);
    const q = this.device.queue;
    wb(q, this.stateBuf, this.S.POS * 16, p);
    for (const k of ["VEL", "LG", "LU", "CAND", "INERT"]) wb(q, this.stateBuf, this.S[k] * 16, k === "CAND" || k === "INERT" ? p : z);
    this.pinTarget.set(p);
    const ls = Math.log(initialScale);
    wb(q, this.netBuf, 0, new Float32Array([1, ls, ls, ls]));
  }

  setFabric(fab: Fabric) {
    this.fab = fab;
    const n = this.n;
    for (let v = 0; v < n; v++) { this.vstatic[4 * v] = this.topo.vertexArea[v] * fab.density; this.vstatic[4 * v + 1] = this.pinned[v]; }
    wb(this.device.queue, this.stateBuf, this.S.VS * 16, this.vstatic);
    const hw = Float32Array.from(this.topo.hingeLen, (l) => l * fab.edge_ke);
    if (hw.length) wb(this.device.queue, this.meshBuf, this.M.HW * 4, hw);
  }

  setPinned(v: number, on: boolean) {
    this.pinned[v] = on ? 1 : 0; this.vstatic[4 * v + 1] = this.pinned[v];
    wb(this.device.queue, this.stateBuf, (this.S.VS + v) * 16, this.vstatic, 4 * v, 4);
  }
  freeCount() { let c = 0; for (let v = 0; v < this.n; v++) if (!this.pinned[v]) c++; return c; }

  /** Encode + submit one time step. pinTargets: xyz per vertex (only pinned entries matter). */
  step(yawCur: number, yawNext: number, iterations: number) {
    const prm = this.prm, fab = this.fab, { mu, bulk, slope } = stretchCoeffs(fab);
    const pb = new ArrayBuffer(128), u = new Uint32Array(pb), f = new Float32Array(pb);
    u[0] = this.n; u[1] = this.topo.f; u[2] = this.topo.h; u[3] = this.prims.length;
    f.set([prm.dt, prm.gravity, mu, bulk, slope, prm.bodyRadius, prm.bodyK, fab.friction, prm.frictionEps * prm.dt, this.freeCount(), prm.skin, prm.groundY,
      Math.cos(yawCur), Math.sin(yawCur), Math.cos(yawNext), Math.sin(yawNext), prm.minGap], 4);
    const q = this.device.queue;
    wb(q, this.paramBuf, 0, pb);
    wb(q, this.stateBuf, this.S.PINT * 16, this.pinTarget);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setBindGroup(0, this.bind);
    const n = this.n, F = this.topo.f, H = this.topo.h;
    const d = (name: string, count: number) => { pass.setPipeline(this.pipes[name]); pass.dispatchWorkgroups(Math.max(1, Math.ceil(count / WG))); };
    d("k_prepare", n);
    for (let it = 0; it < iterations; it++) {
      d("k_elem", F + H); d("k_vgrad", n);
      pass.setPipeline(this.pipes.k_rms); pass.dispatchWorkgroups(1);
      d("k_encode", n); d("k_block", n);
      pass.setPipeline(this.pipes.k_scale); pass.dispatchWorkgroups(1);
      d("k_apply", n);
    }
    d("k_finish", n);
    pass.end();
    q.submit([enc.finish()]);
  }

  /** Copy current positions into a free staging buffer and map it. Returns null if both are busy. */
  async readPositions(): Promise<Float32Array | null> {
    const i = this.stagingBusy.indexOf(false);
    if (i < 0) return null;
    this.stagingBusy[i] = true;
    const st = this.staging[i];
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.stateBuf, this.S.POS * 16, st, 0, this.n * 16);
    this.device.queue.submit([enc.finish()]);
    await st.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(st.getMappedRange().slice(0));
    st.unmap();
    this.stagingBusy[i] = false;
    return out;
  }

  async readSlot(name: string, count = this.n): Promise<Float32Array> {
    const st = this.device.createBuffer({ size: count * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder(); enc.copyBufferToBuffer(this.stateBuf, this.S[name] * 16, st, 0, count * 16); this.device.queue.submit([enc.finish()]);
    await st.mapAsync(GPUMapMode.READ); const r = new Float32Array(st.getMappedRange().slice(0)); st.unmap(); st.destroy(); return r;
  }

  async readStats(): Promise<Float32Array> {
    const st = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder(); enc.copyBufferToBuffer(this.netBuf, 0, st, 0, 16); this.device.queue.submit([enc.finish()]);
    await st.mapAsync(GPUMapMode.READ); const r = new Float32Array(st.getMappedRange().slice(0)); st.unmap(); st.destroy(); return r;
  }

  destroy() { for (const b of [this.stateBuf, this.netBuf, this.meshBuf, this.weightBuf, this.paramBuf, this.primBuf, ...this.staging]) b.destroy(); }

  wgsl(W: NedoWeights): string {
    const o = (k: string) => `${W.t[k].offset}u`;
    const S = this.S, M = this.M, n = this.n;
    return /* wgsl */ `
struct Params {
  n: u32, f: u32, h: u32, nprims: u32,
  dt: f32, gravity: f32, mu: f32, bulk: f32,
  slope: f32, bodyR: f32, bodyK: f32, friction: f32,
  eps: f32, freeCount: f32, skin: f32, groundY: f32,
  cosC: f32, sinC: f32, cosN: f32, sinN: f32,
  minGap: f32, _p0: f32, _p1: f32, _p2: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<uniform> prims: array<vec4f, ${MAXP * 2}>;
@group(0) @binding(2) var<storage, read> Wt: array<f32>;
@group(0) @binding(3) var<storage, read> mesh: array<u32>;
@group(0) @binding(4) var<storage, read_write> st: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> net: array<f32>;

const NV: u32 = ${n}u;
const W: u32 = ${WIDTH}u;
const HID: u32 = ${HIDDEN}u;
const TINY: f32 = 1.17549435e-38;
const S_POS: u32 = ${S.POS}u; const S_VEL: u32 = ${S.VEL}u; const S_INERT: u32 = ${S.INERT}u; const S_CAND: u32 = ${S.CAND}u;
const S_GRAD: u32 = ${S.GRAD}u; const S_LG: u32 = ${S.LG}u; const S_LU: u32 = ${S.LU}u; const S_DIR: u32 = ${S.DIR}u;
const S_BP: u32 = ${S.BP0}u; const S_BN: u32 = ${S.BN0}u; const S_BD: u32 = ${S.BD0}u;
const S_PINT: u32 = ${S.PINT}u; const S_VS: u32 = ${S.VS}u; const S_EG: u32 = ${S.EG}u;
const M_FACES: u32 = ${M.FACES}u; const M_DM: u32 = ${M.DM}u; const M_AREA: u32 = ${M.AREA}u; const M_HINGES: u32 = ${M.HINGES}u;
const M_HW: u32 = ${M.HW}u; const M_INCP: u32 = ${M.INCP}u; const M_INCI: u32 = ${M.INCI}u; const M_NBP: u32 = ${M.NBP}u; const M_NBI: u32 = ${M.NBI}u;
const N_H: u32 = 16u; const N_NB: u32 = ${16 + WIDTH * n}u; const N_OUT: u32 = ${16 + 2 * WIDTH * n}u;

fn fl(i: u32) -> f32 { return bitcast<f32>(mesh[i]); }
fn stanh(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }
fn softclip(x: vec3f) -> vec3f { return 10.0 * vec3f(stanh(clamp(x.x / 10.0, -10.0, 10.0)), stanh(clamp(x.y / 10.0, -10.0, 10.0)), stanh(clamp(x.z / 10.0, -10.0, 10.0))); }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }
fn erf_(x: f32) -> f32 {
  let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return sign(x) * y;
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_(x * 0.70710678118)); }

// ---- body SDF (round cones), same as body.ts ----
fn sdPrim(p: vec3f, i: u32) -> f32 {
  let A = prims[2u * i]; let B = prims[2u * i + 1u];
  let a = A.xyz; let b = B.xyz; let ra = A.w; let rb = B.w;
  let ba = b - a; let pa = p - a; let l2 = dot(ba, ba);
  if (l2 < 1e-10) { return length(pa) - ra; }
  let rr = ra - rb; let a2 = l2 - rr * rr; let il2 = 1.0 / l2;
  let y = dot(pa, ba); let z = y - l2;
  let xv = pa * l2 - ba * y; let x2 = dot(xv, xv); let y2 = y * y * l2; let z2 = z * z * l2;
  let k = sign(rr) * rr * rr * x2;
  if (sign(z) * a2 * z2 > k) { return sqrt(x2 + z2) * il2 - rb; }
  if (sign(y) * a2 * y2 < k) { return sqrt(x2 + y2) * il2 - ra; }
  return (sqrt(x2 * a2 * il2) + y * rr) * il2 - ra;
}
fn sdBody(p: vec3f) -> f32 { var d = 1e9; for (var i = 0u; i < P.nprims; i++) { d = min(d, sdPrim(p, i)); } return d; }
fn bodyNormal(p: vec3f) -> vec3f {
  let h = ${FD_H};
  let g = vec3f(sdBody(p + vec3f(h, 0., 0.)) - sdBody(p - vec3f(h, 0., 0.)), sdBody(p + vec3f(0., h, 0.)) - sdBody(p - vec3f(0., h, 0.)), sdBody(p + vec3f(0., 0., h)) - sdBody(p - vec3f(0., 0., h)));
  let l = length(g); if (l > 0.0) { return g / l; } return vec3f(0., 1., 0.);
}
fn rotY(v: vec3f, c: f32, s: f32) -> vec3f { return vec3f(c * v.x + s * v.z, v.y, -s * v.x + c * v.z); }
fn rotYinv(v: vec3f, c: f32, s: f32) -> vec3f { return vec3f(c * v.x - s * v.z, v.y, s * v.x + c * v.z); }
fn projectOut(p: vec3f) -> vec3f {
  var l = rotYinv(p, P.cosN, P.sinN);
  let d = sdBody(l) - P.skin;
  if (d < P.minGap) { l = l + bodyNormal(l) * (P.minGap - d); }
  var w = rotY(l, P.cosN, P.sinN);
  w.y = max(w.y, P.groundY + P.minGap);
  return w;
}
fn isPinned(v: u32) -> bool { return st[S_VS + v].y > 0.5; }

@compute @workgroup_size(${WG}) fn k_prepare(@builtin(global_invocation_id) gid: vec3u) {
  let v = gid.x; if (v >= NV) { return; }
  let x = st[S_POS + v].xyz;
  var it = x + P.dt * st[S_VEL + v].xyz;
  if (isPinned(v)) { it = st[S_PINT + v].xyz; }
  st[S_INERT + v] = vec4f(it, 0.0);
  let l = rotYinv(x, P.cosN, P.sinN);
  let d = sdBody(l) - P.skin;
  let nl = bodyNormal(l);
  let cl = l - nl * d;
  let cpN = rotY(cl, P.cosN, P.sinN);
  st[S_BP + v] = vec4f(cpN, 0.0);
  st[S_BN + v] = vec4f(rotY(nl, P.cosN, P.sinN), 0.0);
  st[S_BD + v] = vec4f(cpN - rotY(cl, P.cosC, P.sinC), 0.0);
  st[S_BP + NV + v] = vec4f(x.x, P.groundY, x.z, 0.0);
  st[S_BN + NV + v] = vec4f(0.0, 1.0, 0.0, 0.0);
  st[S_BD + NV + v] = vec4f(0.0);
  if (isPinned(v)) { st[S_CAND + v] = vec4f(it, 0.0); } else { st[S_CAND + v] = vec4f(projectOut(it), 0.0); }
}

fn X(i: u32) -> vec3f { return st[S_CAND + i].xyz; }
fn nderiv(nn: vec3f, l: f32, g: vec3f) -> vec3f { return (g - nn * dot(nn, g)) / l; }

@compute @workgroup_size(${WG}) fn k_elem(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx < P.f) {
    let i = mesh[M_FACES + 4u * idx]; let j = mesh[M_FACES + 4u * idx + 1u]; let k = mesh[M_FACES + 4u * idx + 2u];
    let d = vec4f(fl(M_DM + 4u * idx), fl(M_DM + 4u * idx + 1u), fl(M_DM + 4u * idx + 2u), fl(M_DM + 4u * idx + 3u));
    let area = fl(M_AREA + idx);
    let a = X(j) - X(i); let b = X(k) - X(i);
    let f0 = a * d.x + b * d.y; let f1 = a * d.z + b * d.w;
    let cr = cross(f0, f1); let det = dot(cr, cr);
    let ratio = sqrt(max(det, 1e-20));
    var der = (P.bulk * (ratio - 1.0) - P.mu) / (2.0 * ratio);
    if (det < 1e-20) { der = P.slope; }
    let p0 = area * (P.mu * f0 + 2.0 * der * cross(f1, cr));
    let p1 = area * (P.mu * f1 + 2.0 * der * cross(cr, f0));
    let g1 = p0 * d.x + p1 * d.z; let g2 = p0 * d.y + p1 * d.w;
    st[S_EG + 3u * idx] = vec4f(-g1 - g2, 0.0);
    st[S_EG + 3u * idx + 1u] = vec4f(g1, 0.0);
    st[S_EG + 3u * idx + 2u] = vec4f(g2, 0.0);
  } else if (idx < P.f + P.h) {
    let hq = idx - P.f;
    let x0 = X(mesh[M_HINGES + 4u * hq]); let x1 = X(mesh[M_HINGES + 4u * hq + 1u]);
    let x2 = X(mesh[M_HINGES + 4u * hq + 2u]); let x3 = X(mesh[M_HINGES + 4u * hq + 3u]);
    let weight = fl(M_HW + hq);
    let a = x2 - x0; let b = x3 - x0; let c = x3 - x1; let d = x2 - x1;
    let first = cross(a, b); let second = cross(c, d); let edge = x3 - x2;
    let al = length(first); let bl = length(second); let el = length(edge);
    var gi = vec3f(0.0); var gj = vec3f(0.0); var gk = vec3f(0.0); var gl = vec3f(0.0);
    if (al >= 1e-6 && bl >= 1e-6 && el >= 1e-6) {
      let n1 = first / al; let n2 = second / bl; let tg = edge / el;
      let cr = cross(n1, n2); let cosine = dot(n1, n2); let sine = dot(tg, cr);
      // guard: some WebGPU backends (SwiftShader) return pi for atan2(-0, +x)
      let angle = select(atan2(sine, cosine), select(0.0, 3.14159265, cosine < 0.0), sine == 0.0);
      let scale = weight * angle / (cosine * cosine + sine * sine);
      let dc = -sine * scale; let ds = cosine * scale;
      let g1 = nderiv(n1, al, dc * n2 + ds * cross(n2, tg));
      let g2 = nderiv(n2, bl, dc * n1 + ds * cross(tg, n1));
      let ge = nderiv(tg, el, ds * cr);
      let ga = cross(b, g1); let gb = cross(g1, a); let gc = cross(d, g2); let gd = cross(g2, c);
      gi = -ga - gb; gj = -gc - gd; gk = ga + gd - ge; gl = gb + gc + ge;
    }
    let base = S_EG + 3u * P.f + 4u * hq;
    st[base] = vec4f(gi, 0.0); st[base + 1u] = vec4f(gj, 0.0); st[base + 2u] = vec4f(gk, 0.0); st[base + 3u] = vec4f(gl, 0.0);
  }
}

@compute @workgroup_size(${WG}) fn k_vgrad(@builtin(global_invocation_id) gid: vec3u) {
  let v = gid.x; if (v >= NV) { return; }
  let x = X(v); let m = st[S_VS + v].x;
  var g = m * (x - st[S_INERT + v].xyz) / (P.dt * P.dt);
  g.y += P.gravity * m;
  let cur = st[S_POS + v].xyz;
  for (var s = 0u; s < 2u; s++) {
    let nn = st[S_BN + s * NV + v].xyz;
    let gap = dot(x - st[S_BP + s * NV + v].xyz, nn);
    let pen = max(P.bodyR - gap, 0.0);
    let load = P.bodyK * (pen / P.bodyR) * pen;
    if (load > 0.0) {
      g -= load * nn;
      let rel = x - cur - st[S_BD + s * NV + v].xyz;
      let tangent = rel - dot(rel, nn) * nn; let dist = length(tangent);
      let fl_ = P.friction * load;
      let ratio = min(dist / P.eps, 1.0);
      var der = fl_; if (dist < P.eps) { der = fl_ * ratio * (2.0 - ratio); }
      if (dist > 0.0) { var fg = der * (tangent / dist); fg -= dot(fg, nn) * nn; g += fg; }
    }
  }
  for (var e = mesh[M_INCP + v]; e < mesh[M_INCP + v + 1u]; e++) { g += st[S_EG + mesh[M_INCI + e]].xyz; }
  if (isPinned(v)) { g = vec3f(0.0); }
  st[S_GRAD + v] = vec4f(g, 0.0);
}

var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256) fn k_rms(@builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  var pk = 0.0;
  for (var v = t; v < NV; v += 256u) { let g = abs(st[S_GRAD + v].xyz); pk = max(pk, max(g.x, max(g.y, g.z))); }
  red[t] = pk; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (t < s) { red[t] = max(red[t], red[t + s]); } workgroupBarrier(); }
  let peak = red[0]; workgroupBarrier();
  var div = 1.0; if (peak > 0.0) { div = peak; }
  var ss = 0.0;
  for (var v = t; v < NV; v += 256u) { let g = st[S_GRAD + v].xyz / div; ss += dot(g, g); }
  red[t] = ss; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (t < s) { red[t] = red[t] + red[t + s]; } workgroupBarrier(); }
  if (t == 0u) {
    let ms = red[0] / max(P.freeCount * 3.0, 1.0);
    net[0] = max(peak * sqrt(max(ms, TINY)), TINY);
  }
}

fn layerNorm(x: ptr<function, array<f32, ${WIDTH}>>, wo: u32, bo: u32) {
  var m = 0.0; for (var i = 0u; i < W; i++) { m += (*x)[i]; } m /= f32(W);
  var va = 0.0; for (var i = 0u; i < W; i++) { let d = (*x)[i] - m; va += d * d; } va /= f32(W);
  let s = inverseSqrt(va + 1e-5);
  for (var i = 0u; i < W; i++) { (*x)[i] = ((*x)[i] - m) * s * Wt[wo + i] + Wt[bo + i]; }
}

@compute @workgroup_size(${WG}) fn k_encode(@builtin(global_invocation_id) gid: vec3u) {
  let v = gid.x; if (v >= NV) { return; }
  let rms = net[0];
  let us = max(exp(vec3f(net[1], net[2], net[3])), vec3f(TINY));
  var lg = st[S_LG + v].xyz; var lu = st[S_LU + v].xyz;
  if (isPinned(v)) { lg = vec3f(0.0); lu = vec3f(0.0); }
  let f0 = softclip(st[S_GRAD + v].xyz / rms); let f1 = softclip(lg / rms); let f2 = softclip(lu / us);
  var feat = array<f32, 9>(f0.x, f0.y, f0.z, f1.x, f1.y, f1.z, f2.x, f2.y, f2.z);
  var h1: array<f32, ${WIDTH}>;
  for (var j = 0u; j < W; j++) {
    var a = Wt[${o("input_encoder.0.bias")} + j];
    for (var i = 0u; i < 9u; i++) { a += Wt[${o("input_encoder.0.weight")} + j * 9u + i] * feat[i]; }
    h1[j] = silu(a);
  }
  var h: array<f32, ${WIDTH}>;
  for (var k = 0u; k < W; k++) {
    var a = Wt[${o("input_encoder.2.bias")} + k];
    for (var j = 0u; j < W; j++) { a += Wt[${o("input_encoder.2.weight")} + k * W + j] * h1[j]; }
    h[k] = a; net[N_H + v * W + k] = a;
  }
  layerNorm(&h, ${o("blocks.0.norm1.weight")}, ${o("blocks.0.norm1.bias")});
  for (var k = 0u; k < W; k++) { net[N_NB + v * W + k] = h[k]; }
}

@compute @workgroup_size(${WG}) fn k_block(@builtin(global_invocation_id) gid: vec3u) {
  let v = gid.x; if (v >= NV) { return; }
  var mean: array<f32, ${WIDTH}>;
  let s0 = mesh[M_NBP + v]; let s1 = mesh[M_NBP + v + 1u];
  for (var q = s0; q < s1; q++) { let u = mesh[M_NBI + q]; for (var i = 0u; i < W; i++) { mean[i] += net[N_NB + u * W + i]; } }
  let inv = 1.0 / f32(s1 - s0);
  var h: array<f32, ${WIDTH}>;
  for (var k = 0u; k < W; k++) {
    var a = net[N_H + v * W + k] + Wt[${o("blocks.0.projection.bias")} + k];
    for (var j = 0u; j < W; j++) { a += Wt[${o("blocks.0.projection.weight")} + k * W + j] * mean[j] * inv; }
    h[k] = a;
  }
  var t = h;
  layerNorm(&t, ${o("blocks.0.norm2.weight")}, ${o("blocks.0.norm2.bias")});
  var y: array<f32, ${WIDTH}>;
  for (var k = 0u; k < W; k++) { y[k] = Wt[${o("blocks.0.mlp.2.bias")} + k]; }
  for (var j = 0u; j < HID; j++) {
    var a = Wt[${o("blocks.0.mlp.0.bias")} + j];
    for (var i = 0u; i < W; i++) { a += Wt[${o("blocks.0.mlp.0.weight")} + j * W + i] * t[i]; }
    a = gelu(a);
    for (var k = 0u; k < W; k++) { y[k] += Wt[${o("blocks.0.mlp.2.weight")} + k * HID + j] * a; }
  }
  for (var k = 0u; k < W; k++) { h[k] += y[k]; }
  layerNorm(&h, ${o("output_norm.weight")}, ${o("output_norm.bias")});
  for (var k = 0u; k < W; k++) { net[N_OUT + v * W + k] = h[k]; }
  var d1: array<f32, ${WIDTH}>;
  for (var j = 0u; j < W; j++) {
    var a = Wt[${o("direction_head.0.bias")} + j];
    for (var i = 0u; i < W; i++) { a += Wt[${o("direction_head.0.weight")} + j * W + i] * h[i]; }
    d1[j] = silu(a);
  }
  var dir = vec3f(0.0);
  for (var c = 0u; c < 3u; c++) {
    var a = Wt[${o("direction_head.2.bias")} + c];
    for (var j = 0u; j < W; j++) { a += Wt[${o("direction_head.2.weight")} + c * W + j] * d1[j]; }
    dir[c] = stanh(a);
  }
  st[S_DIR + v] = vec4f(dir, 0.0);
}

var<workgroup> meanv: array<f32, ${WIDTH}>;
var<workgroup> hid: array<f32, ${WIDTH}>;
@compute @workgroup_size(128) fn k_scale(@builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  if (t < W) { var s = 0.0; for (var v = 0u; v < NV; v++) { s += net[N_OUT + v * W + t]; } meanv[t] = s / f32(NV); }
  workgroupBarrier();
  if (t < W) {
    var a = Wt[${o("scale_head.0.bias")} + t];
    for (var j = 0u; j < W; j++) { a += Wt[${o("scale_head.0.weight")} + t * W + j] * meanv[j]; }
    hid[t] = silu(a);
  }
  workgroupBarrier();
  if (t < 3u) {
    var a = Wt[${o("scale_head.2.bias")} + t];
    for (var j = 0u; j < W; j++) { a += Wt[${o("scale_head.2.weight")} + t * W + j] * hid[j]; }
    net[1u + t] = max(net[1u + t] + 2.0 * stanh(a / 2.0) - 1.0, -20.0);
  }
}

@compute @workgroup_size(${WG}) fn k_apply(@builtin(global_invocation_id) gid: vec3u) {
  let v = gid.x; if (v >= NV) { return; }
  let sc = exp(vec3f(net[1], net[2], net[3]));
  let cur = st[S_CAND + v].xyz;
  var p = cur + sc * st[S_DIR + v].xyz;
  if (isPinned(v)) { p = st[S_PINT + v].xyz; } else { p = projectOut(p); }
  st[S_LU + v] = vec4f(p - cur, 0.0);
  st[S_LG + v] = st[S_GRAD + v];
  st[S_CAND + v] = vec4f(p, 0.0);
}

@compute @workgroup_size(${WG}) fn k_finish(@builtin(global_invocation_id) gid: vec3u) {
  let v = gid.x; if (v >= NV) { return; }
  let c = st[S_CAND + v].xyz; let x = st[S_POS + v].xyz;
  st[S_VEL + v] = vec4f((c - x) / P.dt, 0.0);
  st[S_POS + v] = vec4f(c, 0.0);
}
`;
  }
}
