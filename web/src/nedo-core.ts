/**
 * CPU reference port of NeDO inference (Zhou et al., Apache-2.0, github.com/zhojyu/nedo):
 *   - nedo/nn/network.py  LearnedOptimizer.forward  (features, encoder, MeanGraphBlock, heads, log-scale controller)
 *   - nedo/energy/kernels.py  stretching / bending / body contact / friction gradients
 *   - nedo/solver/solver.py  prepare -> iterate -> accept -> finish
 * Simplifications vs upstream (also mirrored by the WGSL solver): no cloth self-contact and no DAT;
 * penetration with the analytic mannequin is prevented by projecting each proposal out of the body SDF.
 * Used for unit tests and the in-browser GPU self-test.
 */
import { type Prim, sdBody, bodyNormal } from "./body.ts";
import type { Fabric, Topology } from "./mesh.ts";

export const WIDTH = 96, HIDDEN = 384, IN = 9;
export const TINY = 1.1754943508222875e-38; // torch.finfo(float32).tiny

export interface WeightTensor { name: string; shape: number[]; offset: number; size: number }
export interface NedoWeights { data: Float32Array; t: Record<string, WeightTensor>; parameters: number; initialScale: number }
export function parseWeights(bin: ArrayBuffer, manifest: { tensors: WeightTensor[]; parameters: number; config: { initial_scale?: number } }): NedoWeights {
  const data = new Float32Array(bin);
  if (data.length !== manifest.parameters) throw new Error("weight size mismatch");
  const t: Record<string, WeightTensor> = {};
  for (const w of manifest.tensors) t[w.name] = w;
  return { data, t, parameters: manifest.parameters, initialScale: manifest.config.initial_scale ?? 1e-4 };
}

export interface SimParams {
  dt: number; gravity: number; bodyRadius: number; bodyK: number; frictionEps: number;
  skin: number; minGap: number; groundY: number; iterations: number;
}
export const DEFAULT_PARAMS: SimParams = {
  dt: 1 / 300, gravity: 9.81, bodyRadius: 0.002, bodyK: 1000, frictionEps: 0.01,
  skin: 0.003, minGap: 0.0005, groundY: 0.0, iterations: 10,
};
export function stretchCoeffs(fab: Fabric) {
  const bulk = fab.tri_ka + fab.tri_ke;
  return { mu: fab.tri_ke, bulk, slope: (bulk * (1e-10 - 1) - fab.tri_ke) / 2e-10 };
}

// ---------------- math helpers (identical formulas in WGSL) ----------------
export const softclip = (x: number) => 10 * Math.tanh(Math.max(-10, Math.min(10, x / 10)));
export const silu = (x: number) => x / (1 + Math.exp(-x));
export function erf(x: number) {
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}
export const gelu = (x: number) => 0.5 * x * (1 + erf(x * Math.SQRT1_2));

function layerNorm(x: Float64Array, w: Float32Array, wo: number, bo: number, out: Float64Array) {
  let m = 0; for (let i = 0; i < WIDTH; i++) m += x[i]; m /= WIDTH;
  let v = 0; for (let i = 0; i < WIDTH; i++) v += (x[i] - m) ** 2; v /= WIDTH;
  const s = 1 / Math.sqrt(v + 1e-5);
  for (let i = 0; i < WIDTH; i++) out[i] = (x[i] - m) * s * w[wo + i] + w[bo + i];
}

/** LearnedOptimizer.forward for one mesh. raw = pinned-masked gradient. Returns direction (tanh) and the new log-scale. */
export function networkForward(W: NedoWeights, n: number, raw: Float64Array, lastGrad: Float64Array, lastUpd: Float64Array,
  logScale: number[], pinned: Uint8Array, nbrPtr: Uint32Array, nbrIdx: Uint32Array) {
  const w = W.data, O: Record<string, number> = {};
  for (const k in W.t) O[k] = W.t[k].offset;
  // free_rms
  let peak = 0, free = 0;
  for (let i = 0; i < 3 * n; i++) peak = Math.max(peak, Math.abs(raw[i]));
  for (let v = 0; v < n; v++) if (!pinned[v]) free++;
  const div = peak > 0 ? peak : 1;
  let ss = 0; for (let i = 0; i < 3 * n; i++) ss += (raw[i] / div) ** 2;
  const ms = ss / Math.max(free * 3, 1);
  const rms = Math.max(peak * Math.sqrt(Math.max(ms, TINY)), TINY);
  const us = logScale.map((l) => Math.max(Math.exp(l), TINY));
  const nb = new Float64Array(n * WIDTH), H = new Float64Array(n * WIDTH), OUT = new Float64Array(n * WIDTH);
  const feat = new Float64Array(IN), h1 = new Float64Array(WIDTH), h = new Float64Array(WIDTH), tmp = new Float64Array(WIDTH);
  for (let v = 0; v < n; v++) {
    const pin = pinned[v];
    for (let c = 0; c < 3; c++) {
      feat[c] = softclip(raw[3 * v + c] / rms);
      feat[3 + c] = softclip((pin ? 0 : lastGrad[3 * v + c]) / rms);
      feat[6 + c] = softclip((pin ? 0 : lastUpd[3 * v + c]) / us[c]);
    }
    for (let j = 0; j < WIDTH; j++) {
      let a = w[O["input_encoder.0.bias"] + j];
      for (let i = 0; i < IN; i++) a += w[O["input_encoder.0.weight"] + j * IN + i] * feat[i];
      h1[j] = silu(a);
    }
    for (let k = 0; k < WIDTH; k++) {
      let a = w[O["input_encoder.2.bias"] + k];
      for (let j = 0; j < WIDTH; j++) a += w[O["input_encoder.2.weight"] + k * WIDTH + j] * h1[j];
      h[k] = a;
    }
    H.set(h, v * WIDTH);
    layerNorm(h, w, O["blocks.0.norm1.weight"], O["blocks.0.norm1.bias"], tmp);
    nb.set(tmp, v * WIDTH);
  }
  const mean = new Float64Array(WIDTH), t2 = new Float64Array(WIDTH), y = new Float64Array(WIDTH);
  const dir = new Float64Array(3 * n), d1 = new Float64Array(WIDTH);
  for (let v = 0; v < n; v++) {
    mean.fill(0);
    const s = nbrPtr[v], e = nbrPtr[v + 1];
    for (let q = s; q < e; q++) { const u = nbrIdx[q]; for (let i = 0; i < WIDTH; i++) mean[i] += nb[u * WIDTH + i]; }
    for (let i = 0; i < WIDTH; i++) mean[i] /= e - s;
    for (let k = 0; k < WIDTH; k++) {
      let a = H[v * WIDTH + k] + w[O["blocks.0.projection.bias"] + k];
      for (let j = 0; j < WIDTH; j++) a += w[O["blocks.0.projection.weight"] + k * WIDTH + j] * mean[j];
      h[k] = a;
    }
    layerNorm(h, w, O["blocks.0.norm2.weight"], O["blocks.0.norm2.bias"], t2);
    for (let k = 0; k < WIDTH; k++) y[k] = w[O["blocks.0.mlp.2.bias"] + k];
    for (let j = 0; j < HIDDEN; j++) {
      let a = w[O["blocks.0.mlp.0.bias"] + j];
      for (let i = 0; i < WIDTH; i++) a += w[O["blocks.0.mlp.0.weight"] + j * WIDTH + i] * t2[i];
      a = gelu(a);
      for (let k = 0; k < WIDTH; k++) y[k] += w[O["blocks.0.mlp.2.weight"] + k * HIDDEN + j] * a;
    }
    for (let k = 0; k < WIDTH; k++) h[k] += y[k];
    layerNorm(h, w, O["output_norm.weight"], O["output_norm.bias"], tmp);
    OUT.set(tmp, v * WIDTH);
    for (let j = 0; j < WIDTH; j++) {
      let a = w[O["direction_head.0.bias"] + j];
      for (let i = 0; i < WIDTH; i++) a += w[O["direction_head.0.weight"] + j * WIDTH + i] * tmp[i];
      d1[j] = silu(a);
    }
    for (let c = 0; c < 3; c++) {
      let a = w[O["direction_head.2.bias"] + c];
      for (let j = 0; j < WIDTH; j++) a += w[O["direction_head.2.weight"] + c * WIDTH + j] * d1[j];
      dir[3 * v + c] = Math.tanh(a);
    }
  }
  // scale controller on the mean hidden state
  const mh = new Float64Array(WIDTH);
  for (let v = 0; v < n; v++) for (let i = 0; i < WIDTH; i++) mh[i] += OUT[v * WIDTH + i];
  for (let i = 0; i < WIDTH; i++) mh[i] /= n;
  for (let j = 0; j < WIDTH; j++) {
    let a = w[O["scale_head.0.bias"] + j];
    for (let i = 0; i < WIDTH; i++) a += w[O["scale_head.0.weight"] + j * WIDTH + i] * mh[i];
    d1[j] = silu(a);
  }
  const newLog = [0, 1, 2].map((c) => {
    let a = w[O["scale_head.2.bias"] + c];
    for (let j = 0; j < WIDTH; j++) a += w[O["scale_head.2.weight"] + c * WIDTH + j] * d1[j];
    return Math.max(logScale[c] + 2 * Math.tanh(a / 2) - 1, -20);
  });
  return { dir, logScale: newLog, rms };
}

// ---------------- energy (kernels.py) ----------------
type Vec = [number, number, number];
const sub = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: Vec, b: Vec): Vec => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: Vec, s: number): Vec => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec, b: Vec): Vec => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: Vec) => Math.sqrt(dot(a, a));
const get = (x: ArrayLike<number>, i: number): Vec => [x[3 * i], x[3 * i + 1], x[3 * i + 2]];

export function stretching(a: Vec, b: Vec, d: ArrayLike<number>, area: number, mu: number, bulk: number, slope: number) {
  const [dm00, dm10, dm01, dm11] = [d[0], d[1], d[2], d[3]];
  const f0 = add(mul(a, dm00), mul(b, dm10)), f1 = add(mul(a, dm01), mul(b, dm11));
  const cr = cross(f0, f1), det = dot(cr, cr), ratio = Math.sqrt(Math.max(det, 1e-20));
  let density = 0.5 * mu * (dot(f0, f0) + dot(f1, f1) - 2 * ratio) + 0.5 * bulk * (ratio - 1) ** 2;
  if (det < 1e-20) density += slope * (det - 1e-20);
  let der = (bulk * (ratio - 1) - mu) / (2 * ratio);
  if (det < 1e-20) der = slope;
  const p0 = mul(add(mul(f0, mu), mul(cross(f1, cr), 2 * der)), area);
  const p1 = mul(add(mul(f1, mu), mul(cross(cr, f0), 2 * der)), area);
  return { value: area * density, g1: add(mul(p0, dm00), mul(p1, dm01)), g2: add(mul(p0, dm10), mul(p1, dm11)) };
}

const nd = (n: Vec, l: number, g: Vec): Vec => mul(sub(g, mul(n, dot(n, g))), 1 / l);
export function bending(x0: Vec, x1: Vec, x2: Vec, x3: Vec, weight: number) {
  const a = sub(x2, x0), b = sub(x3, x0), c = sub(x3, x1), d = sub(x2, x1);
  const first = cross(a, b), second = cross(c, d), edge = sub(x3, x2);
  const al = len(first), bl = len(second), el = len(edge);
  const z: Vec = [0, 0, 0];
  if (!(al >= 1e-6 && bl >= 1e-6 && el >= 1e-6)) return { value: 0, g: [z, z, z, z] };
  const n1 = mul(first, 1 / al), n2 = mul(second, 1 / bl), tg = mul(edge, 1 / el);
  const cr = cross(n1, n2), cosine = dot(n1, n2), sine = dot(tg, cr), angle = Math.atan2(sine, cosine);
  const scale = (weight * angle) / (cosine * cosine + sine * sine);
  const dc = -sine * scale, ds = cosine * scale;
  const g1 = nd(n1, al, add(mul(n2, dc), mul(cross(n2, tg), ds)));
  const g2 = nd(n2, bl, add(mul(n1, dc), mul(cross(tg, n1), ds)));
  const ge = nd(tg, el, mul(cr, ds));
  const ga = cross(b, g1), gb = cross(g1, a), gc = cross(d, g2), gd = cross(g2, c);
  return { value: 0.5 * weight * angle * angle, g: [mul(add(ga, gb), -1), mul(add(gc, gd), -1), sub(add(ga, gd), ge), add(add(gb, gc), ge)] as Vec[] };
}

export function contactPotential(gap: number, radius: number, k: number) {
  const pen = Math.max(radius - gap, 0), load = k * (pen / radius) * pen;
  return { value: (load * pen) / 3, load };
}
export function frictionGrad(rel: Vec, n: Vec, load: number, eps: number): Vec {
  const tangent = sub(rel, mul(n, dot(rel, n))), dist = len(tangent);
  const ratio = Math.min(dist / eps, 1);
  const der = dist < eps ? load * ratio * (2 - ratio) : load;
  if (!(dist > 0)) return [0, 0, 0];
  let g = mul(tangent, der / dist);
  g = sub(g, mul(n, dot(g, n)));
  return g;
}

/** Elastic energy (stretch + bend) for finite-difference tests. */
export function elasticEnergy(topo: Topology, x: ArrayLike<number>, fab: Fabric) {
  const { mu, bulk, slope } = stretchCoeffs(fab);
  let e = 0;
  for (let t = 0; t < topo.f; t++) {
    const i = topo.faces[3 * t], j = topo.faces[3 * t + 1], k = topo.faces[3 * t + 2];
    e += stretching(sub(get(x, j), get(x, i)), sub(get(x, k), get(x, i)), topo.dmInv.subarray(4 * t), topo.area[t], mu, bulk, slope).value;
  }
  for (let q = 0; q < topo.h; q++) {
    const hh = topo.hinges.subarray(4 * q);
    e += bending(get(x, hh[0]), get(x, hh[1]), get(x, hh[2]), get(x, hh[3]), fab.edge_ke * topo.hingeLen[q]).value;
  }
  return e;
}
export function elasticGradient(topo: Topology, x: ArrayLike<number>, fab: Fabric, out: Float64Array) {
  const { mu, bulk, slope } = stretchCoeffs(fab);
  const acc = (v: number, g: Vec) => { out[3 * v] += g[0]; out[3 * v + 1] += g[1]; out[3 * v + 2] += g[2]; };
  for (let t = 0; t < topo.f; t++) {
    const i = topo.faces[3 * t], j = topo.faces[3 * t + 1], k = topo.faces[3 * t + 2];
    const r = stretching(sub(get(x, j), get(x, i)), sub(get(x, k), get(x, i)), topo.dmInv.subarray(4 * t), topo.area[t], mu, bulk, slope);
    acc(i, mul(add(r.g1, r.g2), -1)); acc(j, r.g1); acc(k, r.g2);
  }
  for (let q = 0; q < topo.h; q++) {
    const hh = topo.hinges.subarray(4 * q);
    const r = bending(get(x, hh[0]), get(x, hh[1]), get(x, hh[2]), get(x, hh[3]), fab.edge_ke * topo.hingeLen[q]);
    for (let s = 0; s < 4; s++) acc(hh[s], r.g[s]);
  }
}

// ---------------- body transform helpers ----------------
export const rotY = (v: Vec, c: number, s: number): Vec => [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]];
export const rotYinv = (v: Vec, c: number, s: number): Vec => [c * v[0] - s * v[2], v[1], s * v[0] + c * v[2]];

export function projectOut(prims: Prim[], p: Vec, cN: number, sN: number, prm: SimParams): Vec {
  let l = rotYinv(p, cN, sN);
  const d = sdBody(prims, l[0], l[1], l[2]) - prm.skin;
  if (d < prm.minGap) l = add(l, mul(bodyNormal(prims, l[0], l[1], l[2]), prm.minGap - d));
  const w = rotY(l, cN, sN);
  w[1] = Math.max(w[1], prm.groundY + prm.minGap);
  return w;
}

/** CPU reference solver with the same step structure as the WGSL solver. */
export class NedoCPU {
  n: number; pos: Float64Array; vel: Float64Array; lastGrad: Float64Array; lastUpd: Float64Array; logScale: number[];
  pinned: Uint8Array; pinTarget: Float64Array; mass: Float64Array;
  lastRms = 0; firstRaw: Float64Array | null = null;
  W: NedoWeights; topo: Topology; prims: Prim[]; fab: Fabric; prm: SimParams;
  constructor(W: NedoWeights, topo: Topology, prims: Prim[], fab: Fabric, prm: SimParams, init: ArrayLike<number>, pinned: Uint8Array) {
    this.W = W; this.topo = topo; this.prims = prims; this.fab = fab; this.prm = prm;
    const n = (this.n = topo.n);
    this.pos = Float64Array.from(init); this.vel = new Float64Array(3 * n);
    this.lastGrad = new Float64Array(3 * n); this.lastUpd = new Float64Array(3 * n);
    this.logScale = [0, 0, 0].map(() => Math.log(W.initialScale));
    this.pinned = Uint8Array.from(pinned); this.pinTarget = Float64Array.from(init);
    this.mass = Float64Array.from(topo.vertexArea, (a) => a * fab.density);
  }
  step(yawCur: number, yawNext: number) {
    const { n, prm, prims, topo, fab } = this, dt = prm.dt;
    const cC = Math.cos(yawCur), sC = Math.sin(yawCur), cN = Math.cos(yawNext), sN = Math.sin(yawNext);
    const inert = new Float64Array(3 * n), cand = new Float64Array(3 * n);
    const bp: Vec[] = [], bn: Vec[] = [], bd: Vec[] = [];
    for (let v = 0; v < n; v++) {
      const x = get(this.pos, v);
      let it = add(x, mul(get(this.vel, v), dt));
      if (this.pinned[v]) it = get(this.pinTarget, v);
      inert.set(it, 3 * v);
      const l = rotYinv(x, cN, sN);
      const d = sdBody(prims, l[0], l[1], l[2]) - prm.skin;
      const nl = bodyNormal(prims, l[0], l[1], l[2]);
      const cl = sub(l, mul(nl, d));
      bp[2 * v] = rotY(cl, cN, sN); bn[2 * v] = rotY(nl, cN, sN); bd[2 * v] = sub(rotY(cl, cN, sN), rotY(cl, cC, sC));
      bp[2 * v + 1] = [x[0], prm.groundY, x[2]]; bn[2 * v + 1] = [0, 1, 0]; bd[2 * v + 1] = [0, 0, 0];
      cand.set(this.pinned[v] ? it : projectOut(prims, it, cN, sN, prm), 3 * v);
    }
    const raw = new Float64Array(3 * n);
    for (let iter = 0; iter < prm.iterations; iter++) {
      raw.fill(0);
      elasticGradient(topo, cand, fab, raw);
      for (let v = 0; v < n; v++) {
        const x = get(cand, v), m = this.mass[v];
        let g = add(get(raw, v), mul(sub(x, get(inert, v)), m / (dt * dt)));
        g[1] += prm.gravity * m;
        for (let s = 0; s < 2; s++) {
          const nn = bn[2 * v + s];
          const { load } = contactPotential(dot(sub(x, bp[2 * v + s]), nn), prm.bodyRadius, prm.bodyK);
          if (load > 0) {
            g = sub(g, mul(nn, load));
            const rel = sub(sub(x, get(this.pos, v)), bd[2 * v + s]);
            g = add(g, frictionGrad(rel, nn, fab.friction * load, prm.frictionEps * dt));
          }
        }
        if (this.pinned[v]) g = [0, 0, 0];
        raw.set(g, 3 * v);
      }
      if (iter === 0) this.firstRaw = raw.slice();
      const r = networkForward(this.W, n, raw, this.lastGrad, this.lastUpd, this.logScale, this.pinned, topo.nbrPtr, topo.nbrIdx);
      this.logScale = r.logScale; this.lastRms = r.rms;
      const sc = r.logScale.map(Math.exp);
      for (let v = 0; v < n; v++) {
        const cur = get(cand, v);
        let p: Vec = [cur[0] + sc[0] * r.dir[3 * v], cur[1] + sc[1] * r.dir[3 * v + 1], cur[2] + sc[2] * r.dir[3 * v + 2]];
        p = this.pinned[v] ? get(this.pinTarget, v) : projectOut(prims, p, cN, sN, prm);
        this.lastUpd.set(sub(p, cur), 3 * v);
        cand.set(p, 3 * v);
      }
      this.lastGrad.set(raw);
    }
    for (let i = 0; i < 3 * n; i++) { this.vel[i] = (cand[i] - this.pos[i]) / dt; this.pos[i] = cand[i]; }
  }
}
