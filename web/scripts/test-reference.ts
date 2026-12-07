// Node 24 (native TS type stripping): node scripts/test-reference.ts
import { readFileSync } from "node:fs";
import { parseWeights, networkForward, elasticEnergy, elasticGradient, NedoCPU, DEFAULT_PARAMS } from "../src/nedo-core.ts";
import { buildTopology } from "../src/mesh.ts";
import { MANNEQUIN, sdBody } from "../src/body.ts";
import { FABRICS } from "../src/garments.ts";

const root = new URL("..", import.meta.url).pathname;
const W = parseWeights(readFileSync(root + "public/nedo-weights.bin").buffer.slice(0) as ArrayBuffer, JSON.parse(readFileSync(root + "public/nedo-weights.json", "utf8")));
let failures = 0;
const check = (name: string, ok: boolean, info: string) => { console.log(`${ok ? "PASS" : "FAIL"} ${name}: ${info}`); if (!ok) failures++; };
check("parameter count", W.parameters === 113574, String(W.parameters));

// 1) network vs upstream torch forward
const ref = JSON.parse(readFileSync(root + "scripts/nedo-reference.json", "utf8"));
{
  const V = ref.vertices;
  const nb: number[][] = Array.from({ length: V }, (_, v) => [v]);
  for (const [a, b] of ref.edges) { nb[a].push(b); nb[b].push(a); }
  const ptr = new Uint32Array(V + 1), flat: number[] = [];
  nb.forEach((l, v) => { flat.push(...l); ptr[v + 1] = flat.length; });
  const pinned = Uint8Array.from(ref.pinned);
  const raw = Float64Array.from(ref.gradient.flat()); for (let v = 0; v < V; v++) if (pinned[v]) raw.fill(0, 3 * v, 3 * v + 3);
  const r = networkForward(W, V, raw, Float64Array.from(ref.last_gradient.flat()), Float64Array.from(ref.last_update.flat()), ref.log_scale, pinned, ptr, new Uint32Array(flat));
  const upd = ref.update.flat();
  let err = 0, mag = 0;
  for (let i = 0; i < 3 * V; i++) { const u = Math.exp(r.logScale[i % 3]) * r.dir[i]; err = Math.max(err, Math.abs(u - upd[i])); mag = Math.max(mag, Math.abs(upd[i])); }
  const lsErr = Math.max(...r.logScale.map((l, c) => Math.abs(l - ref.new_log_scale[c])));
  check("network update vs torch", err / mag < 1e-4, `max abs err ${err.toExponential(2)} (max |update| ${mag.toExponential(2)})`);
  check("log-scale controller vs torch", lsErr < 1e-5, lsErr.toExponential(2));
}

// 2) finite-difference check of the elastic gradient
{
  const n = 4, rest: number[] = [], faces: number[] = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) rest.push(j * 0.03, 0, i * 0.03);
  for (let i = 0; i < n - 1; i++) for (let j = 0; j < n - 1; j++) { const a = i * n + j; faces.push(a, a + n + 1, a + n, a, a + 1, a + n + 1); }
  const mesh = { rest: Float32Array.from(rest), init: Float32Array.from(rest), faces: Uint32Array.from(faces), uv: new Float32Array(2 * n * n), pinned: new Uint8Array(n * n), parts: [] };
  const topo = buildTopology(mesh);
  let seed = 3; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5);
  const x = Float64Array.from(rest, (v) => v * 1.05 + rnd() * 0.01);
  const fab = FABRICS.cotton;
  const g = new Float64Array(x.length); elasticGradient(topo, x, fab, g);
  let worst = 0, gm = 0;
  for (let i = 0; i < x.length; i++) {
    const h = 1e-6, xp = Float64Array.from(x), xm = Float64Array.from(x); xp[i] += h; xm[i] -= h;
    const fd = (elasticEnergy(topo, xp, fab) - elasticEnergy(topo, xm, fab)) / (2 * h);
    worst = Math.max(worst, Math.abs(fd - g[i])); gm = Math.max(gm, Math.abs(g[i]));
  }
  check("elastic gradient vs finite differences", worst / gm < 1e-4, `rel err ${(worst / gm).toExponential(2)}`);
}

// 3) short CPU NeDO drop test: a 0.3 m square falls onto the right shoulder of the mannequin
{
  const n = 11, rest: number[] = [], faces: number[] = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) rest.push(-0.17 + (j - 5) * 0.03, 1.53, (i - 5) * 0.03);
  for (let i = 0; i < n - 1; i++) for (let j = 0; j < n - 1; j++) { const a = i * n + j; faces.push(a, a + n + 1, a + n, a, a + 1, a + n + 1); }
  const mesh = { rest: Float32Array.from(rest), init: Float32Array.from(rest), faces: Uint32Array.from(faces), uv: new Float32Array(2 * n * n), pinned: new Uint8Array(n * n), parts: [] };
  const topo = buildTopology(mesh);
  const sim = new NedoCPU(W, topo, MANNEQUIN, FABRICS.cotton, { ...DEFAULT_PARAMS, iterations: 10 }, mesh.init, mesh.pinned);
  const t0 = performance.now();
  const steps = 120;
  for (let s = 0; s < steps; s++) sim.step(0, 0);
  const ms = (performance.now() - t0) / steps;
  let nan = false, minD = 1e9, maxStretch = 0, minY = 1e9;
  for (let v = 0; v < topo.n; v++) {
    const x = sim.pos[3 * v], y = sim.pos[3 * v + 1], z = sim.pos[3 * v + 2];
    if (!Number.isFinite(x + y + z)) nan = true;
    minD = Math.min(minD, sdBody(MANNEQUIN, x, y, z)); minY = Math.min(minY, y);
  }
  for (let e = 0; e < topo.edges.length; e += 2) {
    const a = topo.edges[e], b = topo.edges[e + 1];
    const L = Math.hypot(sim.pos[3 * a] - sim.pos[3 * b], sim.pos[3 * a + 1] - sim.pos[3 * b + 1], sim.pos[3 * a + 2] - sim.pos[3 * b + 2]);
    const R = Math.hypot(rest[3 * a] - rest[3 * b], rest[3 * a + 1] - rest[3 * b + 1], rest[3 * a + 2] - rest[3 * b + 2]);
    maxStretch = Math.max(maxStretch, L / R);
  }
  const vmax = Math.max(...Array.from(sim.vel, Math.abs));
  check("CPU NeDO drop: finite", !nan, `0.5 s simulated, ${ms.toFixed(0)} ms/step (${topo.n} verts, 10 iters)`);
  check("CPU NeDO drop: no body penetration", minD > 0, `min SDF ${minD.toFixed(4)} m`);
  check("CPU NeDO drop: draped (fell, stretch bounded)", minY < 1.45 && maxStretch < 1.35, `lowest y ${minY.toFixed(3)}, max edge stretch ${maxStretch.toFixed(3)}, max |v| ${vmax.toFixed(2)}`);
}
console.log(failures ? `${failures} FAILED` : "ALL PASSED");
process.exit(failures ? 1 : 0);
