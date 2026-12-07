/** Garment patterns, built directly in mannequin-local space. Rest shape = initial shape (a "cut" piece). */
import type { ClothMesh, Fabric } from "./mesh.ts";

export const FABRICS: Record<string, Fabric> = {
  silk: { id: "silk", density: 0.12, tri_ke: 8, tri_ka: 16, edge_ke: 0.0004, friction: 0.45 },
  cotton: { id: "cotton", density: 0.2, tri_ke: 10, tri_ka: 20, edge_ke: 0.001, friction: 0.6 },
  velvet: { id: "velvet", density: 0.32, tri_ke: 14, tri_ka: 28, edge_ke: 0.003, friction: 0.7 },
};

type V = [number, number, number];
const norm = (v: V): V => { const l = Math.hypot(...v) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };

/** Grid of (cols x rows) vertices with alternating diagonals. wrap=true closes the u direction. */
function gridFaces(cols: number, rows: number, wrap = false, keep?: (i: number, j: number) => boolean): number[] {
  const f: number[] = [];
  const cu = wrap ? cols : cols - 1;
  for (let r = 0; r < rows - 1; r++) for (let c = 0; c < cu; c++) {
    if (keep && !keep(c, r)) continue;
    const c1 = (c + 1) % cols;
    const a = r * cols + c, b = r * cols + c1, d = (r + 1) * cols + c, e = (r + 1) * cols + c1;
    if ((r + c) % 2 === 0) f.push(a, e, d, a, b, e); else f.push(a, b, d, b, e, d);
  }
  return f;
}

function finish(pos: number[], faces: number[], uv: number[], pinned: number[]): ClothMesh {
  // drop unreferenced vertices
  const n = pos.length / 3, used = new Int32Array(n).fill(-1);
  let k = 0; for (const v of faces) if (used[v] < 0) used[v] = k++;
  const P = new Float32Array(3 * k), U = new Float32Array(2 * k), Pin = new Uint8Array(k);
  for (let v = 0; v < n; v++) if (used[v] >= 0) { P.set(pos.slice(3 * v, 3 * v + 3), 3 * used[v]); U.set(uv.slice(2 * v, 2 * v + 2), 2 * used[v]); Pin[used[v]] = pinned[v]; }
  return { rest: P, init: P.slice(), faces: Uint32Array.from(faces, (v) => used[v]), uv: U, pinned: Pin, parts: [] };
}

/** Long silk scarf: back half wraps around the neck on the shoulders, both ends hang down the front. */
export function makeScarf(spacing = 0.02): ClothMesh {
  const Wd = 0.14, rc = 0.135, y0 = 1.512;
  const th0 = (150 * Math.PI) / 180, th1 = (390 * Math.PI) / 180;
  // centreline samples with width directions
  const samples: { p: V; w: V }[] = [];
  const hang = (side: -1 | 1) => {
    const th = side < 0 ? th0 : th1;
    const P0: V = [rc * Math.cos(th), y0, rc * Math.sin(th)];
    const T0: V = side < 0 ? [Math.sin(th), 0, -Math.cos(th)] : [-Math.sin(th), 0, Math.cos(th)];
    const P2: V = [0.125 * side, 1.43, 0.125], P3: V = [0.135 * side, 1.07, 0.122];
    const C1: V = [P0[0] + T0[0] * 0.05, P0[1] + 0.01, P0[2] + T0[2] * 0.05], C2: V = [P2[0], P2[1] + 0.06, P2[2]];
    const r0: V = [Math.cos(th), 0, Math.sin(th)], r1: V = [side, 0, 0];
    const pts: { p: V; w: V }[] = [];
    for (let i = 0; i <= 40; i++) {
      const t = i / 40, u = 1 - t;
      const p: V = [0, 1, 2].map((c) => u * u * u * P0[c] + 3 * u * u * t * C1[c] + 3 * u * t * t * C2[c] + t * t * t * P2[c]) as V;
      const s = t * t * (3 - 2 * t);
      pts.push({ p, w: norm([r0[0] * (1 - s) + r1[0] * s, 0, r0[2] * (1 - s) + r1[2] * s]) });
    }
    for (let i = 1; i <= 40; i++) { const t = i / 40; pts.push({ p: [0, 1, 2].map((c) => P2[c] + (P3[c] - P2[c]) * t) as V, w: r1 }); }
    return pts; // from the annulus end outward
  };
  const left = hang(-1).reverse(), right = hang(1);
  samples.push(...left);
  for (let i = 0; i <= 120; i++) { const th = th0 + ((th1 - th0) * i) / 120; samples.push({ p: [rc * Math.cos(th), y0, rc * Math.sin(th)], w: [Math.cos(th), 0, Math.sin(th)] }); }
  samples.push(...right);
  // arc-length resample
  const acc = [0];
  for (let i = 1; i < samples.length; i++) acc.push(acc[i - 1] + Math.hypot(...([0, 1, 2].map((c) => samples[i].p[c] - samples[i - 1].p[c]) as V)));
  const L = acc[acc.length - 1];
  const cols = Math.round(L / spacing) + 1, rows = Math.round(Wd / spacing) + 1;
  const pos: number[] = [], uv: number[] = [], pinned: number[] = [];
  let seg = 0;
  const midCol = (cols - 1) / 2;
  for (let r = 0; r < rows; r++) {
    seg = 0;
    for (let c = 0; c < cols; c++) {
      const s = (c / (cols - 1)) * L;
      while (seg < acc.length - 2 && acc[seg + 1] < s) seg++;
      const t = (s - acc[seg]) / (acc[seg + 1] - acc[seg] || 1);
      const A = samples[seg], B = samples[seg + 1];
      const p = [0, 1, 2].map((k) => A.p[k] + (B.p[k] - A.p[k]) * t);
      const w = norm([0, 1, 2].map((k) => A.w[k] + (B.w[k] - A.w[k]) * t) as V);
      const off = (r / (rows - 1) - 0.5) * Wd;
      pos.push(p[0] + w[0] * off, p[1] + w[1] * off, p[2] + w[2] * off);
      uv.push(s, (r / (rows - 1)) * Wd);
      pinned.push(Math.abs(c - midCol) <= 1.01 && r <= rows / 2 ? 1 : 0);
    }
  }
  return finish(pos, gridFaces(cols, rows), uv, pinned);
}

/** Open-front cape: a cone shell hanging from the shoulders down the back. */
export function makeCape(spacing = 0.028): ClothMesh {
  const th0 = (148 * Math.PI) / 180, th1 = (392 * Math.PI) / 180;
  const top = { r: 0.165, y: 1.505 }, bot = { r: 0.37, y: 0.9 };
  const slant = Math.hypot(bot.r - top.r, bot.y - top.y);
  const rows = Math.round(slant / spacing) + 1;
  const cols = Math.round(((th1 - th0) * (top.r + bot.r) * 0.5) / spacing) + 1;
  const pos: number[] = [], uv: number[] = [], pinned: number[] = [];
  for (let r = 0; r < rows; r++) {
    const t = r / (rows - 1), rad = top.r + (bot.r - top.r) * t, y = top.y + (bot.y - top.y) * t;
    for (let c = 0; c < cols; c++) {
      const th = th0 + ((th1 - th0) * c) / (cols - 1);
      pos.push(rad * Math.cos(th), y, rad * Math.sin(th) * 0.92 - 0.01);
      uv.push((th - th0) * rad, t * slant);
      const back = Math.abs(th - 1.5 * Math.PI) < 0.42;
      pinned.push(r === 0 && back ? 1 : 0);
    }
  }
  return finish(pos, gridFaces(cols, rows), uv, pinned);
}

/** A-line skirt: elliptic cone from the waist (pinned ring) flaring to the knee. */
export function makeSkirt(spacing = 0.03): ClothMesh {
  const top = { rx: 0.182, rz: 0.118, y: 1.035 }, bot = { rx: 0.35, rz: 0.31, y: 0.46 };
  const perim = (rx: number, rz: number) => Math.PI * (3 * (rx + rz) - Math.sqrt((3 * rx + rz) * (rx + 3 * rz)));
  const cols = Math.round(perim((top.rx + bot.rx) / 2, (top.rz + bot.rz) / 2) / spacing);
  const slant = Math.hypot(bot.rx - top.rx, bot.y - top.y);
  const rows = Math.round(slant / spacing) + 1;
  const pos: number[] = [], uv: number[] = [], pinned: number[] = [];
  for (let r = 0; r < rows; r++) {
    const t = r / (rows - 1);
    const rx = top.rx + (bot.rx - top.rx) * t, rz = top.rz + (bot.rz - top.rz) * t, y = top.y + (bot.y - top.y) * t;
    for (let c = 0; c < cols; c++) {
      const th = (c / cols) * Math.PI * 2;
      pos.push(rx * Math.cos(th), y, rz * Math.sin(th));
      uv.push((c / cols) * perim(rx, rz), t * slant);
      pinned.push(r === 0 ? 1 : 0);
    }
  }
  return finish(pos, gridFaces(cols, rows, true), uv, pinned);
}

export type GarmentId = "scarf" | "cape" | "skirt" | "scarf+skirt";
