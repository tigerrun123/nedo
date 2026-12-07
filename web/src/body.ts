/**
 * Procedural dress-form mannequin made of "round cones" (capsules with two radii).
 * The same primitives drive the visual mesh, the CPU reference SDF and the WGSL SDF, so cloth contact
 * matches what you see. Units: metres, +Y up, +Z = front, feet on y = 0.
 */
export type V3 = [number, number, number];
export interface Prim { a: V3; b: V3; ra: number; rb: number }

const mirror = (p: Prim): Prim => ({ a: [-p.a[0], p.a[1], p.a[2]], b: [-p.b[0], p.b[1], p.b[2]], ra: p.ra, rb: p.rb });
const pair = (p: Prim) => [p, mirror(p)];
const P = (a: V3, b: V3, ra: number, rb: number): Prim => ({ a, b, ra, rb });

export const MANNEQUIN: Prim[] = [
  P([0, 1.615, 0.005], [0, 1.7, 0], 0.075, 0.085), // head
  P([0, 1.43, 0], [0, 1.6, 0], 0.058, 0.05), // neck
  ...pair(P([-0.03, 1.45, -0.005], [-0.16, 1.415, -0.005], 0.062, 0.055)), // trapezius
  ...pair(P([-0.175, 1.395, 0], [-0.175, 1.395, 0], 0.06, 0.06)), // shoulder ball
  ...pair(P([-0.07, 1.36, 0], [-0.065, 1.08, 0], 0.105, 0.085)), // chest
  P([0, 1.38, -0.01], [0, 1.08, 0], 0.11, 0.085), // upper torso core
  ...pair(P([-0.07, 1.05, 0], [-0.08, 0.87, 0], 0.088, 0.096)), // hips
  P([0, 1.0, 0], [0, 0.89, 0], 0.096, 0.1), // pelvis
  ...pair(P([-0.09, 0.86, 0], [-0.085, 0.48, 0.005], 0.085, 0.052)), // thigh
  ...pair(P([-0.085, 0.48, 0.005], [-0.08, 0.09, -0.01], 0.05, 0.036)), // shin
  ...pair(P([-0.08, 0.05, -0.02], [-0.085, 0.04, 0.09], 0.035, 0.03)), // foot
  ...pair(P([-0.19, 1.37, 0], [-0.25, 1.1, -0.01], 0.045, 0.036)), // upper arm
  ...pair(P([-0.25, 1.1, -0.01], [-0.3, 0.86, 0.03], 0.034, 0.026)), // forearm
  ...pair(P([-0.3, 0.86, 0.03], [-0.31, 0.77, 0.04], 0.03, 0.022)), // hand
];

/** Signed distance to a round cone (Inigo Quilez), sphere when a == b. */
export function sdPrim(px: number, py: number, pz: number, p: Prim): number {
  const bax = p.b[0] - p.a[0], bay = p.b[1] - p.a[1], baz = p.b[2] - p.a[2];
  const pax = px - p.a[0], pay = py - p.a[1], paz = pz - p.a[2];
  const l2 = bax * bax + bay * bay + baz * baz;
  if (l2 < 1e-10) return Math.sqrt(pax * pax + pay * pay + paz * paz) - p.ra;
  const rr = p.ra - p.rb, a2 = l2 - rr * rr, il2 = 1 / l2;
  const y = pax * bax + pay * bay + paz * baz, z = y - l2;
  const xx = pax * l2 - bax * y, xy = pay * l2 - bay * y, xz = paz * l2 - baz * y;
  const x2 = xx * xx + xy * xy + xz * xz, y2 = y * y * l2, z2 = z * z * l2;
  const k = Math.sign(rr) * rr * rr * x2;
  if (Math.sign(z) * a2 * z2 > k) return Math.sqrt(x2 + z2) * il2 - p.rb;
  if (Math.sign(y) * a2 * y2 < k) return Math.sqrt(x2 + y2) * il2 - p.ra;
  return (Math.sqrt(x2 * a2 * il2) + y * rr) * il2 - p.ra;
}

export function sdBody(prims: Prim[], x: number, y: number, z: number): number {
  let d = 1e9;
  for (const p of prims) d = Math.min(d, sdPrim(x, y, z, p));
  return d;
}

export const FD_H = 1e-4;
export function bodyNormal(prims: Prim[], x: number, y: number, z: number): V3 {
  const h = FD_H;
  const nx = sdBody(prims, x + h, y, z) - sdBody(prims, x - h, y, z);
  const ny = sdBody(prims, x, y + h, z) - sdBody(prims, x, y - h, z);
  const nz = sdBody(prims, x, y, z + h) - sdBody(prims, x, y, z - h);
  const l = Math.hypot(nx, ny, nz) || 1;
  return [nx / l, ny / l, nz / l];
}

/** Turntable motion: yaw (radians) for a given phase, eased in after the cloth settles. */
export const TURN_AMPLITUDE = 0.95;
export function yawAt(phase: number, simTime: number): number {
  const t = Math.min(1, Math.max(0, (simTime - 1.2) / 1.5));
  const ease = t * t * (3 - 2 * t);
  return TURN_AMPLITUDE * Math.sin(phase) * ease;
}

export function packPrims(prims: Prim[]): Float32Array {
  const out = new Float32Array(prims.length * 8);
  prims.forEach((p, i) => out.set([p.a[0], p.a[1], p.a[2], p.ra, p.b[0], p.b[1], p.b[2], p.rb], i * 8));
  return out;
}
