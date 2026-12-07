/** Cloth topology / rest geometry, following nedo/model.py (ModelBuilder) on the CPU. */
export interface Fabric { id: string; density: number; tri_ke: number; tri_ka: number; edge_ke: number; friction: number }

export interface ClothMesh {
  rest: Float32Array; // 3N rest positions (rest shape defines the material metric)
  init: Float32Array; // 3N initial positions, body-local
  faces: Uint32Array; // 3F
  uv: Float32Array; // 2N (metres)
  pinned: Uint8Array; // N
  parts: { name: string; start: number; count: number }[];
}

export interface Topology {
  n: number; f: number; h: number;
  faces: Uint32Array; dmInv: Float32Array; area: Float32Array; vertexArea: Float32Array;
  hinges: Uint32Array; hingeLen: Float32Array;
  nbrPtr: Uint32Array; nbrIdx: Uint32Array; incPtr: Uint32Array; incIdx: Uint32Array;
  edges: Uint32Array;
}

export function buildTopology(mesh: ClothMesh): Topology {
  const { rest, faces } = mesh;
  const n = rest.length / 3, f = faces.length / 3;
  const dmInv = new Float32Array(4 * f), area = new Float32Array(f), vertexArea = new Float32Array(n);
  for (let t = 0; t < f; t++) {
    const i = faces[3 * t], j = faces[3 * t + 1], k = faces[3 * t + 2];
    const e1 = [0, 1, 2].map((c) => rest[3 * j + c] - rest[3 * i + c]);
    const e2 = [0, 1, 2].map((c) => rest[3 * k + c] - rest[3 * i + c]);
    const cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const cl = Math.hypot(...cr);
    if (cl <= 2e-12) throw new Error("degenerate rest triangle " + t);
    area[t] = 0.5 * cl;
    const l1 = Math.hypot(...e1);
    const b0 = e1.map((v) => v / l1);
    const nn = cr.map((v) => v / cl);
    let b1 = [nn[1] * b0[2] - nn[2] * b0[1], nn[2] * b0[0] - nn[0] * b0[2], nn[0] * b0[1] - nn[1] * b0[0]];
    const bl = Math.hypot(...b1); b1 = b1.map((v) => v / bl);
    const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // dm[r][c] = basis_r . edge_c ; store inverse as (inv00, inv10, inv01, inv11)
    const d00 = dot(b0, e1), d01 = dot(b0, e2), d10 = dot(b1, e1), d11 = dot(b1, e2);
    const det = d00 * d11 - d01 * d10;
    const i00 = d11 / det, i01 = -d01 / det, i10 = -d10 / det, i11 = d00 / det;
    dmInv.set([i00, i10, i01, i11], 4 * t);
    for (const v of [i, j, k]) vertexArea[v] += area[t] / 3;
  }
  // edges + hinges
  const edgeFaces = new Map<number, number[][]>();
  for (let t = 0; t < f; t++) {
    for (let c = 0; c < 3; c++) {
      const a = faces[3 * t + c], b = faces[3 * t + ((c + 1) % 3)], o = faces[3 * t + ((c + 2) % 3)];
      const key = Math.min(a, b) * n + Math.max(a, b);
      if (!edgeFaces.has(key)) edgeFaces.set(key, []);
      edgeFaces.get(key)!.push([t, o]);
    }
  }
  const edges: number[] = [], hinges: number[] = [], hingeLen: number[] = [];
  for (const [key, list] of edgeFaces) {
    const a = Math.floor(key / n), b = key % n;
    edges.push(a, b);
    if (list.length === 2) {
      hinges.push(list[0][1], list[1][1], a, b);
      hingeLen.push(Math.hypot(rest[3 * b] - rest[3 * a], rest[3 * b + 1] - rest[3 * a + 1], rest[3 * b + 2] - rest[3 * a + 2]));
    }
  }
  const h = hingeLen.length;
  // graph CSR (neighbours incl. self loop), as MeshGraph.build with edges both ways + loops
  const nb: number[][] = Array.from({ length: n }, (_, v) => [v]);
  for (let e = 0; e < edges.length; e += 2) { nb[edges[e]].push(edges[e + 1]); nb[edges[e + 1]].push(edges[e]); }
  const nbrPtr = new Uint32Array(n + 1), nbrFlat: number[] = [];
  for (let v = 0; v < n; v++) { nbrFlat.push(...nb[v]); nbrPtr[v + 1] = nbrFlat.length; }
  // gradient incidence CSR: face corner -> 3t+c ; hinge slot -> 3F + 4h + s
  const inc: number[][] = Array.from({ length: n }, () => []);
  for (let t = 0; t < f; t++) for (let c = 0; c < 3; c++) inc[faces[3 * t + c]].push(3 * t + c);
  for (let q = 0; q < h; q++) for (let s = 0; s < 4; s++) inc[hinges[4 * q + s]].push(3 * f + 4 * q + s);
  const incPtr = new Uint32Array(n + 1), incFlat: number[] = [];
  for (let v = 0; v < n; v++) { incFlat.push(...inc[v]); incPtr[v + 1] = incFlat.length; }
  return {
    n, f, h, faces, dmInv, area, vertexArea, hinges: new Uint32Array(hinges), hingeLen: new Float32Array(hingeLen),
    nbrPtr, nbrIdx: new Uint32Array(nbrFlat), incPtr, incIdx: new Uint32Array(incFlat), edges: new Uint32Array(edges),
  };
}

export function mergeMeshes(list: { name: string; mesh: ClothMesh }[]): ClothMesh {
  const N = list.reduce((s, m) => s + m.mesh.rest.length / 3, 0);
  const F = list.reduce((s, m) => s + m.mesh.faces.length, 0);
  const out: ClothMesh = { rest: new Float32Array(3 * N), init: new Float32Array(3 * N), faces: new Uint32Array(F), uv: new Float32Array(2 * N), pinned: new Uint8Array(N), parts: [] };
  let v0 = 0, f0 = 0;
  for (const { name, mesh } of list) {
    const n = mesh.rest.length / 3;
    out.rest.set(mesh.rest, 3 * v0); out.init.set(mesh.init, 3 * v0); out.uv.set(mesh.uv, 2 * v0); out.pinned.set(mesh.pinned, v0);
    for (let i = 0; i < mesh.faces.length; i++) out.faces[f0 + i] = mesh.faces[i] + v0;
    out.parts.push({ name, start: v0, count: n });
    v0 += n; f0 += mesh.faces.length;
  }
  return out;
}
