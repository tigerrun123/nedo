/**
 * Sapphire pendant necklace, re-using the procedural jewellery from the Sydney "Jewelry Studio" store
 * (sydney-cbd-roam / jewelry-tryon pieces.ts: pear-cut brilliant + rose-gold chain), fitted to the mannequin:
 * the chain loop is projected onto the body SDF so it rests on the neckline.
 */
import * as THREE from "three";
import { type Prim, type V3, MANNEQUIN, sdBody, bodyNormal } from "./body.ts";

export function brilliantGeometry(r: number): THREE.BufferGeometry {
  const pts = [new THREE.Vector2(0, -0.86 * r), new THREE.Vector2(r, -0.06 * r), new THREE.Vector2(r, 0.02 * r),
    new THREE.Vector2(0.78 * r, 0.22 * r), new THREE.Vector2(0.56 * r, 0.34 * r), new THREE.Vector2(0, 0.34 * r)];
  const g = new THREE.LatheGeometry(pts, 16).toNonIndexed();
  g.computeVertexNormals();
  return g;
}
function pearGeometry(r: number): THREE.BufferGeometry {
  const g = brilliantGeometry(r);
  const pos = g.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), z = pos.getZ(i);
    pos.setZ(i, z * (z < 0 ? 1 + (-z / r) * 0.7 : 1));
    pos.setX(i, x * (1 - Math.max(0, -z / r) * 0.25));
  }
  g.computeVertexNormals();
  return g;
}

export interface Necklace { group: THREE.Group; prims: Prim[]; pendantPos: THREE.Vector3 }

export function makeNecklace(env: THREE.Texture): Necklace {
  const rose = new THREE.MeshPhysicalMaterial({ color: "#e8a990", metalness: 1, roughness: 0.16, envMap: env, envMapIntensity: 1.6, clearcoat: 0.4, clearcoatRoughness: 0.1 });
  const sapphire = new THREE.MeshPhysicalMaterial({
    color: "#3b62ff", metalness: 0, roughness: 0, transmission: 1, thickness: 0.006, ior: 1.77, dispersion: 1,
    attenuationColor: new THREE.Color("#1636c8"), attenuationDistance: 0.012, envMap: env, envMapIntensity: 2.6, specularIntensity: 1, flatShading: true,
  });
  const offset = 0.0045;
  const pts: THREE.Vector3[] = [];
  const K = 96;
  for (let i = 0; i < K; i++) {
    const a = (i / K) * Math.PI * 2; // a = PI/2 -> front (+Z)
    const front = Math.max(0, Math.sin(a));
    let p: V3 = [Math.cos(a) * 0.072, 1.5 - Math.pow(front, 2.4) * 0.135, Math.sin(a) * 0.068];
    for (let it = 0; it < 6; it++) {
      const d = sdBody(MANNEQUIN, ...p) - offset;
      const n = bodyNormal(MANNEQUIN, ...p);
      p = [p[0] - n[0] * d, p[1] - n[1] * d * 0.3, p[2] - n[2] * d];
    }
    pts.push(new THREE.Vector3(...p));
  }
  const curve = new THREE.CatmullRomCurve3(pts, true);
  const group = new THREE.Group();
  const chain = new THREE.Mesh(new THREE.TubeGeometry(curve, 320, 0.0011, 6, true), rose);
  chain.castShadow = true;
  group.add(chain);
  // pendant at the lowest front point
  const tip = curve.getPointAt(0.25);
  const n = bodyNormal(MANNEQUIN, tip.x, tip.y, tip.z);
  const holder = new THREE.Group();
  holder.position.copy(tip);
  holder.lookAt(tip.clone().add(new THREE.Vector3(...n)));
  const bail = new THREE.Mesh(new THREE.TorusGeometry(0.0035, 0.0012, 8, 16), rose);
  bail.position.set(0, -0.003, 0.002);
  holder.add(bail);
  const pr = 0.0105;
  const pendant = new THREE.Mesh(pearGeometry(pr), sapphire);
  pendant.rotation.set(Math.PI / 2, 0, Math.PI);
  pendant.position.set(0, -0.0075 - pr * 1.25, 0.005);
  holder.add(pendant);
  const halo = new THREE.Mesh(new THREE.TorusGeometry(pr * 1.12, 0.0009, 6, 32), rose);
  halo.position.set(0, -0.0075 - pr * 1.5, 0.0035);
  halo.scale.set(1, 1.3, 1);
  holder.add(halo);
  group.add(holder);
  // chain collision primitives so garments lie over the chain instead of through it
  const prims: Prim[] = [];
  const SEG = 32;
  for (let i = 0; i < SEG; i++) {
    const a = curve.getPointAt(i / SEG), b = curve.getPointAt((i + 1) / SEG);
    prims.push({ a: [a.x, a.y, a.z], b: [b.x, b.y, b.z], ra: 0.0025, rb: 0.0025 });
  }
  const pendantPos = new THREE.Vector3(); pendant.getWorldPosition(pendantPos);
  return { group, prims, pendantPos: tip.clone() };
}
