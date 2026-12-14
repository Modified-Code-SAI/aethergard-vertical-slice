import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

export interface LoftSlice {
  y: number;
  rx: number;
  rz: number;
  ox?: number;
  oz?: number;
  /** Optional polygonal / angularity pinch (0 = smooth ellipse, >0 = sculpted armored facets) */
  crestFront?: number;
  crestBack?: number;
  flatBottom?: number;
}

export interface BoneWeightSpec {
  boneIndices: [number, number, number, number];
  weights: [number, number, number, number];
}

export type WeightFn = (x: number, y: number, z: number) => BoneWeightSpec;

/**
 * Generates a smooth, anatomically sculpted lofted mesh from arbitrary cross-section slices
 * (heroic V-taper cuirass, anatomically contoured limbs, domed cathedral pauldrons, tapered greaves, helms).
 */
export function createLoftedMesh(
  slices: LoftSlice[],
  radialSegs = 16,
  capBottom = true,
  capTop = true
): THREE.BufferGeometry {
  const ringCount = slices.length;
  const cols = radialSegs + 1;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let r = 0; r < ringCount; r++) {
    const s = slices[r];
    const ox = s.ox ?? 0;
    const oz = s.oz ?? 0;
    const cf = s.crestFront ?? 0;
    const cb = s.crestBack ?? 0;
    const v = r / Math.max(1, ringCount - 1);

    for (let c = 0; c <= radialSegs; c++) {
      const u = c / radialSegs;
      const theta = u * Math.PI * 2;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      // Sculpted heroic armor ridge along front (+Z) or back (-Z) centerline
      let zScale = s.rz;
      if (cosT > 0 && cf !== 0) {
        zScale += cf * Math.pow(cosT, 3);
      } else if (cosT < 0 && cb !== 0) {
        zScale += cb * Math.pow(-cosT, 3);
      }

      const px = ox + sinT * s.rx;
      const pz = oz + cosT * zScale;
      positions.push(px, s.y, pz);
      uvs.push(u, v);
    }
  }

  for (let r = 0; r < ringCount - 1; r++) {
    for (let c = 0; c < radialSegs; c++) {
      const a = r * cols + c;
      const b = a + 1;
      const d = (r + 1) * cols + c;
      const e = d + 1;
      // Winding order for outward normals (+Y up, theta starting at +Z moving toward +X)
      indices.push(a, b, e);
      indices.push(a, e, d);
    }
  }

  if (capBottom && slices.length > 0) {
    const first = slices[0];
    const centerIdx = positions.length / 3;
    positions.push(first.ox ?? 0, first.y, first.oz ?? 0);
    uvs.push(0.5, 0);
    for (let c = 0; c < radialSegs; c++) {
      indices.push(centerIdx, c + 1, c);
    }
  }

  if (capTop && slices.length > 0) {
    const last = slices[slices.length - 1];
    const base = (ringCount - 1) * cols;
    const centerIdx = positions.length / 3;
    positions.push(last.ox ?? 0, last.y, last.oz ?? 0);
    uvs.push(0.5, 1);
    for (let c = 0; c < radialSegs; c++) {
      indices.push(centerIdx, base + c, base + c + 1);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates a curved, beveled domed fantasy pauldron shell (arched cathedral armor plate).
 */
export function createPauldronShell(opts: {
  radiusX: number;
  radiusY: number;
  radiusZ: number;
  thickness: number;
  arcU: number; // span over shoulder (radians)
  arcV: number; // span front-to-back (radians)
  flareBottom?: number;
  segsU?: number;
  segsV?: number;
}): THREE.BufferGeometry {
  const segU = opts.segsU ?? 12;
  const segV = opts.segsV ?? 10;
  const flare = opts.flareBottom ?? 0.14;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const evalSurf = (u: number, v: number, offset: number): [number, number, number] => {
    const phi = (u - 0.5) * opts.arcU; // vertical arch over deltoid
    const psi = (v - 0.5) * opts.arcV; // front-back wrap
    const flareFactor = 1 + Math.max(0, u - 0.55) * flare * 2.2;
    const rx = (opts.radiusX + offset) * flareFactor;
    const ry = opts.radiusY + offset;
    const rz = (opts.radiusZ + offset) * flareFactor;

    const sx = Math.sin(phi) * Math.cos(psi * 0.55);
    const sy = Math.cos(phi) * Math.cos(psi * 0.45);
    const sz = Math.sin(psi);
    return [sx * rx, sy * ry, sz * rz];
  };

  // Outer shell + Inner shell for true physical armor plate thickness!
  const layerVerts = (segU + 1) * (segV + 1);
  for (const layer of [0, 1]) {
    const off = layer === 0 ? opts.thickness * 0.5 : -opts.thickness * 0.5;
    for (let iu = 0; iu <= segU; iu++) {
      const u = iu / segU;
      for (let iv = 0; iv <= segV; iv++) {
        const v = iv / segV;
        const [px, py, pz] = evalSurf(u, v, off);
        positions.push(px, py, pz);
        uvs.push(v, u);
      }
    }
  }

  const cols = segV + 1;
  // Outer faces
  for (let iu = 0; iu < segU; iu++) {
    for (let iv = 0; iv < segV; iv++) {
      const a = iu * cols + iv;
      const b = a + 1;
      const c = (iu + 1) * cols + iv;
      const d = c + 1;
      indices.push(a, c, d, a, d, b);
    }
  }
  // Inner faces (reversed winding)
  for (let iu = 0; iu < segU; iu++) {
    for (let iv = 0; iv < segV; iv++) {
      const a = layerVerts + iu * cols + iv;
      const b = a + 1;
      const c = layerVerts + (iu + 1) * cols + iv;
      const d = c + 1;
      indices.push(a, d, c, a, b, d);
    }
  }
  // Stitch perimeter beveled rim edges so armor has crisp metallic highlights on every edge
  const stitchEdge = (ringA: number[], ringB: number[]) => {
    for (let i = 0; i < ringA.length - 1; i++) {
      indices.push(ringA[i], ringB[i], ringB[i + 1], ringA[i], ringB[i + 1], ringA[i + 1]);
    }
  };
  // Top & bottom rims
  const topOut: number[] = [];
  const topIn: number[] = [];
  const botOut: number[] = [];
  const botIn: number[] = [];
  for (let iv = 0; iv <= segV; iv++) {
    topOut.push(iv);
    topIn.push(layerVerts + iv);
    botOut.push(segU * cols + iv);
    botIn.push(layerVerts + segU * cols + iv);
  }
  stitchEdge(topIn, topOut);
  stitchEdge(botOut, botIn);

  const leftOut: number[] = [];
  const leftIn: number[] = [];
  const rightOut: number[] = [];
  const rightIn: number[] = [];
  for (let iu = 0; iu <= segU; iu++) {
    leftOut.push(iu * cols);
    leftIn.push(layerVerts + iu * cols);
    rightOut.push(iu * cols + segV);
    rightIn.push(layerVerts + iu * cols + segV);
  }
  stitchEdge(leftOut, leftIn);
  stitchEdge(rightIn, rightOut);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates a beveled 2D fantasy shape extruded into 3D (sunburst wings, helm crests, blade silhouettes, shield plates).
 */
export function createBeveledPlate(
  points: [number, number][],
  depth: number,
  bevelSize = 0.018,
  bevelThickness = 0.016
): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  shape.moveTo(points[0][0], points[0][1]);
  for (let i = 1; i < points.length; i++) {
    shape.lineTo(points[i][0], points[i][1]);
  }
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelSegments: 2,
    steps: 1,
    bevelSize,
    bevelThickness,
  });
  geo.translate(0, 0, -depth * 0.5);
  // Normalize UVs into [0, 1] range for clean filigree PBR mapping
  geo.computeBoundingBox();
  const bb = geo.boundingBox!;
  const sx = Math.max(0.001, bb.max.x - bb.min.x);
  const sy = Math.max(0.001, bb.max.y - bb.min.y);
  const uv = geo.attributes.uv;
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    uv.setXY(i, (pos.getX(i) - bb.min.x) / sx, (pos.getY(i) - bb.min.y) / sy);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates a sculpted multi-pleat draped fantasy cape or split battlemage robe tail.
 */
export function createDrapedClothSheet(opts: {
  topWidth: number;
  bottomWidth: number;
  length: number;
  topY: number;
  topZ: number;
  curveBack: number;
  pleatAmp?: number;
  pleatCount?: number;
  segsX?: number;
  segsY?: number;
  xOffset?: number;
  tiltOutX?: number;
}): THREE.BufferGeometry {
  const segX = opts.segsX ?? 10;
  const segY = opts.segsY ?? 14;
  const pleatAmp = opts.pleatAmp ?? 0.032;
  const pleatCount = opts.pleatCount ?? 3;
  const xOff = opts.xOffset ?? 0;
  const tiltOutX = opts.tiltOutX ?? 0;

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let iy = 0; iy <= segY; iy++) {
    const v = iy / segY; // 0 = top attachment, 1 = bottom hem
    const halfW = (opts.topWidth + (opts.bottomWidth - opts.topWidth) * Math.pow(v, 0.85)) * 0.5;
    const py = opts.topY - v * opts.length;
    const baseZ = opts.topZ - Math.pow(v, 1.15) * opts.curveBack;

    for (let ix = 0; ix <= segX; ix++) {
      const u = ix / segX; // 0..1 across width
      const nx = (u - 0.5) * 2; // -1..1
      const archWrap = (1 - nx * nx) * -0.05 * (1 - v * 0.4);
      const pleat = Math.sin(u * Math.PI * pleatCount * 2) * pleatAmp * (0.2 + 0.8 * v);
      const px = xOff + nx * halfW + v * tiltOutX;
      const pz = baseZ + archWrap + pleat;
      positions.push(px, py, pz);
      uvs.push(u, 1 - v);
    }
  }

  const cols = segX + 1;
  for (let iy = 0; iy < segY; iy++) {
    for (let ix = 0; ix < segX; ix++) {
      const a = iy * cols + ix;
      const b = a + 1;
      const c = (iy + 1) * cols + ix;
      const d = c + 1;
      indices.push(a, c, d, a, d, b);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Normalizes a BufferGeometry and attaches skinIndex + skinWeight attributes
 * for smooth skeletal deformation in a merged THREE.SkinnedMesh.
 */
export function skinGeometry(
  rawGeo: THREE.BufferGeometry,
  weightFn: WeightFn
): THREE.BufferGeometry {
  const geo = rawGeo.index ? rawGeo.toNonIndexed() : rawGeo.clone();
  if (!geo.attributes.normal) {
    geo.computeVertexNormals();
  }
  const pos = geo.attributes.position;
  const count = pos.count;

  if (!geo.attributes.uv) {
    geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  }
  if (!geo.attributes.uv2) {
    geo.setAttribute('uv2', geo.attributes.uv.clone());
  }

  const skinIndices = new Uint16Array(count * 4);
  const skinWeights = new Float32Array(count * 4);

  for (let i = 0; i < count; i++) {
    const spec = weightFn(pos.getX(i), pos.getY(i), pos.getZ(i));
    const sum = spec.weights[0] + spec.weights[1] + spec.weights[2] + spec.weights[3] || 1;
    const base = i * 4;
    for (let k = 0; k < 4; k++) {
      skinIndices[base + k] = spec.boneIndices[k];
      skinWeights[base + k] = spec.weights[k] / sum;
    }
  }

  // Strip stray attributes so mergeGeometries never fails
  for (const key of Object.keys(geo.attributes)) {
    if (key !== 'position' && key !== 'normal' && key !== 'uv' && key !== 'uv2') {
      geo.deleteAttribute(key);
    }
  }

  geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndices, 4));
  geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeights, 4));
  return geo;
}

export function rigidBone(boneIdx: number): WeightFn {
  return () => ({ boneIndices: [boneIdx, 0, 0, 0], weights: [1, 0, 0, 0] });
}

export function verticalBlendBones(
  boneA: number,
  yA: number,
  boneB: number,
  yB: number
): WeightFn {
  const span = Math.max(0.001, yB - yA);
  return (_x, y) => {
    const t = Math.max(0, Math.min(1, (y - yA) / span));
    return {
      boneIndices: [boneA, boneB, 0, 0],
      weights: [1 - t, t, 0, 0],
    };
  };
}

/**
 * Smooth multi-stop chain weighting along Y (ideal for torso spine01..03 and 4-bone flowing capes!).
 */
export function chainBlendY(stops: { bone: number; y: number }[]): WeightFn {
  return (_x, y) => {
    // Assumes stops are ordered high-to-low or low-to-high
    const desc = stops[0].y > stops[stops.length - 1].y;
    for (let i = 0; i < stops.length - 1; i++) {
      const a = stops[i];
      const b = stops[i + 1];
      const inRange = desc ? y <= a.y && y >= b.y : y >= a.y && y <= b.y;
      if (inRange) {
        const span = Math.abs(b.y - a.y) || 0.001;
        const t = Math.abs(y - a.y) / span;
        return {
          boneIndices: [a.bone, b.bone, 0, 0],
          weights: [1 - t, t, 0, 0],
        };
      }
    }
    const clampBone =
      (desc ? y > stops[0].y : y < stops[0].y) ? stops[0].bone : stops[stops.length - 1].bone;
    return { boneIndices: [clampBone, 0, 0, 0], weights: [1, 0, 0, 0] };
  };
}

/**
 * Merges a collection of already-skinned geometries sharing one material into a single SkinnedMesh.
 */
export function finalizeSkinnedMesh(
  parts: THREE.BufferGeometry[],
  material: THREE.Material,
  skeleton: THREE.Skeleton,
  castShadow = true
): THREE.SkinnedMesh {
  const merged = mergeGeometries(parts, false);
  parts.forEach((p) => p.dispose());
  merged.computeBoundingSphere();
  const mesh = new THREE.SkinnedMesh(merged, material);
  mesh.castShadow = castShadow;
  mesh.receiveShadow = true;
  mesh.frustumCulled = false; // Animated skeletons deform outside bind-pose AABB
  mesh.bind(skeleton);
  return mesh;
}
