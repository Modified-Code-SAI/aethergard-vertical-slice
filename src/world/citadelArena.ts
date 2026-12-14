import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { MeshBVH, acceleratedRaycast } from 'three-mesh-bvh';
import { PBRMaterialPack } from '../materials/pbrForge';
import { ArenaBounds, TeamId } from '../types/game';

// Patch Three.js raycast for sub-millisecond BVH acceleration
THREE.Mesh.prototype.raycast = acceleratedRaycast;

export interface StaticBoxCollider {
  cx: number;
  cy: number;
  cz: number;
  hx: number;
  hy: number;
  hz: number;
}

export interface MinimapRect {
  x: number;
  z: number;
  w: number;
  d: number;
  kind: 'wall' | 'highground' | 'pillar' | 'stair' | 'dais';
}

export interface CitadelArena {
  group: THREE.Group;
  bounds: ArenaBounds;
  collisionMesh: THREE.Mesh; // BVH-accelerated static collider mesh (foot IK, camera arm, CCD, audio occlusion)
  boxColliders: StaticBoxCollider[]; // Used to register Rapier3D rigid static colliders
  minimapRects: MinimapRect[];
  brazierPositions: THREE.Vector3[];
  update: (timeSec: number, captureOwner: TeamId, captureProgress: number) => void;
}

function normalizeGeo(raw: THREE.BufferGeometry): THREE.BufferGeometry {
  const g = raw.index ? raw.toNonIndexed() : raw.clone();
  if (!g.attributes.normal) {
    g.computeVertexNormals();
  }
  const count = g.attributes.position.count;
  if (!g.attributes.uv) {
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  }
  // Ensure uv2 parity for AO maps
  if (!g.attributes.uv2) {
    g.setAttribute('uv2', g.attributes.uv.clone());
  }
  // Strip any extra mismatched attributes
  for (const key of Object.keys(g.attributes)) {
    if (key !== 'position' && key !== 'normal' && key !== 'uv' && key !== 'uv2') {
      g.deleteAttribute(key);
    }
  }
  return g;
}

function createBoxGeo(
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number,
  uvScale = 0.25
): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(w, h, d);
  // World-scaled box UVs so stonework bricks stay proportional across every wall & column!
  const pos = g.attributes.position;
  const norm = g.attributes.normal;
  const uv = g.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    const px = pos.getX(i);
    const py = pos.getY(i);
    const pz = pos.getZ(i);
    const nx = Math.abs(norm.getX(i));
    const ny = Math.abs(norm.getY(i));
    if (ny > 0.5) {
      uv.setXY(i, (px + x) * uvScale, (pz + z) * uvScale);
    } else if (nx > 0.5) {
      uv.setXY(i, (pz + z) * uvScale, (py + y) * uvScale);
    } else {
      uv.setXY(i, (px + x) * uvScale, (py + y) * uvScale);
    }
  }
  g.translate(x, y, z);
  return normalizeGeo(g);
}

function createCylinderGeo(
  rTop: number,
  rBot: number,
  h: number,
  segs: number,
  x: number,
  y: number,
  z: number
): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(rTop, rBot, h, segs, 1);
  g.translate(x, y, z);
  return normalizeGeo(g);
}

function createBannerMaterial(baseMat: THREE.MeshStandardMaterial): {
  mat: THREE.MeshStandardMaterial;
  uniforms: { uTime: { value: number } };
} {
  const mat = baseMat.clone();
  const uniforms = { uTime: { value: 0 } };
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = uniforms.uTime;
    shader.vertexShader = shader.vertexShader.replace(
      '#include <common>',
      `#include <common>
      uniform float uTime;`
    );
    shader.vertexShader = shader.vertexShader.replace(
      '#include <begin_vertex>',
      `#include <begin_vertex>
      float hang = clamp(1.0 - uv.y, 0.0, 1.0);
      float ripple = sin(uTime * 2.8 + position.y * 1.4 + position.x * 0.9) * 0.16 * hang * hang;
      float sway = cos(uTime * 1.7 + position.y * 0.6) * 0.08 * hang;
      transformed.z += ripple + sway;
      transformed.x += sway * 0.35;`
    );
  };
  return { mat, uniforms };
}

export function buildCitadelArena(materials: PBRMaterialPack): CitadelArena {
  const group = new THREE.Group();
  group.name = 'CitadelArena';

  const stoneParts: THREE.BufferGeometry[] = [];
  const goldParts: THREE.BufferGeometry[] = [];
  const emberParts: THREE.BufferGeometry[] = [];
  const colliderParts: THREE.BufferGeometry[] = [];
  const boxColliders: StaticBoxCollider[] = [];
  const minimapRects: MinimapRect[] = [];
  const brazierPositions: THREE.Vector3[] = [];

  const addStaticBox = (
    target: THREE.BufferGeometry[],
    w: number,
    h: number,
    d: number,
    cx: number,
    cy: number,
    cz: number,
    collidable = true,
    minimapKind?: MinimapRect['kind']
  ) => {
    const geo = createBoxGeo(w, h, d, cx, cy, cz, 0.22);
    target.push(geo);
    if (collidable) {
      colliderParts.push(geo.clone());
      boxColliders.push({ cx, cy, cz, hx: w * 0.5, hy: h * 0.5, hz: d * 0.5 });
    }
    if (minimapKind) {
      minimapRects.push({ x: cx, z: cz, w, d, kind: minimapKind });
    }
  };

  // =========================================================================
  // 1. COURTYARD FLOOR (56m x 46m Sunlit Interlocking Slate & Sandstone)
  // =========================================================================
  const floorW = 56;
  const floorD = 46;
  const floorGeo = createBoxGeo(floorW, 1.0, floorD, 0, -0.5, 0, 0.06);
  const floorMesh = new THREE.Mesh(floorGeo, materials.citadelSlateFlagstone);
  floorMesh.receiveShadow = true;
  group.add(floorMesh);
  colliderParts.push(floorGeo.clone());
  boxColliders.push({ cx: 0, cy: -0.5, cz: 0, hx: floorW * 0.5, hy: 0.5, hz: floorD * 0.5 });

  // =========================================================================
  // 2. CENTRAL STEPPED SANCTUM CAPTURE DAIS (Tests 2-Bone Foot IK & Objective)
  // =========================================================================
  const daisOuter = createCylinderGeo(7.0, 7.35, 0.18, 8, 0, 0.09, 0);
  const daisInner = createCylinderGeo(5.8, 6.1, 0.18, 8, 0, 0.27, 0);
  stoneParts.push(daisOuter, daisInner);
  colliderParts.push(daisOuter.clone(), daisInner.clone());
  // Approximate octagonal dais with layered box colliders + exact BVH
  boxColliders.push({ cx: 0, cy: 0.09, cz: 0, hx: 6.5, hy: 0.09, hz: 6.5 });
  boxColliders.push({ cx: 0, cy: 0.27, cz: 0, hx: 5.4, hy: 0.09, hz: 5.4 });
  minimapRects.push({ x: 0, z: 0, w: 12.2, d: 12.2, kind: 'dais' });

  // Ornate inlaid Runic Medallion Top Surface
  const medallionGeo = new THREE.CylinderGeometry(5.55, 5.55, 0.03, 32);
  medallionGeo.translate(0, 0.365, 0);
  const medallionNorm = normalizeGeo(medallionGeo);
  const medallionMesh = new THREE.Mesh(medallionNorm, materials.sanctumRuneFloor);
  medallionMesh.receiveShadow = true;
  group.add(medallionMesh);

  // Dynamic Animated Capture Progress Ring Shader around the Dais Rim
  const captureRingMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(0x38bdf8) },
      uProgress: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vLocal;
      void main() {
        vUv = uv;
        vLocal = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      uniform float uProgress;
      varying vec2 vUv;
      varying vec3 vLocal;

      void main() {
        float ang = atan(vLocal.z, vLocal.x);
        float normAng = (ang + 3.14159265) / 6.2831853;
        float fill = step(normAng, max(0.08, abs(uProgress) / 100.0));
        float pulse = 0.72 + 0.28 * sin(uTime * 3.5 + ang * 6.0);
        float runeTicks = smoothstep(0.35, 0.65, sin(ang * 24.0 + uTime * 0.8));
        float radialEdge = smoothstep(0.0, 0.18, vUv.y) * smoothstep(1.0, 0.82, vUv.y);
        float alpha = radialEdge * (0.28 + fill * 0.55) * (0.75 + runeTicks * 0.25);
        vec3 col = uColor * (1.2 + fill * 1.4) * pulse;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
  const captureRingGeo = new THREE.RingGeometry(5.55, 5.95, 64, 1);
  captureRingGeo.rotateX(-Math.PI / 2);
  captureRingGeo.translate(0, 0.39, 0);
  const captureRingMesh = new THREE.Mesh(captureRingGeo, captureRingMat);
  group.add(captureRingMesh);

  // Subtle vertical luminous sanctum pillar curtains (faint golden-azure beacon on objective rim)
  const beaconMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(0x38bdf8) },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      varying vec2 vUv;
      void main() {
        float fade = pow(1.0 - vUv.y, 2.4);
        float shimmer = 0.5 + 0.5 * sin(vUv.x * 37.699 + uTime * 1.4);
        gl_FragColor = vec4(uColor * 1.35, fade * (0.08 + shimmer * 0.08));
      }
    `,
  });
  const beaconGeo = new THREE.CylinderGeometry(5.78, 5.78, 2.2, 48, 1, true);
  beaconGeo.translate(0, 1.48, 0);
  const beaconMesh = new THREE.Mesh(beaconGeo, beaconMat);
  group.add(beaconMesh);

  // =========================================================================
  // 3. EAST & WEST ELEVATED OVERLOOK BALCONIES + WALKABLE STONE STAIRCASES
  // =========================================================================
  const platformH = 2.8;
  const sideX = 18.5;
  for (const dir of [-1, 1]) {
    const px = dir * sideX;
    // Main elevated stone terrace (10m wide x 14m long, y = 2.8m)
    addStaticBox(stoneParts, 9.5, platformH, 14.0, px, platformH * 0.5, 0, true, 'highground');

    // Ornate gilded molding lip facing courtyard
    goldParts.push(createBoxGeo(0.35, 0.26, 14.2, px - dir * 4.75, platformH - 0.13, 0, 0.4));

    // Carved crenulated overlook parapet walls with open center firing lane!
    addStaticBox(stoneParts, 0.75, 1.05, 4.4, px - dir * 4.35, platformH + 0.525, -4.6, true);
    addStaticBox(stoneParts, 0.75, 1.05, 4.4, px - dir * 4.35, platformH + 0.525, 4.6, true);
    goldParts.push(createBoxGeo(0.86, 0.14, 4.5, px - dir * 4.35, platformH + 1.08, -4.6, 0.4));
    goldParts.push(createBoxGeo(0.86, 0.14, 4.5, px - dir * 4.35, platformH + 1.08, 4.6, 0.4));

    // Twin High-Fantasy Colonnade Pillars framing the balcony
    for (const pz of [-5.8, 5.8]) {
      const colX = px - dir * 3.8;
      stoneParts.push(createBoxGeo(1.4, 0.45, 1.4, colX, platformH + 0.225, pz, 0.3));
      stoneParts.push(createCylinderGeo(0.46, 0.54, 5.4, 12, colX, platformH + 3.1, pz));
      goldParts.push(createCylinderGeo(0.68, 0.50, 0.42, 12, colX, platformH + 5.95, pz));
      stoneParts.push(createBoxGeo(1.5, 0.4, 1.5, colX, platformH + 6.3, pz, 0.3));
      // Add pillar collider
      const pCol = createBoxGeo(1.05, 6.0, 1.05, colX, platformH + 3.0, pz, 0.2);
      colliderParts.push(pCol);
      boxColliders.push({ cx: colX, cy: platformH + 3.0, cz: pz, hx: 0.525, hy: 3.0, hz: 0.525 });
    }
    // Overhead vaulted architrave lintel spanning balcony pillars
    stoneParts.push(createBoxGeo(1.4, 0.95, 13.6, px - dir * 3.8, platformH + 6.95, 0, 0.2));
    goldParts.push(createBoxGeo(1.55, 0.22, 13.8, px - dir * 3.8, platformH + 6.48, 0, 0.4));

    // Walkable Grand Stone Staircases (North & South approaches — 14 clean steps each!)
    const numSteps = 14;
    const stepRise = platformH / numSteps; // 0.20 m rise per step (well within 0.32m auto-step!)
    const stepRun = 0.44;
    const stairW = 4.6;
    const stairX = px - dir * 1.4;

    for (const zSign of [-1, 1]) {
      const stairStartZ = zSign * 7.0;
      for (let i = 0; i < numSteps; i++) {
        const stepH = (numSteps - i) * stepRise;
        const cz = stairStartZ + zSign * (i + 0.5) * stepRun;
        addStaticBox(stoneParts, stairW, stepH, stepRun + 0.04, stairX, stepH * 0.5, cz, true);
      }
      minimapRects.push({
        x: stairX,
        z: stairStartZ + zSign * (numSteps * stepRun * 0.5),
        w: stairW,
        d: numSteps * stepRun,
        kind: 'stair',
      });

      // Flanking stone stair stringers (low diagonal walls)
      const strLen = numSteps * stepRun;
      const strCenterZ = stairStartZ + zSign * (strLen * 0.5);
      addStaticBox(stoneParts, 0.48, 1.15, strLen, stairX - stairW * 0.5 - 0.24, 0.575, strCenterZ, true);
      addStaticBox(stoneParts, 0.48, 1.15, strLen, stairX + stairW * 0.5 + 0.24, 0.575, strCenterZ, true);
    }
  }

  // =========================================================================
  // 4. COURTYARD FLUTED RUNE PILLARS, COVER PARAPETS & BRAZIERS
  // =========================================================================
  const courtyardPillars: [number, number][] = [
    [-8.8, -8.5],
    [8.8, -8.5],
    [-8.8, 8.5],
    [8.8, 8.5],
  ];
  for (const [px, pz] of courtyardPillars) {
    // Stepped plinth + fluted column + ornate golden capital + glowing crown brazier
    addStaticBox(stoneParts, 2.2, 0.55, 2.2, px, 0.275, pz, true, 'pillar');
    goldParts.push(createBoxGeo(2.3, 0.16, 2.3, px, 0.62, pz, 0.4));
    stoneParts.push(createCylinderGeo(0.72, 0.86, 6.2, 12, px, 3.8, pz));
    goldParts.push(createCylinderGeo(1.06, 0.78, 0.55, 12, px, 7.1, pz));
    stoneParts.push(createBoxGeo(2.2, 0.45, 2.2, px, 7.55, pz, 0.3));
    // Glowing brazier dish atop each pillar
    emberParts.push(createCylinderGeo(0.68, 0.35, 0.32, 10, px, 7.95, pz));
    brazierPositions.push(new THREE.Vector3(px, 8.2, pz));

    const pCol = createBoxGeo(1.65, 7.6, 1.65, px, 3.8, pz, 0.2);
    colliderParts.push(pCol);
    boxColliders.push({ cx: px, cy: 3.8, cz: pz, hx: 0.825, hy: 3.8, hz: 0.825 });
  }

  // Tactical waist-high carved stone cover parapets flanking the central ceremonial approach
  const parapets: [number, number, number, number][] = [
    [-4.8, -12.0, 3.6, 1.0],
    [4.8, -12.0, 3.6, 1.0],
    [-4.8, 12.0, 3.6, 1.0],
    [4.8, 12.0, 3.6, 1.0],
    [-10.4, 0, 1.15, 4.6],
    [10.4, 0, 1.15, 4.6],
  ];
  for (const [cx, cz, w, d] of parapets) {
    addStaticBox(stoneParts, w, 1.25, d, cx, 0.625, cz, true, 'wall');
    goldParts.push(createBoxGeo(w + 0.14, 0.14, d + 0.14, cx, 1.32, cz, 0.4));
  }

  // Ground-level flanking warm braziers near the central sanctum steps
  const lowBraziers: [number, number][] = [
    [-5.8, -5.8],
    [5.8, -5.8],
    [-5.8, 5.8],
    [5.8, 5.8],
  ];
  for (const [bx, bz] of lowBraziers) {
    stoneParts.push(createCylinderGeo(0.38, 0.52, 1.1, 8, bx, 0.55, bz));
    goldParts.push(createCylinderGeo(0.56, 0.38, 0.24, 8, bx, 1.18, bz));
    emberParts.push(createCylinderGeo(0.42, 0.26, 0.18, 8, bx, 1.32, bz));
    brazierPositions.push(new THREE.Vector3(bx, 1.48, bz));
    const bCol = createBoxGeo(0.95, 1.3, 0.95, bx, 0.65, bz, 0.2);
    colliderParts.push(bCol);
    boxColliders.push({ cx: bx, cy: 0.65, cz: bz, hx: 0.475, hy: 0.65, hz: 0.475 });
  }

  // =========================================================================
  // 5. PERIMETER CITADEL BATTLEMENTS, SPAWN ARCHWAYS & DISTANT FANTASY SPIRES
  // =========================================================================
  const wallH = 6.2;
  const hw = floorW * 0.5;
  const hd = floorD * 0.5;

  // North & South fortress perimeter walls with monumental central portal arches
  for (const zSign of [-1, 1]) {
    const wz = zSign * (hd - 0.8);
    addStaticBox(stoneParts, floorW, wallH, 1.6, 0, wallH * 0.5, wz, true, 'wall');
    goldParts.push(createBoxGeo(floorW, 0.26, 1.85, 0, wallH + 0.12, wz, 0.35));

    // Crenellations (battlement merlons)
    for (let mx = -hw + 2; mx <= hw - 2; mx += 4.0) {
      stoneParts.push(createBoxGeo(1.8, 1.2, 1.7, mx, wallH + 0.8, wz, 0.25));
    }

    // Grand Twin Portal Towers framing Ally (South) & Enemy (North) spawn shrines
    for (const tx of [-5.2, 5.2]) {
      stoneParts.push(createBoxGeo(2.8, 11.5, 2.8, tx, 5.75, wz - zSign * 1.1, 0.2));
      goldParts.push(createBoxGeo(3.05, 0.35, 3.05, tx, 11.65, wz - zSign * 1.1, 0.35));
      stoneParts.push(createCylinderGeo(0.15, 2.0, 4.2, 4, tx, 13.9, wz - zSign * 1.1));
    }
    // Arch bridge connecting the twin spawn towers
    stoneParts.push(createBoxGeo(11.6, 1.8, 2.2, 0, 9.6, wz - zSign * 1.1, 0.2));
    goldParts.push(createBoxGeo(11.8, 0.3, 2.4, 0, 8.65, wz - zSign * 1.1, 0.35));
  }

  // East & West fortress perimeter walls
  for (const xSign of [-1, 1]) {
    const wx = xSign * (hw - 0.8);
    addStaticBox(stoneParts, 1.6, wallH + 1.5, floorD, wx, (wallH + 1.5) * 0.5, 0, true, 'wall');
    goldParts.push(createBoxGeo(1.85, 0.26, floorD, wx, wallH + 1.62, 0, 0.35));
    for (let mz = -hd + 2; mz <= hd - 2; mz += 4.2) {
      stoneParts.push(createBoxGeo(1.7, 1.25, 1.9, wx, wallH + 2.35, mz, 0.25));
    }
  }

  // Monumental Distant Sunlit Citadel Spires & Floating Arcane Obelisks (Epic WoW-Scale Horizon!)
  const spires: [number, number, number, number][] = [
    [-42, -38, 28, 3.4],
    [42, -38, 32, 3.8],
    [-46, 36, 26, 3.2],
    [46, 36, 30, 3.6],
    [0, -52, 44, 5.2],
    [0, 52, 40, 4.8],
  ];
  for (const [sx, sz, sh, sr] of spires) {
    stoneParts.push(createCylinderGeo(sr * 0.72, sr, sh, 8, sx, sh * 0.5 - 4, sz));
    goldParts.push(createCylinderGeo(sr * 0.92, sr * 0.82, 1.2, 8, sx, sh - 3.6, sz));
    stoneParts.push(createCylinderGeo(0.2, sr * 0.88, sh * 0.36, 8, sx, sh - 3 + sh * 0.18, sz));
    // Hovering luminous arcane crown ring above each spire
    emberParts.push(createCylinderGeo(sr * 0.5, sr * 0.5, 0.9, 8, sx, sh + sh * 0.36, sz));
  }

  // =========================================================================
  // 6. MERGE STATIC BATCHES BY MATERIAL (Ultra-Low Draw Calls!)
  // =========================================================================
  const stoneMerged = mergeGeometries(stoneParts, false);
  const stoneMesh = new THREE.Mesh(stoneMerged, materials.citadelIvoryStone);
  stoneMesh.castShadow = true;
  stoneMesh.receiveShadow = true;
  group.add(stoneMesh);

  const goldMerged = mergeGeometries(goldParts, false);
  const goldMesh = new THREE.Mesh(goldMerged, materials.citadelGoldTrim);
  goldMesh.castShadow = true;
  goldMesh.receiveShadow = true;
  group.add(goldMesh);

  const emberMerged = mergeGeometries(emberParts, false);
  const emberMesh = new THREE.Mesh(emberMerged, materials.brazierEmber);
  group.add(emberMesh);

  // Dispose temporary unmerged parts
  stoneParts.forEach((g) => g.dispose());
  goldParts.forEach((g) => g.dispose());
  emberParts.forEach((g) => g.dispose());

  // =========================================================================
  // 7. RIPPLING HERALDIC BANNERS (Vertex-Shader Wind)
  // =========================================================================
  const allyBannerAnim = createBannerMaterial(materials.bannerAlly);
  const enemyBannerAnim = createBannerMaterial(materials.bannerEnemy);

  const bannerGeo = new THREE.PlaneGeometry(1.55, 4.6, 4, 14);
  const bannerSpecs: { x: number; y: number; z: number; ry: number; team: 'ally' | 'enemy' }[] = [
    { x: -5.2, y: 6.2, z: 20.1, ry: Math.PI, team: 'ally' },
    { x: 5.2, y: 6.2, z: 20.1, ry: Math.PI, team: 'ally' },
    { x: -14.0, y: 6.1, z: 5.8, ry: Math.PI * 0.5, team: 'ally' },
    { x: 14.0, y: 6.1, z: 5.8, ry: -Math.PI * 0.5, team: 'ally' },
    { x: -5.2, y: 6.2, z: -20.1, ry: 0, team: 'enemy' },
    { x: 5.2, y: 6.2, z: -20.1, ry: 0, team: 'enemy' },
    { x: -14.0, y: 6.1, z: -5.8, ry: Math.PI * 0.5, team: 'enemy' },
    { x: 14.0, y: 6.1, z: -5.8, ry: -Math.PI * 0.5, team: 'enemy' },
  ];

  for (const b of bannerSpecs) {
    const mesh = new THREE.Mesh(
      bannerGeo,
      b.team === 'ally' ? allyBannerAnim.mat : enemyBannerAnim.mat
    );
    mesh.position.set(b.x, b.y, b.z);
    mesh.rotation.y = b.ry;
    mesh.castShadow = true;
    group.add(mesh);
  }

  // =========================================================================
  // 8. BVH ACCELERATED COLLISION MESH (Invisible, Zero Draw Calls!)
  // =========================================================================
  const mergedColliderGeo = mergeGeometries(colliderParts, false);
  colliderParts.forEach((g) => g.dispose());
  (mergedColliderGeo as THREE.BufferGeometry & { boundsTree?: MeshBVH }).boundsTree = new MeshBVH(
    mergedColliderGeo
  );
  const collisionMesh = new THREE.Mesh(
    mergedColliderGeo,
    new THREE.MeshBasicMaterial({ visible: false })
  );
  collisionMesh.visible = false;
  collisionMesh.updateMatrixWorld(true);

  const bounds: ArenaBounds = {
    halfWidth: hw - 1.8,
    halfDepth: hd - 1.8,
    captureCenter: new THREE.Vector3(0, 0.36, 0),
    captureRadius: 5.8,
  };

  const colorNeutral = new THREE.Color(0xf6c453);
  const colorAlly = new THREE.Color(0x38bdf8);
  const colorEnemy = new THREE.Color(0xf43f5e);
  const tmpColor = new THREE.Color();

  const update = (timeSec: number, captureOwner: TeamId, captureProgress: number) => {
    allyBannerAnim.uniforms.uTime.value = timeSec;
    enemyBannerAnim.uniforms.uTime.value = timeSec;

    if (captureOwner === 'ally' || captureProgress > 8) {
      tmpColor.copy(colorAlly);
    } else if (captureOwner === 'enemy' || captureProgress < -8) {
      tmpColor.copy(colorEnemy);
    } else {
      tmpColor.copy(colorNeutral);
    }

    captureRingMat.uniforms.uTime.value = timeSec;
    captureRingMat.uniforms.uProgress.value = captureProgress;
    captureRingMat.uniforms.uColor.value.lerp(tmpColor, 0.12);

    beaconMat.uniforms.uTime.value = timeSec;
    beaconMat.uniforms.uColor.value.lerp(tmpColor, 0.12);
  };

  return {
    group,
    bounds,
    collisionMesh,
    boxColliders,
    minimapRects,
    brazierPositions,
    update,
  };
}
