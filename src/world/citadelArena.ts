import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { MeshBVH, acceleratedRaycast } from 'three-mesh-bvh';
import { PBRMaterialPack } from '../materials/pbrForge';
import { ArenaBounds, TeamId } from '../types/game';
import { EnvironmentModelPack, createSculptedInstances } from './envAssets';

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
  collisionMesh: THREE.Mesh;
  boxColliders: StaticBoxCollider[];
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
  if (!g.attributes.uv2) {
    g.setAttribute('uv2', g.attributes.uv.clone());
  }
  for (const key of Object.keys(g.attributes)) {
    if (key !== 'position' && key !== 'normal' && key !== 'uv' && key !== 'uv2') {
      g.deleteAttribute(key);
    }
  }
  return g;
}

/** Applies triplanar world-space UV projection so structural stonework tiles seamlessly with zero distortion. */
function applyWorldBoxUVs(g: THREE.BufferGeometry, uvScale: number): THREE.BufferGeometry {
  const normGeo = normalizeGeo(g);
  const pos = normGeo.attributes.position;
  const norm = normGeo.attributes.normal;
  const uv = normGeo.attributes.uv;
  const uv2 = normGeo.attributes.uv2;
  for (let i = 0; i < pos.count; i++) {
    const px = pos.getX(i);
    const py = pos.getY(i);
    const pz = pos.getZ(i);
    const nx = Math.abs(norm.getX(i));
    const ny = Math.abs(norm.getY(i));
    let u = 0;
    let v = 0;
    if (ny > 0.55) {
      u = px * uvScale;
      v = pz * uvScale;
    } else if (nx > 0.55) {
      u = pz * uvScale;
      v = py * uvScale;
    } else {
      u = px * uvScale;
      v = py * uvScale;
    }
    uv.setXY(i, u, v);
    uv2.setXY(i, u, v);
  }
  return normGeo;
}

function createBoxGeo(
  w: number,
  h: number,
  d: number,
  x: number,
  y: number,
  z: number,
  uvScale = 0.24
): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(w, h, d);
  g.translate(x, y, z);
  return applyWorldBoxUVs(g, uvScale);
}

function createCylinderGeo(
  rTop: number,
  rBot: number,
  h: number,
  segs: number,
  x: number,
  y: number,
  z: number,
  uvScale = 0.25
): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(rTop, rBot, h, segs, 1);
  g.translate(x, y, z);
  return applyWorldBoxUVs(g, uvScale);
}

function makeTransform(
  x: number,
  y: number,
  z: number,
  rotY = 0,
  sx = 1,
  sy = 1,
  sz = 1
): THREE.Matrix4 {
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), rotY);
  m.compose(new THREE.Vector3(x, y, z), q, new THREE.Vector3(sx, sy, sz));
  return m;
}

/**
 * Volumetric Golden-Hour Sunbeam Light Shaft Shader streaming diagonally across the Gothic arches.
 */
function createSunbeamMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(0xffdfa6) },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vec3 wn = mat3(modelMatrix) * normal;
        vNormal = wn / max(length(wn), 1e-5);
        vec3 vd = cameraPosition - wp.xyz;
        vViewDir = vd / max(length(vd), 1e-5);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        float edgeX = sin(clamp(vUv.x, 0.0, 1.0) * 3.14159265);
        float edgeY = smoothstep(0.0, 0.25, vUv.y) * smoothstep(1.0, 0.15, vUv.y);
        float streak = 0.72 + 0.28 * sin(vUv.x * 18.0 + uTime * 0.35) * cos(vUv.y * 6.0 - uTime * 0.2);
        vec3 n = vNormal / max(length(vNormal), 1e-5);
        vec3 v = vViewDir / max(length(vViewDir), 1e-5);
        float viewSoft = pow(max(abs(dot(n, v)), 1e-4), 0.65);
        float alpha = clamp(edgeX * edgeX * edgeY * streak * viewSoft * 0.075, 0.0, 1.0);
        gl_FragColor = vec4(clamp(uColor * 1.25, vec3(0.0), vec3(6.0)), alpha);
      }
    `,
  });
}

/**
 * Volumetric Billowing Azure Sanctum Mist Plume rising softly from the glowing white-marble medallion.
 */
function createSanctumMistMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(0x52c8ff) },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vec3 wn = mat3(modelMatrix) * normal;
        vNormal = wn / max(length(wn), 1e-5);
        vec3 vd = cameraPosition - wp.xyz;
        vViewDir = vd / max(length(vd), 1e-5);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;

      float hash(vec2 p) {
        return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
      }
      float noise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
          mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
          f.y
        );
      }

      void main() {
        vec2 p = vec2(vUv.x * 5.0, vUv.y * 2.8 - uTime * 0.42);
        float n1 = noise(p);
        float n2 = noise(p * 2.1 + vec2(uTime * 0.25, -uTime * 0.55));
        float wisp = smoothstep(0.28, 0.88, n1 * 0.62 + n2 * 0.48);
        float vFade = smoothstep(0.0, 0.16, vUv.y) * pow(max(1.0 - vUv.y, 1e-4), 1.85);
        vec3 n = vNormal / max(length(vNormal), 1e-5);
        vec3 v = vViewDir / max(length(vViewDir), 1e-5);
        float fresnel = pow(max(abs(dot(n, v)), 1e-4), 0.55);
        vec3 col = clamp(mix(uColor, vec3(0.86, 0.96, 1.0), wisp * 0.50) * 1.35, vec3(0.0), vec3(6.0));
        float alpha = clamp(wisp * vFade * fresnel * 0.21, 0.0, 1.0);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
}

export function buildCitadelArena(
  materials: PBRMaterialPack,
  envModels: EnvironmentModelPack
): CitadelArena {
  const group = new THREE.Group();
  group.name = 'CitadelArena';

  // Retained structural walkable stonework, recessed shadow alcoves, minimal gold trims & colliders
  const stoneParts: THREE.BufferGeometry[] = [];
  const darkAlcoveParts: THREE.BufferGeometry[] = [];
  const goldParts: THREE.BufferGeometry[] = [];
  const colliderParts: THREE.BufferGeometry[] = [];
  const boxColliders: StaticBoxCollider[] = [];
  const minimapRects: MinimapRect[] = [];
  const brazierPositions: THREE.Vector3[] = [];

  // GPU InstancedMesh transform buffers for all 10 sculpted full-PBR .glb environment kits
  const archMatrices: THREE.Matrix4[] = [];
  const pillarMatrices: THREE.Matrix4[] = [];
  const balustradeMatrices: THREE.Matrix4[] = [];
  const spireMatrices: THREE.Matrix4[] = [];
  const cypressMatrices: THREE.Matrix4[] = [];
  const ivyMatrices: THREE.Matrix4[] = [];
  const bannerAllyMatrices: THREE.Matrix4[] = [];
  const bannerEnemyMatrices: THREE.Matrix4[] = [];
  const sconceMatrices: THREE.Matrix4[] = [];
  const statueMatrices: THREE.Matrix4[] = [];

  const addStaticBox = (
    target: THREE.BufferGeometry[],
    w: number,
    h: number,
    d: number,
    cx: number,
    cy: number,
    cz: number,
    collidable = true,
    minimapKind?: MinimapRect['kind'],
    uvScale = 0.22
  ) => {
    const geo = createBoxGeo(w, h, d, cx, cy, cz, uvScale);
    target.push(geo);
    if (collidable) {
      colliderParts.push(geo.clone());
      boxColliders.push({ cx, cy, cz, hx: w * 0.5, hy: h * 0.5, hz: d * 0.5 });
    }
    if (minimapKind) {
      minimapRects.push({ x: cx, z: cz, w, d, kind: minimapKind });
    }
  };

  /**
   * Places modular sculpted open classical stone balustrades (env_balustrade.glb, canonical 4.4m x 1.24m)
   * along any segment (x0, z0) -> (x1, z1) with exact matching physical cover colliders.
   */
  const addSculptedBalustrade = (
    x0: number,
    z0: number,
    x1: number,
    z1: number,
    baseY: number,
    collidable = true,
    maxSegLen = 5.95
  ) => {
    const dx = x1 - x0;
    const dz = z1 - z0;
    const len = Math.hypot(dx, dz);
    if (len < 0.6) return;
    // Local +X of env_balustrade.glb runs along the balustrade length
    const rotY = Math.atan2(-dz, dx);
    const nSegs = Math.max(1, Math.ceil(len / maxSegLen));
    const segLen = len / nSegs;
    const sx = segLen / 4.4;

    for (let i = 0; i < nSegs; i++) {
      const f = (i + 0.5) / nSegs;
      const px = x0 + dx * f;
      const pz = z0 + dz * f;
      balustradeMatrices.push(makeTransform(px, baseY, pz, rotY, sx, 1.0, 1.0));
    }

    if (collidable) {
      const cx = (x0 + x1) * 0.5;
      const cz = (z0 + z1) * 0.5;
      const isAlongZ = Math.abs(dz) >= Math.abs(dx);
      const colW = isAlongZ ? 0.52 : len;
      const colD = isAlongZ ? len : 0.52;
      const colGeo = createBoxGeo(colW, 1.08, colD, cx, baseY + 0.54, cz, 0.2);
      colliderParts.push(colGeo);
      boxColliders.push({ cx, cy: baseY + 0.54, cz, hx: colW * 0.5, hy: 0.54, hz: colD * 0.5 });
    }
  };

  /** Places a 360°-sculpted Mediterranean Italian Cypress in a carved fluted sandstone urn. */
  const addSculptedCypress = (
    x: number,
    y: number,
    z: number,
    heightM: number,
    seed: number,
    collidable = true
  ) => {
    const sy = heightM / 5.8;
    const sxz = sy * (0.94 + 0.12 * Math.abs(Math.sin(seed * 1.9)));
    cypressMatrices.push(makeTransform(x, y, z, seed * 2.13, sxz, sy, sxz));
    if (collidable) {
      const cGeo = createBoxGeo(1.18, 1.5, 1.18, x, y + 0.75, z, 0.2);
      colliderParts.push(cGeo);
      boxColliders.push({ cx: x, cy: y + 0.75, cz: z, hx: 0.59, hy: 0.75, hz: 0.59 });
    }
  };

  /**
   * Assembles a row of sculpted pierced Pointed Gothic Cloister Archway Bays (env_gothic_arch.glb),
   * backed by deep shadowed vaulted stone alcoves, glowing wrought-iron wall sconces, and cascading emerald ivy.
   */
  const addSculptedCloisterRow = (
    count: number,
    bayW: number,
    bayH: number,
    alcoveDepth: number,
    startX: number,
    baseY: number,
    startZ: number,
    rotY: number,
    withSconces: boolean,
    withIvy: boolean,
    ivyStride = 2
  ) => {
    const cosR = Math.cos(rotY);
    const sinR = Math.sin(rotY);
    const totalW = count * bayW;

    const placeGeo = (
      g: THREE.BufferGeometry,
      lx: number,
      ly: number,
      lz: number,
      target: THREE.BufferGeometry[]
    ) => {
      g.rotateY(rotY);
      const wx = startX + lx * cosR + lz * sinR;
      const wz = startZ - lx * sinR + lz * cosR;
      g.translate(wx, baseY + ly, wz);
      target.push(g);
    };

    const sx = (bayW * 1.015) / 5.2; // tiny 1.5% seam overlap so adjacent arch piers fuse cleanly
    const sy = bayH / 5.2;

    for (let i = 0; i < count; i++) {
      const lx = (i - (count - 1) * 0.5) * bayW;
      const wx = startX + lx * cosR;
      const wz = startZ - lx * sinR;

      // Sculpted pierced Gothic Archway Bay facing +Z local (inward toward courtyard)
      archMatrices.push(makeTransform(wx, baseY, wz, rotY, sx, sy, 1.0));

      // Recessed dark vaulted alcove shell behind the pierced arch opening
      if (alcoveDepth > 0.45) {
        const backW = createBoxGeo(bayW + 0.06, bayH, 0.46, 0, bayH * 0.5, -alcoveDepth, 0.22);
        placeGeo(backW, lx, 0, 0, darkAlcoveParts);
        const ceil = createBoxGeo(bayW, 0.36, alcoveDepth, 0, bayH - 0.18, -alcoveDepth * 0.5, 0.22);
        placeGeo(ceil, lx, 0, 0, darkAlcoveParts);
        const divider = createBoxGeo(0.42, bayH, alcoveDepth, -bayW * 0.5, bayH * 0.5, -alcoveDepth * 0.5, 0.22);
        placeGeo(divider, lx, 0, 0, darkAlcoveParts);
        const aFloor = createBoxGeo(bayW, 0.14, alcoveDepth, 0, 0.07, -alcoveDepth * 0.5, 0.2);
        placeGeo(aFloor, lx, 0, 0, darkAlcoveParts);

        // Sculpted Wrought-Iron & Glowing Amber Wall Sconce mounted in FULL PROFILE on the alcove inner side pier!
        if (withSconces && i % 2 === 1) {
          const pierX = lx - bayW * 0.36;
          const alcoveZ = -alcoveDepth * 0.48;
          const scX = startX + pierX * cosR + alcoveZ * sinR;
          const scZ = startZ - pierX * sinR + alcoveZ * cosR;
          const scY = baseY + bayH * 0.56;
          // Aligns bracket to inner left pier so ornate wrought-iron scroll + glowing hexagonal lantern show in full profile!
          sconceMatrices.push(makeTransform(scX, scY, scZ, rotY, 1.05, 1.05, 1.05));
          const flameX = pierX + 0.52;
          brazierPositions.push(
            new THREE.Vector3(
              startX + flameX * cosR + alcoveZ * sinR,
              scY + 0.04,
              startZ - flameX * sinR + alcoveZ * cosR
            )
          );
        }
      }

      // Cascading sculpted emerald ivy garlands clinging flush across Gothic arch cornices
      if (withIvy && i % ivyStride === 0) {
        const izOff = 0.47;
        const ix = startX + (lx + ((i % 3) - 1) * 0.22) * cosR + izOff * sinR;
        const iz = startZ - (lx + ((i % 3) - 1) * 0.22) * sinR + izOff * cosR;
        const ivyWScale = (bayW * 0.68) / 3.2;
        const ivyHScale = (1.65 + (i % 3) * 0.36) / 3.2;
        ivyMatrices.push(makeTransform(ix, baseY + bayH + 0.18, iz, rotY, ivyWScale, ivyHScale, 1.0));
      }
    }

    // Continuous top sandstone entablature cornice & subtle gilt molding uniting the cloister row
    placeGeo(createBoxGeo(totalW + 0.6, 0.36, 1.18, 0, bayH + 0.18, 0.12, 0.24), 0, 0, 0, stoneParts);
    placeGeo(createBoxGeo(totalW + 0.7, 0.12, 1.24, 0, bayH + 0.40, 0.16, 0.35), 0, 0, 0, goldParts);
  };

  // =========================================================================
  // 1. MOSSY MEDIEVAL COURTYARD FLAGSTONE FLOOR (56m x 46m)
  // =========================================================================
  const floorW = 56;
  const floorD = 46;
  const floorGeo = createBoxGeo(floorW, 1.0, floorD, 0, -0.5, 0, 0.16);
  const floorMesh = new THREE.Mesh(floorGeo, materials.citadelFlagstones);
  floorMesh.receiveShadow = true;
  group.add(floorMesh);
  colliderParts.push(floorGeo.clone());
  boxColliders.push({ cx: 0, cy: -0.5, cz: 0, hx: floorW * 0.5, hy: 0.5, hz: floorD * 0.5 });

  // =========================================================================
  // 2. ORNATE OCTAGONAL WHITE-MARBLE & BRONZE SANCTUM MEDALLION + AZURE MIST
  // =========================================================================
  const daisOuter = createCylinderGeo(7.35, 7.65, 0.16, 8, 0, 0.08, 0, 0.24);
  const daisInner = createCylinderGeo(6.15, 6.40, 0.16, 8, 0, 0.24, 0, 0.24);
  stoneParts.push(daisOuter, daisInner);
  goldParts.push(createCylinderGeo(6.24, 6.32, 0.045, 8, 0, 0.325, 0, 0.45));

  colliderParts.push(daisOuter.clone(), daisInner.clone());
  boxColliders.push({ cx: 0, cy: 0.08, cz: 0, hx: 6.7, hy: 0.08, hz: 6.7 });
  boxColliders.push({ cx: 0, cy: 0.24, cz: 0, hx: 5.65, hy: 0.08, hz: 5.65 });
  minimapRects.push({ x: 0, z: 0, w: 12.6, d: 12.6, kind: 'dais' });

  const medallionGeo = new THREE.CylinderGeometry(5.96, 6.02, 0.032, 8);
  const mPos = medallionGeo.attributes.position;
  const mUv = medallionGeo.attributes.uv;
  for (let i = 0; i < mPos.count; i++) {
    const px = mPos.getX(i);
    const pz = mPos.getZ(i);
    mUv.setXY(i, px / (5.96 * 2) + 0.5, pz / (5.96 * 2) + 0.5);
  }
  medallionGeo.translate(0, 0.362, 0);
  const medallionMesh = new THREE.Mesh(normalizeGeo(medallionGeo), materials.sanctumMedallion);
  medallionMesh.receiveShadow = true;
  group.add(medallionMesh);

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
        float pulse = 0.74 + 0.26 * sin(uTime * 3.2 + ang * 6.0);
        float runeTicks = smoothstep(0.35, 0.65, sin(ang * 24.0 + uTime * 0.8));
        float radialEdge = smoothstep(0.0, 0.2, vUv.y) * smoothstep(1.0, 0.8, vUv.y);
        float alpha = radialEdge * (0.24 + fill * 0.48) * (0.78 + runeTicks * 0.22);
        vec3 col = clamp(uColor * (1.2 + fill * 1.35) * pulse, vec3(0.0), vec3(6.0));
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
  const captureRingGeo = new THREE.RingGeometry(5.38, 5.72, 64, 1);
  captureRingGeo.rotateX(-Math.PI / 2);
  captureRingGeo.translate(0, 0.386, 0);
  group.add(new THREE.Mesh(captureRingGeo, captureRingMat));

  const sanctumMistMat = createSanctumMistMaterial();
  const mistInner = new THREE.CylinderGeometry(1.35, 1.95, 1.75, 28, 1, true);
  mistInner.translate(0, 1.25, 0);
  const mistOuter = new THREE.CylinderGeometry(2.35, 2.95, 1.15, 28, 1, true);
  mistOuter.translate(0, 0.95, 0);
  const mistMeshA = new THREE.Mesh(mistInner, sanctumMistMat);
  const mistMeshB = new THREE.Mesh(mistOuter, sanctumMistMat);
  mistMeshA.renderOrder = 6;
  mistMeshB.renderOrder = 6;
  group.add(mistMeshA, mistMeshB);

  // =========================================================================
  // 3. EAST & WEST TWO-STORY SCULPTED GOTHIC CLOISTERS, BALUSTRADES & STAIRCASES
  // =========================================================================
  const platformH = 2.8;
  const sideX = 19.2;
  const hw = floorW * 0.5;
  const hd = floorD * 0.5;

  for (const dir of [-1, 1]) {
    const px = dir * sideX;
    const faceRot = dir > 0 ? -Math.PI * 0.5 : Math.PI * 0.5;
    const innerEdgeX = px - dir * 4.75;

    // Walkable elevated stone terrace deck (9.5m wide x 15m long, y = 2.8m)
    addStaticBox(stoneParts, 9.5, platformH, 15.0, px, platformH * 0.5, 0, true, 'highground', 0.22);

    // Lower blind Gothic arcade along the terrace facade (4 sculpted arch bays = 14.8m!)
    addSculptedCloisterRow(4, 3.7, platformH, 0.0, innerEdgeX - dir * 0.10, 0, 0, faceRot, false, true, 2);

    // Sculpted Open Classical Stone Balustrades flanking the open central overlook lane
    addSculptedBalustrade(innerEdgeX + dir * 0.25, -7.2, innerEdgeX + dir * 0.25, -2.6, platformH, true);
    addSculptedBalustrade(innerEdgeX + dir * 0.25, 2.6, innerEdgeX + dir * 0.25, 7.2, platformH, true);

    // Upper Second-Story Sculpted Gothic Cathedral Arcade rising behind the elevated terrace (5 bays)
    addSculptedCloisterRow(5, 4.6, 5.4, 2.5, px + dir * 2.6, platformH, 0, faceRot, true, true, 2);

    // Upper rooftop sculpted balustrade crowning the second story (4 modular sections)
    addSculptedBalustrade(px + dir * 2.35, -11.4, px + dir * 2.35, 11.4, platformH + 5.76, false, 6.0);

    // Sculpted Cypress Urns flanking the East & West staircases and courtyard edges
    addSculptedCypress(innerEdgeX - dir * 1.15, 0, -11.8, 5.8, -8.8 + dir * 5, true);
    addSculptedCypress(innerEdgeX - dir * 1.15, 0, 11.8, 5.8, 8.8 + dir * 5, true);
    addSculptedCypress(innerEdgeX - dir * 1.05, 0, -6.9, 5.1, dir * 11, true);
    addSculptedCypress(innerEdgeX - dir * 1.05, 0, 6.9, 5.1, dir * 17, true);

    // Walkable Grand Stone Staircases (North & South approaches — 14 smooth steps each!)
    const numSteps = 14;
    const stepRise = platformH / numSteps;
    const stepRun = 0.44;
    const stairW = 4.8;
    const stairX = px - dir * 1.35;

    for (const zSign of [-1, 1]) {
      const stairStartZ = zSign * 7.5;
      for (let i = 0; i < numSteps; i++) {
        const stepH = (numSteps - i) * stepRise;
        const cz = stairStartZ + zSign * (i + 0.5) * stepRun;
        addStaticBox(stoneParts, stairW, stepH, stepRun + 0.04, stairX, stepH * 0.5, cz, true, undefined, 0.22);
      }
      minimapRects.push({
        x: stairX,
        z: stairStartZ + zSign * (numSteps * stepRun * 0.5),
        w: stairW,
        d: numSteps * stepRun,
        kind: 'stair',
      });

      const strLen = numSteps * stepRun;
      const strCenterZ = stairStartZ + zSign * (strLen * 0.5);
      addStaticBox(stoneParts, 0.54, 1.15, strLen, stairX - stairW * 0.5 - 0.27, 0.575, strCenterZ, true);
      addStaticBox(stoneParts, 0.54, 1.15, strLen, stairX + stairW * 0.5 + 0.27, 0.575, strCenterZ, true);
    }

    // Perimeter outer cloister containment wall (casts architectural shadow & seals East/West bounds)
    const wx = dir * (hw - 0.8);
    addStaticBox(stoneParts, 1.6, 8.8, floorD, wx, 4.4, 0, true, 'wall');
  }

  // =========================================================================
  // 4. NORTH & SOUTH MONUMENTAL SCULPTED GOTHIC CLOISTERS & WINGED GUARDIANS
  // =========================================================================
  for (const zSign of [-1, 1]) {
    const faceRot = zSign < 0 ? 0 : Math.PI;
    const cloisterZ = zSign * (hd - 4.4);
    const outerWallZ = zSign * (hd - 0.8);

    // Outer solid Citadel perimeter collider wall
    addStaticBox(stoneParts, floorW, 7.6, 1.6, 0, 3.8, outerWallZ, true, 'wall');

    // Ground-Level 7-Bay Sculpted Pointed Gothic Cloister Arcade spanning North & South ends
    addSculptedCloisterRow(7, 5.2, 5.2, 2.7, 0, 0, cloisterZ, faceRot, true, true, 2);

    // Upper gallery sculpted classical stone balustrade spanning across the cloister cornice (6 modular sections)
    addSculptedBalustrade(-17.8, cloisterZ - zSign * 0.15, 17.8, cloisterZ - zSign * 0.15, 5.56, false, 6.2);

    // Central raised overlook cornice + 3-Bay Sculpted Gothic Skybridge Arcade rising above the portal!
    stoneParts.push(createBoxGeo(16.6, 0.8, 2.6, 0, 5.4, cloisterZ + zSign * 1.1, 0.22));
    addSculptedCloisterRow(3, 5.4, 4.9, 0.0, 0, 5.6, cloisterZ + zSign * 1.5, faceRot, false, true, 2);

    // Twin Sculpted Gothic Belfry Spires framing the grand central portal skyline!
    for (const tx of [-9.4, 9.4]) {
      spireMatrices.push(makeTransform(tx, 5.0, cloisterZ + zSign * 1.9, faceRot, 0.36, 0.36, 0.36));
    }

    // 4 Monumental Winged Sun-Guardian Marble & Gold Statues flanking the North & South portals!
    for (const sx of [-5.8, 5.8]) {
      const stZ = cloisterZ - zSign * 1.85;
      const inwardAngle = (sx < 0 ? 1 : -1) * (zSign < 0 ? 0.24 : -0.24);
      statueMatrices.push(makeTransform(sx, 0.0, stZ, faceRot + inwardAngle, 1.04, 1.04, 1.04));

      const sCol = createBoxGeo(1.85, 4.6, 1.65, sx, 2.3, stZ, 0.2);
      colliderParts.push(sCol);
      boxColliders.push({ cx: sx, cy: 2.3, cz: stZ, hx: 0.925, hy: 2.3, hz: 0.825 });
    }

    // Sculpted Mediterranean Cypress Urns framing the portal Guardians & upper gallery
    addSculptedCypress(-9.4, 0, cloisterZ - zSign * 1.35, 5.6, zSign * 23, true);
    addSculptedCypress(9.4, 0, cloisterZ - zSign * 1.35, 5.6, zSign * 29, true);
    addSculptedCypress(-13.2, 5.55, cloisterZ + zSign * 0.75, 4.9, zSign * 37, false);
    addSculptedCypress(13.2, 5.55, cloisterZ + zSign * 0.75, 4.9, zSign * 41, false);

    // Solid pier colliders along North/South cloister bays
    for (const px of [-13.0, -7.8, -2.6, 2.6, 7.8, 13.0]) {
      const pCol = createBoxGeo(1.1, 5.4, 1.1, px, 2.7, cloisterZ, 0.2);
      colliderParts.push(pCol);
      boxColliders.push({ cx: px, cy: 2.7, cz: cloisterZ, hx: 0.55, hy: 2.7, hz: 0.55 });
    }
  }

  // =========================================================================
  // 5. COURTYARD TACTICAL COVER PARAPETS & 360° FLUTED BRAZIER PILLARS
  // =========================================================================
  const courtyardPillars: [number, number][] = [
    [-10.2, -9.8],
    [10.2, -9.8],
    [-10.2, 9.8],
    [10.2, 9.8],
  ];
  for (const [px, pz] of courtyardPillars) {
    // 360° Axial-Revolution Fluted Sandstone Pillar + Antique Bronze Capital + Glowing Ember Bowl
    pillarMatrices.push(makeTransform(px, 0.0, pz, 0, 1.06, 1.0, 1.06));
    brazierPositions.push(new THREE.Vector3(px, 6.96, pz));

    // Exact solid tactical cover colliders & minimap markers
    const pBaseCol = createBoxGeo(2.1, 0.52, 2.1, px, 0.26, pz, 0.2);
    colliderParts.push(pBaseCol);
    boxColliders.push({ cx: px, cy: 0.26, cz: pz, hx: 1.05, hy: 0.26, hz: 1.05 });
    minimapRects.push({ x: px, z: pz, w: 2.1, d: 2.1, kind: 'pillar' });

    const pShaftCol = createBoxGeo(1.48, 6.6, 1.48, px, 3.3, pz, 0.2);
    colliderParts.push(pShaftCol);
    boxColliders.push({ cx: px, cy: 3.3, cz: pz, hx: 0.74, hy: 3.3, hz: 0.74 });
  }

  // Waist-high sculpted stone cover balustrades around the courtyard flanks
  const coverParapets: [number, number, number, number][] = [
    [-10.8, -2.4, -10.8, 2.4],
    [10.8, -2.4, 10.8, 2.4],
    [-6.6, -12.8, -3.2, -12.8],
    [3.2, -12.8, 6.6, -12.8],
    [-6.6, 12.8, -3.2, 12.8],
    [3.2, 12.8, 6.6, 12.8],
  ];
  for (const [x0, z0, x1, z1] of coverParapets) {
    addSculptedBalustrade(x0, z0, x1, z1, 0, true);
    minimapRects.push({
      x: (x0 + x1) * 0.5,
      z: (z0 + z1) * 0.5,
      w: Math.max(0.9, Math.abs(x1 - x0)),
      d: Math.max(0.9, Math.abs(z1 - z0)),
      kind: 'wall',
    });
  }

  // =========================================================================
  // 6. SOARING DISTANT SCULPTED GOTHIC CATHEDRAL SPIRES (Epic Golden-Hour Horizon!)
  // =========================================================================
  const horizonSpires: [number, number, number][] = [
    [22, -54, 1.15],
    [-28, -50, 0.94],
    [46, -24, 0.88],
    [-46, -22, 0.90],
    [0, 54, 1.02],
    [44, 34, 0.82],
    [-44, 34, 0.82],
  ];
  for (const [sx, sz, sc] of horizonSpires) {
    // Orient every soaring Gothic cathedral facade directly inward toward the sunlit courtyard!
    const faceOrigin = Math.atan2(-sx, -sz);
    spireMatrices.push(makeTransform(sx, -2.5, sz, faceOrigin, sc, sc, sc));
  }

  // =========================================================================
  // 7. RIPPLING SCULPTED HERALDIC BANNERS ON HAMMERED-GOLD SPEAR STANDARDS
  // =========================================================================
  const bannerSpecs: { x: number; y: number; z: number; ry: number; team: 'ally' | 'enemy' }[] = [
    { x: -5.2, y: 9.2, z: 17.85, ry: Math.PI, team: 'ally' },
    { x: 5.2, y: 9.2, z: 17.85, ry: Math.PI, team: 'ally' },
    { x: -21.15, y: 7.8, z: 4.6, ry: Math.PI * 0.5, team: 'ally' },
    { x: 21.15, y: 7.8, z: 4.6, ry: -Math.PI * 0.5, team: 'ally' },
    { x: -5.2, y: 9.2, z: -17.85, ry: 0, team: 'enemy' },
    { x: 5.2, y: 9.2, z: -17.85, ry: 0, team: 'enemy' },
    { x: -21.15, y: 7.8, z: -4.6, ry: Math.PI * 0.5, team: 'enemy' },
    { x: 21.15, y: 7.8, z: -4.6, ry: -Math.PI * 0.5, team: 'enemy' },
  ];
  for (const b of bannerSpecs) {
    const m = makeTransform(b.x, b.y, b.z, b.ry, 1.0, 1.0, 1.0);
    if (b.team === 'ally') {
      bannerAllyMatrices.push(m);
    } else {
      bannerEnemyMatrices.push(m);
    }
  }

  // =========================================================================
  // 8. ADD ALL 10 GPU-INSTANCED SCULPTED PBR KITS (Only 10 Draw Calls Total!)
  // =========================================================================
  group.add(
    createSculptedInstances(envModels.gothicArch, archMatrices, 'SculptedGothicArches', {
      castShadow: false,
      receiveShadow: true,
    }),
    createSculptedInstances(envModels.brazierPillar, pillarMatrices, 'SculptedBrazierPillars', {
      castShadow: true,
      receiveShadow: true,
    }),
    createSculptedInstances(envModels.balustrade, balustradeMatrices, 'SculptedBalustrades', {
      castShadow: false,
      receiveShadow: true,
    }),
    createSculptedInstances(envModels.cathedralSpire, spireMatrices, 'SculptedCathedralSpires', {
      castShadow: false,
      receiveShadow: false,
    }),
    createSculptedInstances(envModels.cypressUrn, cypressMatrices, 'SculptedCypressUrns', {
      castShadow: false,
      receiveShadow: true,
    }),
    createSculptedInstances(envModels.ivyDrape, ivyMatrices, 'SculptedIvyDrapes', {
      castShadow: false,
      receiveShadow: true,
    }),
    createSculptedInstances(envModels.bannerAlly, bannerAllyMatrices, 'SculptedBannersAlly', {
      castShadow: false,
      receiveShadow: true,
    }),
    createSculptedInstances(envModels.bannerEnemy, bannerEnemyMatrices, 'SculptedBannersEnemy', {
      castShadow: false,
      receiveShadow: true,
    }),
    createSculptedInstances(envModels.wallSconce, sconceMatrices, 'SculptedWallSconces', {
      castShadow: false,
      receiveShadow: false,
    }),
    createSculptedInstances(envModels.guardianStatue, statueMatrices, 'SculptedGuardianStatues', {
      castShadow: false,
      receiveShadow: true,
    })
  );

  // =========================================================================
  // 9. MERGE ULTRA-LOW-POLY STRUCTURAL STONE, RECESSED ALCOVES & GILT CORNICE
  //    (Casts crisp directional Gothic architecture shadows with minimal tris!)
  // =========================================================================
  const stoneMerged = mergeGeometries(stoneParts, false);
  const stoneMesh = new THREE.Mesh(stoneMerged, materials.citadelSandstone);
  stoneMesh.castShadow = true;
  stoneMesh.receiveShadow = true;
  group.add(stoneMesh);

  const alcoveMat = materials.citadelSandstone.clone();
  alcoveMat.color = new THREE.Color(0x5b4e40);
  alcoveMat.roughness = 0.96;
  const alcoveMerged = mergeGeometries(darkAlcoveParts, false);
  const alcoveMesh = new THREE.Mesh(alcoveMerged, alcoveMat);
  alcoveMesh.castShadow = false;
  alcoveMesh.receiveShadow = true;
  group.add(alcoveMesh);

  const goldMerged = mergeGeometries(goldParts, false);
  const goldMesh = new THREE.Mesh(goldMerged, materials.citadelGoldTrim);
  goldMesh.castShadow = false;
  goldMesh.receiveShadow = true;
  group.add(goldMesh);

  stoneParts.forEach((g) => g.dispose());
  darkAlcoveParts.forEach((g) => g.dispose());
  goldParts.forEach((g) => g.dispose());

  // =========================================================================
  // 10. VOLUMETRIC GOLDEN-HOUR SUNBEAM GOD-RAY SHAFTS
  // =========================================================================
  const sunbeamMat = createSunbeamMaterial();
  const sunbeamSpecs: [number, number, number, number, number][] = [
    [-7.5, 9.5, -6.0, 9.5, 22.0],
    [5.5, 10.2, 2.5, 10.5, 23.0],
    [-1.5, 11.0, -14.5, 11.0, 24.0],
    [11.0, 9.8, -11.0, 8.5, 21.0],
  ];
  for (const [bx, by, bz, bw, bh] of sunbeamSpecs) {
    const beamGeo = new THREE.PlaneGeometry(bw, bh);
    const beam = new THREE.Mesh(beamGeo, sunbeamMat);
    beam.position.set(bx, by, bz);
    beam.rotation.set(0.32, -0.62, -0.48);
    beam.renderOrder = 7;
    group.add(beam);
  }

  // =========================================================================
  // 11. BVH ACCELERATED COLLISION MESH (Invisible, Zero Draw Calls!)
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
    halfWidth: hw - 2.2,
    halfDepth: hd - 5.2,
    captureCenter: new THREE.Vector3(0, 0.34, 0),
    captureRadius: 5.9,
  };

  const colorNeutral = new THREE.Color(0x52c8ff);
  const colorAlly = new THREE.Color(0x38bdf8);
  const colorEnemy = new THREE.Color(0xf43f5e);
  const tmpColor = new THREE.Color();

  const update = (timeSec: number, captureOwner: TeamId, captureProgress: number) => {
    envModels.windUniforms.uTime.value = timeSec;
    sunbeamMat.uniforms.uTime.value = timeSec;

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

    sanctumMistMat.uniforms.uTime.value = timeSec;
    sanctumMistMat.uniforms.uColor.value.lerp(tmpColor, 0.12);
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
