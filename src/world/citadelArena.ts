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

/** Applies triplanar world-space UV projection so carved stonework tiles seamlessly with zero distortion! */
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

/**
 * Creates a true 3D Extruded Pointed Gothic Lancet Arch Bay with pierced doorway opening,
 * beveled Gothic archivolts, and flanking engaged piers (matches sunlit cathedral cloisters!).
 */
function buildGothicArchWall(
  spanW: number,
  totalH: number,
  depth: number,
  openW: number,
  springY: number,
  apexY: number,
  uvScale = 0.22
): THREE.BufferGeometry {
  const hw = spanW * 0.5;
  const ohw = Math.min(openW * 0.5, hw - 0.32);

  // Outer rectangular stone bay with genuine pointed Gothic lancet arch cutout!
  const shape = new THREE.Shape();
  shape.moveTo(-hw, 0);
  shape.lineTo(-ohw, 0);
  shape.lineTo(-ohw, springY);
  // Left pointed Gothic curve meeting apex cleanly
  shape.quadraticCurveTo(-ohw, apexY - (apexY - springY) * 0.24, 0, apexY);
  // Right pointed Gothic curve
  shape.quadraticCurveTo(ohw, apexY - (apexY - springY) * 0.24, ohw, springY);
  shape.lineTo(ohw, 0);
  shape.lineTo(hw, 0);
  shape.lineTo(hw, totalH);
  shape.lineTo(-hw, totalH);
  shape.closePath();

  const extrude = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: false,
    curveSegments: 6,
  });
  extrude.translate(0, 0, -depth * 0.5);
  return applyWorldBoxUVs(extrude, uvScale);
}

/**
 * Builds a protruding carved Gothic Archivolt Molding Rib tracing the pointed arch rim!
 */
function buildGothicArchRib(
  openW: number,
  springY: number,
  apexY: number,
  ribW: number,
  depth: number
): THREE.BufferGeometry {
  const ohw = openW * 0.5;
  const outerW = ohw + ribW;
  const outerApex = apexY + ribW * 1.15;

  const shape = new THREE.Shape();
  shape.moveTo(-outerW, springY);
  shape.quadraticCurveTo(-outerW, outerApex - (outerApex - springY) * 0.24, 0, outerApex);
  shape.quadraticCurveTo(outerW, outerApex - (outerApex - springY) * 0.24, outerW, springY);
  shape.lineTo(ohw, springY);
  shape.quadraticCurveTo(ohw, apexY - (apexY - springY) * 0.24, 0, apexY);
  shape.quadraticCurveTo(-ohw, apexY - (apexY - springY) * 0.24, -ohw, springY);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: false,
    curveSegments: 6,
  });
  geo.translate(0, 0, -depth * 0.5);
  return applyWorldBoxUVs(geo, 0.28);
}

/**
 * Builds a single carved classical turned-lathe stone baluster (reused across all balconies & terraces).
 */
function createBalusterTemplate(): THREE.BufferGeometry {
  const pts = [
    new THREE.Vector2(0.085, 0.0),
    new THREE.Vector2(0.052, 0.14),
    new THREE.Vector2(0.084, 0.38),
    new THREE.Vector2(0.046, 0.62),
    new THREE.Vector2(0.085, 0.78),
  ];
  const g = new THREE.LatheGeometry(pts, 5);
  return applyWorldBoxUVs(g, 0.35);
}

/**
 * Creates a carved Mediterranean sandstone urn planter for our courtyard cypress trees.
 */
function createUrnPlanterTemplate(): THREE.BufferGeometry {
  const pts = [
    new THREE.Vector2(0.01, 0.0),
    new THREE.Vector2(0.42, 0.0),
    new THREE.Vector2(0.32, 0.26),
    new THREE.Vector2(0.60, 0.72),
    new THREE.Vector2(0.54, 0.94),
    new THREE.Vector2(0.66, 1.04),
    new THREE.Vector2(0.48, 0.96),
  ];
  const g = new THREE.LatheGeometry(pts, 8);
  return applyWorldBoxUVs(g, 0.32);
}

/**
 * Creates a smooth, organically ruffled Mediterranean Italian Cypress Tree spire (classic flame silhouette!).
 */
function buildCypressCrownGeo(
  cx: number,
  baseY: number,
  cz: number,
  height: number,
  maxRadius: number,
  seed: number
): THREE.BufferGeometry[] {
  const segsY = 14;
  const pts: THREE.Vector2[] = [];
  for (let i = 0; i <= segsY; i++) {
    const t = i / segsY;
    const y = t * height;
    // Classic slender Mediterranean cypress flame silhouette with natural organic foliage tufts
    let env = 0;
    if (t < 0.08) {
      env = THREE.MathUtils.lerp(0.18, 0.72, t / 0.08);
    } else {
      const u = (t - 0.08) / 0.92;
      env = Math.pow(Math.sin(Math.pow(u, 0.52) * Math.PI * 0.96), 0.78) * (1.0 - u * 0.42);
    }
    const ruffle = 1.0 + Math.sin(t * 22.0 + seed * 3.1) * 0.09 + Math.cos(t * 37.0 - seed) * 0.05;
    const r = i === segsY ? 0.02 : Math.max(0.05, maxRadius * env * ruffle);
    pts.push(new THREE.Vector2(r, y));
  }
  const geo = new THREE.LatheGeometry(pts, 12);
  // Subtle organic azimuthal bough undulation so no cypress looks like a mathematical cone!
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const px = pos.getX(i);
    const py = pos.getY(i);
    const pz = pos.getZ(i);
    const ang = Math.atan2(pz, px);
    const bump = 1.0 + Math.sin(ang * 5.0 + py * 2.4 + seed) * 0.08 + Math.cos(ang * 3.0 - py * 3.6) * 0.06;
    pos.setXYZ(i, px * bump, py, pz * bump);
  }
  geo.computeVertexNormals();
  // Use clean cylindrical Lathe UVs scaled for crisp seamless cypress foliage needles from base to tip!
  const uv = geo.attributes.uv;
  for (let i = 0; i < uv.count; i++) {
    uv.setXY(i, uv.getX(i) * 3.5, uv.getY(i) * 5.0);
  }
  geo.rotateY(seed);
  geo.translate(cx, baseY, cz);
  return [normalizeGeo(geo)];
}

/**
 * Creates lush, continuous clinging emerald ivy drapes cascading organically down Gothic stone walls & balustrades!
 */
function buildIvyCascadeGeo(
  cx: number,
  topY: number,
  cz: number,
  width: number,
  dropLen: number,
  rotY: number,
  seed: number
): THREE.BufferGeometry[] {
  const parts: THREE.BufferGeometry[] = [];
  const cosR = Math.cos(rotY);
  const sinR = Math.sin(rotY);

  // Build 2 overlapping sculpted organic draped vine curtains clinging directly against the stonework!
  const drapeCount = 2;
  for (let d = 0; d < drapeCount; d++) {
    const w = width * (d === 0 ? 0.95 : 0.65);
    const h = dropLen * (d === 0 ? 1.0 : 0.72);
    const segX = 6;
    const segY = 7;
    const g = new THREE.PlaneGeometry(w, h, segX, segY);
    const pos = g.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const lx = pos.getX(i);
      const ly = pos.getY(i); // +h/2 at top, -h/2 at bottom
      const vNorm = (h * 0.5 - ly) / Math.max(h, 0.01); // 0 at top ledge, 1 at trailing vine tips
      const uNorm = lx / Math.max(w * 0.5, 0.01); // -1..+1
      // Organic tapered leafy curtain silhouette (wide at balustrade ledge, undulating vine tongues at bottom!)
      const taper = 1.0 - vNorm * 0.55 + Math.sin(uNorm * 4.5 + seed + d * 2.1) * 0.14 * vNorm;
      const tipJitter = Math.sin(uNorm * 7.2 + seed * 2.3 + d) * 0.24 * vNorm * vNorm;
      const nx = lx * Math.max(0.18, taper);
      const ny = ly - tipJitter;
      // Hug stone facade closely with lush leafy thickness bulge!
      const bulge = (0.04 + 0.12 * Math.sin(vNorm * Math.PI) * (1.0 - Math.abs(uNorm) * 0.45)) + d * 0.05;
      pos.setXYZ(i, nx, ny, bulge);
    }
    g.computeVertexNormals();
    const xOff = (d === 0 ? 0 : (Math.sin(seed * 4.7) * width * 0.18));
    g.translate(xOff, -h * 0.45, 0);
    g.rotateY(rotY);
    g.translate(cx, topY, cz);
    parts.push(applyWorldBoxUVs(g, 0.75));
  }
  return parts;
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
      float ripple = sin(uTime * 2.8 + position.y * 1.4 + position.x * 0.9) * 0.14 * hang * hang;
      float sway = cos(uTime * 1.7 + position.y * 0.6) * 0.07 * hang;
      transformed.z += ripple + sway;
      transformed.x += sway * 0.32;`
    );
  };
  return { mat, uniforms };
}

function createWindFoliageMaterial(baseMat: THREE.MeshStandardMaterial): {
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
      float gust = sin(uTime * 1.65 + position.x * 0.35 + position.z * 0.28 + position.y * 0.6);
      float flutter = cos(uTime * 3.4 + position.y * 2.1 + position.x * 1.7) * 0.015;
      float amp = clamp((position.y - 1.0) * 0.018, 0.0, 0.065);
      transformed.x += gust * amp + flutter;
      transformed.z += gust * amp * 0.6;`
    );
  };
  return { mat, uniforms };
}

/**
 * Volumetric Golden-Hour Sunbeam Light Shaft Shader streaming diagonally across the Gothic arches!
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
 * Volumetric Billowing Azure Sanctum Mist Plume rising softly from the glowing white-marble medallion!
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

export function buildCitadelArena(materials: PBRMaterialPack): CitadelArena {
  const group = new THREE.Group();
  group.name = 'CitadelArena';

  const stoneParts: THREE.BufferGeometry[] = [];
  const darkAlcoveParts: THREE.BufferGeometry[] = [];
  const goldParts: THREE.BufferGeometry[] = [];
  const emberParts: THREE.BufferGeometry[] = [];
  const foliageParts: THREE.BufferGeometry[] = [];
  const colliderParts: THREE.BufferGeometry[] = [];
  const boxColliders: StaticBoxCollider[] = [];
  const minimapRects: MinimapRect[] = [];
  const brazierPositions: THREE.Vector3[] = [];

  const balusterTemplate = createBalusterTemplate();
  const urnTemplate = createUrnPlanterTemplate();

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

  /** Adds a full open carved classical stone balustrade along X or Z! */
  const addBalustrade = (
    x0: number,
    z0: number,
    x1: number,
    z1: number,
    baseY: number,
    collidable = true
  ) => {
    const dx = x1 - x0;
    const dz = z1 - z0;
    const len = Math.hypot(dx, dz);
    if (len < 0.6) return;
    const cx = (x0 + x1) * 0.5;
    const cz = (z0 + z1) * 0.5;
    const ang = Math.atan2(dx, dz); // local +Z runs along segment

    const pushOriented = (g: THREE.BufferGeometry) => {
      g.rotateY(ang);
      g.translate(cx, baseY, cz);
      stoneParts.push(applyWorldBoxUVs(g, 0.26));
    };

    // Bottom plinth curb & beveled stone top handrail
    const bot = new THREE.BoxGeometry(0.42, 0.18, len);
    bot.translate(0, 0.09, 0);
    pushOriented(bot);

    const top = new THREE.BoxGeometry(0.48, 0.14, len + 0.08);
    top.translate(0, 0.99, 0);
    pushOriented(top);

    // Square end newel posts
    for (const end of [-len * 0.5 + 0.16, len * 0.5 - 0.16]) {
      const post = new THREE.BoxGeometry(0.44, 1.06, 0.44);
      post.translate(0, 0.53, end);
      pushOriented(post);
      const cap = new THREE.BoxGeometry(0.52, 0.10, 0.52);
      cap.translate(0, 1.10, end);
      pushOriented(cap);
    }

    // Carved turned balusters spaced cleanly between newels
    const innerLen = Math.max(0.2, len - 0.8);
    const count = Math.max(2, Math.floor(innerLen / 0.52));
    for (let i = 0; i < count; i++) {
      const f = count === 1 ? 0 : i / (count - 1) - 0.5;
      const b = balusterTemplate.clone();
      b.translate(0, 0.16, f * innerLen);
      pushOriented(b);
    }

    if (collidable) {
      const isAlongZ = Math.abs(dz) >= Math.abs(dx);
      const colW = isAlongZ ? 0.48 : len;
      const colD = isAlongZ ? len : 0.48;
      const colGeo = createBoxGeo(colW, 1.05, colD, cx, baseY + 0.525, cz, 0.2);
      colliderParts.push(colGeo);
      boxColliders.push({ cx, cy: baseY + 0.525, cz, hx: colW * 0.5, hy: 0.525, hz: colD * 0.5 });
    }
  };

  /** Places a carved sandstone urn planter + sculpted Italian Cypress tree! */
  const addCypressPlanter = (x: number, y: number, z: number, height: number, radius: number, seed: number, collidable = true) => {
    const urn = urnTemplate.clone();
    urn.translate(x, y, z);
    stoneParts.push(urn);
    foliageParts.push(...buildCypressCrownGeo(x, y + 0.85, z, height, radius, seed));
    if (collidable) {
      const cGeo = createBoxGeo(1.15, 1.4, 1.15, x, y + 0.7, z, 0.2);
      colliderParts.push(cGeo);
      boxColliders.push({ cx: x, cy: y + 0.7, cz: z, hx: 0.575, hy: 0.7, hz: 0.575 });
    }
  };

  /**
   * Adds a complete Pointed Gothic Cloister Arcade Bay (pierced lancet arch + projecting archivolts
   * + engaged fluted colonnette piers + deep recessed shadowy alcove + warm flickering wall sconce!).
   */
  const addGothicCloisterRow = (
    count: number,
    bayW: number,
    bayH: number,
    alcoveDepth: number,
    startX: number,
    baseY: number,
    startZ: number,
    rotY: number,
    withSconces: boolean,
    withIvy: boolean
  ) => {
    const cosR = Math.cos(rotY);
    const sinR = Math.sin(rotY);
    const totalW = count * bayW;

    const place = (g: THREE.BufferGeometry, lx: number, ly: number, lz: number, target: THREE.BufferGeometry[]) => {
      g.rotateY(rotY);
      const wx = startX + lx * cosR + lz * sinR;
      const wz = startZ - lx * sinR + lz * cosR;
      g.translate(wx, baseY + ly, wz);
      target.push(g);
    };

    for (let i = 0; i < count; i++) {
      const lx = (i - (count - 1) * 0.5) * bayW;
      // Front Gothic Lancet Arch Spandrel
      const openW = bayW * 0.68;
      const springY = bayH * 0.50;
      const apexY = bayH * 0.84;
      const archWall = buildGothicArchWall(bayW, bayH, 0.72, openW, springY, apexY, 0.22);
      place(archWall, lx, 0, 0, stoneParts);

      // Carved stepped Gothic Archivolt Molding projecting slightly toward courtyard (+Z local)
      const rib = buildGothicArchRib(openW, springY, apexY, 0.28, 0.22);
      place(rib, lx, 0, 0.36, stoneParts);

      // Deep dark recessed alcove interior (back wall, ceiling vault slab, side shadow dividers)
      if (alcoveDepth > 0.4) {
        const backW = createBoxGeo(bayW + 0.08, bayH, 0.55, 0, bayH * 0.5, -alcoveDepth, 0.22);
        place(backW, lx, 0, 0, darkAlcoveParts);
        const ceil = createBoxGeo(bayW, 0.42, alcoveDepth, 0, bayH - 0.2, -alcoveDepth * 0.5, 0.22);
        place(ceil, lx, 0, 0, darkAlcoveParts);
        const divider = createBoxGeo(0.45, bayH, alcoveDepth, -bayW * 0.5, bayH * 0.5, -alcoveDepth * 0.5, 0.22);
        place(divider, lx, 0, 0, darkAlcoveParts);
        // Subtle recessed alcove floor slab
        const aFloor = createBoxGeo(bayW, 0.16, alcoveDepth, 0, 0.08, -alcoveDepth * 0.5, 0.2);
        place(aFloor, lx, 0, 0, darkAlcoveParts);

        // Warm glowing iron wall sconce lantern deep inside alternate Gothic alcoves!
        if (withSconces && i % 2 === 0) {
          const sx = startX + lx * cosR + (-alcoveDepth + 0.52) * sinR;
          const sz = startZ - lx * sinR + (-alcoveDepth + 0.52) * cosR;
          const sy = baseY + bayH * 0.48;
          goldParts.push(createCylinderGeo(0.14, 0.06, 0.38, 6, sx, sy - 0.18, sz));
          emberParts.push(createCylinderGeo(0.11, 0.08, 0.26, 6, sx, sy + 0.08, sz));
          brazierPositions.push(new THREE.Vector3(sx, sy + 0.16, sz));
        }
      }

      // Engaged stone pier between bays with stepped base plinth & carved capital
      const pierX = lx - bayW * 0.5;
      place(createBoxGeo(0.95, 0.52, 1.05, pierX, 0.26, 0.12, 0.25), 0, 0, 0, stoneParts);
      place(createBoxGeo(0.72, springY - 0.3, 0.92, pierX, (springY + 0.2) * 0.5, 0.08, 0.24), 0, 0, 0, stoneParts);
      place(createBoxGeo(0.96, 0.28, 1.08, pierX, springY + 0.05, 0.12, 0.25), 0, 0, 0, stoneParts);

      // Cascading emerald ivy draping over alternating bays (flush against Gothic stonework!)
      if (withIvy && (i % 2 === 0 || i === count - 1)) {
        const ix = startX + (lx + 0.35) * cosR + 0.38 * sinR;
        const iz = startZ - (lx + 0.35) * sinR + 0.38 * cosR;
        foliageParts.push(...buildIvyCascadeGeo(ix, baseY + bayH + 0.28, iz, bayW * 0.56, 1.85 + (i % 3) * 0.55, rotY, i * 3.7 + startX));
      }
    }

    // Final end pier & overhanging stone cornice frieze spanning entire arcade row
    const endX = totalW * 0.5;
    place(createBoxGeo(0.95, 0.52, 1.05, endX, 0.26, 0.12, 0.25), 0, 0, 0, stoneParts);
    place(createBoxGeo(0.72, bayH * 0.5, 0.92, endX, bayH * 0.25, 0.08, 0.24), 0, 0, 0, stoneParts);
    place(createBoxGeo(totalW + 0.8, 0.42, 1.25, 0, bayH + 0.21, 0.18, 0.24), 0, 0, 0, stoneParts);
    place(createBoxGeo(totalW + 0.9, 0.14, 1.32, 0, bayH + 0.45, 0.22, 0.35), 0, 0, 0, goldParts);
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
  // Subtle recessed octagonal carved sandstone curbstone platform (low 2-step rise for Foot IK!)
  const daisOuter = createCylinderGeo(7.35, 7.65, 0.16, 8, 0, 0.08, 0, 0.24);
  const daisInner = createCylinderGeo(6.15, 6.40, 0.16, 8, 0, 0.24, 0, 0.24);
  stoneParts.push(daisOuter, daisInner);
  // Bronze inlaid octagonal bevel collar framing the outer rim just below the white-marble top surface!
  goldParts.push(createCylinderGeo(6.24, 6.32, 0.045, 8, 0, 0.325, 0, 0.45));

  colliderParts.push(daisOuter.clone(), daisInner.clone());
  boxColliders.push({ cx: 0, cy: 0.08, cz: 0, hx: 6.7, hy: 0.08, hz: 6.7 });
  boxColliders.push({ cx: 0, cy: 0.24, cz: 0, hx: 5.65, hy: 0.08, hz: 5.65 });
  minimapRects.push({ x: 0, z: 0, w: 12.6, d: 12.6, kind: 'dais' });

  // Real 1024x1024 Hand-Painted White-Marble & Bronze Glowing Sanctum Medallion Top Surface (sits cleanly ON TOP!)
  const medallionGeo = new THREE.CylinderGeometry(5.96, 6.02, 0.032, 8);
  // Align flat octagonal faces to match daisInner (default CylinderGeometry 8-seg alignment!)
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

  // Dynamic Animated Capture Progress Ring Shader around the Medallion Rim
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
        vec3 col = uColor * (1.2 + fill * 1.35) * pulse;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
  const captureRingGeo = new THREE.RingGeometry(5.38, 5.72, 64, 1);
  captureRingGeo.rotateX(-Math.PI / 2);
  captureRingGeo.translate(0, 0.386, 0);
  group.add(new THREE.Mesh(captureRingGeo, captureRingMat));

  // Delicate Ethereal Volumetric Misty Azure Vapors rising softly from the Medallion Center (citadel_arena_target!)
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
  // 3. EAST & WEST TWO-STORY GOTHIC CLOISTER COLONNADES, BALUSTRADES & STAIRCASES
  // =========================================================================
  const platformH = 2.8;
  const sideX = 19.2;
  const hw = floorW * 0.5;
  const hd = floorD * 0.5;

  for (const dir of [-1, 1]) {
    const px = dir * sideX;
    const faceRot = dir > 0 ? -Math.PI * 0.5 : Math.PI * 0.5; // faces inward toward courtyard!
    const innerEdgeX = px - dir * 4.75;

    // Main elevated stone terrace deck (9.5m wide x 15m long, y = 2.8m)
    addStaticBox(stoneParts, 9.5, platformH, 15.0, px, platformH * 0.5, 0, true, 'highground', 0.22);

    // Lower Gothic blind arcade arches carved right along the terrace facade!
    addGothicCloisterRow(3, 4.8, platformH, 1.1, innerEdgeX + dir * 0.35, 0, 0, faceRot, true, true);

    // Carved Classical Turned-Lathe Stone Balustrades flanking open central overlook lane!
    addBalustrade(innerEdgeX + dir * 0.25, -7.2, innerEdgeX + dir * 0.25, -2.6, platformH, true);
    addBalustrade(innerEdgeX + dir * 0.25, 2.6, innerEdgeX + dir * 0.25, 7.2, platformH, true);

    // Upper Second-Story Pointed Gothic Cathedral Arcade rising behind the elevated terrace!
    addGothicCloisterRow(5, 4.6, 5.4, 2.6, px + dir * 2.6, platformH, 0, faceRot, true, true);

    // Upper rooftop turned stone balustrade crowning the second story!
    addBalustrade(px + dir * 2.2, -11.4, px + dir * 2.2, 11.4, platformH + 5.82, false);

    // Third-story Gothic Cathedral Gables & Lancet Belfry rising above the East/West cloister!
    for (const bz of [-8.8, 8.8]) {
      const bx = px + dir * 5.2;
      stoneParts.push(createBoxGeo(4.4, 14.5, 4.4, bx, 7.25, bz, 0.2));
      goldParts.push(createBoxGeo(4.65, 0.26, 4.65, bx, 14.6, bz, 0.35));
      stoneParts.push(createCylinderGeo(0.25, 3.1, 5.6, 4, bx, 17.5, bz, 0.22));
      // Tall cypress urn planters flanking the lower courtyard cloister piers!
      addCypressPlanter(innerEdgeX - dir * 1.1, 0, bz * 1.35, 5.4, 0.92, bz + dir * 5, true);
    }
    // Courtyard-edge cypress urns framing the staircases
    addCypressPlanter(innerEdgeX - dir * 1.0, 0, -6.9, 4.8, 0.86, dir * 11, true);
    addCypressPlanter(innerEdgeX - dir * 1.0, 0, 6.9, 4.8, 0.86, dir * 17, true);

    // Walkable Grand Stone Staircases (North & South approaches — 14 smooth steps each!)
    const numSteps = 14;
    const stepRise = platformH / numSteps; // 0.20 m rise per step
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

      // Stepped carved sandstone stair cheek walls with beveled trim
      const strLen = numSteps * stepRun;
      const strCenterZ = stairStartZ + zSign * (strLen * 0.5);
      addStaticBox(stoneParts, 0.54, 1.15, strLen, stairX - stairW * 0.5 - 0.27, 0.575, strCenterZ, true);
      addStaticBox(stoneParts, 0.54, 1.15, strLen, stairX + stairW * 0.5 + 0.27, 0.575, strCenterZ, true);
    }

    // Perimeter outer cloister walls sealing East/West ends beyond the staircases
    const wx = dir * (hw - 0.8);
    addStaticBox(stoneParts, 1.6, 8.8, floorD, wx, 4.4, 0, true, 'wall');
  }

  // =========================================================================
  // 4. NORTH & SOUTH MONUMENTAL GOTHIC ARCHWAY CLOISTERS + TWIN FLANKING STAIRS
  //    (Directly composes the breathtaking background of citadel_arena_target!)
  // =========================================================================
  for (const zSign of [-1, 1]) {
    const faceRot = zSign < 0 ? 0 : Math.PI; // faces inward toward courtyard center!
    const cloisterZ = zSign * (hd - 4.4);
    const outerWallZ = zSign * (hd - 0.8);

    // Outer solid citadel perimeter collider wall
    addStaticBox(stoneParts, floorW, 7.6, 1.6, 0, 3.8, outerWallZ, true, 'wall');

    // Ground-Level Pointed Gothic Cloister Arcade spanning North & South ends!
    // Left wing (3 Gothic arches) + Grand Central Portal Archway + Right wing (3 Gothic arches)
    addGothicCloisterRow(7, 5.2, 5.2, 2.8, 0, 0, cloisterZ, faceRot, true, true);

    // Classical Turned Stone Balustrade running cleanly along the entire upper gallery above the arches!
    addBalustrade(-17.8, cloisterZ - zSign * 0.15, 17.8, cloisterZ - zSign * 0.15, 5.62, false);

    // Monumental Central Raised Overlook Terrace + Gothic Skybridge Arches above the center bay!
    stoneParts.push(createBoxGeo(8.2, 1.2, 3.2, 0, 5.6, cloisterZ + zSign * 1.1, 0.22));
    addGothicCloisterRow(3, 5.6, 4.8, 0.6, 0, 5.6, cloisterZ + zSign * 1.6, faceRot, false, true);

    // Twin Octagonal Watchtower Turrets framing the grand central archway
    for (const tx of [-9.4, 9.4]) {
      stoneParts.push(createCylinderGeo(1.45, 1.62, 12.2, 8, tx, 6.1, cloisterZ + zSign * 1.6, 0.22));
      stoneParts.push(createCylinderGeo(1.72, 1.55, 0.65, 8, tx, 12.4, cloisterZ + zSign * 1.6, 0.24));
      goldParts.push(createCylinderGeo(1.78, 1.72, 0.22, 8, tx, 12.8, cloisterZ + zSign * 1.6, 0.38));
      // Conical Gothic slate-sandstone turret spire
      stoneParts.push(createCylinderGeo(0.16, 1.65, 4.4, 8, tx, 15.1, cloisterZ + zSign * 1.6, 0.24));
    }

    // Cypress urn planters flanking the monumental central portal!
    addCypressPlanter(-7.8, 0, cloisterZ - zSign * 1.35, 5.2, 0.88, zSign * 23, true);
    addCypressPlanter(7.8, 0, cloisterZ - zSign * 1.35, 5.2, 0.88, zSign * 29, true);
    // Upper balcony cypress trees peaking above the carved balustrades!
    addCypressPlanter(-12.5, 5.6, cloisterZ + zSign * 0.8, 4.6, 0.78, zSign * 37, false);
    addCypressPlanter(12.5, 5.6, cloisterZ + zSign * 0.8, 4.6, 0.78, zSign * 41, false);

    // Solid colliders for cloister pier pillars along North/South so champions can't clip through piers
    for (const px of [-13.0, -7.8, -2.6, 2.6, 7.8, 13.0]) {
      const pCol = createBoxGeo(1.1, 5.4, 1.1, px, 2.7, cloisterZ, 0.2);
      colliderParts.push(pCol);
      boxColliders.push({ cx: px, cy: 2.7, cz: cloisterZ, hx: 0.55, hy: 2.7, hz: 0.55 });
    }
  }

  // =========================================================================
  // 5. COURTYARD TACTICAL COVER PARAPETS & CARVED LANTERN BRAZIER PEDESTALS
  //    (Clean, open sightlines around the white-marble medallion like citadel_arena_target!)
  // =========================================================================
  // 4 Carved Gothic Stone Cover Pillars framing the mid-courtyard diagonals (low-profile architectural elegance!)
  const courtyardPillars: [number, number][] = [
    [-10.2, -9.8],
    [10.2, -9.8],
    [-10.2, 9.8],
    [10.2, 9.8],
  ];
  for (const [px, pz] of courtyardPillars) {
    addStaticBox(stoneParts, 2.1, 0.52, 2.1, px, 0.26, pz, true, 'pillar');
    stoneParts.push(createCylinderGeo(0.62, 0.72, 5.4, 12, px, 3.2, pz, 0.25));
    goldParts.push(createCylinderGeo(0.92, 0.68, 0.42, 12, px, 6.08, pz, 0.42));
    stoneParts.push(createBoxGeo(1.9, 0.36, 1.9, px, 6.45, pz, 0.25));
    emberParts.push(createCylinderGeo(0.58, 0.32, 0.28, 10, px, 6.78, pz));
    brazierPositions.push(new THREE.Vector3(px, 7.05, pz));

    const pCol = createBoxGeo(1.48, 6.6, 1.48, px, 3.3, pz, 0.2);
    colliderParts.push(pCol);
    boxColliders.push({ cx: px, cy: 3.3, cz: pz, hx: 0.74, hy: 3.3, hz: 0.74 });
  }

  // Waist-high carved sandstone cover balustrades on the flanks
  const coverParapets: [number, number, number, number][] = [
    [-10.8, -2.4, -10.8, 2.4],
    [10.8, -2.4, 10.8, 2.4],
    [-6.6, -12.8, -3.2, -12.8],
    [3.2, -12.8, 6.6, -12.8],
    [-6.6, 12.8, -3.2, 12.8],
    [3.2, 12.8, 6.6, 12.8],
  ];
  for (const [x0, z0, x1, z1] of coverParapets) {
    addBalustrade(x0, z0, x1, z1, 0, true);
    minimapRects.push({
      x: (x0 + x1) * 0.5,
      z: (z0 + z1) * 0.5,
      w: Math.max(0.9, Math.abs(x1 - x0)),
      d: Math.max(0.9, Math.abs(z1 - z0)),
      kind: 'wall',
    });
  }

  // =========================================================================
  // 6. SOARING DISTANT GOTHIC CATHEDRAL FLYING-BUTTRESS SPIRES (Epic Horizon!)
  // =========================================================================
  const distantStoneParts: THREE.BufferGeometry[] = [];
  const buildCathedralSpire = (sx: number, sz: number, baseH: number, width: number, rotY: number) => {
    const tmp: THREE.BufferGeometry[] = [];
    // Lower nave tower mass
    tmp.push(createBoxGeo(width, baseH, width, 0, baseH * 0.5 - 3, 0, 0.14));
    // Pointed upper belfry tier
    const tier2H = baseH * 0.45;
    tmp.push(createBoxGeo(width * 0.72, tier2H, width * 0.72, 0, baseH - 3 + tier2H * 0.5, 0, 0.16));
    // Tall Gothic needle spire
    const spireH = baseH * 0.55;
    tmp.push(createCylinderGeo(0.25, width * 0.44, spireH, 8, 0, baseH - 3 + tier2H + spireH * 0.5, 0, 0.18));
    // 4 Corner Gothic pinnacle spirelets (signature high-fantasy cathedral silhouette!)
    for (const cx of [-1, 1]) {
      for (const cz of [-1, 1]) {
        const px = cx * width * 0.48;
        const pz = cz * width * 0.48;
        tmp.push(createBoxGeo(width * 0.22, baseH * 0.9, width * 0.22, px, baseH * 0.45 - 3, pz, 0.18));
        tmp.push(createCylinderGeo(0.08, width * 0.18, baseH * 0.34, 6, px, baseH * 0.9 - 3 + baseH * 0.17, pz, 0.2));
      }
    }
    // Sweeping Gothic arched flying-buttress wings!
    for (const side of [-1, 1]) {
      const wing = buildGothicArchWall(width * 1.1, baseH * 0.48, width * 0.26, width * 0.58, baseH * 0.18, baseH * 0.38, 0.15);
      wing.translate(side * width * 0.95, baseH * 0.35, 0);
      tmp.push(wing);
    }

    for (const g of tmp) {
      g.rotateY(rotY);
      g.translate(sx, 0, sz);
      distantStoneParts.push(g);
    }
  };

  // Grand North-East Sunlit Cathedral Citadel (rising right in front of the golden sun!)
  buildCathedralSpire(22, -56, 30, 8.8, -0.25);
  buildCathedralSpire(-28, -52, 24, 6.8, 0.22);
  buildCathedralSpire(46, -24, 22, 6.2, -0.6);
  buildCathedralSpire(-46, -22, 23, 6.4, 0.55);
  buildCathedralSpire(0, 56, 26, 7.6, Math.PI);
  buildCathedralSpire(44, 34, 20, 5.8, 0.4);
  buildCathedralSpire(-44, 34, 20, 5.8, -0.4);

  // =========================================================================
  // 7. MERGE STATIC ARCHITECTURAL BATCHES (Ultra-Low Draw Calls!)
  // =========================================================================
  const stoneMerged = mergeGeometries(stoneParts, false);
  const stoneMesh = new THREE.Mesh(stoneMerged, materials.citadelSandstone);
  stoneMesh.castShadow = true;
  stoneMesh.receiveShadow = true;
  group.add(stoneMesh);

  const distantMerged = mergeGeometries(distantStoneParts, false);
  const distantMesh = new THREE.Mesh(distantMerged, materials.citadelSandstone);
  distantMesh.castShadow = false;
  distantMesh.receiveShadow = false;
  group.add(distantMesh);
  distantStoneParts.forEach((g) => g.dispose());

  // Slightly darkened weathered interior sandstone for deep shadowy cloister alcoves!
  const alcoveMat = materials.citadelSandstone.clone();
  alcoveMat.color = new THREE.Color(0x6c5e4e);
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

  const emberMerged = mergeGeometries(emberParts, false);
  const emberMesh = new THREE.Mesh(emberMerged, materials.brazierEmber);
  group.add(emberMesh);

  const windFoliage = createWindFoliageMaterial(materials.foliageMaterial);
  const foliageMerged = mergeGeometries(foliageParts, false);
  const foliageMesh = new THREE.Mesh(foliageMerged, windFoliage.mat);
  foliageMesh.castShadow = false;
  foliageMesh.receiveShadow = true;
  group.add(foliageMesh);

  // Dispose temporary geometry arrays
  stoneParts.forEach((g) => g.dispose());
  darkAlcoveParts.forEach((g) => g.dispose());
  goldParts.forEach((g) => g.dispose());
  emberParts.forEach((g) => g.dispose());
  foliageParts.forEach((g) => g.dispose());
  balusterTemplate.dispose();
  urnTemplate.dispose();

  // =========================================================================
  // 8. VOLUMETRIC GOLDEN-HOUR SUNBEAM GOD-RAY SHAFTS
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
    // Align beam slant parallel to the golden-hour key sunlight vector!
    beam.rotation.set(0.32, -0.62, -0.48);
    beam.renderOrder = 7;
    group.add(beam);
  }

  // =========================================================================
  // 9. RIPPLING HERALDIC BANNERS ON WROUGHT-GOLD STANDARDS
  // =========================================================================
  const allyBannerAnim = createBannerMaterial(materials.bannerAlly);
  const enemyBannerAnim = createBannerMaterial(materials.bannerEnemy);

  const bannerGeo = new THREE.PlaneGeometry(1.48, 4.4, 4, 14);
  const bannerSpecs: { x: number; y: number; z: number; ry: number; team: 'ally' | 'enemy' }[] = [
    { x: -5.2, y: 7.4, z: 18.2, ry: Math.PI, team: 'ally' },
    { x: 5.2, y: 7.4, z: 18.2, ry: Math.PI, team: 'ally' },
    { x: -14.1, y: 6.4, z: 5.6, ry: Math.PI * 0.5, team: 'ally' },
    { x: 14.1, y: 6.4, z: 5.6, ry: -Math.PI * 0.5, team: 'ally' },
    { x: -5.2, y: 7.4, z: -18.2, ry: 0, team: 'enemy' },
    { x: 5.2, y: 7.4, z: -18.2, ry: 0, team: 'enemy' },
    { x: -14.1, y: 6.4, z: -5.6, ry: Math.PI * 0.5, team: 'enemy' },
    { x: 14.1, y: 6.4, z: -5.6, ry: -Math.PI * 0.5, team: 'enemy' },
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
  // 10. BVH ACCELERATED COLLISION MESH (Invisible, Zero Draw Calls!)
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
    allyBannerAnim.uniforms.uTime.value = timeSec;
    enemyBannerAnim.uniforms.uTime.value = timeSec;
    windFoliage.uniforms.uTime.value = timeSec;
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
