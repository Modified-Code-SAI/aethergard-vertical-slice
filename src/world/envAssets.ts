import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

export interface SculptedKitAsset {
  geometry: THREE.BufferGeometry;
  material: THREE.MeshStandardMaterial;
}

export interface EnvironmentModelPack {
  gothicArch: SculptedKitAsset;
  brazierPillar: SculptedKitAsset;
  balustrade: SculptedKitAsset;
  cathedralSpire: SculptedKitAsset;
  cypressUrn: SculptedKitAsset;
  ivyDrape: SculptedKitAsset;
  bannerAlly: SculptedKitAsset;
  bannerEnemy: SculptedKitAsset;
  wallSconce: SculptedKitAsset;
  guardianStatue: SculptedKitAsset;
  windUniforms: { uTime: { value: number } };
}

let cachedEnvModels: EnvironmentModelPack | null = null;

type WindPatchMode = 'none' | 'banner' | 'cypress' | 'ivy';

function patchInstancedWind(
  mat: THREE.MeshStandardMaterial,
  windUniforms: { uTime: { value: number } },
  mode: WindPatchMode
): void {
  if (mode === 'none') return;

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = windUniforms.uTime;
    shader.vertexShader = shader.vertexShader.replace(
      '#include <common>',
      `#include <common>
      uniform float uTime;`
    );

    if (mode === 'banner') {
      // Top hammered-gold spear crossbar sits around y >= -0.35 (rigid), cloth billows down to y ~ -3.9
      shader.vertexShader = shader.vertexShader.replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        float bPhase = 0.0;
        #ifdef USE_INSTANCING
          bPhase = instanceMatrix[3].x * 0.37 + instanceMatrix[3].z * 0.29;
        #endif
        float hang = clamp((-position.y - 0.35) / 3.55, 0.0, 1.0);
        float ripple = sin(uTime * 2.65 + position.y * 1.35 + position.x * 0.95 + bPhase) * 0.14 * hang * hang;
        float sway = cos(uTime * 1.55 + position.y * 0.55 + bPhase) * 0.065 * hang;
        transformed.z += ripple + sway;
        transformed.x += sway * 0.26;`
      );
    } else if (mode === 'cypress') {
      // Carved sandstone urn stays anchored (y <= 1.65), upper cypress crown sways gently in golden-hour breeze
      shader.vertexShader = shader.vertexShader.replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        float cPhase = 0.0;
        #ifdef USE_INSTANCING
          cPhase = instanceMatrix[3].x * 0.31 + instanceMatrix[3].z * 0.43;
        #endif
        float crown = clamp((position.y - 1.65) / 4.15, 0.0, 1.0);
        float gust = sin(uTime * 1.55 + position.y * 0.65 + cPhase);
        float flutter = cos(uTime * 3.1 + position.y * 1.8 + position.x * 1.5 + cPhase) * 0.014 * crown;
        float amp = crown * crown * 0.095;
        transformed.x += gust * amp + flutter;
        transformed.z += gust * amp * 0.65;`
      );
    } else if (mode === 'ivy') {
      // Top ivy crown stays anchored to Gothic cornice (y = 0), trailing vines sway delicately down to y = -3.2
      shader.vertexShader = shader.vertexShader.replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        float iPhase = 0.0;
        #ifdef USE_INSTANCING
          iPhase = instanceMatrix[3].x * 0.41 + instanceMatrix[3].z * 0.33;
        #endif
        float trail = clamp(-position.y / 3.2, 0.0, 1.0);
        float breeze = sin(uTime * 1.85 + position.x * 1.1 + position.y * 1.4 + iPhase);
        transformed.z += breeze * 0.055 * trail * trail;
        transformed.x += cos(uTime * 1.4 + iPhase) * 0.028 * trail;`
      );
    }
  };
  mat.customProgramCacheKey = () => `env_wind_${mode}_v1`;
}

function extractSculptedKit(
  scene: THREE.Group,
  maxAnisotropy: number,
  windUniforms: { uTime: { value: number } },
  opts: {
    normalScale?: number;
    envMapIntensity?: number;
    emissiveBoost?: number;
    doubleSided?: boolean;
    windMode?: WindPatchMode;
  }
): SculptedKitAsset {
  let foundMesh: THREE.Mesh | null = null;
  scene.traverse((obj) => {
    if (!foundMesh && (obj as THREE.Mesh).isMesh) {
      foundMesh = obj as THREE.Mesh;
    }
  });
  if (!foundMesh) {
    throw new Error('Sculpted environment GLB contained no mesh');
  }
  const mesh = foundMesh as THREE.Mesh;
  const geometry = mesh.geometry;
  if (!geometry.attributes.uv2 && geometry.attributes.uv) {
    geometry.setAttribute('uv2', geometry.attributes.uv.clone());
  }

  const rawMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
  const material = (rawMat as THREE.MeshStandardMaterial).clone();
  material.envMapIntensity = opts.envMapIntensity ?? 1.08;
  material.side = opts.doubleSided ? THREE.DoubleSide : THREE.FrontSide;
  if (material.map) {
    material.map.anisotropy = maxAnisotropy;
    material.map.colorSpace = THREE.SRGBColorSpace;
  }
  if (material.normalMap) {
    material.normalMap.anisotropy = maxAnisotropy;
    const ns = opts.normalScale ?? 1.25;
    material.normalScale.set(ns, ns);
  }
  if (material.roughnessMap) {
    material.roughnessMap.anisotropy = maxAnisotropy;
  }
  if (material.aoMap) {
    material.aoMap.anisotropy = maxAnisotropy;
    material.aoMapIntensity = 0.88;
  }
  if (material.emissiveMap) {
    material.emissive = new THREE.Color(0xffffff);
    material.emissiveIntensity = opts.emissiveBoost ?? 1.85;
  }
  patchInstancedWind(material, windUniforms, opts.windMode ?? 'none');
  material.needsUpdate = true;

  return { geometry, material };
}

/**
 * Asynchronously preloads all 10 sculpted full-PBR binary glTF 2.0 (.glb) Sunlit Citadel
 * environment kits in parallel once at boot for ultra-low-draw-call GPU InstancedMesh rendering.
 */
export async function preloadEnvironmentModels(
  renderer: THREE.WebGLRenderer
): Promise<EnvironmentModelPack> {
  if (cachedEnvModels) return cachedEnvModels;

  const maxAnisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const loader = new GLTFLoader();
  const windUniforms = { uTime: { value: 0 } };

  const loadKit = (
    file: string,
    opts: {
      normalScale?: number;
      envMapIntensity?: number;
      emissiveBoost?: number;
      doubleSided?: boolean;
      windMode?: WindPatchMode;
    } = {}
  ): Promise<SculptedKitAsset> =>
    new Promise((resolve, reject) => {
      loader.load(
        `./models/${file}`,
        (gltf) => resolve(extractSculptedKit(gltf.scene, maxAnisotropy, windUniforms, opts)),
        undefined,
        (err) => reject(new Error(`Failed to load ./models/${file}: ${String(err)}`))
      );
    });

  const [
    gothicArch,
    brazierPillar,
    balustrade,
    cathedralSpire,
    cypressUrn,
    ivyDrape,
    bannerAlly,
    bannerEnemy,
    wallSconce,
    guardianStatue,
  ] = await Promise.all([
    loadKit('env_gothic_arch.glb', { normalScale: 1.35, envMapIntensity: 0.96 }),
    loadKit('env_brazier_pillar.glb', { normalScale: 1.30, envMapIntensity: 1.15, emissiveBoost: 2.35 }),
    loadKit('env_balustrade.glb', { normalScale: 1.25, envMapIntensity: 0.96 }),
    loadKit('env_cathedral_spire.glb', { normalScale: 1.15, envMapIntensity: 0.92, emissiveBoost: 1.75 }),
    loadKit('env_cypress_urn.glb', { normalScale: 1.18, envMapIntensity: 0.88, windMode: 'cypress' }),
    loadKit('env_ivy_drape.glb', { normalScale: 1.12, envMapIntensity: 0.90, doubleSided: true, windMode: 'ivy' }),
    loadKit('env_banner_ally.glb', { normalScale: 1.22, envMapIntensity: 1.22, doubleSided: true, windMode: 'banner' }),
    loadKit('env_banner_enemy.glb', { normalScale: 1.22, envMapIntensity: 1.22, doubleSided: true, windMode: 'banner' }),
    loadKit('env_wall_sconce.glb', { normalScale: 1.20, envMapIntensity: 1.15, emissiveBoost: 2.65 }),
    loadKit('env_guardian_statue.glb', { normalScale: 1.32, envMapIntensity: 1.18 }),
  ]);

  cachedEnvModels = {
    gothicArch,
    brazierPillar,
    balustrade,
    cathedralSpire,
    cypressUrn,
    ivyDrape,
    bannerAlly,
    bannerEnemy,
    wallSconce,
    guardianStatue,
    windUniforms,
  };
  return cachedEnvModels;
}

/**
 * Packs a list of world transforms into a single GPU-instanced draw call (THREE.InstancedMesh).
 */
export function createSculptedInstances(
  asset: SculptedKitAsset,
  transforms: THREE.Matrix4[],
  name: string,
  opts: { castShadow?: boolean; receiveShadow?: boolean } = {}
): THREE.InstancedMesh {
  const inst = new THREE.InstancedMesh(asset.geometry, asset.material, transforms.length);
  inst.name = name;
  inst.castShadow = opts.castShadow ?? false;
  inst.receiveShadow = opts.receiveShadow ?? true;
  inst.frustumCulled = false;
  for (let i = 0; i < transforms.length; i++) {
    inst.setMatrixAt(i, transforms[i]);
  }
  inst.instanceMatrix.needsUpdate = true;
  return inst;
}
