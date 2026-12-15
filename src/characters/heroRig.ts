import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import * as SkeletonUtils from 'three/examples/jsm/utils/SkeletonUtils.js';
import { PBRMaterialPack } from '../materials/pbrForge';
import { HeroId, TeamId } from '../types/game';
import { createLoftedMesh, createPauldronShell } from './sculptGeometry';

/**
 * Shared 27-Bone Anatomical Humanoid + Cloth Skeleton Index Map
 * Convention: Metres, +Y up, +Z forward, +X = Character Left, -X = Character Right.
 */
export const BONE = {
  ROOT: 0,
  PELVIS: 1,
  SPINE_1: 2,
  SPINE_2: 3,
  SPINE_3: 4,
  NECK: 5,
  HEAD: 6,
  CLAVICLE_L: 7,
  UPPERARM_L: 8,
  LOWERARM_L: 9,
  HAND_L: 10,
  CLAVICLE_R: 11,
  UPPERARM_R: 12,
  LOWERARM_R: 13,
  HAND_R: 14,
  CAPE_1: 15,
  CAPE_2: 16,
  CAPE_3: 17,
  CAPE_4: 18,
  THIGH_L: 19,
  CALF_L: 20,
  FOOT_L: 21,
  TOE_L: 22,
  THIGH_R: 23,
  CALF_R: 24,
  FOOT_R: 25,
  TOE_R: 26,
} as const;

const BONE_NAMES: string[] = [
  'root',
  'pelvis',
  'spine_01',
  'spine_02',
  'spine_03',
  'neck_01',
  'head',
  'clavicle_l',
  'upperarm_l',
  'lowerarm_l',
  'hand_l',
  'clavicle_r',
  'upperarm_r',
  'lowerarm_r',
  'hand_r',
  'cape_01',
  'cape_02',
  'cape_03',
  'cape_04',
  'thigh_l',
  'calf_l',
  'foot_l',
  'toe_l',
  'thigh_r',
  'calf_r',
  'foot_r',
  'toe_r',
];

export interface HeroVisualRig {
  rootGroup: THREE.Group;
  skeleton: THREE.Skeleton;
  bones: THREE.Bone[];
  restPositions: THREE.Vector3[];
  /** Optional 4-bone articulated sculpted cape skeleton synced to BONE.CAPE_1..4 by springPhysics */
  capeMirrorBones?: THREE.Bone[];
  hipHeight: number;
  upperLegLen: number;
  lowerLegLen: number;
  handRAttach: THREE.Object3D;
  handLAttach: THREE.Object3D;
  weaponMeshGroup: THREE.Group;
  offhandMeshGroup?: THREE.Group;
  weaponGripPoint: THREE.Object3D;
  weaponTipPoint: THREE.Object3D;
  castOriginPoint: THREE.Object3D;
  ambientAccents: {
    floatingCrystalL?: THREE.Object3D;
    floatingCrystalR?: THREE.Object3D;
    backHalo?: THREE.Object3D;
    castSigil?: THREE.Object3D;
    shieldGlow?: THREE.Object3D;
    wingL?: THREE.Object3D;
    wingR?: THREE.Object3D;
  };
  updateAccents: (
    timeSec: number,
    isCasting: boolean,
    shieldActive: boolean,
    physicsSway?: { pitch: number; roll: number; bounce: number }
  ) => void;
}

interface ModelCache {
  heroTemplar: THREE.Group;
  heroAetherweaver: THREE.Group;
  weaponDawnbreaker: THREE.Group;
  weaponAegisShield: THREE.Group;
  gearTemplarCape: THREE.Group;
  gearTemplarWingL: THREE.Group;
  gearTemplarWingR: THREE.Group;
  weaponAstralStaff: THREE.Group;
  gearAetherHalo: THREE.Group;
  gearAetherCrystal: THREE.Group;
}

let cachedModels: ModelCache | null = null;

function prepareLoadedModel(
  root: THREE.Group,
  maxAnisotropy: number,
  emissiveBoost = 1.85,
  castShadow = true
): THREE.Group {
  root.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      mesh.castShadow = castShadow;
      mesh.receiveShadow = true;
      if ((mesh as THREE.SkinnedMesh).isSkinnedMesh) {
        mesh.frustumCulled = false;
      }
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        if (m && (m as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
          const sm = m as THREE.MeshStandardMaterial;
          sm.envMapIntensity = 1.32;
          if (sm.map) sm.map.anisotropy = maxAnisotropy;
          if (sm.normalMap) {
            sm.normalMap.anisotropy = maxAnisotropy;
            sm.normalScale.set(1.2, 1.2);
          }
          if (sm.roughnessMap) sm.roughnessMap.anisotropy = maxAnisotropy;
          if (sm.emissiveMap) {
            sm.emissive = new THREE.Color(0xffffff);
            sm.emissiveIntensity = emissiveBoost;
          }
          sm.needsUpdate = true;
        }
      }
    }
  });
  return root;
}

/**
 * Asynchronously preloads all 10 sculpted full-PBR binary glTF 2.0 (.glb) Hero & Weapon assets
 * once at boot so hero instances spawn instantaneously with shared geometry & textures!
 */
export async function preloadHeroModels(renderer: THREE.WebGLRenderer): Promise<void> {
  if (cachedModels) return;
  const maxAnisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const loader = new GLTFLoader();

  const loadOne = (file: string, emissiveBoost = 1.9, castShadow = true): Promise<THREE.Group> =>
    new Promise((resolve, reject) => {
      loader.load(
        `./models/${file}`,
        (gltf) => resolve(prepareLoadedModel(gltf.scene, maxAnisotropy, emissiveBoost, castShadow)),
        undefined,
        (err) => reject(new Error(`Failed to load ./models/${file}: ${String(err)}`))
      );
    });

  const [
    heroTemplar,
    heroAetherweaver,
    weaponDawnbreaker,
    weaponAegisShield,
    gearTemplarCape,
    gearTemplarWingL,
    gearTemplarWingR,
    weaponAstralStaff,
    gearAetherHalo,
    gearAetherCrystal,
  ] = await Promise.all([
    loadOne('hero_templar.glb', 1.75, true),
    loadOne('hero_aetherweaver.glb', 1.75, true),
    loadOne('weapon_dawnbreaker.glb', 2.05, true),
    loadOne('weapon_aegis_shield.glb', 1.75, false),
    loadOne('gear_templar_cape.glb', 1.0, true),
    loadOne('gear_templar_wing_l.glb', 1.5, false),
    loadOne('gear_templar_wing_r.glb', 1.5, false),
    loadOne('weapon_astral_staff.glb', 1.35, true),
    loadOne('gear_aether_halo.glb', 1.55, false),
    loadOne('gear_aether_crystal.glb', 1.15, false),
  ]);

  cachedModels = {
    heroTemplar,
    heroAetherweaver,
    weaponDawnbreaker,
    weaponAegisShield,
    gearTemplarCape,
    gearTemplarWingL,
    gearTemplarWingR,
    weaponAstralStaff,
    gearAetherHalo,
    gearAetherCrystal,
  };
}

/** Applies Dominion Enemy crimson-obsidian armor & rune variant while preserving full hand-painted filigree! */
function applyEnemyDominionTint(root: THREE.Object3D): void {
  root.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      const src = mesh.material;
      if (src && !Array.isArray(src) && (src as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
        const cloned = (src as THREE.MeshStandardMaterial).clone();
        cloned.color = new THREE.Color(0xc87a84);
        if (cloned.emissiveMap) {
          cloned.emissive = new THREE.Color(0xff3d5e);
          cloned.emissiveIntensity = 2.0;
        }
        mesh.material = cloned;
      }
    }
  });
}

function extractOrderedBones(clonedRoot: THREE.Object3D): {
  bones: THREE.Bone[];
  skeleton: THREE.Skeleton;
} {
  let skinned: THREE.SkinnedMesh | null = null;
  clonedRoot.traverse((obj) => {
    if (!skinned && (obj as THREE.SkinnedMesh).isSkinnedMesh) {
      skinned = obj as THREE.SkinnedMesh;
    }
  });
  if (!skinned) {
    throw new Error('Loaded hero GLB does not contain a SkinnedMesh!');
  }
  const sm = skinned as THREE.SkinnedMesh;
  sm.frustumCulled = false;

  const byName = new Map<string, THREE.Bone>();
  for (const b of sm.skeleton.bones) {
    byName.set(b.name, b);
  }
  const ordered: THREE.Bone[] = BONE_NAMES.map((name) => {
    const found = byName.get(name);
    if (!found) {
      throw new Error(`Hero GLB missing expected bone "${name}"`);
    }
    return found;
  });

  return { bones: ordered, skeleton: sm.skeleton };
}

function cloneStaticProp(template: THREE.Group, isEnemy: boolean): THREE.Group {
  const copy = template.clone(true);
  if (isEnemy) {
    applyEnemyDominionTint(copy);
  }
  return copy;
}

/**
 * Builds Vaelor (Sunforged Templar) from our sculpted 27-bone rigged GLB +
 * Dawnbreaker Runeblade + Aegis Sun-Crest Shield + 4-Bone Articulated Tattered Crimson Cape + Feathered Pauldron Wings!
 */
function buildSunforgedTemplar(team: TeamId): HeroVisualRig {
  if (!cachedModels) {
    throw new Error('Call preloadHeroModels() before spawning heroes!');
  }
  const isEnemy = team === 'enemy';
  const rootGroup = new THREE.Group();
  rootGroup.name = `Hero_Templar_${team}`;

  const heroClone = SkeletonUtils.clone(cachedModels.heroTemplar) as THREE.Group;
  if (isEnemy) applyEnemyDominionTint(heroClone);
  rootGroup.add(heroClone);

  const { bones, skeleton } = extractOrderedBones(heroClone);
  const restPositions = bones.map((b) => b.position.clone());

  // Hand attachment sockets mounted directly inside the sculpted gauntlet palms
  const handRAttach = new THREE.Object3D();
  handRAttach.name = 'hand_r_attach';
  handRAttach.position.set(0.01, -0.05, 0.04);
  bones[BONE.HAND_R].add(handRAttach);

  const handLAttach = new THREE.Object3D();
  handLAttach.name = 'hand_l_attach';
  handLAttach.position.set(-0.01, -0.04, 0.04);
  bones[BONE.HAND_L].add(handLAttach);

  // 1. Sculpted Dawnbreaker Runeblade (grip at (0,0,0), blazing runes extending +Y!)
  const swordGroup = new THREE.Group();
  swordGroup.name = 'DawnbreakerRuneblade';
  const swordMesh = cloneStaticProp(cachedModels.weaponDawnbreaker, isEnemy);
  swordGroup.add(swordMesh);
  // Natural heroic combat grip: blade angled forward & slightly outward to the right
  swordGroup.rotation.set(Math.PI * 0.36, 0.14, 0.14);

  const weaponGripPoint = new THREE.Object3D();
  weaponGripPoint.position.set(0, 0.08, 0);
  swordGroup.add(weaponGripPoint);

  const weaponTipPoint = new THREE.Object3D();
  weaponTipPoint.position.set(0, 1.28, 0);
  swordGroup.add(weaponTipPoint);
  handRAttach.add(swordGroup);

  // 2. Sculpted Curved Aegis Sun-Crest Tower Shield on left forearm (radiant sunburst facing OUTWARD-FORWARD!)
  const shieldGroup = new THREE.Group();
  shieldGroup.name = 'AegisSunShield';
  const shieldMesh = cloneStaticProp(cachedModels.weaponAegisShield, isEnemy);
  shieldMesh.scale.setScalar(0.94);
  shieldGroup.add(shieldMesh);
  // +Z on shieldMesh is the sculpted golden sunburst front; orient it facing +X/+Z outward from left forearm!
  shieldGroup.position.set(0.09, 0.06, 0.07);
  shieldGroup.rotation.set(-0.06, 0.42, 0.12);
  handLAttach.add(shieldGroup);

  // 3. Sculpted 4-Bone Articulated Tattered Crimson Damask Cape!
  const capeClone = SkeletonUtils.clone(cachedModels.gearTemplarCape) as THREE.Group;
  if (isEnemy) {
    capeClone.traverse((o) => {
      if ((o as THREE.Mesh).isMesh) {
        const m = (o as THREE.Mesh).material as THREE.MeshStandardMaterial;
        if (m && m.isMeshStandardMaterial) {
          const mc = m.clone();
          mc.color = new THREE.Color(0x4a1926);
          (o as THREE.Mesh).material = mc;
        }
      }
    });
  }
  capeClone.position.set(0, 0.12, -0.175);
  bones[BONE.SPINE_3].add(capeClone);

  const capeMirrorBones: THREE.Bone[] = [];
  capeClone.traverse((obj) => {
    if ((obj as THREE.SkinnedMesh).isSkinnedMesh) {
      const csm = obj as THREE.SkinnedMesh;
      csm.frustumCulled = false;
      const byN = new Map<string, THREE.Bone>();
      csm.skeleton.bones.forEach((b) => byN.set(b.name, b));
      for (const n of ['cape_01', 'cape_02', 'cape_03', 'cape_04']) {
        const b = byN.get(n);
        if (b) capeMirrorBones.push(b);
      }
    }
  });

  // 4. Sculpted Feathered Golden Angel-Wing Pauldron Crests (sweeping majestically upward & back!)
  const wingL = cloneStaticProp(cachedModels.gearTemplarWingR, isEnemy);
  wingL.position.set(0.08, 0.08, -0.04);
  wingL.rotation.set(0.08, -0.28, -0.06);
  bones[BONE.UPPERARM_L].add(wingL);

  const wingR = cloneStaticProp(cachedModels.gearTemplarWingL, isEnemy);
  wingR.position.set(-0.08, 0.08, -0.04);
  wingR.rotation.set(0.08, 0.28, 0.06);
  bones[BONE.UPPERARM_R].add(wingR);

  const castOriginPoint = new THREE.Object3D();
  castOriginPoint.position.set(0, 0.05, 0.56);
  bones[BONE.SPINE_3].add(castOriginPoint);

  return {
    rootGroup,
    skeleton,
    bones,
    restPositions,
    capeMirrorBones,
    hipHeight: bones[BONE.PELVIS].position.y,
    upperLegLen: Math.abs(bones[BONE.CALF_L].position.y),
    lowerLegLen: Math.abs(bones[BONE.FOOT_L].position.y),
    handRAttach,
    handLAttach,
    weaponMeshGroup: swordGroup,
    offhandMeshGroup: shieldGroup,
    weaponGripPoint,
    weaponTipPoint,
    castOriginPoint,
    ambientAccents: {
      wingL,
      wingR,
    },
    updateAccents: (timeSec, _isCasting, shieldActive, physicsSway) => {
      const swayP = physicsSway?.pitch ?? 0;
      const swayR = physicsSway?.roll ?? 0;
      const swayB = physicsSway?.bounce ?? 0;
      const breathe = Math.sin(timeSec * 2.2) * 0.025;
      wingL.rotation.x = 0.08 + swayP * 0.32;
      wingL.rotation.z = -0.06 + breathe - swayB * 0.45 + swayR * 0.25;
      wingR.rotation.x = 0.08 + swayP * 0.32;
      wingR.rotation.z = 0.06 - breathe + swayB * 0.45 + swayR * 0.25;
      shieldGroup.scale.setScalar(shieldActive ? 1.05 : 0.96);
    },
  };
}

/**
 * Builds Lyra (Sovereign Aetherweaver) from our sculpted 27-bone rigged GLB +
 * Open-Cradle Astral Spire Staff + Wrought-Gold Astrolabe Back-Halo + Twin Hovering Shoulder Crystals!
 */
function buildAetherweaver(team: TeamId): HeroVisualRig {
  if (!cachedModels) {
    throw new Error('Call preloadHeroModels() before spawning heroes!');
  }
  const isEnemy = team === 'enemy';
  const rootGroup = new THREE.Group();
  rootGroup.name = `Hero_Aetherweaver_${team}`;

  const heroClone = SkeletonUtils.clone(cachedModels.heroAetherweaver) as THREE.Group;
  if (isEnemy) applyEnemyDominionTint(heroClone);
  rootGroup.add(heroClone);

  const { bones, skeleton } = extractOrderedBones(heroClone);
  const restPositions = bones.map((b) => b.position.clone());

  const handRAttach = new THREE.Object3D();
  handRAttach.name = 'hand_r_attach';
  handRAttach.position.set(0.0, -0.04, 0.03);
  bones[BONE.HAND_R].add(handRAttach);

  const handLAttach = new THREE.Object3D();
  handLAttach.name = 'hand_l_attach';
  handLAttach.position.set(0.0, -0.04, 0.04);
  bones[BONE.HAND_L].add(handLAttach);

  // 1. Sculpted Astral Spire Staff with Open Wrought-Gold Cradle & Radiant Crystal Core!
  const staffGroup = new THREE.Group();
  staffGroup.name = 'AstralSpireStaff';
  const staffMesh = cloneStaticProp(cachedModels.weaponAstralStaff, isEnemy);
  staffGroup.add(staffMesh);
  staffGroup.rotation.set(0.24, 0.10, 0.16);

  const weaponGripPoint = new THREE.Object3D();
  weaponGripPoint.position.set(0, 0.12, 0);
  staffGroup.add(weaponGripPoint);

  const weaponTipPoint = new THREE.Object3D();
  weaponTipPoint.position.set(0, 1.08, 0);
  staffGroup.add(weaponTipPoint);
  handRAttach.add(staffGroup);

  // 2. Levitating Wrought-Gold Astrolabe Crescent Back-Halo!
  const backHalo = cloneStaticProp(cachedModels.gearAetherHalo, isEnemy);
  backHalo.position.set(0, 0.24, -0.24);
  bones[BONE.SPINE_3].add(backHalo);

  // 3. Twin Levitating Faceted Arcane Shoulder Crystals (hovering above pauldrons, angled crisply!)
  const floatingCrystalL = cloneStaticProp(cachedModels.gearAetherCrystal, isEnemy);
  floatingCrystalL.position.set(0.21, 0.21, 0.01);
  floatingCrystalL.scale.setScalar(0.86);
  bones[BONE.CLAVICLE_L].add(floatingCrystalL);

  const floatingCrystalR = cloneStaticProp(cachedModels.gearAetherCrystal, isEnemy);
  floatingCrystalR.position.set(-0.21, 0.21, 0.01);
  floatingCrystalR.scale.setScalar(0.86);
  bones[BONE.CLAVICLE_R].add(floatingCrystalR);

  // 4. Left-Palm Luminous Arcane Cast Sigil Ring (blooms softly while weaving spells!)
  const sigilMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(isEnemy ? 0xf43f5e : 0x38bdf8).multiplyScalar(1.8),
    transparent: true,
    opacity: 0.62,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const castSigil = new THREE.Mesh(new THREE.RingGeometry(0.07, 0.098, 24), sigilMat);
  castSigil.position.set(0, -0.02, 0.10);
  handLAttach.add(castSigil);

  const castOriginPoint = new THREE.Object3D();
  castOriginPoint.position.set(0, 0.08, 0.56);
  bones[BONE.SPINE_3].add(castOriginPoint);

  return {
    rootGroup,
    skeleton,
    bones,
    restPositions,
    hipHeight: bones[BONE.PELVIS].position.y,
    upperLegLen: Math.abs(bones[BONE.CALF_L].position.y),
    lowerLegLen: Math.abs(bones[BONE.FOOT_L].position.y),
    handRAttach,
    handLAttach,
    weaponMeshGroup: staffGroup,
    weaponGripPoint,
    weaponTipPoint,
    castOriginPoint,
    ambientAccents: {
      floatingCrystalL,
      floatingCrystalR,
      backHalo,
      castSigil,
    },
    updateAccents: (timeSec, isCasting, _shieldActive, physicsSway) => {
      const swayP = physicsSway?.pitch ?? 0;
      const swayR = physicsSway?.roll ?? 0;
      const swayB = physicsSway?.bounce ?? 0;
      const swayMult = isCasting ? 2.4 : 1.0;
      const castFlare = isCasting ? 0.055 : 0;

      // Physics-lagged hovering orbital inertia (trails smoothly behind sprints, turns & Phase Blink!)
      floatingCrystalL.rotation.y = 0.32 + Math.sin(timeSec * 1.45 * swayMult) * 0.36 - swayR * 0.55;
      floatingCrystalL.rotation.x = swayP * 0.42;
      floatingCrystalL.rotation.z = -0.10 + swayR * 0.35;
      floatingCrystalL.position.set(
        0.21 + castFlare + swayR * 0.045,
        0.21 + Math.sin(timeSec * 3.1) * 0.024 - swayB * 0.065,
        0.01 - swayP * 0.085
      );

      floatingCrystalR.rotation.y = -0.32 - Math.sin(timeSec * 1.45 * swayMult) * 0.36 - swayR * 0.55;
      floatingCrystalR.rotation.x = swayP * 0.42;
      floatingCrystalR.rotation.z = 0.10 + swayR * 0.35;
      floatingCrystalR.position.set(
        -0.21 - castFlare + swayR * 0.045,
        0.21 + Math.cos(timeSec * 3.1) * 0.024 - swayB * 0.065,
        0.01 - swayP * 0.085
      );

      backHalo.rotation.x = swayP * 0.32;
      backHalo.rotation.z = Math.sin(timeSec * 1.05) * 0.14 - swayR * 0.38;
      backHalo.position.set(
        swayR * 0.04,
        0.24 + Math.sin(timeSec * 2.1) * 0.022 - swayB * 0.05,
        -0.24 - swayP * 0.075
      );

      const s = isCasting ? 1.42 + Math.sin(timeSec * 18) * 0.2 : 0.72 + Math.sin(timeSec * 3.4) * 0.08;
      castSigil.scale.setScalar(s);
      castSigil.rotation.z = timeSec * (isCasting ? 6.0 : 1.2);
    },
  };
}

export function createHeroVisualRig(
  heroId: HeroId,
  team: TeamId,
  _materials: PBRMaterialPack
): HeroVisualRig {
  if (heroId === 'templar') {
    return buildSunforgedTemplar(team);
  }
  return buildAetherweaver(team);
}

function mergeSimpleParts(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const norm = parts.map((raw) => {
    const g = raw.index ? raw.toNonIndexed() : raw.clone();
    if (!g.attributes.normal) g.computeVertexNormals();
    if (!g.attributes.uv) {
      g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(g.attributes.position.count * 2), 2));
    }
    if (!g.attributes.uv2) g.setAttribute('uv2', g.attributes.uv.clone());
    for (const k of Object.keys(g.attributes)) {
      if (k !== 'position' && k !== 'normal' && k !== 'uv' && k !== 'uv2') g.deleteAttribute(k);
    }
    return g;
  });
  const merged = mergeGeometries(norm, false);
  norm.forEach((g) => g.dispose());
  parts.forEach((p) => p.dispose());
  return merged;
}

/**
 * Builds an armored carved-oak & iron medieval Training Dummy for Sandbox DPS & VFX testing.
 */
export function createTrainingDummyMesh(materials: PBRMaterialPack): {
  root: THREE.Group;
  wobblePivot: THREE.Group;
} {
  const root = new THREE.Group();
  root.name = 'TrainingDummy';

  const baseGeo = new THREE.CylinderGeometry(0.42, 0.52, 0.16, 8);
  baseGeo.translate(0, 0.08, 0);
  const baseMesh = new THREE.Mesh(mergeSimpleParts([baseGeo]), materials.citadelSandstone);
  baseMesh.castShadow = true;
  baseMesh.receiveShadow = true;
  root.add(baseMesh);

  const wobblePivot = new THREE.Group();
  wobblePivot.position.set(0, 0.16, 0);
  root.add(wobblePivot);

  const woodParts: THREE.BufferGeometry[] = [];
  const goldParts: THREE.BufferGeometry[] = [];

  const post = new THREE.CylinderGeometry(0.085, 0.10, 1.38, 10);
  post.translate(0, 0.69, 0);
  woodParts.push(post);

  const torso = createLoftedMesh(
    [
      { y: 0.72, rx: 0.17, rz: 0.14 },
      { y: 1.08, rx: 0.25, rz: 0.19, crestFront: 0.03 },
      { y: 1.34, rx: 0.22, rz: 0.16 },
    ],
    14
  );
  woodParts.push(torso);

  const crossArm = new THREE.CylinderGeometry(0.055, 0.055, 1.15, 8);
  crossArm.rotateZ(Math.PI * 0.5);
  crossArm.translate(0, 1.18, 0);
  woodParts.push(crossArm);

  const dummyHelm = createLoftedMesh(
    [
      { y: 1.38, rx: 0.11, rz: 0.115 },
      { y: 1.56, rx: 0.125, rz: 0.13 },
      { y: 1.68, rx: 0.075, rz: 0.085 },
    ],
    12
  );
  goldParts.push(dummyHelm);

  for (const side of [-1, 1]) {
    const sh = createPauldronShell({
      radiusX: 0.15,
      radiusY: 0.14,
      radiusZ: 0.15,
      thickness: 0.022,
      arcU: Math.PI * 0.75,
      arcV: Math.PI * 0.8,
    });
    sh.rotateZ(side * -0.3);
    sh.translate(side * 0.34, 1.22, 0);
    goldParts.push(sh);
  }

  const woodMesh = new THREE.Mesh(mergeSimpleParts(woodParts), materials.dummyWoodIron);
  woodMesh.castShadow = true;
  woodMesh.receiveShadow = true;

  const metalMesh = new THREE.Mesh(mergeSimpleParts(goldParts), materials.citadelGoldTrim);
  metalMesh.castShadow = true;
  metalMesh.receiveShadow = true;

  const bullseyeMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(0x67e8f9),
    emissive: new THREE.Color(0x38bdf8),
    emissiveIntensity: 2.5,
    roughness: 0.2,
    metalness: 0.1,
  });
  const bullseye = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.018, 8, 20), bullseyeMat);
  bullseye.position.set(0, 1.08, 0.22);

  wobblePivot.add(woodMesh, metalMesh, bullseye);
  return { root, wobblePivot };
}
