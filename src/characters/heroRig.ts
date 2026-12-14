import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { PBRMaterialPack } from '../materials/pbrForge';
import { HeroId, TeamId } from '../types/game';
import {
  chainBlendY,
  createBeveledPlate,
  createDrapedClothSheet,
  createLoftedMesh,
  createPauldronShell,
  finalizeSkinnedMesh,
  rigidBone,
  skinGeometry,
  verticalBlendBones,
} from './sculptGeometry';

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

export interface HeroVisualRig {
  rootGroup: THREE.Group;
  skeleton: THREE.Skeleton;
  bones: THREE.Bone[];
  restPositions: THREE.Vector3[];
  hipHeight: number;
  upperLegLen: number;
  lowerLegLen: number;
  handRAttach: THREE.Object3D;
  handLAttach: THREE.Object3D;
  weaponGripPoint: THREE.Object3D;
  weaponTipPoint: THREE.Object3D;
  castOriginPoint: THREE.Object3D;
  /** Floating arcane objects animated subtly every frame (staff crystal, mage halo, mantle orbs) */
  ambientAccents: {
    floatingCrystal?: THREE.Object3D;
    orbitRingA?: THREE.Object3D;
    orbitRingB?: THREE.Object3D;
    backHalo?: THREE.Object3D;
    castSigil?: THREE.Object3D;
    shieldGlow?: THREE.Object3D;
  };
  updateAccents: (timeSec: number, isCasting: boolean, shieldActive: boolean) => void;
}

interface RigProportions {
  hipH: number;
  shoulderHalfW: number;
  hipHalfW: number;
  upperLeg: number;
  lowerLeg: number;
  upperArm: number;
  lowerArm: number;
  spine1: number;
  spine2: number;
  spine3: number;
  neck: number;
  head: number;
}

function buildSkeleton(p: RigProportions): {
  bones: THREE.Bone[];
  skeleton: THREE.Skeleton;
  restPositions: THREE.Vector3[];
  handRAttach: THREE.Object3D;
  handLAttach: THREE.Object3D;
} {
  const bones: THREE.Bone[] = [];
  const makeBone = (name: string, parentIdx: number | null, x: number, y: number, z: number) => {
    const b = new THREE.Bone();
    b.name = name;
    b.position.set(x, y, z);
    if (parentIdx !== null) {
      bones[parentIdx].add(b);
    }
    bones.push(b);
    return b;
  };

  makeBone('root', null, 0, 0, 0);
  makeBone('pelvis', BONE.ROOT, 0, p.hipH, 0);
  makeBone('spine_01', BONE.PELVIS, 0, p.spine1, 0);
  makeBone('spine_02', BONE.SPINE_1, 0, p.spine2, 0);
  makeBone('spine_03', BONE.SPINE_2, 0, p.spine3, 0);
  makeBone('neck_01', BONE.SPINE_3, 0, p.neck, 0.01);
  makeBone('head', BONE.NECK, 0, p.head, 0.01);

  // Left Arm (+X)
  makeBone('clavicle_l', BONE.SPINE_3, p.shoulderHalfW * 0.36, p.neck * 0.72, 0);
  makeBone('upperarm_l', BONE.CLAVICLE_L, p.shoulderHalfW * 0.64, -0.02, 0);
  makeBone('lowerarm_l', BONE.UPPERARM_L, 0, -p.upperArm, 0);
  const handL = makeBone('hand_l', BONE.LOWERARM_L, 0, -p.lowerArm, 0);

  // Right Arm (-X)
  makeBone('clavicle_r', BONE.SPINE_3, -p.shoulderHalfW * 0.36, p.neck * 0.72, 0);
  makeBone('upperarm_r', BONE.CLAVICLE_R, -p.shoulderHalfW * 0.64, -0.02, 0);
  makeBone('lowerarm_r', BONE.UPPERARM_R, 0, -p.upperArm, 0);
  const handR = makeBone('hand_r', BONE.LOWERARM_R, 0, -p.lowerArm, 0);

  // Cape / Split Robe Secondary Physics Chain (attached at upper back)
  makeBone('cape_01', BONE.SPINE_3, 0, p.neck * 0.6, -0.16);
  makeBone('cape_02', BONE.CAPE_1, 0, -0.32, -0.05);
  makeBone('cape_03', BONE.CAPE_2, 0, -0.34, -0.04);
  makeBone('cape_04', BONE.CAPE_3, 0, -0.32, -0.03);

  // Left Leg (+X)
  makeBone('thigh_l', BONE.PELVIS, p.hipHalfW, -0.04, 0);
  makeBone('calf_l', BONE.THIGH_L, 0, -p.upperLeg, 0);
  makeBone('foot_l', BONE.CALF_L, 0, -p.lowerLeg, 0);
  makeBone('toe_l', BONE.FOOT_L, 0, -0.065, 0.13);

  // Right Leg (-X)
  makeBone('thigh_r', BONE.PELVIS, -p.hipHalfW, -0.04, 0);
  makeBone('calf_r', BONE.THIGH_R, 0, -p.upperLeg, 0);
  makeBone('foot_r', BONE.CALF_R, 0, -p.lowerLeg, 0);
  makeBone('toe_r', BONE.FOOT_R, 0, -0.065, 0.13);

  // Compute bind-pose world matrices cleanly before binding SkinnedMeshes
  bones[BONE.ROOT].updateMatrixWorld(true);
  const skeleton = new THREE.Skeleton(bones);
  const restPositions = bones.map((b) => b.position.clone());

  const handRAttach = new THREE.Object3D();
  handRAttach.name = 'hand_r_attach';
  handRAttach.position.set(0, -0.08, 0.04);
  handR.add(handRAttach);

  const handLAttach = new THREE.Object3D();
  handLAttach.name = 'hand_l_attach';
  handLAttach.position.set(0, -0.08, 0.04);
  handL.add(handLAttach);

  return { bones, skeleton, restPositions, handRAttach, handLAttach };
}

function getWorldY(bones: THREE.Bone[], idx: number): number {
  const v = new THREE.Vector3();
  bones[idx].getWorldPosition(v);
  return v.y;
}

function getWorldPos(bones: THREE.Bone[], idx: number): THREE.Vector3 {
  const v = new THREE.Vector3();
  bones[idx].getWorldPosition(v);
  return v;
}

function mergeSimpleWeaponParts(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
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
 * ============================================================================
 * HERO 1: VAELOR, SUNFORGED TEMPLAR (Heavy High-Fantasy Vanguard / Paladin)
 * Sculpted V-taper ivory-gold runeplate, massive arched sunburst cathedral pauldrons,
 * winged sun-visor greathelm, flowing spring crimson cape, Dawnbreaker Runeblade & Aegis Buckler!
 * ============================================================================
 */
function buildSunforgedTemplar(team: TeamId, materials: PBRMaterialPack): HeroVisualRig {
  const props: RigProportions = {
    hipH: 1.0,
    shoulderHalfW: 0.275,
    hipHalfW: 0.125,
    upperLeg: 0.45,
    lowerLeg: 0.45,
    upperArm: 0.31,
    lowerArm: 0.28,
    spine1: 0.14,
    spine2: 0.18,
    spine3: 0.19,
    neck: 0.15,
    head: 0.13,
  };

  const { bones, skeleton, restPositions, handRAttach, handLAttach } = buildSkeleton(props);
  const rootGroup = new THREE.Group();
  rootGroup.name = `Hero_Templar_${team}`;
  rootGroup.add(bones[BONE.ROOT]);

  const plateMat = team === 'enemy' ? materials.templarPlateEnemy : materials.templarPlateAlly;
  const steelMat = materials.templarSteelLeather;
  const capeMat = team === 'enemy' ? materials.templarCapeEnemy : materials.templarCapeAlly;
  const glowMat = team === 'enemy' ? materials.templarEmissiveEnemy : materials.templarEmissiveAlly;
  const goldMat = materials.citadelGoldTrim;

  const plateParts: THREE.BufferGeometry[] = [];
  const steelParts: THREE.BufferGeometry[] = [];
  const goldParts: THREE.BufferGeometry[] = [];
  const capeParts: THREE.BufferGeometry[] = [];
  const glowParts: THREE.BufferGeometry[] = [];

  const yPelvis = getWorldY(bones, BONE.PELVIS);
  const yS1 = getWorldY(bones, BONE.SPINE_1);
  const yS2 = getWorldY(bones, BONE.SPINE_2);
  const yS3 = getWorldY(bones, BONE.SPINE_3);
  const yNeck = getWorldY(bones, BONE.NECK);
  const yHead = getWorldY(bones, BONE.HEAD);

  const spineBlend = chainBlendY([
    { bone: BONE.PELVIS, y: yPelvis - 0.08 },
    { bone: BONE.SPINE_1, y: yS1 },
    { bone: BONE.SPINE_2, y: yS2 },
    { bone: BONE.SPINE_3, y: yS3 + 0.12 },
  ]);

  // 1. HEROIC SCULPTED CUIRASS & V-TAPER TORSO (Front pectoral ridge + dramatic back spine crest!)
  const cuirass = createLoftedMesh(
    [
      { y: yPelvis - 0.12, rx: 0.175, rz: 0.145, crestFront: 0.02, crestBack: 0.015 },
      { y: yPelvis + 0.02, rx: 0.19, rz: 0.155, crestFront: 0.025, crestBack: 0.02 },
      { y: yS1 + 0.06, rx: 0.175, rz: 0.15, crestFront: 0.03, crestBack: 0.02 },
      { y: yS2 + 0.02, rx: 0.245, rz: 0.19, crestFront: 0.055, crestBack: 0.035 },
      { y: yS3 + 0.02, rx: 0.285, rz: 0.20, crestFront: 0.065, crestBack: 0.045 },
      { y: yS3 + 0.13, rx: 0.23, rz: 0.165, crestFront: 0.03, crestBack: 0.03 },
      { y: yNeck + 0.02, rx: 0.115, rz: 0.11 },
    ],
    18
  );
  plateParts.push(skinGeometry(cuirass, spineBlend));

  // Heavy Gilded Gorget Collar & Back Cathedral Spine Crest (Heroic OTS back view!)
  const gorget = createLoftedMesh(
    [
      { y: yS3 + 0.10, rx: 0.205, rz: 0.165 },
      { y: yNeck + 0.04, rx: 0.145, rz: 0.135, crestFront: 0.025, crestBack: 0.03 },
      { y: yNeck + 0.09, rx: 0.128, rz: 0.125 },
    ],
    16
  );
  goldParts.push(skinGeometry(gorget, rigidBone(BONE.SPINE_3)));

  // Raised golden spine fin + glowing chest sun-core & back reliquary core
  const backCrest = createBeveledPlate(
    [
      [-0.06, 0],
      [0.06, 0],
      [0.095, 0.22],
      [0.0, 0.34],
      [-0.095, 0.22],
    ],
    0.05,
    0.014,
    0.014
  );
  backCrest.translate(0, yS2 - 0.02, -0.21);
  goldParts.push(skinGeometry(backCrest, rigidBone(BONE.SPINE_3)));

  const chestSunCore = new THREE.OctahedronGeometry(0.068, 1);
  chestSunCore.scale(1.05, 1.25, 0.55);
  chestSunCore.translate(0, yS3 - 0.01, 0.235);
  glowParts.push(skinGeometry(chestSunCore, rigidBone(BONE.SPINE_3)));

  const backSunCore = new THREE.OctahedronGeometry(0.052, 1);
  backSunCore.scale(0.95, 1.35, 0.5);
  backSunCore.translate(0, yS3 - 0.02, -0.24);
  glowParts.push(skinGeometry(backSunCore, rigidBone(BONE.SPINE_3)));

  // Massive Gilded Champion Belt & Front/Back Armored Tabard Loinplates
  const belt = createLoftedMesh(
    [
      { y: yPelvis + 0.01, rx: 0.215, rz: 0.175 },
      { y: yPelvis + 0.085, rx: 0.22, rz: 0.18, crestFront: 0.035 },
      { y: yPelvis + 0.135, rx: 0.205, rz: 0.17 },
    ],
    16
  );
  goldParts.push(skinGeometry(belt, rigidBone(BONE.PELVIS)));

  const beltBuckle = createBeveledPlate(
    [
      [-0.075, -0.06],
      [0.075, -0.06],
      [0.095, 0.02],
      [0.0, 0.09],
      [-0.095, 0.02],
    ],
    0.04,
    0.012,
    0.012
  );
  beltBuckle.translate(0, yPelvis + 0.07, 0.195);
  goldParts.push(skinGeometry(beltBuckle, rigidBone(BONE.PELVIS)));

  // Hanging Front & Hip Armored Fauld Tassets
  for (const side of [-1, 1]) {
    const hipTasset = createBeveledPlate(
      [
        [-0.08, 0],
        [0.08, 0],
        [0.105, -0.28],
        [0.0, -0.34],
        [-0.105, -0.28],
      ],
      0.032,
      0.012,
      0.012
    );
    hipTasset.rotateY(side * Math.PI * 0.5);
    hipTasset.rotateZ(side * 0.14);
    hipTasset.translate(side * 0.22, yPelvis + 0.03, 0.0);
    plateParts.push(skinGeometry(hipTasset, rigidBone(BONE.PELVIS)));
  }

  // Front Royal Cloth Tabard
  const frontTabard = createDrapedClothSheet({
    topWidth: 0.22,
    bottomWidth: 0.28,
    length: 0.56,
    topY: yPelvis + 0.04,
    topZ: 0.175,
    curveBack: -0.04,
    pleatAmp: 0.012,
    pleatCount: 2,
    segsX: 6,
    segsY: 8,
  });
  capeParts.push(skinGeometry(frontTabard, rigidBone(BONE.PELVIS)));

  // 2. WINGED SUN-VISOR GREATHELM
  const helmDome = createLoftedMesh(
    [
      { y: yHead - 0.09, rx: 0.105, rz: 0.115, crestFront: 0.035 },
      { y: yHead - 0.02, rx: 0.118, rz: 0.132, crestFront: 0.048 },
      { y: yHead + 0.06, rx: 0.122, rz: 0.138, crestFront: 0.042 },
      { y: yHead + 0.14, rx: 0.108, rz: 0.122, crestFront: 0.02 },
      { y: yHead + 0.20, rx: 0.055, rz: 0.075 },
    ],
    16
  );
  plateParts.push(skinGeometry(helmDome, rigidBone(BONE.HEAD)));

  // Helm Crown Fin Crest + Sweeping Golden Temple Wings (Heroic Silhouette!)
  const helmFin = createBeveledPlate(
    [
      [-0.018, 0],
      [0.018, 0],
      [0.016, 0.14],
      [0.0, 0.18],
      [-0.016, 0.14],
    ],
    0.22,
    0.008,
    0.008
  );
  helmFin.translate(0, yHead + 0.10, -0.01);
  goldParts.push(skinGeometry(helmFin, rigidBone(BONE.HEAD)));

  for (const side of [-1, 1]) {
    const wing = createBeveledPlate(
      [
        [0, 0],
        [0.08, 0.02],
        [0.24, 0.15],
        [0.19, 0.22],
        [0.07, 0.13],
        [0, 0.09],
      ],
      0.018,
      0.007,
      0.007
    );
    wing.rotateY(side > 0 ? -0.45 : Math.PI + 0.45);
    wing.rotateZ(side * 0.12);
    wing.translate(side * 0.105, yHead + 0.04, 0.02);
    goldParts.push(skinGeometry(wing, rigidBone(BONE.HEAD)));
  }

  // Sculpted Golden Brow Ridge & Nasal T-Guard framing the Luminous Visor Eye-Slit
  const browGuard = createBeveledPlate(
    [
      [-0.105, 0.015],
      [0.0, 0.045],
      [0.105, 0.015],
      [0.095, -0.012],
      [0.018, 0.008],
      [0.015, -0.075],
      [-0.015, -0.075],
      [-0.018, 0.008],
      [-0.095, -0.012],
    ],
    0.024,
    0.006,
    0.006
  );
  browGuard.translate(0, yHead + 0.058, 0.145);
  goldParts.push(skinGeometry(browGuard, rigidBone(BONE.HEAD)));

  // Luminous Golden Visor Eye-Slit tucked cleanly beneath the brow guard
  const visorGlow = new THREE.BoxGeometry(0.135, 0.022, 0.04);
  visorGlow.translate(0, yHead + 0.032, 0.132);
  glowParts.push(skinGeometry(visorGlow, rigidBone(BONE.HEAD)));

  // 3. ICONIC WOW-SCALE SUNFORGED CATHEDRAL PAULDRONS (Multi-Tiered + Sunburst Wings + Glowing Cores!)
  for (const side of [-1, 1]) {
    const isLeft = side > 0;
    const armBone = isLeft ? BONE.UPPERARM_L : BONE.UPPERARM_R;
    const shPos = getWorldPos(bones, armBone);

    // Primary massive curved domed cathedral pauldron
    const mainShell = createPauldronShell({
      radiusX: 0.23,
      radiusY: 0.22,
      radiusZ: 0.24,
      thickness: 0.034,
      arcU: Math.PI * 0.92,
      arcV: Math.PI * 0.88,
      flareBottom: 0.24,
    });
    mainShell.rotateZ(side * -0.42);
    mainShell.translate(shPos.x + side * 0.04, shPos.y + 0.07, shPos.z);
    plateParts.push(skinGeometry(mainShell, rigidBone(armBone)));

    // Layered secondary lower armor lame
    const lowerLame = createPauldronShell({
      radiusX: 0.19,
      radiusY: 0.14,
      radiusZ: 0.21,
      thickness: 0.026,
      arcU: Math.PI * 0.65,
      arcV: Math.PI * 0.82,
      flareBottom: 0.28,
    });
    lowerLame.rotateZ(side * -0.68);
    lowerLame.translate(shPos.x + side * 0.08, shPos.y - 0.06, shPos.z);
    goldParts.push(skinGeometry(lowerLame, rigidBone(armBone)));

    // Iconic Swept Golden Cathedral Wing Crest Rising Off Top-Outer Pauldron Edge!
    const pauldronWing = createBeveledPlate(
      [
        [0, 0],
        [0.14, 0.04],
        [0.28, 0.22],
        [0.20, 0.30],
        [0.10, 0.19],
        [0.02, 0.16],
      ],
      0.036,
      0.012,
      0.012
    );
    if (side < 0) {
      pauldronWing.scale(-1, 1, 1);
    }
    pauldronWing.rotateY(side * -0.25);
    pauldronWing.translate(shPos.x + side * 0.08, shPos.y + 0.14, shPos.z - 0.03);
    goldParts.push(skinGeometry(pauldronWing, rigidBone(armBone)));

    // Glowing Molten Sun-Core Gem inset into outer pauldron face
    const pGem = new THREE.OctahedronGeometry(0.056, 1);
    pGem.scale(0.65, 1.3, 1.1);
    pGem.translate(shPos.x + side * 0.215, shPos.y + 0.065, shPos.z);
    glowParts.push(skinGeometry(pGem, rigidBone(armBone)));

    // Anatomical Sculpted Upper Arm + Flared Gauntlet Vambrace + Hand
    const elbowPos = getWorldPos(bones, isLeft ? BONE.LOWERARM_L : BONE.LOWERARM_R);
    const handPos = getWorldPos(bones, isLeft ? BONE.HAND_L : BONE.HAND_R);
    const lowerBone = isLeft ? BONE.LOWERARM_L : BONE.LOWERARM_R;
    const handBone = isLeft ? BONE.HAND_L : BONE.HAND_R;

    const upperArmGeo = createLoftedMesh(
      [
        { y: elbowPos.y + 0.01, rx: 0.068, rz: 0.072 },
        { y: (shPos.y + elbowPos.y) * 0.5, rx: 0.088, rz: 0.092 },
        { y: shPos.y - 0.02, rx: 0.095, rz: 0.096 },
      ],
      12
    );
    upperArmGeo.translate(shPos.x, 0, shPos.z);
    steelParts.push(skinGeometry(upperArmGeo, rigidBone(armBone)));

    // Flared Heavy Paladin Vambrace + Elbow Couter Fin
    const vambrace = createLoftedMesh(
      [
        { y: handPos.y + 0.02, rx: 0.064, rz: 0.068 },
        { y: handPos.y + 0.12, rx: 0.082, rz: 0.086, crestBack: 0.025 },
        { y: elbowPos.y + 0.02, rx: 0.094, rz: 0.098, crestBack: 0.035 },
      ],
      12
    );
    vambrace.translate(elbowPos.x, 0, elbowPos.z);
    plateParts.push(skinGeometry(vambrace, rigidBone(lowerBone)));

    // Gold Vambrace Cuff Ring
    const cuff = createLoftedMesh(
      [
        { y: elbowPos.y - 0.03, rx: 0.098, rz: 0.102 },
        { y: elbowPos.y + 0.035, rx: 0.108, rz: 0.112, crestBack: 0.04 },
      ],
      12
    );
    cuff.translate(elbowPos.x, 0, elbowPos.z);
    goldParts.push(skinGeometry(cuff, rigidBone(lowerBone)));

    // Sculpted Armored Gauntlet Fist
    const gauntlet = createLoftedMesh(
      [
        { y: handPos.y - 0.105, rx: 0.056, rz: 0.064 },
        { y: handPos.y - 0.04, rx: 0.066, rz: 0.072, crestFront: 0.018 },
        { y: handPos.y + 0.025, rx: 0.062, rz: 0.066 },
      ],
      10
    );
    gauntlet.translate(handPos.x, 0, handPos.z);
    goldParts.push(skinGeometry(gauntlet, rigidBone(handBone)));
  }

  // 4. ANATOMICAL LEGS, WINGED KNEE POLEYNS & FLARED HIGH-FANTASY GREAVES/SABATONS
  for (const side of [-1, 1]) {
    const isLeft = side > 0;
    const thighBone = isLeft ? BONE.THIGH_L : BONE.THIGH_R;
    const calfBone = isLeft ? BONE.CALF_L : BONE.CALF_R;
    const footBone = isLeft ? BONE.FOOT_L : BONE.FOOT_R;
    const toeBone = isLeft ? BONE.TOE_L : BONE.TOE_R;

    const thighPos = getWorldPos(bones, thighBone);
    const kneePos = getWorldPos(bones, calfBone);
    const anklePos = getWorldPos(bones, footBone);

    // Sculpted Armored Cuisse (tapered muscular quad curve)
    const thighGeo = createLoftedMesh(
      [
        { y: kneePos.y + 0.02, rx: 0.088, rz: 0.092 },
        { y: (thighPos.y + kneePos.y) * 0.5, rx: 0.118, rz: 0.125, crestFront: 0.022 },
        { y: thighPos.y + 0.03, rx: 0.128, rz: 0.132 },
      ],
      14
    );
    thighGeo.translate(thighPos.x, 0, thighPos.z);
    steelParts.push(skinGeometry(thighGeo, rigidBone(thighBone)));

    // Outer Thigh Plate Guard
    const thighGuard = createLoftedMesh(
      [
        { y: kneePos.y + 0.08, rx: 0.095, rz: 0.098, crestFront: 0.028 },
        { y: thighPos.y - 0.05, rx: 0.122, rz: 0.124, crestFront: 0.025 },
      ],
      12
    );
    thighGuard.translate(thighPos.x, 0, thighPos.z);
    plateParts.push(skinGeometry(thighGuard, rigidBone(thighBone)));

    // Sculpted Winged Knee Poleyn
    const kneeGuard = createBeveledPlate(
      [
        [-0.075, -0.07],
        [0.075, -0.07],
        [0.095, 0.02],
        [0.0, 0.11],
        [-0.095, 0.02],
      ],
      0.045,
      0.012,
      0.012
    );
    kneeGuard.translate(kneePos.x, kneePos.y + 0.015, kneePos.z + 0.105);
    goldParts.push(skinGeometry(kneeGuard, rigidBone(calfBone)));

    // Heavy Flared Paladin Greave (iconic chunky heroic WoW boot silhouette!)
    const greaveGeo = createLoftedMesh(
      [
        { y: anklePos.y - 0.01, rx: 0.086, rz: 0.098, crestFront: 0.035 },
        { y: anklePos.y + 0.18, rx: 0.102, rz: 0.116, crestFront: 0.04 },
        { y: kneePos.y - 0.02, rx: 0.116, rz: 0.124, crestFront: 0.045 },
      ],
      14
    );
    greaveGeo.translate(kneePos.x, 0, kneePos.z);
    plateParts.push(skinGeometry(greaveGeo, rigidBone(calfBone)));

    // Armored Sabaton Heel & Toe Cap
    const heelGeo = createLoftedMesh(
      [
        { y: 0.0, rx: 0.088, rz: 0.11, oz: 0.02 },
        { y: anklePos.y * 0.65, rx: 0.082, rz: 0.10, oz: 0.01 },
        { y: anklePos.y + 0.02, rx: 0.078, rz: 0.086, oz: 0.0 },
      ],
      12
    );
    heelGeo.translate(anklePos.x, 0, anklePos.z);
    plateParts.push(skinGeometry(heelGeo, rigidBone(footBone)));

    const toeCap = createLoftedMesh(
      [
        { y: 0.0, rx: 0.084, rz: 0.095, oz: 0.135, crestFront: 0.035 },
        { y: 0.065, rx: 0.074, rz: 0.082, oz: 0.12, crestFront: 0.025 },
        { y: 0.10, rx: 0.045, rz: 0.055, oz: 0.095 },
      ],
      10
    );
    toeCap.translate(anklePos.x, 0, anklePos.z);
    goldParts.push(skinGeometry(toeCap, rigidBone(toeBone)));
  }

  // 5. FLOWING ROYAL CRIMSON-GOLD SPRING-PHYSICS CAPE (Weighted smoothly across cape_01..04!)
  const capeTopY = getWorldY(bones, BONE.CAPE_1);
  const capeStops = [
    { bone: BONE.CAPE_1, y: capeTopY },
    { bone: BONE.CAPE_2, y: getWorldY(bones, BONE.CAPE_2) },
    { bone: BONE.CAPE_3, y: getWorldY(bones, BONE.CAPE_3) },
    { bone: BONE.CAPE_4, y: getWorldY(bones, BONE.CAPE_4) - 0.12 },
  ];
  const capeSheet = createDrapedClothSheet({
    topWidth: 0.44,
    bottomWidth: 0.78,
    length: 1.18,
    topY: capeTopY + 0.02,
    topZ: -0.175,
    curveBack: 0.24,
    pleatAmp: 0.036,
    pleatCount: 3,
    segsX: 12,
    segsY: 16,
  });
  capeParts.push(skinGeometry(capeSheet, chainBlendY(capeStops)));

  // Finalize Merged SkinnedMeshes (ONLY 5 draw calls for entire ultra-detailed hero!)
  rootGroup.add(finalizeSkinnedMesh(plateParts, plateMat, skeleton, true));
  rootGroup.add(finalizeSkinnedMesh(steelParts, steelMat, skeleton, true));
  rootGroup.add(finalizeSkinnedMesh(goldParts, goldMat, skeleton, true));
  rootGroup.add(finalizeSkinnedMesh(capeParts, capeMat, skeleton, true));
  rootGroup.add(finalizeSkinnedMesh(glowParts, glowMat, skeleton, false));

  // 6. DAWNBREAKER RUNEBLADE (Attached to hand_r_attach, angled heroically outward to the right side!)
  const weaponGroup = new THREE.Group();
  weaponGroup.name = 'DawnbreakerRuneblade';
  weaponGroup.rotation.set(Math.PI * 0.40, 0.16, 0.34);

  const bladeSteelParts: THREE.BufferGeometry[] = [];
  const bladeGoldParts: THREE.BufferGeometry[] = [];
  const bladeGlowParts: THREE.BufferGeometry[] = [];

  // Broad beveled heroic fantasy blade
  const bladeMain = createBeveledPlate(
    [
      [-0.072, 0.0],
      [0.072, 0.0],
      [0.095, 0.42],
      [0.082, 0.96],
      [0.0, 1.24],
      [-0.082, 0.96],
      [-0.095, 0.42],
    ],
    0.026,
    0.014,
    0.014
  );
  bladeMain.translate(0, 0.24, 0);
  bladeSteelParts.push(bladeMain);

  // Sweeping Winged Golden Crossguard + Pommel + Wrapped Hilt
  const crossguard = createBeveledPlate(
    [
      [-0.24, 0.06],
      [-0.13, -0.02],
      [0.0, -0.05],
      [0.13, -0.02],
      [0.24, 0.06],
      [0.21, 0.13],
      [0.08, 0.06],
      [0.0, 0.11],
      [-0.08, 0.06],
      [-0.21, 0.13],
    ],
    0.055,
    0.012,
    0.012
  );
  crossguard.translate(0, 0.20, 0);
  bladeGoldParts.push(crossguard);

  const hilt = new THREE.CylinderGeometry(0.028, 0.032, 0.34, 10);
  hilt.translate(0, 0.02, 0);
  bladeSteelParts.push(hilt);

  const pommel = new THREE.OctahedronGeometry(0.052, 1);
  pommel.translate(0, -0.17, 0);
  bladeGoldParts.push(pommel);

  // Glowing Molten-Sun Runic Channel down the center of the blade + crossguard sun-core!
  const bladeCore = createBeveledPlate(
    [
      [-0.022, 0.06],
      [0.022, 0.06],
      [0.030, 0.56],
      [0.0, 1.06],
      [-0.030, 0.56],
    ],
    0.044,
    0.005,
    0.005
  );
  bladeCore.translate(0, 0.24, 0);
  bladeGlowParts.push(bladeCore);

  const guardGem = new THREE.OctahedronGeometry(0.046, 1);
  guardGem.translate(0, 0.23, 0);
  bladeGlowParts.push(guardGem);

  const wSteelMesh = new THREE.Mesh(mergeSimpleWeaponParts(bladeSteelParts), plateMat);
  wSteelMesh.castShadow = true;
  const wGoldMesh = new THREE.Mesh(mergeSimpleWeaponParts(bladeGoldParts), goldMat);
  wGoldMesh.castShadow = true;
  const wGlowMesh = new THREE.Mesh(mergeSimpleWeaponParts(bladeGlowParts), glowMat);
  weaponGroup.add(wSteelMesh, wGoldMesh, wGlowMesh);

  const weaponGripPoint = new THREE.Object3D();
  weaponGripPoint.position.set(0, 0.24, 0);
  weaponGroup.add(weaponGripPoint);

  const weaponTipPoint = new THREE.Object3D();
  weaponTipPoint.position.set(0, 1.46, 0);
  weaponGroup.add(weaponTipPoint);
  handRAttach.add(weaponGroup);

  // 7. LEFT FOREARM AEGIS SUN-CREST BUCKLER
  const bucklerGroup = new THREE.Group();
  bucklerGroup.position.set(0.06, 0.02, 0.04);
  bucklerGroup.rotation.set(0, Math.PI * 0.45, 0);
  const shieldPlate = createBeveledPlate(
    [
      [-0.18, 0.24],
      [0.0, 0.30],
      [0.18, 0.24],
      [0.21, 0.02],
      [0.14, -0.22],
      [0.0, -0.34],
      [-0.14, -0.22],
      [-0.21, 0.02],
    ],
    0.036,
    0.014,
    0.014
  );
  const bucklerMesh = new THREE.Mesh(mergeSimpleWeaponParts([shieldPlate]), goldMat);
  bucklerMesh.castShadow = true;
  const bucklerGem = new THREE.Mesh(new THREE.OctahedronGeometry(0.072, 1), glowMat);
  bucklerGem.scale.set(1.0, 1.35, 0.48);
  bucklerGem.position.set(0, 0.02, 0.03);
  bucklerGroup.add(bucklerMesh, bucklerGem);
  handLAttach.add(bucklerGroup);

  const castOriginPoint = new THREE.Object3D();
  castOriginPoint.position.set(0, 0.05, 0.55);
  bones[BONE.SPINE_3].add(castOriginPoint);

  return {
    rootGroup,
    skeleton,
    bones,
    restPositions,
    hipHeight: props.hipH,
    upperLegLen: props.upperLeg,
    lowerLegLen: props.lowerLeg,
    handRAttach,
    handLAttach,
    weaponGripPoint,
    weaponTipPoint,
    castOriginPoint,
    ambientAccents: { shieldGlow: bucklerGem },
    updateAccents: (timeSec, isCasting, shieldActive) => {
      const pulse = 1.0 + Math.sin(timeSec * 4.5) * 0.12 + (shieldActive ? 0.35 : 0) + (isCasting ? 0.25 : 0);
      bucklerGem.scale.set(pulse, pulse * 1.35, 0.5);
    },
  };
}

/**
 * ============================================================================
 * HERO 2: LYRA, SOVEREIGN AETHERWEAVER (High-Fantasy Battlemage)
 * Ornate layered sapphire-obsidian war-robes with spring split coat-tails, high upturned
 * gilded cathedral collar, floating runic shoulder mantles, luminous arcane halo & Astral Spire Staff!
 * ============================================================================
 */
function buildAetherweaver(team: TeamId, materials: PBRMaterialPack): HeroVisualRig {
  const props: RigProportions = {
    hipH: 0.96,
    shoulderHalfW: 0.22,
    hipHalfW: 0.11,
    upperLeg: 0.43,
    lowerLeg: 0.43,
    upperArm: 0.29,
    lowerArm: 0.27,
    spine1: 0.135,
    spine2: 0.165,
    spine3: 0.175,
    neck: 0.135,
    head: 0.125,
  };

  const { bones, skeleton, restPositions, handRAttach, handLAttach } = buildSkeleton(props);
  const rootGroup = new THREE.Group();
  rootGroup.name = `Hero_Aetherweaver_${team}`;
  rootGroup.add(bones[BONE.ROOT]);

  const robeMat = team === 'enemy' ? materials.aetherBrocadeEnemy : materials.aetherBrocadeAlly;
  const goldArmorMat = materials.aetherGoldArmor;
  const leatherMat = materials.aetherLeather;
  const glowMat = team === 'enemy' ? materials.aetherEmissiveEnemy : materials.aetherEmissiveAlly;
  const goldTrimMat = materials.citadelGoldTrim;

  const robeParts: THREE.BufferGeometry[] = [];
  const goldParts: THREE.BufferGeometry[] = [];
  const leatherParts: THREE.BufferGeometry[] = [];
  const glowParts: THREE.BufferGeometry[] = [];

  const yPelvis = getWorldY(bones, BONE.PELVIS);
  const yS1 = getWorldY(bones, BONE.SPINE_1);
  const yS2 = getWorldY(bones, BONE.SPINE_2);
  const yS3 = getWorldY(bones, BONE.SPINE_3);
  const yNeck = getWorldY(bones, BONE.NECK);
  const yHead = getWorldY(bones, BONE.HEAD);

  const spineBlend = chainBlendY([
    { bone: BONE.PELVIS, y: yPelvis - 0.08 },
    { bone: BONE.SPINE_1, y: yS1 },
    { bone: BONE.SPINE_2, y: yS2 },
    { bone: BONE.SPINE_3, y: yS3 + 0.12 },
  ]);

  // 1. TAILORED BATTLEMAGE WAR-TUNIC & CORSET ARMOR
  const tunic = createLoftedMesh(
    [
      { y: yPelvis - 0.14, rx: 0.18, rz: 0.145 },
      { y: yPelvis + 0.01, rx: 0.165, rz: 0.135 },
      { y: yS1 + 0.04, rx: 0.142, rz: 0.122 },
      { y: yS2 + 0.02, rx: 0.195, rz: 0.155, crestFront: 0.028 },
      { y: yS3 + 0.03, rx: 0.225, rz: 0.162, crestFront: 0.032, crestBack: 0.022 },
      { y: yNeck + 0.01, rx: 0.095, rz: 0.095 },
    ],
    18
  );
  robeParts.push(skinGeometry(tunic, spineBlend));

  // Ornate Gilded Arcane Chest Medallion + Corset Belt
  const corset = createLoftedMesh(
    [
      { y: yPelvis + 0.02, rx: 0.175, rz: 0.145 },
      { y: yS1 + 0.05, rx: 0.152, rz: 0.132, crestFront: 0.024 },
      { y: yS2 - 0.03, rx: 0.178, rz: 0.148 },
    ],
    16
  );
  leatherParts.push(skinGeometry(corset, spineBlend));

  const astrolabeBrooch = new THREE.TorusGeometry(0.068, 0.014, 8, 20);
  astrolabeBrooch.translate(0, yS3 - 0.01, 0.175);
  goldParts.push(skinGeometry(astrolabeBrooch, rigidBone(BONE.SPINE_3)));

  const chestCrystal = new THREE.OctahedronGeometry(0.048, 0);
  chestCrystal.scale(0.85, 1.35, 0.55);
  chestCrystal.translate(0, yS3 - 0.01, 0.185);
  glowParts.push(skinGeometry(chestCrystal, rigidBone(BONE.SPINE_3)));

  // 2. DRAMATIC HIGH-SWEPT UPTURNED BATTLEMAGE CATHEDRAL COLLAR (Swept back framing hood cleanly!)
  const collarShell = createPauldronShell({
    radiusX: 0.23,
    radiusY: 0.24,
    radiusZ: 0.16,
    thickness: 0.022,
    arcU: Math.PI * 0.68,
    arcV: Math.PI * 0.88,
    flareBottom: 0.32,
  });
  collarShell.rotateX(-Math.PI * 0.48);
  collarShell.rotateZ(Math.PI);
  collarShell.translate(0, yNeck + 0.08, -0.115);
  goldParts.push(skinGeometry(collarShell, rigidBone(BONE.SPINE_3)));

  // 3. OPEN-FACED SCULPTED ARCANE CROWN-HOOD, SHADOWED FACE, GILDED DIADEM & LUMINOUS EYES
  // Hood sweeps back cleanly over crown & temples while opening around the front face!
  const hoodBack = createLoftedMesh(
    [
      { y: yHead - 0.06, rx: 0.125, rz: 0.115, oz: -0.055 },
      { y: yHead + 0.04, rx: 0.142, rz: 0.132, oz: -0.065, crestBack: 0.055 },
      { y: yHead + 0.14, rx: 0.138, rz: 0.132, oz: -0.065, crestBack: 0.075 },
      { y: yHead + 0.22, rx: 0.090, rz: 0.105, oz: -0.085, crestBack: 0.08 },
      { y: yHead + 0.27, rx: 0.028, rz: 0.042, oz: -0.125 },
    ],
    16
  );
  robeParts.push(skinGeometry(hoodBack, rigidBone(BONE.HEAD)));

  // Sculpted Gilded Hood-Rim Arch framing the face opening
  const hoodRimArch = new THREE.TorusGeometry(0.118, 0.015, 8, 22, Math.PI * 1.22);
  hoodRimArch.rotateZ(-Math.PI * 0.11);
  hoodRimArch.translate(0, yHead + 0.055, 0.068);
  goldParts.push(skinGeometry(hoodRimArch, rigidBone(BONE.HEAD)));

  // Sculpted Mysterious Shadowed Face beneath the arched hood
  const innerFace = createLoftedMesh(
    [
      { y: yHead - 0.075, rx: 0.068, rz: 0.078, oz: 0.025, crestFront: 0.014 },
      { y: yHead - 0.015, rx: 0.088, rz: 0.095, oz: 0.025, crestFront: 0.016 },
      { y: yHead + 0.055, rx: 0.094, rz: 0.098, oz: 0.022, crestFront: 0.012 },
      { y: yHead + 0.125, rx: 0.084, rz: 0.092, oz: 0.012 },
    ],
    14
  );
  leatherParts.push(skinGeometry(innerFace, rigidBone(BONE.HEAD)));

  // Ornate Gilded Astral Crown Diadem perched proudly on the brow
  const circlet = createBeveledPlate(
    [
      [-0.095, 0.0],
      [-0.045, 0.036],
      [0.0, 0.115],
      [0.045, 0.036],
      [0.095, 0.0],
      [0.058, -0.022],
      [0.0, 0.014],
      [-0.058, -0.022],
    ],
    0.02,
    0.006,
    0.006
  );
  circlet.translate(0, yHead + 0.118, 0.112);
  goldParts.push(skinGeometry(circlet, rigidBone(BONE.HEAD)));

  // Crisp Luminous Arcane Eyes gleaming beneath the brow diadem!
  for (const side of [-1, 1]) {
    const eye = new THREE.SphereGeometry(0.015, 8, 6);
    eye.scale(1.55, 0.62, 0.72);
    eye.translate(side * 0.036, yHead + 0.048, 0.124);
    glowParts.push(skinGeometry(eye, rigidBone(BONE.HEAD)));
  }

  // Draped Velvet Shawl Mantle seamlessly bridging shoulders into the neck & hood cowl
  const shawlCollar = createLoftedMesh(
    [
      { y: yS3 - 0.03, rx: 0.255, rz: 0.195, crestFront: 0.025, crestBack: 0.025 },
      { y: yS3 + 0.06, rx: 0.225, rz: 0.175, crestFront: 0.015 },
      { y: yNeck + 0.03, rx: 0.125, rz: 0.122 },
      { y: yNeck + 0.09, rx: 0.105, rz: 0.108 },
    ],
    18
  );
  robeParts.push(skinGeometry(shawlCollar, rigidBone(BONE.SPINE_3)));

  // 4. FLOATING GILDED RUNIC SHOULDER MANTLES + ORGANIC ROUNDED DELTOID SLEEVES & BRACERS
  for (const side of [-1, 1]) {
    const isLeft = side > 0;
    const armBone = isLeft ? BONE.UPPERARM_L : BONE.UPPERARM_R;
    const lowerBone = isLeft ? BONE.LOWERARM_L : BONE.LOWERARM_R;
    const handBone = isLeft ? BONE.HAND_L : BONE.HAND_R;

    const shPos = getWorldPos(bones, armBone);
    const elbowPos = getWorldPos(bones, lowerBone);
    const handPos = getWorldPos(bones, handBone);

    // Ornate Sculpted Curved Floating Arcane Mantle hovering cleanly above each shoulder!
    const mantleArch = createPauldronShell({
      radiusX: 0.19,
      radiusY: 0.17,
      radiusZ: 0.19,
      thickness: 0.024,
      arcU: Math.PI * 0.8,
      arcV: Math.PI * 0.85,
      flareBottom: 0.34,
    });
    mantleArch.rotateZ(side * -0.35);
    mantleArch.translate(shPos.x + side * 0.055, shPos.y + 0.095, shPos.z);
    goldParts.push(skinGeometry(mantleArch, rigidBone(armBone)));

    // Swept Crystalline Spire Accent rising off the floating mantle
    const crystalSpire = new THREE.ConeGeometry(0.036, 0.22, 6);
    crystalSpire.rotateZ(side * -0.45);
    crystalSpire.rotateX(-0.2);
    crystalSpire.translate(shPos.x + side * 0.16, shPos.y + 0.17, shPos.z - 0.02);
    glowParts.push(skinGeometry(crystalSpire, rigidBone(armBone)));

    // Organic Rounded Deltoid Shoulder Dome + Tailored Upper Sleeve + Flared Bracer
    const uSleeve = createLoftedMesh(
      [
        { y: elbowPos.y + 0.01, rx: 0.055, rz: 0.058 },
        { y: (shPos.y + elbowPos.y) * 0.5, rx: 0.068, rz: 0.072 },
        { y: shPos.y - 0.02, rx: 0.078, rz: 0.080 },
        { y: shPos.y + 0.03, rx: 0.068, rz: 0.070, ox: -side * 0.018 },
        { y: shPos.y + 0.062, rx: 0.036, rz: 0.038, ox: -side * 0.032 },
      ],
      14
    );
    uSleeve.translate(shPos.x, 0, shPos.z);
    robeParts.push(skinGeometry(uSleeve, rigidBone(armBone)));

    const bracer = createLoftedMesh(
      [
        { y: handPos.y + 0.02, rx: 0.050, rz: 0.054 },
        { y: handPos.y + 0.14, rx: 0.068, rz: 0.072, crestBack: 0.022 },
        { y: elbowPos.y + 0.02, rx: 0.076, rz: 0.080 },
      ],
      12
    );
    bracer.translate(elbowPos.x, 0, elbowPos.z);
    goldParts.push(skinGeometry(bracer, rigidBone(lowerBone)));

    const wristRuneRing = new THREE.TorusGeometry(0.064, 0.008, 6, 16);
    wristRuneRing.rotateX(Math.PI * 0.5);
    wristRuneRing.translate(handPos.x, handPos.y + 0.035, handPos.z);
    glowParts.push(skinGeometry(wristRuneRing, rigidBone(lowerBone)));

    const handGeo = createLoftedMesh(
      [
        { y: handPos.y - 0.09, rx: 0.042, rz: 0.048 },
        { y: handPos.y - 0.02, rx: 0.048, rz: 0.054 },
        { y: handPos.y + 0.02, rx: 0.046, rz: 0.050 },
      ],
      10
    );
    handGeo.translate(handPos.x, 0, handPos.z);
    leatherParts.push(skinGeometry(handGeo, rigidBone(handBone)));
  }

  // 5. LAYERED LEGS & KNEE-HIGH BATTLEMAGE BOOTS
  for (const side of [-1, 1]) {
    const isLeft = side > 0;
    const thighBone = isLeft ? BONE.THIGH_L : BONE.THIGH_R;
    const calfBone = isLeft ? BONE.CALF_L : BONE.CALF_R;
    const footBone = isLeft ? BONE.FOOT_L : BONE.FOOT_R;
    const toeBone = isLeft ? BONE.TOE_L : BONE.TOE_R;

    const thighPos = getWorldPos(bones, thighBone);
    const kneePos = getWorldPos(bones, calfBone);
    const anklePos = getWorldPos(bones, footBone);

    const thighGeo = createLoftedMesh(
      [
        { y: kneePos.y + 0.01, rx: 0.070, rz: 0.075 },
        { y: (thighPos.y + kneePos.y) * 0.5, rx: 0.095, rz: 0.10 },
        { y: thighPos.y + 0.03, rx: 0.104, rz: 0.108 },
      ],
      12
    );
    thighGeo.translate(thighPos.x, 0, thighPos.z);
    leatherParts.push(skinGeometry(thighGeo, rigidBone(thighBone)));

    const bootShaft = createLoftedMesh(
      [
        { y: anklePos.y - 0.01, rx: 0.066, rz: 0.076 },
        { y: anklePos.y + 0.18, rx: 0.080, rz: 0.088 },
        { y: kneePos.y + 0.04, rx: 0.094, rz: 0.098, crestFront: 0.028 },
      ],
      12
    );
    bootShaft.translate(kneePos.x, 0, kneePos.z);
    leatherParts.push(skinGeometry(bootShaft, rigidBone(calfBone)));

    const bootTrim = createLoftedMesh(
      [
        { y: kneePos.y - 0.01, rx: 0.096, rz: 0.10 },
        { y: kneePos.y + 0.055, rx: 0.102, rz: 0.106, crestFront: 0.032 },
      ],
      12
    );
    bootTrim.translate(kneePos.x, 0, kneePos.z);
    goldParts.push(skinGeometry(bootTrim, rigidBone(calfBone)));

    const footGeo = createLoftedMesh(
      [
        { y: 0.0, rx: 0.066, rz: 0.095, oz: 0.03 },
        { y: anklePos.y * 0.6, rx: 0.062, rz: 0.085, oz: 0.01 },
        { y: anklePos.y + 0.01, rx: 0.060, rz: 0.072, oz: 0 },
      ],
      10
    );
    footGeo.translate(anklePos.x, 0, anklePos.z);
    leatherParts.push(skinGeometry(footGeo, rigidBone(footBone)));

    const toeGeo = createLoftedMesh(
      [
        { y: 0.0, rx: 0.062, rz: 0.085, oz: 0.125, crestFront: 0.03 },
        { y: 0.055, rx: 0.052, rz: 0.065, oz: 0.105 },
      ],
      10
    );
    toeGeo.translate(anklePos.x, 0, anklePos.z);
    goldParts.push(skinGeometry(toeGeo, rigidBone(toeBone)));
  }

  // 6. FLOWING SPLIT BATTLEMAGE ROBE COAT-TAILS & BACK MANTLE (Spring Physics Chain cape_01..04!)
  const capeTopY = getWorldY(bones, BONE.CAPE_1);
  const capeStops = [
    { bone: BONE.CAPE_1, y: capeTopY },
    { bone: BONE.CAPE_2, y: getWorldY(bones, BONE.CAPE_2) },
    { bone: BONE.CAPE_3, y: getWorldY(bones, BONE.CAPE_3) },
    { bone: BONE.CAPE_4, y: getWorldY(bones, BONE.CAPE_4) - 0.12 },
  ];

  // Sweeping Back Battlemage Mantle Cape (Embroidered Sapphire/Gold Brocade!)
  const backMantle = createDrapedClothSheet({
    topWidth: 0.36,
    bottomWidth: 0.76,
    length: 1.24,
    topY: capeTopY + 0.02,
    topZ: -0.155,
    curveBack: 0.26,
    pleatAmp: 0.038,
    pleatCount: 4,
    segsX: 12,
    segsY: 16,
  });
  robeParts.push(skinGeometry(backMantle, chainBlendY(capeStops)));

  // Flared Left & Right Split War-Robe Side Skirts (move naturally with thighs + cape!)
  for (const side of [-1, 1]) {
    const thighBone = side > 0 ? BONE.THIGH_L : BONE.THIGH_R;
    const sideSkirt = createDrapedClothSheet({
      topWidth: 0.20,
      bottomWidth: 0.34,
      length: 0.72,
      topY: yPelvis + 0.02,
      topZ: 0.0,
      curveBack: 0.04,
      pleatAmp: 0.018,
      pleatCount: 2,
      segsX: 6,
      segsY: 10,
      tiltOutX: 0.09,
    });
    sideSkirt.rotateY(side * Math.PI * 0.5);
    sideSkirt.translate(side * 0.165, 0, -0.02);
    robeParts.push(
      skinGeometry(sideSkirt, verticalBlendBones(thighBone, yPelvis - 0.65, BONE.PELVIS, yPelvis))
    );
  }

  // Front Astral Sash
  const frontSash = createDrapedClothSheet({
    topWidth: 0.16,
    bottomWidth: 0.22,
    length: 0.62,
    topY: yPelvis + 0.03,
    topZ: 0.15,
    curveBack: -0.05,
    pleatAmp: 0.012,
    pleatCount: 2,
    segsX: 5,
    segsY: 8,
  });
  robeParts.push(skinGeometry(frontSash, rigidBone(BONE.PELVIS)));

  // Finalize Merged SkinnedMeshes (ONLY 4 draw calls for Aetherweaver!)
  rootGroup.add(finalizeSkinnedMesh(robeParts, robeMat, skeleton, true));
  rootGroup.add(finalizeSkinnedMesh(goldParts, goldArmorMat, skeleton, true));
  rootGroup.add(finalizeSkinnedMesh(leatherParts, leatherMat, skeleton, true));
  rootGroup.add(finalizeSkinnedMesh(glowParts, glowMat, skeleton, false));

  // 7. LEVITATING BACK ARCANE CRESCENT HALO (Refined sleek golden-cyan crescent hovering cleanly behind shoulders!)
  const backHalo = new THREE.Group();
  backHalo.position.set(0, 0.27, -0.25);
  const haloRing = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.011, 8, 28, Math.PI * 1.28), goldTrimMat);
  haloRing.rotation.z = -Math.PI * 0.14;
  const haloInnerGlow = new THREE.Mesh(new THREE.TorusGeometry(0.205, 0.005, 6, 28, Math.PI * 1.15), glowMat);
  haloInnerGlow.rotation.z = -Math.PI * 0.075;
  backHalo.add(haloRing, haloInnerGlow);
  bones[BONE.SPINE_3].add(backHalo);

  // 8. ASTRAL SPIRE STAFF (hand_r_attach) angled heroically OUTWARD (+Z rotation tilts tip toward -X right side!)
  const staffGroup = new THREE.Group();
  staffGroup.name = 'AstralSpireStaff';
  staffGroup.rotation.set(Math.PI * 0.34, 0.14, 0.28);

  const staffShaft = new THREE.CylinderGeometry(0.022, 0.028, 1.72, 10);
  staffShaft.translate(0, 0.18, 0);
  const cradleArc = createBeveledPlate(
    [
      [-0.04, 0.0],
      [0.04, 0.0],
      [0.16, 0.14],
      [0.18, 0.34],
      [0.09, 0.48],
      [0.05, 0.42],
      [0.11, 0.30],
      [0.09, 0.16],
      [0.0, 0.09],
      [-0.09, 0.16],
      [-0.11, 0.30],
      [-0.05, 0.42],
      [-0.09, 0.48],
      [-0.18, 0.34],
      [-0.16, 0.14],
    ],
    0.032,
    0.008,
    0.008
  );
  cradleArc.translate(0, 1.0, 0);
  const staffEndCap = new THREE.ConeGeometry(0.036, 0.14, 6);
  staffEndCap.rotateX(Math.PI);
  staffEndCap.translate(0, -0.74, 0);

  const shaftMesh = new THREE.Mesh(mergeSimpleWeaponParts([staffShaft]), leatherMat);
  shaftMesh.castShadow = true;
  const cradleMesh = new THREE.Mesh(mergeSimpleWeaponParts([cradleArc, staffEndCap]), goldTrimMat);
  cradleMesh.castShadow = true;
  staffGroup.add(shaftMesh, cradleMesh);

  // Levitating Spinning Faceted Aether Crystal + Twin Gyroscopic Rune Rings!
  const floatingCrystal = new THREE.Mesh(new THREE.OctahedronGeometry(0.095, 0), glowMat);
  floatingCrystal.scale.set(0.75, 1.55, 0.75);
  floatingCrystal.position.set(0, 1.28, 0);
  staffGroup.add(floatingCrystal);

  const orbitRingA = new THREE.Mesh(new THREE.TorusGeometry(0.165, 0.008, 6, 24), glowMat);
  orbitRingA.position.set(0, 1.28, 0);
  staffGroup.add(orbitRingA);

  const orbitRingB = new THREE.Mesh(new THREE.TorusGeometry(0.195, 0.007, 6, 24), goldTrimMat);
  orbitRingB.position.set(0, 1.28, 0);
  staffGroup.add(orbitRingB);

  const weaponGripPoint = new THREE.Object3D();
  weaponGripPoint.position.set(0, 0.96, 0);
  staffGroup.add(weaponGripPoint);

  const weaponTipPoint = new THREE.Object3D();
  weaponTipPoint.position.set(0, 1.32, 0);
  staffGroup.add(weaponTipPoint);
  handRAttach.add(staffGroup);

  // 9. LEFT HAND FLOATING ARCANE CAST SIGIL
  const castSigil = new THREE.Mesh(new THREE.TorusGeometry(0.09, 0.01, 6, 6), glowMat);
  castSigil.position.set(0, -0.05, 0.08);
  handLAttach.add(castSigil);

  const castOriginPoint = new THREE.Object3D();
  castOriginPoint.position.set(0, 0.06, 0.55);
  bones[BONE.SPINE_3].add(castOriginPoint);

  return {
    rootGroup,
    skeleton,
    bones,
    restPositions,
    hipHeight: props.hipH,
    upperLegLen: props.upperLeg,
    lowerLegLen: props.lowerLeg,
    handRAttach,
    handLAttach,
    weaponGripPoint,
    weaponTipPoint,
    castOriginPoint,
    ambientAccents: {
      floatingCrystal,
      orbitRingA,
      orbitRingB,
      backHalo,
      castSigil,
    },
    updateAccents: (timeSec, isCasting) => {
      const spinMult = isCasting ? 3.2 : 1.0;
      floatingCrystal.rotation.y = timeSec * 1.6 * spinMult;
      floatingCrystal.position.y = 1.28 + Math.sin(timeSec * 3.2) * 0.025;

      orbitRingA.rotation.x = timeSec * 1.4 * spinMult;
      orbitRingA.rotation.y = timeSec * 1.9 * spinMult;
      orbitRingB.rotation.x = -timeSec * 1.1 * spinMult;
      orbitRingB.rotation.z = timeSec * 1.5 * spinMult;

      backHalo.rotation.z = Math.sin(timeSec * 1.1) * 0.14;
      backHalo.position.y = 0.24 + Math.sin(timeSec * 2.2) * 0.02;

      const s = isCasting ? 1.45 + Math.sin(timeSec * 18) * 0.2 : 0.75 + Math.sin(timeSec * 3.5) * 0.08;
      castSigil.scale.setScalar(s);
      castSigil.rotation.z = timeSec * (isCasting ? 6.0 : 1.2);
    },
  };
}

export function createHeroVisualRig(
  heroId: HeroId,
  team: TeamId,
  materials: PBRMaterialPack
): HeroVisualRig {
  if (heroId === 'templar') {
    return buildSunforgedTemplar(team, materials);
  }
  return buildAetherweaver(team, materials);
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

  // Weighted stone & timber pedestal base
  const baseGeo = new THREE.CylinderGeometry(0.42, 0.52, 0.16, 8);
  baseGeo.translate(0, 0.08, 0);
  const baseMesh = new THREE.Mesh(mergeSimpleWeaponParts([baseGeo]), materials.citadelIvoryStone);
  baseMesh.castShadow = true;
  baseMesh.receiveShadow = true;
  root.add(baseMesh);

  const wobblePivot = new THREE.Group();
  wobblePivot.position.set(0, 0.16, 0);
  root.add(wobblePivot);

  const woodParts: THREE.BufferGeometry[] = [];
  const goldParts: THREE.BufferGeometry[] = [];

  // Central post + sculpted armored dummy torso + crossbeam arms + iron bucket helm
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

  const woodMesh = new THREE.Mesh(mergeSimpleWeaponParts(woodParts), materials.dummyWoodIron);
  woodMesh.castShadow = true;
  woodMesh.receiveShadow = true;

  const metalMesh = new THREE.Mesh(mergeSimpleWeaponParts(goldParts), materials.citadelGoldTrim);
  metalMesh.castShadow = true;
  metalMesh.receiveShadow = true;

  // Glowing arcane target bullseye core on chest
  const bullseye = new THREE.Mesh(
    new THREE.TorusGeometry(0.11, 0.018, 8, 20),
    materials.aetherEmissiveAlly
  );
  bullseye.position.set(0, 1.08, 0.22);

  wobblePivot.add(woodMesh, metalMesh, bullseye);
  return { root, wobblePivot };
}
