import * as THREE from 'three';
import { BONE, HeroVisualRig } from './heroRig';

const AXIS_Y = new THREE.Vector3(0, 1, 0);
const AXIS_Z = new THREE.Vector3(0, 0, 1);

/**
 * Smooth soft-clamping using hyperbolic tangent knee near bounds so anatomical joints
 * never hit abrupt hard-stop discontinuities while strictly respecting human ROM limits.
 */
export function softClamp(value: number, min: number, max: number, knee = 0.08): number {
  if (max <= min) return min;
  const k = Math.min(knee, (max - min) * 0.25);
  if (k <= 1e-5) {
    return value < min ? min : value > max ? max : value;
  }
  const innerMin = min + k;
  const innerMax = max - k;
  if (value > innerMax) {
    return innerMax + k * Math.tanh((value - innerMax) / k);
  }
  if (value < innerMin) {
    return innerMin - k * Math.tanh((innerMin - value) / k);
  }
  return value;
}

/**
 * Exact Swing-Twist Quaternion Decomposition around an arbitrary unit axis.
 * Guarantees q === outSwing * outTwist with zero Euler gimbal ambiguity.
 * Returns the signed twist angle in radians in [-PI, PI].
 */
export function decomposeSwingTwist(
  q: THREE.Quaternion,
  unitAxis: THREE.Vector3,
  outSwing?: THREE.Quaternion,
  outTwist?: THREE.Quaternion
): number {
  // Ensure shortest-arc hemisphere so twist angle stays continuous around 0
  const sign = q.w < 0 ? -1 : 1;
  const qx = q.x * sign;
  const qy = q.y * sign;
  const qz = q.z * sign;
  const qw = q.w * sign;

  const proj = qx * unitAxis.x + qy * unitAxis.y + qz * unitAxis.z;
  const tx = unitAxis.x * proj;
  const ty = unitAxis.y * proj;
  const tz = unitAxis.z * proj;
  const tw = qw;
  const tLen = Math.hypot(tx, ty, tz, tw);

  let ntx = 0;
  let nty = 0;
  let ntz = 0;
  let ntw = 1;
  if (tLen > 1e-7) {
    ntx = tx / tLen;
    nty = ty / tLen;
    ntz = tz / tLen;
    ntw = tw / tLen;
  }

  if (outTwist) {
    outTwist.set(ntx, nty, ntz, ntw);
  }
  if (outSwing) {
    // swing = q * conjugate(twist)
    const cx = -ntx;
    const cy = -nty;
    const cz = -ntz;
    const cw = ntw;
    outSwing
      .set(
        qx * cw + qw * cx + qy * cz - qz * cy,
        qy * cw + qw * cy + qz * cx - qx * cz,
        qz * cw + qw * cz + qx * cy - qy * cx,
        qw * cw - qx * cx - qy * cy - qz * cz
      )
      .normalize();
  }

  const sinHalf = ntx * unitAxis.x + nty * unitAxis.y + ntz * unitAxis.z;
  return 2 * Math.atan2(sinHalf, Math.max(-1, Math.min(1, ntw)));
}

/**
 * Per-bone anatomical Euler Range-of-Motion (ROM) table in radians (YXZ order).
 * Convention: +Y up, +Z forward, +X character left.
 * - Downward limbs: -X = flexion forward (hip/shoulder/elbow), +X = extension / knee bend.
 * - Spine/Head: +X = forward flexion, -X = backward extension, +Y = turn left.
 */
interface JointROMLimit {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
}

const JOINT_ROM: Partial<Record<number, JointROMLimit>> = {
  // Pelvis tilt & twist limits
  [BONE.PELVIS]: { minX: -0.35, maxX: 0.45, minY: -0.58, maxY: 0.58, minZ: -0.32, maxZ: 0.32 },
  // Lumbar & Thoracic Spine (cumulative max twist <= ~52 deg, flexion <= ~45 deg!)
  [BONE.SPINE_1]: { minX: -0.18, maxX: 0.32, minY: -0.26, maxY: 0.26, minZ: -0.20, maxZ: 0.20 },
  [BONE.SPINE_2]: { minX: -0.22, maxX: 0.36, minY: -0.34, maxY: 0.34, minZ: -0.22, maxZ: 0.22 },
  [BONE.SPINE_3]: { minX: -0.22, maxX: 0.34, minY: -0.34, maxY: 0.34, minZ: -0.20, maxZ: 0.20 },
  // Cervical Neck & Atlanto-Occipital Head
  [BONE.NECK]: { minX: -0.38, maxX: 0.42, minY: -0.52, maxY: 0.52, minZ: -0.28, maxZ: 0.28 },
  [BONE.HEAD]: { minX: -0.42, maxX: 0.48, minY: -0.68, maxY: 0.68, minZ: -0.30, maxZ: 0.30 },
  // Clavicles (scapulohumeral elevation & protraction/retraction)
  [BONE.CLAVICLE_L]: { minX: -0.16, maxX: 0.16, minY: -0.28, maxY: 0.32, minZ: -0.14, maxZ: 0.44 },
  [BONE.CLAVICLE_R]: { minX: -0.16, maxX: 0.16, minY: -0.32, maxY: 0.28, minZ: -0.44, maxZ: 0.14 },
  // Shoulders (anatomical neutral space: 0 = arm at side!)
  [BONE.UPPERARM_L]: { minX: -2.85, maxX: 0.92, minY: -1.35, maxY: 1.45, minZ: -0.36, maxZ: 2.35 },
  [BONE.UPPERARM_R]: { minX: -2.85, maxX: 0.92, minY: -1.45, maxY: 1.35, minZ: -2.35, maxZ: 0.36 },
  // Elbows (strict single-axis anatomical hinge: 3 deg..142 deg flexion, ZERO hyperextension!)
  [BONE.LOWERARM_L]: { minX: -2.48, maxX: -0.05, minY: -0.08, maxY: 0.08, minZ: -0.05, maxZ: 0.05 },
  [BONE.LOWERARM_R]: { minX: -2.48, maxX: -0.05, minY: -0.08, maxY: 0.08, minZ: -0.05, maxZ: 0.05 },
  // Wrists (flexion/extension, forearm pronation/supination twist in Y, radial/ulnar deviation in Z)
  [BONE.HAND_L]: { minX: -1.05, maxX: 1.05, minY: -1.35, maxY: 1.35, minZ: -0.48, maxZ: 0.56 },
  [BONE.HAND_R]: { minX: -1.05, maxX: 1.05, minY: -1.35, maxY: 1.35, minZ: -0.56, maxZ: 0.48 },
  // Hips (femoroacetabular ball joint)
  [BONE.THIGH_L]: { minX: -1.92, maxX: 0.52, minY: -0.62, maxY: 0.72, minZ: -0.26, maxZ: 0.85 },
  [BONE.THIGH_R]: { minX: -1.92, maxX: 0.52, minY: -0.72, maxY: 0.62, minZ: -0.85, maxZ: 0.26 },
  // Knees (strict single-axis hinge: 3 deg..142 deg flexion, ZERO backward hyperextension!)
  [BONE.CALF_L]: { minX: 0.05, maxX: 2.48, minY: -0.04, maxY: 0.04, minZ: -0.04, maxZ: 0.04 },
  [BONE.CALF_R]: { minX: 0.05, maxX: 2.48, minY: -0.04, maxY: 0.04, minZ: -0.04, maxZ: 0.04 },
  // Ankles (dorsiflexion -X up to 28 deg, plantarflexion +X up to 48 deg, subtle roll)
  [BONE.FOOT_L]: { minX: -0.50, maxX: 0.84, minY: -0.32, maxY: 0.36, minZ: -0.32, maxZ: 0.32 },
  [BONE.FOOT_R]: { minX: -0.50, maxX: 0.84, minY: -0.36, maxY: 0.32, minZ: -0.32, maxZ: 0.32 },
  // Metatarsal Toe Break (-X = toe dorsiflexion up on push-off, +X = subtle downward grip)
  [BONE.TOE_L]: { minX: -0.82, maxX: 0.14, minY: 0, maxY: 0, minZ: 0, maxZ: 0 },
  [BONE.TOE_R]: { minX: -0.82, maxX: 0.14, minY: 0, maxY: 0, minZ: 0, maxZ: 0 },
};

/**
 * Softly enforces physiological Range-of-Motion limits on an anatomical Euler angle in-place.
 */
export function clampAnatomicalEuler(boneIdx: number, euler: THREE.Euler): void {
  const lim = JOINT_ROM[boneIdx];
  if (!lim) return;
  euler.x = softClamp(euler.x, lim.minX, lim.maxX, 0.06);
  euler.y = softClamp(euler.y, lim.minY, lim.maxY, 0.06);
  euler.z = softClamp(euler.z, lim.minZ, lim.maxZ, 0.06);
}

/**
 * Enforces cumulative lumbar + thoracic spine rotation caps so multi-segment poses
 * (aim twist + melee cleave + hit flinch) never corkscrew past human ~54 deg axial limits.
 */
export function enforceCumulativeSpineLimits(eulers: THREE.Euler[]): void {
  const s1 = eulers[BONE.SPINE_1];
  const s2 = eulers[BONE.SPINE_2];
  const s3 = eulers[BONE.SPINE_3];

  const totalYaw = s1.y + s2.y + s3.y;
  const maxSpineYaw = 0.94; // ~54 deg physiological total lumbar+thoracic rotation
  if (Math.abs(totalYaw) > maxSpineYaw) {
    const scale = softClamp(totalYaw, -maxSpineYaw, maxSpineYaw, 0.08) / totalYaw;
    s1.y *= scale;
    s2.y *= scale;
    s3.y *= scale;
  }

  const totalPitch = s1.x + s2.x + s3.x;
  const clampedPitch = softClamp(totalPitch, -0.48, 0.82, 0.08);
  if (Math.abs(totalPitch) > 1e-4 && Math.abs(clampedPitch - totalPitch) > 1e-4) {
    const scale = clampedPitch / totalPitch;
    s1.x *= scale;
    s2.x *= scale;
    s3.x *= scale;
  }

  const totalRoll = s1.z + s2.z + s3.z;
  const maxSpineRoll = 0.44;
  if (Math.abs(totalRoll) > maxSpineRoll) {
    const scale = softClamp(totalRoll, -maxSpineRoll, maxSpineRoll, 0.06) / totalRoll;
    s1.z *= scale;
    s2.z *= scale;
    s3.z *= scale;
  }
}

/**
 * Applies Codman's Scapulohumeral Rhythm: elevating or protracting the upper arm automatically
 * recruits the clavicle (~1:2.5 ratio above 28 deg elevation) for natural shoulder silhouettes.
 */
export function applyScapulohumeralRhythm(
  clavicleEuler: THREE.Euler,
  upperArmAnatEuler: THREE.Euler,
  sideSign: 1 | -1 // +1 left, -1 right
): void {
  // Elevation from forward flexion (-X) or lateral abduction (sideSign * Z)
  const flexElev = Math.max(0, -upperArmAnatEuler.x - 0.45);
  const abdElev = Math.max(0, sideSign * upperArmAnatEuler.z - 0.38);
  const totalElev = Math.min(2.2, Math.hypot(flexElev, abdElev));

  // Clavicle elevates (+Z on left, -Z on right)
  clavicleEuler.z += sideSign * totalElev * 0.22;

  // Forward reach protracts clavicle slightly inward around Y (-Y on left moves shoulder forward +Z; +Y on right)
  const reachFwd = Math.max(0, -upperArmAnatEuler.x - 0.35);
  const reachBack = Math.max(0, upperArmAnatEuler.x - 0.15);
  clavicleEuler.y += -sideSign * (reachFwd * 0.14 - reachBack * 0.18);
}

// Module-level scratch quaternions for zero per-frame allocations
const _qAnat = new THREE.Quaternion();
const _qBindToNeutral = new THREE.Quaternion();
const _qNeutralToBind = new THREE.Quaternion();
const _qParentRestore = new THREE.Quaternion();
const _qSwing = new THREE.Quaternion();
const _qTwist = new THREE.Quaternion();

/**
 * Converts pure anatomical limb rotations (authored in neutral straight-down -Y human frame)
 * into the mesh's exact A-pose bind-space bone quaternions:
 * - Upperarm: q_u = qAnat_u * RotZ(-side * alpha_u)
 * - Lowerarm: q_l = RotZ(+side * alpha_u) * qAnat_l * RotZ(-side * alpha_l)
 * - Hand:     q_h = RotZ(+side * alpha_l) * qAnat_h * RotZ(-side * alpha_l)
 *
 * Guarantees that elbow bending (-X) folds cleanly in the anatomical plane with zero A-pose winging!
 */
export function composeBindAwareArmChain(
  sideSign: 1 | -1,
  upperBindTiltRad: number,
  forearmBindTiltRad: number,
  upperAnatEuler: THREE.Euler,
  lowerAnatEuler: THREE.Euler,
  handAnatEuler: THREE.Euler,
  outUpperQuat: THREE.Quaternion,
  outLowerQuat: THREE.Quaternion,
  outHandQuat: THREE.Quaternion
): void {
  // 1. Upperarm: bring A-pose bind humerus to neutral -Y, then apply anatomical shoulder pose
  _qAnat.setFromEuler(upperAnatEuler);
  _qBindToNeutral.setFromAxisAngle(AXIS_Z, -sideSign * upperBindTiltRad);
  outUpperQuat.copy(_qAnat).multiply(_qBindToNeutral).normalize();

  // 2. Lowerarm: restore parent's neutral alignment, bend pure hinge, cancel forearm bind tilt
  _qParentRestore.setFromAxisAngle(AXIS_Z, sideSign * upperBindTiltRad);
  _qAnat.setFromEuler(lowerAnatEuler);
  _qBindToNeutral.setFromAxisAngle(AXIS_Z, -sideSign * forearmBindTiltRad);
  outLowerQuat.copy(_qParentRestore).multiply(_qAnat).multiply(_qBindToNeutral).normalize();

  // 3. Hand: conjugate into forearm neutral frame so pronation/supination & wrist flexion align cleanly
  _qNeutralToBind.setFromAxisAngle(AXIS_Z, sideSign * forearmBindTiltRad);
  _qAnat.setFromEuler(handAnatEuler);
  _qBindToNeutral.setFromAxisAngle(AXIS_Z, -sideSign * forearmBindTiltRad);
  outHandQuat.copy(_qNeutralToBind).multiply(_qAnat).multiply(_qBindToNeutral).normalize();
}

/**
 * Distributes exact axial twist across all 6 anatomical twist bones (upperarm_twist_l/r,
 * lowerarm_twist_l/r, thigh_twist_l/r) using Swing-Twist decomposition.
 * Safe to invoke after animation inertialization, after 3D Foot IK, and after Ragdoll sync!
 */
export function updateAnatomicalTwistBones(rig: HeroVisualRig): void {
  const bones = rig.bones;
  if (bones.length < 33) return;

  // 1. Upperarm Twist L/R: counter-rotate proximal deltoid by -55% of humerus axial twist
  //    so raising or crossing arms never produces shoulder candy-wrapper collapse!
  const twistUpperL = decomposeSwingTwist(
    bones[BONE.UPPERARM_L].quaternion,
    rig.limbAxes.upperArmL,
    _qSwing,
    _qTwist
  );
  bones[BONE.UPPERARM_TWIST_L].quaternion.setFromAxisAngle(
    rig.limbAxes.upperArmL,
    softClamp(-twistUpperL * 0.55, -0.85, 0.85, 0.08)
  );

  const twistUpperR = decomposeSwingTwist(
    bones[BONE.UPPERARM_R].quaternion,
    rig.limbAxes.upperArmR,
    _qSwing,
    _qTwist
  );
  bones[BONE.UPPERARM_TWIST_R].quaternion.setFromAxisAngle(
    rig.limbAxes.upperArmR,
    softClamp(-twistUpperR * 0.55, -0.85, 0.85, 0.08)
  );

  // 2. Lowerarm Twist L/R: distribute +58% of wrist pronation/supination smoothly down forearm
  const twistHandL = decomposeSwingTwist(
    bones[BONE.HAND_L].quaternion,
    rig.limbAxes.lowerArmL,
    _qSwing,
    _qTwist
  );
  bones[BONE.LOWERARM_TWIST_L].quaternion.setFromAxisAngle(
    rig.limbAxes.lowerArmL,
    softClamp(twistHandL * 0.58, -0.95, 0.95, 0.08)
  );

  const twistHandR = decomposeSwingTwist(
    bones[BONE.HAND_R].quaternion,
    rig.limbAxes.lowerArmR,
    _qSwing,
    _qTwist
  );
  bones[BONE.LOWERARM_TWIST_R].quaternion.setFromAxisAngle(
    rig.limbAxes.lowerArmR,
    softClamp(twistHandR * 0.58, -0.95, 0.95, 0.08)
  );

  // 3. Thigh Twist L/R: counter-rotate upper thigh by -50% of femur axial twist
  //    to keep hip/groin/tasset deformation smooth during pivots and stair climbs!
  const twistThighL = decomposeSwingTwist(
    bones[BONE.THIGH_L].quaternion,
    rig.limbAxes.thighL,
    _qSwing,
    _qTwist
  );
  bones[BONE.THIGH_TWIST_L].quaternion.setFromAxisAngle(
    rig.limbAxes.thighL,
    softClamp(-twistThighL * 0.50, -0.55, 0.55, 0.06)
  );

  const twistThighR = decomposeSwingTwist(
    bones[BONE.THIGH_R].quaternion,
    rig.limbAxes.thighR,
    _qSwing,
    _qTwist
  );
  bones[BONE.THIGH_TWIST_R].quaternion.setFromAxisAngle(
    rig.limbAxes.thighR,
    softClamp(-twistThighR * 0.50, -0.55, 0.55, 0.06)
  );
}

/**
 * Helper to extract current anatomical single-axis flexion angle (rad) of a knee or elbow
 * directly from its local bone quaternion (used by RagdollSystem & telemetry verification).
 */
export function measureHingeFlexionX(q: THREE.Quaternion): number {
  const e = new THREE.Euler().setFromQuaternion(q, 'YXZ');
  return e.x;
}

/**
 * Helper to extract Y-axis rotation from a bone quaternion (used for spine twist telemetry).
 */
export function measureTwistY(q: THREE.Quaternion): number {
  return decomposeSwingTwist(q, AXIS_Y);
}
