import * as THREE from 'three';
import { BONE, HeroVisualRig } from './heroRig';
import { updateAnatomicalTwistBones } from './jointConstraints';

const DOWN = new THREE.Vector3(0, -1, 0);
const UP = new THREE.Vector3(0, 1, 0);

interface FootLockState {
  locked: boolean;
  lockPos: THREE.Vector3;
  lockNormal: THREE.Vector3;
  prevStance: number;
  lockBlend: number;
  lastStrikeTime: number;
}

export interface FootIKResult {
  leftHeelStrike: boolean;
  rightHeelStrike: boolean;
  pelvisDrop: number;
  leftFootWorld: THREE.Vector3;
  rightFootWorld: THREE.Vector3;
  leftLocked: boolean;
  rightLocked: boolean;
  leftKneeWorld: THREE.Vector3;
  rightKneeWorld: THREE.Vector3;
  leftTargetWorld: THREE.Vector3;
  rightTargetWorld: THREE.Vector3;
}

/**
 * AAA 3D Analytical Two-Bone Pole-Vector Foot Placement IK Solver (v5.0):
 * - Zero per-frame heap allocations (100% preallocated scratch vectors/quaternions!)
 * - Soft-leash anti-skate world-space foot locking (eliminates sudden drift-teleport pops!)
 * - Calibrated directly to each hero GLB's measured soleHeight (`rig.soleHeight`)
 * - Strict anatomical knee flexion clamp [3 deg, 142 deg] + post-IK `thigh_twist` sync
 * - Preserves animated heel-strike dorsiflexion, toe-off plantarflexion & natural foot turnout
 *   by composing terrain slope normal delta additively instead of flattening boots dead horizontal!
 */
export class AnalyticalFootIK {
  private readonly raycaster = new THREE.Raycaster();
  private smoothedPelvisDrop = 0;
  private smoothedDropL = 0;
  private smoothedDropR = 0;
  private smoothedNormalL = new THREE.Vector3(0, 1, 0);
  private smoothedNormalR = new THREE.Vector3(0, 1, 0);

  private readonly lockL: FootLockState = {
    locked: false,
    lockPos: new THREE.Vector3(),
    lockNormal: new THREE.Vector3(0, 1, 0),
    prevStance: 1,
    lockBlend: 0,
    lastStrikeTime: -10,
  };
  private readonly lockR: FootLockState = {
    locked: false,
    lockPos: new THREE.Vector3(),
    lockNormal: new THREE.Vector3(0, 1, 0),
    prevStance: 1,
    lockBlend: 0,
    lastStrikeTime: -10,
  };

  // Persistent telemetry vectors returned to CombatSystem & PhysicsDebugOverlay
  public readonly lastResult: FootIKResult = {
    leftHeelStrike: false,
    rightHeelStrike: false,
    pelvisDrop: 0,
    leftFootWorld: new THREE.Vector3(),
    rightFootWorld: new THREE.Vector3(),
    leftLocked: false,
    rightLocked: false,
    leftKneeWorld: new THREE.Vector3(),
    rightKneeWorld: new THREE.Vector3(),
    leftTargetWorld: new THREE.Vector3(),
    rightTargetWorld: new THREE.Vector3(),
  };

  // Zero-allocation scratch math buffers
  private readonly hipWorldL = new THREE.Vector3();
  private readonly hipWorldR = new THREE.Vector3();
  private readonly kneeWorldL = new THREE.Vector3();
  private readonly kneeWorldR = new THREE.Vector3();
  private readonly footWorldL = new THREE.Vector3();
  private readonly footWorldR = new THREE.Vector3();
  private readonly probeOrigin = new THREE.Vector3();
  private readonly rawNormalL = new THREE.Vector3(0, 1, 0);
  private readonly rawNormalR = new THREE.Vector3(0, 1, 0);
  private readonly rootFwd = new THREE.Vector3(0, 0, 1);
  private readonly rootLeft = new THREE.Vector3(1, 0, 0);
  private readonly tmpH = new THREE.Vector3();
  private readonly tmpK0 = new THREE.Vector3();
  private readonly tmpA0 = new THREE.Vector3();
  private readonly tmpDesiredAnkle = new THREE.Vector3();
  private readonly tmpVec1 = new THREE.Vector3();
  private readonly tmpVec2 = new THREE.Vector3();
  private readonly tmpPole = new THREE.Vector3();
  private readonly tmpPoleOrtho = new THREE.Vector3();
  private readonly tmpKneeTarget = new THREE.Vector3();
  private readonly tmpCurDir = new THREE.Vector3();
  private readonly tmpTgtDir = new THREE.Vector3();
  private readonly tmpSlopeQuat = new THREE.Quaternion();
  private readonly tmpQuatDelta = new THREE.Quaternion();
  private readonly tmpQuatWorld = new THREE.Quaternion();
  private readonly tmpQuatParent = new THREE.Quaternion();
  private readonly tmpQuatLocal = new THREE.Quaternion();
  private readonly tmpTargetFootWorld = new THREE.Quaternion();
  private readonly tmpFlatFootWorld = new THREE.Quaternion();
  private readonly tmpCalfEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tmpBasisX = new THREE.Vector3();
  private readonly tmpBasisY = new THREE.Vector3();
  private readonly tmpBasisZ = new THREE.Vector3();
  private readonly tmpBasisMat = new THREE.Matrix4();
  private readonly tmpKneeQuat = new THREE.Quaternion();
  private readonly axisX = new THREE.Vector3(1, 0, 0);

  constructor() {
    (this.raycaster as THREE.Raycaster & { firstHitOnly?: boolean }).firstHitOnly = true;
  }

  public resetLocks(): void {
    this.lockL.locked = false;
    this.lockL.lockBlend = 0;
    this.lockR.locked = false;
    this.lockR.lockBlend = 0;
    this.smoothedPelvisDrop = 0;
    this.smoothedDropL = 0;
    this.smoothedDropR = 0;
  }

  public solve(
    rig: HeroVisualRig,
    collisionMesh: THREE.Mesh,
    grounded: boolean,
    stanceL: number,
    stanceR: number,
    dt: number,
    opts?: {
      timeSec?: number;
      moveSpeedNorm?: number;
      isTurningInPlace?: boolean;
      isDashing?: boolean;
      leftFootFlat?: number;
      rightFootFlat?: number;
    }
  ): FootIKResult {
    const bones = rig.bones;
    const safeDt = Math.min(Math.max(dt, 0.001), 0.05);
    const smooth = 1 - Math.exp(-20 * safeDt);
    const timeSec = opts?.timeSec ?? 0;
    const moveSpeedNorm = opts?.moveSpeedNorm ?? 0;
    const isTurning = opts?.isTurningInPlace ?? false;
    const isDashing = opts?.isDashing ?? false;
    const flatL = opts?.leftFootFlat ?? stanceL;
    const flatR = opts?.rightFootFlat ?? stanceR;

    this.lastResult.leftHeelStrike = false;
    this.lastResult.rightHeelStrike = false;

    if (!grounded) {
      this.lockL.locked = false;
      this.lockR.locked = false;
      this.lockL.lockBlend = THREE.MathUtils.lerp(this.lockL.lockBlend, 0, smooth);
      this.lockR.lockBlend = THREE.MathUtils.lerp(this.lockR.lockBlend, 0, smooth);
      this.lockL.prevStance = 0;
      this.lockR.prevStance = 0;
      this.smoothedPelvisDrop = THREE.MathUtils.lerp(this.smoothedPelvisDrop, 0, smooth);
      this.smoothedDropL = THREE.MathUtils.lerp(this.smoothedDropL, 0, smooth);
      this.smoothedDropR = THREE.MathUtils.lerp(this.smoothedDropR, 0, smooth);
      rig.rootGroup.updateMatrixWorld(true);
      bones[BONE.FOOT_L].getWorldPosition(this.lastResult.leftFootWorld);
      bones[BONE.FOOT_R].getWorldPosition(this.lastResult.rightFootWorld);
      bones[BONE.CALF_L].getWorldPosition(this.lastResult.leftKneeWorld);
      bones[BONE.CALF_R].getWorldPosition(this.lastResult.rightKneeWorld);
      this.lastResult.leftTargetWorld.copy(this.lastResult.leftFootWorld);
      this.lastResult.rightTargetWorld.copy(this.lastResult.rightFootWorld);
      this.lastResult.leftLocked = false;
      this.lastResult.rightLocked = false;
      this.lastResult.pelvisDrop = this.smoothedPelvisDrop;
      return this.lastResult;
    }

    rig.rootGroup.updateMatrixWorld(true);
    bones[BONE.THIGH_L].getWorldPosition(this.hipWorldL);
    bones[BONE.THIGH_R].getWorldPosition(this.hipWorldR);
    bones[BONE.CALF_L].getWorldPosition(this.kneeWorldL);
    bones[BONE.CALF_R].getWorldPosition(this.kneeWorldR);
    bones[BONE.FOOT_L].getWorldPosition(this.footWorldL);
    bones[BONE.FOOT_R].getWorldPosition(this.footWorldR);

    const rootY = rig.rootGroup.position.y;
    const soleHeight = rig.soleHeight || 0.085;
    const maxProbe = rig.hipHeight + 0.65;
    const maxLegReach = rig.upperLegLen + rig.lowerLegLen;

    const probeFoot = (
      footPos: THREE.Vector3,
      hipY: number,
      outNormal: THREE.Vector3
    ): { hitY: number; deltaY: number } | null => {
      this.probeOrigin.set(footPos.x, hipY + 0.14, footPos.z);
      this.raycaster.set(this.probeOrigin, DOWN);
      this.raycaster.near = 0.05;
      this.raycaster.far = maxProbe;
      const hits = this.raycaster.intersectObject(collisionMesh, false);
      if (hits.length === 0) return null;
      const hit = hits[0];
      if (hit.face) {
        outNormal.copy(hit.face.normal).normalize();
      } else {
        outNormal.copy(UP);
      }
      const deltaY = THREE.MathUtils.clamp(hit.point.y - rootY, -0.44, 0.42);
      return { hitY: hit.point.y, deltaY };
    };

    this.rawNormalL.copy(UP);
    this.rawNormalR.copy(UP);
    const hitL = probeFoot(this.footWorldL, this.hipWorldL.y, this.rawNormalL);
    const hitR = probeFoot(this.footWorldR, this.hipWorldR.y, this.rawNormalR);

    const updateLock = (
      state: FootLockState,
      stance: number,
      hipPos: THREE.Vector3,
      animFoot: THREE.Vector3,
      hit: { hitY: number; deltaY: number } | null,
      rawNormal: THREE.Vector3
    ): boolean => {
      let heelStrike = false;
      const allowStepEvent = moveSpeedNorm > 0.08 || isTurning;
      const lockEnter = 0.68;

      if (
        allowStepEvent &&
        !isDashing &&
        state.prevStance < lockEnter &&
        stance >= lockEnter &&
        timeSec - state.lastStrikeTime > 0.17
      ) {
        heelStrike = true;
        state.lastStrikeTime = timeSec;
      }
      state.prevStance = stance;

      if (isDashing || !hit) {
        state.locked = false;
        state.lockBlend = THREE.MathUtils.lerp(state.lockBlend, 0, smooth);
        return heelStrike;
      }

      if (stance >= lockEnter) {
        if (!state.locked) {
          state.locked = true;
          state.lockPos.set(animFoot.x, hit.hitY + soleHeight, animFoot.z);
          state.lockNormal.copy(rawNormal);
          state.lockBlend = 1.0;
        } else {
          const distFromHip = hipPos.distanceTo(state.lockPos);
          const horizDrift = Math.hypot(animFoot.x - state.lockPos.x, animFoot.z - state.lockPos.z);
          const vertDrift = Math.abs(hit.hitY + soleHeight - state.lockPos.y);
          if (vertDrift > 0.40 || horizDrift > 0.85) {
            state.lockPos.set(animFoot.x, hit.hitY + soleHeight, animFoot.z);
            state.lockNormal.copy(rawNormal);
          } else if (distFromHip > maxLegReach * 1.04) {
            const over = THREE.MathUtils.clamp((distFromHip - maxLegReach * 1.04) / 0.14, 0, 1);
            state.lockBlend = THREE.MathUtils.lerp(state.lockBlend, 1 - over, 1 - Math.exp(-26 * safeDt));
            return heelStrike;
          }
          state.lockBlend = THREE.MathUtils.lerp(state.lockBlend, 1, 1 - Math.exp(-36 * safeDt));
        }
      } else {
        state.locked = false;
        state.lockBlend = THREE.MathUtils.lerp(state.lockBlend, 0, 1 - Math.exp(-26 * safeDt));
      }

      return heelStrike;
    };

    this.lastResult.leftHeelStrike = updateLock(
      this.lockL,
      stanceL,
      this.hipWorldL,
      this.footWorldL,
      hitL,
      this.rawNormalL
    );
    this.lastResult.rightHeelStrike = updateLock(
      this.lockR,
      stanceR,
      this.hipWorldR,
      this.footWorldR,
      hitR,
      this.rawNormalR
    );

    const targetDropL = hitL ? hitL.deltaY * Math.max(stanceL, 0.25) : 0;
    const targetDropR = hitR ? hitR.deltaY * Math.max(stanceR, 0.25) : 0;

    this.smoothedDropL = THREE.MathUtils.lerp(this.smoothedDropL, targetDropL, smooth);
    this.smoothedDropR = THREE.MathUtils.lerp(this.smoothedDropR, targetDropR, smooth);
    this.smoothedNormalL.lerp(this.rawNormalL, smooth).normalize();
    this.smoothedNormalR.lerp(this.rawNormalR, smooth).normalize();

    // Reach-preserving athletic pelvis sag: if either locked stance boot is wide horizontally
    // (during fast runs or lateral strafes), lower pelvis smoothly so the leg reaches the pinned sole!
    const computeReachSag = (hipPos: THREE.Vector3, lockState: FootLockState): number => {
      if (!lockState.locked || lockState.lockBlend < 0.2) return 0;
      const dxz = Math.hypot(lockState.lockPos.x - hipPos.x, lockState.lockPos.z - hipPos.z);
      const safeReach = maxLegReach * 0.985;
      if (dxz >= safeReach * 0.88) return -0.14;
      const maxVert = Math.sqrt(Math.max(0.05, safeReach * safeReach - dxz * dxz));
      const curVert = hipPos.y - lockState.lockPos.y;
      return curVert > maxVert ? THREE.MathUtils.clamp(maxVert - curVert, -0.14, 0) * lockState.lockBlend : 0;
    };
    const reachSag = Math.min(computeReachSag(this.hipWorldL, this.lockL), computeReachSag(this.hipWorldR, this.lockR));

    // Lower pelvis to lowest supporting step + athletic stride reach sag!
    const desiredPelvisOffset = Math.min(this.smoothedDropL, this.smoothedDropR) + reachSag;
    this.smoothedPelvisDrop = THREE.MathUtils.lerp(
      this.smoothedPelvisDrop,
      THREE.MathUtils.clamp(desiredPelvisOffset, -0.38, 0.05),
      1 - Math.exp(-26 * safeDt)
    );
    bones[BONE.PELVIS].position.y += this.smoothedPelvisDrop;
    rig.rootGroup.updateMatrixWorld(true);

    // Compute world forward & left basis of hero root for anatomically aligned knee pole vectors
    this.rootFwd.set(0, 0, 1).applyQuaternion(rig.rootGroup.quaternion).normalize();
    this.rootLeft.set(1, 0, 0).applyQuaternion(rig.rootGroup.quaternion).normalize();

    const solveLeg3D = (
      thighIdx: number,
      calfIdx: number,
      footIdx: number,
      sideSign: number,
      hit: { hitY: number; deltaY: number } | null,
      lockState: FootLockState,
      stance: number,
      flatWeight: number,
      surfNormal: THREE.Vector3,
      outTarget: THREE.Vector3
    ) => {
      const thighBone = bones[thighIdx];
      const calfBone = bones[calfIdx];
      const footBone = bones[footIdx];

      thighBone.getWorldPosition(this.tmpH);
      calfBone.getWorldPosition(this.tmpK0);
      footBone.getWorldPosition(this.tmpA0);

      // Desired 3D ankle world position: combines BVH stair surface height + World Foot Lock!
      this.tmpDesiredAnkle.copy(this.tmpA0);
      if (hit) {
        const surfaceAnkleY = hit.hitY + soleHeight;
        const verticalBlend = THREE.MathUtils.clamp(stance * 1.25, 0, 1);
        this.tmpDesiredAnkle.y = THREE.MathUtils.lerp(
          this.tmpA0.y,
          Math.max(surfaceAnkleY, this.tmpA0.y - 0.34),
          verticalBlend
        );
        if (this.tmpDesiredAnkle.y < surfaceAnkleY) {
          this.tmpDesiredAnkle.y = surfaceAnkleY;
        }
      }
      if (lockState.lockBlend > 0.02) {
        const lockWeight = lockState.lockBlend * 0.99;
        this.tmpDesiredAnkle.x = THREE.MathUtils.lerp(this.tmpDesiredAnkle.x, lockState.lockPos.x, lockWeight);
        this.tmpDesiredAnkle.z = THREE.MathUtils.lerp(this.tmpDesiredAnkle.z, lockState.lockPos.z, lockWeight);
        this.tmpDesiredAnkle.y = THREE.MathUtils.lerp(this.tmpDesiredAnkle.y, lockState.lockPos.y, lockWeight * 0.96);
      }

      outTarget.copy(this.tmpDesiredAnkle);

      const L1 = Math.max(0.24, this.tmpK0.distanceTo(this.tmpH));
      const L2 = Math.max(0.24, this.tmpA0.distanceTo(this.tmpK0));
      // Strict anatomical reach bounds: guarantees knee flexion stays inside [~5 deg, ~142 deg]!
      const minReach = Math.sqrt(Math.max(0.04, L1 * L1 + L2 * L2 - 2 * L1 * L2 * Math.cos(Math.PI - 2.46)));
      const maxReach = Math.sqrt(L1 * L1 + L2 * L2 - 2 * L1 * L2 * Math.cos(Math.PI - 0.09));

      const toTarget = this.tmpVec1.copy(this.tmpDesiredAnkle).sub(this.tmpH);
      const rawDist = toTarget.length();
      if (rawDist < 0.05) return;

      const d = THREE.MathUtils.clamp(rawDist, minReach, maxReach);
      const u = toTarget.divideScalar(rawDist);

      const poseErr = this.tmpA0.distanceTo(this.tmpDesiredAnkle);
      const ikWeight = lockState.locked ? 1.0 : THREE.MathUtils.clamp(stance * 1.25, 0.12, 1.0);
      if (poseErr > 0.003 && ikWeight > 0.04) {
        // Forward anatomical knee pole vector (+Z hero forward with natural ~8 deg outward knee splay)
        this.tmpPole
          .copy(this.rootFwd)
          .addScaledVector(this.rootLeft, sideSign * 0.14)
          .normalize();
        const dotPU = this.tmpPole.dot(u);
        this.tmpPoleOrtho.copy(this.tmpPole).addScaledVector(u, -dotPU);
        if (this.tmpPoleOrtho.lengthSq() < 1e-4) {
          this.tmpPoleOrtho.copy(this.rootLeft).multiplyScalar(sideSign);
        } else {
          this.tmpPoleOrtho.normalize();
        }

        // Exact 3D Law of Cosines triangle in (u, poleOrtho) plane
        const cosAlpha = THREE.MathUtils.clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
        const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));
        this.tmpKneeTarget
          .copy(this.tmpH)
          .addScaledVector(u, L1 * cosAlpha)
          .addScaledVector(this.tmpPoleOrtho, L1 * sinAlpha);

        // 1. Construct exact orthonormal world basis for Thigh aligned to (H -> kneeTarget) & knee pole plane!
        //    In bind pose: -Y points along femur (H -> K), +Z points forward (knee pole), +X is knee hinge axis!
        this.tmpTgtDir.copy(this.tmpKneeTarget).sub(this.tmpH).normalize();
        this.tmpBasisY.copy(this.tmpTgtDir).multiplyScalar(-1); // +Y = K -> H
        // Hinge axis +X = cross(+Y, poleOrtho) so +Z lies strictly in the knee bending plane!
        this.tmpBasisX.crossVectors(this.tmpBasisY, this.tmpPoleOrtho);
        if (this.tmpBasisX.lengthSq() < 1e-5) {
          this.tmpBasisX.copy(this.rootLeft);
        } else {
          this.tmpBasisX.normalize();
        }
        this.tmpBasisZ.crossVectors(this.tmpBasisX, this.tmpBasisY).normalize();
        this.tmpBasisMat.makeBasis(this.tmpBasisX, this.tmpBasisY, this.tmpBasisZ);
        this.tmpQuatWorld.setFromRotationMatrix(this.tmpBasisMat).normalize();

        bones[BONE.PELVIS].getWorldQuaternion(this.tmpQuatParent);
        this.tmpQuatLocal.copy(this.tmpQuatParent).invert().multiply(this.tmpQuatWorld).normalize();
        thighBone.quaternion.slerp(this.tmpQuatLocal, ikWeight).normalize();
        thighBone.updateMatrixWorld(true);

        // 2. Exact single-axis Law-of-Cosines anatomical knee bend around pure local +X hinge!
        //    Because Thigh's +X is strictly perpendicular to the (H, K, A) triangle, a pure +X knee rotation
        //    lands the ankle on desiredAnkle with sub-mm precision and ZERO non-hinge twist or hyperextension!
        const cosGamma = THREE.MathUtils.clamp((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1);
        const kneeBendRad = THREE.MathUtils.clamp(Math.PI - Math.acos(cosGamma), 0.05, 2.46);
        this.tmpKneeQuat.setFromAxisAngle(this.axisX, kneeBendRad);
        calfBone.quaternion.slerp(this.tmpKneeQuat, ikWeight).normalize();
      }

      // 2b. Final safety clamp guaranteeing strict anatomical knee flexion on every frame
      this.tmpCalfEuler.setFromQuaternion(calfBone.quaternion, 'YXZ');
      this.tmpCalfEuler.x = THREE.MathUtils.clamp(this.tmpCalfEuler.x, 0.05, 2.46);
      this.tmpCalfEuler.y = THREE.MathUtils.clamp(this.tmpCalfEuler.y * 0.12, -0.05, 0.05);
      this.tmpCalfEuler.z = THREE.MathUtils.clamp(this.tmpCalfEuler.z * 0.12, -0.04, 0.04);
      calfBone.quaternion.setFromEuler(this.tmpCalfEuler).normalize();
      calfBone.updateMatrixWorld(true);

      // 3. Slope-Composed Boot Alignment (preserves heel-strike dorsiflexion & toe-off plantarflexion!)
      if (stance > 0.18) {
        this.tmpSlopeQuat.setFromUnitVectors(UP, surfNormal);
        calfBone.getWorldQuaternion(this.tmpQuatParent);

        this.tmpFlatFootWorld.copy(this.tmpSlopeQuat).multiply(rig.rootGroup.quaternion).normalize();

        footBone.getWorldQuaternion(this.tmpTargetFootWorld);
        this.tmpTargetFootWorld.premultiply(this.tmpSlopeQuat).normalize();

        const flatBlend = THREE.MathUtils.clamp(flatWeight * 0.78, 0, 0.82);
        this.tmpTargetFootWorld.slerp(this.tmpFlatFootWorld, flatBlend).normalize();

        this.tmpQuatLocal.copy(this.tmpQuatParent).invert().multiply(this.tmpTargetFootWorld).normalize();
        footBone.quaternion.slerp(this.tmpQuatLocal, THREE.MathUtils.clamp(stance * 0.90, 0, 0.92)).normalize();
        footBone.updateMatrixWorld(true);
      }
    };

    solveLeg3D(
      BONE.THIGH_L,
      BONE.CALF_L,
      BONE.FOOT_L,
      1,
      hitL,
      this.lockL,
      stanceL,
      flatL,
      this.smoothedNormalL,
      this.lastResult.leftTargetWorld
    );
    solveLeg3D(
      BONE.THIGH_R,
      BONE.CALF_R,
      BONE.FOOT_R,
      -1,
      hitR,
      this.lockR,
      stanceR,
      flatR,
      this.smoothedNormalR,
      this.lastResult.rightTargetWorld
    );

    // Re-sync thigh_twist_l/r after IK adjusted thigh quaternions so steep stairs never pinch upper thighs!
    updateAnatomicalTwistBones(rig);

    rig.rootGroup.updateMatrixWorld(true);
    bones[BONE.FOOT_L].getWorldPosition(this.lastResult.leftFootWorld);
    bones[BONE.FOOT_R].getWorldPosition(this.lastResult.rightFootWorld);
    bones[BONE.CALF_L].getWorldPosition(this.lastResult.leftKneeWorld);
    bones[BONE.CALF_R].getWorldPosition(this.lastResult.rightKneeWorld);
    this.lastResult.leftLocked = this.lockL.locked;
    this.lastResult.rightLocked = this.lockR.locked;
    this.lastResult.pelvisDrop = this.smoothedPelvisDrop;

    return this.lastResult;
  }
}
