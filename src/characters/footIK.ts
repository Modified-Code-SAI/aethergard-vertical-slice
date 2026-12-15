import * as THREE from 'three';
import { BONE, HeroVisualRig } from './heroRig';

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
 * AAA 3D Analytical Two-Bone Pole-Vector Foot Placement IK Solver
 * with World-Space Anti-Skate Foot-Locking & Exact Heel-Strike Event Emission.
 *
 * Every grounded frame:
 * 1. Raycasts arena BVH directly beneath left & right ankles (stairs, dais rings, flagstones).
 * 2. Detects exact gait heel-strike transitions -> emits leftHeelStrike / rightHeelStrike for 1:1 synced Foley!
 * 3. Pins stance boots in 3D world space (Anti-Skate Foot-Locking) with safe reach release on dashes/blinks.
 * 4. Lowers pelvis smoothly toward min(deltaL, deltaR) so legs never hyper-extend on staircases.
 * 5. Solves true 3D Law-of-Cosines Hip -> Knee (with forward anatomical Pole Vector) -> Ankle quaternions!
 * 6. Aligns ankle pitch & roll to exact BVH triangle surface normals so soles sit flat on every stair tread.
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
  private readonly tmpVec1 = new THREE.Vector3();
  private readonly tmpVec2 = new THREE.Vector3();
  private readonly tmpPole = new THREE.Vector3();
  private readonly tmpPoleOrtho = new THREE.Vector3();
  private readonly tmpKneeTarget = new THREE.Vector3();
  private readonly tmpCurDir = new THREE.Vector3();
  private readonly tmpTgtDir = new THREE.Vector3();
  private readonly tmpLocalNormal = new THREE.Vector3();
  private readonly tmpQuatDelta = new THREE.Quaternion();
  private readonly tmpQuatWorld = new THREE.Quaternion();
  private readonly tmpQuatParent = new THREE.Quaternion();
  private readonly tmpQuatLocal = new THREE.Quaternion();
  private readonly tmpInvRootQuat = new THREE.Quaternion();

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
    }
  ): FootIKResult {
    const bones = rig.bones;
    const safeDt = Math.min(Math.max(dt, 0.001), 0.05);
    const smooth = 1 - Math.exp(-20 * safeDt);
    const timeSec = opts?.timeSec ?? 0;
    const moveSpeedNorm = opts?.moveSpeedNorm ?? 0;
    const isTurning = opts?.isTurningInPlace ?? false;
    const isDashing = opts?.isDashing ?? false;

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
    const soleHeight = 0.085;
    const maxProbe = rig.hipHeight + 0.65;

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
      animFoot: THREE.Vector3,
      hit: { hitY: number; deltaY: number } | null,
      rawNormal: THREE.Vector3
    ): boolean => {
      let heelStrike = false;
      const allowStepEvent = moveSpeedNorm > 0.14 || isTurning;

      // Heel-strike transition detection (synced 1:1 to animation stance phase!)
      if (
        allowStepEvent &&
        !isDashing &&
        state.prevStance < 0.72 &&
        stance >= 0.72 &&
        timeSec - state.lastStrikeTime > 0.19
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

      if (stance >= 0.72) {
        if (!state.locked) {
          state.locked = true;
          state.lockPos.set(animFoot.x, hit.hitY + soleHeight, animFoot.z);
          state.lockNormal.copy(rawNormal);
        } else {
          // Release immediately if rapid sprint/knockback/teleport pulled hero away from lock point
          const horizDrift = Math.hypot(animFoot.x - state.lockPos.x, animFoot.z - state.lockPos.z);
          const vertDrift = Math.abs(hit.hitY + soleHeight - state.lockPos.y);
          if (horizDrift > 0.36 || vertDrift > 0.42) {
            state.lockPos.set(animFoot.x, hit.hitY + soleHeight, animFoot.z);
            state.lockNormal.copy(rawNormal);
          }
        }
        state.lockBlend = THREE.MathUtils.lerp(state.lockBlend, 1, 1 - Math.exp(-26 * safeDt));
      } else {
        state.locked = false;
        state.lockBlend = THREE.MathUtils.lerp(state.lockBlend, 0, 1 - Math.exp(-22 * safeDt));
      }

      return heelStrike;
    };

    this.lastResult.leftHeelStrike = updateLock(this.lockL, stanceL, this.footWorldL, hitL, this.rawNormalL);
    this.lastResult.rightHeelStrike = updateLock(this.lockR, stanceR, this.footWorldR, hitR, this.rawNormalR);

    const targetDropL = hitL ? hitL.deltaY * Math.max(stanceL, 0.25) : 0;
    const targetDropR = hitR ? hitR.deltaY * Math.max(stanceR, 0.25) : 0;

    this.smoothedDropL = THREE.MathUtils.lerp(this.smoothedDropL, targetDropL, smooth);
    this.smoothedDropR = THREE.MathUtils.lerp(this.smoothedDropR, targetDropR, smooth);
    this.smoothedNormalL.lerp(this.rawNormalL, smooth).normalize();
    this.smoothedNormalR.lerp(this.rawNormalR, smooth).normalize();

    // Lower pelvis to lowest supporting step so neither leg hyper-extends on staircases!
    const desiredPelvisOffset = Math.min(this.smoothedDropL, this.smoothedDropR);
    this.smoothedPelvisDrop = THREE.MathUtils.lerp(
      this.smoothedPelvisDrop,
      THREE.MathUtils.clamp(desiredPelvisOffset, -0.36, 0.05),
      smooth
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
      sideSign: number, // +1 left, -1 right
      hit: { hitY: number; deltaY: number } | null,
      lockState: FootLockState,
      stance: number,
      surfNormal: THREE.Vector3,
      outTarget: THREE.Vector3
    ) => {
      const thighBone = bones[thighIdx];
      const calfBone = bones[calfIdx];
      const footBone = bones[footIdx];

      const H = new THREE.Vector3();
      const K0 = new THREE.Vector3();
      const A0 = new THREE.Vector3();
      thighBone.getWorldPosition(H);
      calfBone.getWorldPosition(K0);
      footBone.getWorldPosition(A0);

      // Desired 3D ankle world position: combines BVH stair surface height + Anti-Skate World Foot Lock!
      const desiredAnkle = A0.clone();
      if (hit) {
        const surfaceAnkleY = hit.hitY + soleHeight;
        // Blend cleanly toward exact surface height while grounded in stance, keeping swing foot clear of steps
        const verticalBlend = THREE.MathUtils.clamp(stance * 1.15, 0, 1);
        desiredAnkle.y = THREE.MathUtils.lerp(A0.y, Math.max(surfaceAnkleY, A0.y - 0.34), verticalBlend);
        // Never allow boot to sink below stairs/floor!
        if (desiredAnkle.y < surfaceAnkleY) {
          desiredAnkle.y = surfaceAnkleY;
        }
      }
      if (lockState.lockBlend > 0.02) {
        const lockWeight = lockState.lockBlend * (moveSpeedNorm > 0.05 || isTurning ? 0.78 : 0.92);
        desiredAnkle.x = THREE.MathUtils.lerp(desiredAnkle.x, lockState.lockPos.x, lockWeight);
        desiredAnkle.z = THREE.MathUtils.lerp(desiredAnkle.z, lockState.lockPos.z, lockWeight);
        desiredAnkle.y = THREE.MathUtils.lerp(desiredAnkle.y, lockState.lockPos.y, lockWeight * 0.85);
      }

      outTarget.copy(desiredAnkle);

      const L1 = Math.max(0.22, K0.distanceTo(H));
      const L2 = Math.max(0.22, A0.distanceTo(K0));
      const minReach = Math.abs(L1 - L2) + 0.05;
      const maxReach = L1 + L2 - 0.012;

      const toTarget = this.tmpVec1.copy(desiredAnkle).sub(H);
      const rawDist = toTarget.length();
      if (rawDist < 0.05) return;

      const d = THREE.MathUtils.clamp(rawDist, minReach, maxReach);
      const u = toTarget.divideScalar(rawDist);

      // Only solve 3D IK when ankle meaningfully deviates from animated pose (> 6 mm)
      const poseErr = A0.distanceTo(desiredAnkle);
      const ikWeight = THREE.MathUtils.clamp(stance * 1.12, 0.15, 1.0);
      if (poseErr > 0.006 && ikWeight > 0.05) {
        // Forward anatomical knee pole vector (+Z hero forward with natural 8 deg outward knee splay)
        this.tmpPole
          .copy(this.rootFwd)
          .addScaledVector(this.rootLeft, sideSign * 0.14)
          .normalize();
        // Project pole orthogonal to Hip->Ankle axis u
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
          .copy(H)
          .addScaledVector(u, L1 * cosAlpha)
          .addScaledVector(this.tmpPoleOrtho, L1 * sinAlpha);

        // 1. Rotate Thigh via world-space shortest-arc swing (zero Euler gimbal ambiguity!)
        this.tmpCurDir.copy(K0).sub(H).normalize();
        this.tmpTgtDir.copy(this.tmpKneeTarget).sub(H).normalize();
        this.tmpQuatDelta.setFromUnitVectors(this.tmpCurDir, this.tmpTgtDir);

        thighBone.getWorldQuaternion(this.tmpQuatWorld);
        bones[BONE.PELVIS].getWorldQuaternion(this.tmpQuatParent);
        this.tmpQuatWorld.premultiply(this.tmpQuatDelta).normalize();
        this.tmpQuatLocal.copy(this.tmpQuatParent).invert().multiply(this.tmpQuatWorld).normalize();
        thighBone.quaternion.slerp(this.tmpQuatLocal, ikWeight).normalize();
        thighBone.updateMatrixWorld(true);

        // 2. Re-sample actual Knee & Ankle world points after thigh solve, then swing Calf to exact ankle!
        calfBone.getWorldPosition(this.tmpVec2); // K1
        footBone.getWorldPosition(A0); // A1
        this.tmpCurDir.copy(A0).sub(this.tmpVec2).normalize();
        this.tmpTgtDir.copy(desiredAnkle).sub(this.tmpVec2);
        if (this.tmpTgtDir.lengthSq() > 1e-4) {
          this.tmpTgtDir.normalize();
          this.tmpQuatDelta.setFromUnitVectors(this.tmpCurDir, this.tmpTgtDir);
          calfBone.getWorldQuaternion(this.tmpQuatWorld);
          thighBone.getWorldQuaternion(this.tmpQuatParent);
          this.tmpQuatWorld.premultiply(this.tmpQuatDelta).normalize();
          this.tmpQuatLocal.copy(this.tmpQuatParent).invert().multiply(this.tmpQuatWorld).normalize();
          calfBone.quaternion.slerp(this.tmpQuatLocal, ikWeight).normalize();
          calfBone.updateMatrixWorld(true);
        }
      }

      // 3. Level boot sole cleanly to BVH surface slope normal (stairs / ramps / dais rings!)
      if (stance > 0.25) {
        this.tmpInvRootQuat.copy(rig.rootGroup.quaternion).invert();
        this.tmpLocalNormal.copy(surfNormal).applyQuaternion(this.tmpInvRootQuat).normalize();
        const slopePitch = THREE.MathUtils.clamp(
          Math.atan2(this.tmpLocalNormal.z, Math.max(0.25, this.tmpLocalNormal.y)),
          -0.46,
          0.46
        );
        const slopeRoll = THREE.MathUtils.clamp(
          -Math.atan2(this.tmpLocalNormal.x, Math.max(0.25, this.tmpLocalNormal.y)),
          -0.36,
          0.36
        );
        // Counter-rotate calf world tilt so boot stays parallel to the flagstone tread!
        calfBone.getWorldQuaternion(this.tmpQuatParent);
        const targetFootWorld = rig.rootGroup.quaternion
          .clone()
          .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(slopePitch, 0, slopeRoll, 'YXZ')));
        this.tmpQuatLocal.copy(this.tmpQuatParent).invert().multiply(targetFootWorld).normalize();
        footBone.quaternion.slerp(this.tmpQuatLocal, THREE.MathUtils.clamp(stance * 0.82, 0, 0.88)).normalize();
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
      this.smoothedNormalR,
      this.lastResult.rightTargetWorld
    );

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
