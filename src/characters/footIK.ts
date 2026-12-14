import * as THREE from 'three';
import { BONE, HeroVisualRig } from './heroRig';

const DOWN = new THREE.Vector3(0, -1, 0);
const UP = new THREE.Vector3(0, 1, 0);

/**
 * Analytical Two-Bone Foot Placement IK Solver (Law of Cosines)
 *
 * Probing arena BVH directly beneath left/right ankles each grounded frame:
 * 1. Lowers pelvis smoothly toward min(leftHitDelta, rightHitDelta) so legs never hyper-extend on stairs/steps.
 * 2. Solves exact thigh/calf hinge angles analytically via Law of Cosines.
 * 3. Smoothly aligns ankle pitch & roll to terrain/stair surface slope normals.
 */
export class AnalyticalFootIK {
  private readonly raycaster = new THREE.Raycaster();
  private smoothedPelvisDrop = 0;
  private smoothedFootDropL = 0;
  private smoothedFootDropR = 0;
  private smoothedNormalL = new THREE.Vector3(0, 1, 0);
  private smoothedNormalR = new THREE.Vector3(0, 1, 0);

  // Reusable scratch vectors (zero per-frame GC allocation!)
  private readonly hipWorldL = new THREE.Vector3();
  private readonly hipWorldR = new THREE.Vector3();
  private readonly footWorldL = new THREE.Vector3();
  private readonly footWorldR = new THREE.Vector3();
  private readonly probeOrigin = new THREE.Vector3();
  private readonly localNormal = new THREE.Vector3();
  private readonly invRootQuat = new THREE.Quaternion();

  constructor() {
    (this.raycaster as THREE.Raycaster & { firstHitOnly?: boolean }).firstHitOnly = true;
  }

  public solve(
    rig: HeroVisualRig,
    collisionMesh: THREE.Mesh,
    grounded: boolean,
    stanceL: number,
    stanceR: number,
    dt: number
  ): void {
    const bones = rig.bones;
    const smooth = 1 - Math.exp(-18 * Math.min(dt, 0.05));

    if (!grounded) {
      this.smoothedPelvisDrop = THREE.MathUtils.lerp(this.smoothedPelvisDrop, 0, smooth);
      this.smoothedFootDropL = THREE.MathUtils.lerp(this.smoothedFootDropL, 0, smooth);
      this.smoothedFootDropR = THREE.MathUtils.lerp(this.smoothedFootDropR, 0, smooth);
      return;
    }

    rig.rootGroup.updateMatrixWorld(true);
    bones[BONE.THIGH_L].getWorldPosition(this.hipWorldL);
    bones[BONE.THIGH_R].getWorldPosition(this.hipWorldR);
    bones[BONE.FOOT_L].getWorldPosition(this.footWorldL);
    bones[BONE.FOOT_R].getWorldPosition(this.footWorldR);

    const rootY = rig.rootGroup.position.y;
    const soleHeight = 0.075;
    const maxProbe = rig.hipHeight + 0.55;

    const probeFoot = (
      footPos: THREE.Vector3,
      hipY: number,
      outNormal: THREE.Vector3
    ): number | null => {
      this.probeOrigin.set(footPos.x, hipY + 0.08, footPos.z);
      this.raycaster.set(this.probeOrigin, DOWN);
      this.raycaster.near = 0.05;
      this.raycaster.far = maxProbe;
      const hits = this.raycaster.intersectObject(collisionMesh, false);
      if (hits.length === 0) return null;
      const hit = hits[0];
      if (hit.face) {
        outNormal.copy(hit.face.normal);
      } else {
        outNormal.copy(UP);
      }
      // Delta relative to hero ground rootY
      return THREE.MathUtils.clamp(hit.point.y - rootY, -0.38, 0.36);
    };

    const rawNormalL = new THREE.Vector3(0, 1, 0);
    const rawNormalR = new THREE.Vector3(0, 1, 0);
    const deltaL = probeFoot(this.footWorldL, this.hipWorldL.y, rawNormalL);
    const deltaR = probeFoot(this.footWorldR, this.hipWorldR.y, rawNormalR);

    const targetDropL = deltaL !== null ? deltaL * stanceL : 0;
    const targetDropR = deltaR !== null ? deltaR * stanceR : 0;

    this.smoothedFootDropL = THREE.MathUtils.lerp(this.smoothedFootDropL, targetDropL, smooth);
    this.smoothedFootDropR = THREE.MathUtils.lerp(this.smoothedFootDropR, targetDropR, smooth);
    this.smoothedNormalL.lerp(rawNormalL, smooth).normalize();
    this.smoothedNormalR.lerp(rawNormalR, smooth).normalize();

    // Lower pelvis to lowest supporting foot so neither leg ever stretches unnaturally on stairs!
    const desiredPelvisOffset = Math.min(this.smoothedFootDropL, this.smoothedFootDropR);
    this.smoothedPelvisDrop = THREE.MathUtils.lerp(
      this.smoothedPelvisDrop,
      THREE.MathUtils.clamp(desiredPelvisOffset, -0.32, 0.06),
      smooth
    );
    bones[BONE.PELVIS].position.y += this.smoothedPelvisDrop;

    // Solve Law of Cosines knee bend for any foot elevated above the lowered pelvis baseline!
    const L1 = rig.upperLegLen;
    const L2 = rig.lowerLegLen;
    const fullReach = L1 + L2 - 0.015;

    const applyLegIK = (
      thighIdx: number,
      calfIdx: number,
      footIdx: number,
      footDeltaY: number,
      stance: number,
      surfNormal: THREE.Vector3
    ) => {
      // Elevation of this foot relative to pelvis drop
      const liftNeeded = footDeltaY - this.smoothedPelvisDrop;
      if (liftNeeded > 0.015 && stance > 0.15) {
        const targetDist = THREE.MathUtils.clamp(
          fullReach - liftNeeded * 0.92,
          Math.abs(L1 - L2) + 0.08,
          fullReach
        );
        const cosKnee = THREE.MathUtils.clamp(
          (L1 * L1 + L2 * L2 - targetDist * targetDist) / (2 * L1 * L2),
          -1,
          1
        );
        const solvedKnee = Math.PI - Math.acos(cosKnee);
        const cosHip = THREE.MathUtils.clamp(
          (L1 * L1 + targetDist * targetDist - L2 * L2) / (2 * L1 * targetDist),
          -1,
          1
        );
        const solvedHipFlex = -Math.acos(cosHip);

        const blend = THREE.MathUtils.clamp(stance, 0, 1);
        bones[thighIdx].rotation.x = THREE.MathUtils.lerp(
          bones[thighIdx].rotation.x,
          bones[thighIdx].rotation.x + solvedHipFlex * 0.78,
          blend
        );
        bones[calfIdx].rotation.x = THREE.MathUtils.lerp(
          bones[calfIdx].rotation.x,
          Math.max(bones[calfIdx].rotation.x, solvedKnee * 0.92),
          blend
        );
        // Counter-pitch ankle so boot stays flat on step!
        bones[footIdx].rotation.x = THREE.MathUtils.lerp(
          bones[footIdx].rotation.x,
          -(bones[thighIdx].rotation.x + bones[calfIdx].rotation.x) * 0.72,
          blend
        );
      }

      // Slope normal alignment (ankle pitch & roll matching ramps/stairs)
      if (stance > 0.25 && soleHeight > 0) {
        this.invRootQuat.copy(rig.rootGroup.quaternion).invert();
        this.localNormal.copy(surfNormal).applyQuaternion(this.invRootQuat);
        const slopePitch = Math.atan2(this.localNormal.z, Math.max(0.2, this.localNormal.y));
        const slopeRoll = -Math.atan2(this.localNormal.x, Math.max(0.2, this.localNormal.y));
        bones[footIdx].rotation.x += THREE.MathUtils.clamp(slopePitch, -0.45, 0.45) * stance * 0.65;
        bones[footIdx].rotation.z += THREE.MathUtils.clamp(slopeRoll, -0.35, 0.35) * stance * 0.65;
      }
    };

    applyLegIK(BONE.THIGH_L, BONE.CALF_L, BONE.FOOT_L, this.smoothedFootDropL, stanceL, this.smoothedNormalL);
    applyLegIK(BONE.THIGH_R, BONE.CALF_R, BONE.FOOT_R, this.smoothedFootDropR, stanceR, this.smoothedNormalR);
  }
}
