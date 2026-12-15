import * as THREE from 'three';
import { PhysicsWorld } from '../physics/physicsWorld';
import { HeroId } from '../types/game';
import { BONE, HeroVisualRig } from './heroRig';

interface Spring1D {
  x: number;
  v: number;
}

export interface BodyCollisionCapsule {
  a: THREE.Vector3;
  b: THREE.Vector3;
  radius: number;
}

export interface SecondaryGearSway {
  pitch: number;
  roll: number;
  bounce: number;
}

function stepSpring(s: Spring1D, target: number, omega: number, zeta: number, dt: number): number {
  const acc = -omega * omega * (s.x - target) - 2 * zeta * omega * s.v;
  s.v += acc * dt;
  s.x += s.v * dt;
  return s.x;
}

const DOWN_Y = new THREE.Vector3(0, -1, 0);
const CAPE_BONES = [BONE.CAPE_1, BONE.CAPE_2, BONE.CAPE_3, BONE.CAPE_4] as const;

/**
 * World-Space Position-Based Dynamics (PBD / Verlet) Cloth & Secondary Gear Physics Solver (v5.0):
 * - 5-node world-space Verlet chain supporting BOTH Templar's shoulder-clasp crimson cape AND
 *   Aetherweaver's pelvis-anchored flowing rear battle-coat!
 * - 6 live anatomical body-capsule self-collision constraints (Torso, Pelvis, Thigh L/R, Calf L/R)
 *   preventing cloth hems from ever slicing through back armor, thighs, or boots!
 * - Bind-pose rest-direction alignment (`rig.capeRestDirs`) eliminating rest-pose shoulder kinks.
 * - Full external force-field coupling (Citadel breeze + radial spell blasts + Singularity vortex).
 * - Damped secondary gear inertia (Templar wings + Aetherweaver crystals & astrolabe halo)
 *   + critically damped directional hit-flinch additive spine impulses.
 */
export class SecondarySpringPhysics {
  public readonly clothNodes: THREE.Vector3[] = [];
  private readonly prevNodes: THREE.Vector3[] = [];
  private readonly segLengths: number[] = [0.28, 0.28, 0.28, 0.26];
  private clothInitialized = false;

  // 6 live anatomical body collision capsules (Torso, Pelvis, Thigh L/R, Calf L/R)
  public readonly bodyCapsules: BodyCollisionCapsule[] = [
    { a: new THREE.Vector3(), b: new THREE.Vector3(), radius: 0.215 }, // 0: Torso
    { a: new THREE.Vector3(), b: new THREE.Vector3(), radius: 0.205 }, // 1: Pelvis
    { a: new THREE.Vector3(), b: new THREE.Vector3(), radius: 0.140 }, // 2: Left Thigh
    { a: new THREE.Vector3(), b: new THREE.Vector3(), radius: 0.140 }, // 3: Right Thigh
    { a: new THREE.Vector3(), b: new THREE.Vector3(), radius: 0.108 }, // 4: Left Calf
    { a: new THREE.Vector3(), b: new THREE.Vector3(), radius: 0.108 }, // 5: Right Calf
  ];
  public minCapsuleClearance = 1.0;

  // Critically damped directional hit-flinch spine springs
  private readonly flinchPitch: Spring1D = { x: 0, v: 0 };
  private readonly flinchRoll: Spring1D = { x: 0, v: 0 };
  private readonly flinchQuat = new THREE.Quaternion();
  private readonly flinchEuler = new THREE.Euler(0, 0, 0, 'YXZ');

  // Physics-driven secondary gear sway springs (wings, floating crystals, astrolabe halo)
  private readonly gearPitch: Spring1D = { x: 0, v: 0 };
  private readonly gearRoll: Spring1D = { x: 0, v: 0 };
  private readonly gearBounce: Spring1D = { x: 0, v: 0 };
  public readonly gearSway: SecondaryGearSway = { pitch: 0, roll: 0, bounce: 0 };

  // Scratch vectors (zero per-frame heap allocation)
  private readonly tmpAnchor = new THREE.Vector3();
  private readonly tmpBackDir = new THREE.Vector3();
  private readonly tmpHeroFwd = new THREE.Vector3();
  private readonly tmpFieldAccel = new THREE.Vector3();
  private readonly tmpAccel = new THREE.Vector3();
  private readonly tmpDiff = new THREE.Vector3();
  private readonly tmpClosest = new THREE.Vector3();
  private readonly tmpAB = new THREE.Vector3();
  private readonly tmpAP = new THREE.Vector3();
  private readonly tmpLocalDir = new THREE.Vector3();
  private readonly tmpParentQuat = new THREE.Quaternion();
  private readonly tmpInvParentQuat = new THREE.Quaternion();
  private readonly tmpBoneQuat = new THREE.Quaternion();

  constructor() {
    for (let i = 0; i < 5; i++) {
      this.clothNodes.push(new THREE.Vector3());
      this.prevNodes.push(new THREE.Vector3());
    }
  }

  public triggerHitFlinch(localDirX: number, localDirZ: number, intensity = 1.0): void {
    this.flinchPitch.v += -localDirZ * 6.5 * intensity;
    this.flinchRoll.v += localDirX * 5.0 * intensity;
  }

  public resetClothToRig(rig: HeroVisualRig): void {
    rig.rootGroup.updateMatrixWorld(true);
    const bones = rig.bones;

    for (let i = 0; i < 3; i++) {
      const len = bones[CAPE_BONES[i + 1]].position.length();
      this.segLengths[i] = len > 0.08 ? len : 0.26;
    }
    this.segLengths[3] = this.segLengths[2];

    bones[BONE.CAPE_1].getWorldPosition(this.tmpAnchor);
    this.tmpHeroFwd.set(0, 0, 1).applyQuaternion(rig.rootGroup.quaternion).normalize();
    this.tmpBackDir.copy(this.tmpHeroFwd).multiplyScalar(-1);

    this.clothNodes[0].copy(this.tmpAnchor);
    this.prevNodes[0].copy(this.tmpAnchor);
    let cumDown = 0;
    for (let i = 1; i <= 4; i++) {
      cumDown += this.segLengths[i - 1];
      this.clothNodes[i]
        .copy(this.tmpAnchor)
        .addScaledVector(DOWN_Y, cumDown * 0.96)
        .addScaledVector(this.tmpBackDir, 0.05 + i * 0.035);
      this.prevNodes[i].copy(this.clothNodes[i]);
    }
    this.clothInitialized = true;
  }

  public update(
    rig: HeroVisualRig,
    dt: number,
    timeSec: number,
    localVx: number,
    localVy: number,
    localVz: number,
    yawRate: number,
    opts?: {
      heroId?: HeroId;
      isDead?: boolean;
      physics?: PhysicsWorld;
      worldVx?: number;
      worldVz?: number;
    }
  ): SecondaryGearSway {
    const safeDt = Math.min(Math.max(dt, 0.001), 0.033);
    const bones = rig.bones;
    const isDead = opts?.isDead ?? false;
    const isTemplar = (opts?.heroId ?? 'templar') === 'templar';
    const physics = opts?.physics;

    // 1. Critically damped hit-flinch spine impulse (live heroes only)
    if (!isDead) {
      const fPitch = THREE.MathUtils.clamp(stepSpring(this.flinchPitch, 0, 18, 0.65, safeDt), -0.34, 0.34);
      const fRoll = THREE.MathUtils.clamp(stepSpring(this.flinchRoll, 0, 16, 0.68, safeDt), -0.30, 0.30);
      if (Math.abs(fPitch) > 1e-4 || Math.abs(fRoll) > 1e-4) {
        this.flinchEuler.set(fPitch * 0.52, 0, fRoll * 0.52, 'YXZ');
        this.flinchQuat.setFromEuler(this.flinchEuler);
        bones[BONE.SPINE_2].quaternion.multiply(this.flinchQuat).normalize();

        this.flinchEuler.set(fPitch * 0.42, 0, fRoll * 0.42, 'YXZ');
        this.flinchQuat.setFromEuler(this.flinchEuler);
        bones[BONE.SPINE_3].quaternion.multiply(this.flinchQuat).normalize();
      }
    }

    // 2. Secondary armor / arcane gear inertia
    const tgtPitch = THREE.MathUtils.clamp(localVz * 0.095, -0.55, 0.85);
    const tgtRoll = THREE.MathUtils.clamp(yawRate * 0.11 + localVx * 0.06, -0.65, 0.65);
    const tgtBounce = THREE.MathUtils.clamp(-localVy * 0.085, -0.65, 0.75);
    this.gearSway.pitch = THREE.MathUtils.clamp(stepSpring(this.gearPitch, tgtPitch, 11.5, 0.64, safeDt), -0.8, 1.0);
    this.gearSway.roll = THREE.MathUtils.clamp(stepSpring(this.gearRoll, tgtRoll, 11.0, 0.62, safeDt), -0.85, 0.85);
    this.gearSway.bounce = THREE.MathUtils.clamp(stepSpring(this.gearBounce, tgtBounce, 12.5, 0.58, safeDt), -0.85, 0.95);

    // 3. World-space PBD / Verlet cloth simulation + 6 live anatomical body capsules
    rig.rootGroup.updateMatrixWorld(true);
    bones[BONE.CAPE_1].getWorldPosition(this.tmpAnchor);

    if (!this.clothInitialized || this.clothNodes[0].distanceToSquared(this.tmpAnchor) > 3.6) {
      this.resetClothToRig(rig);
    }

    const rScale = isTemplar ? 1.0 : 0.80;
    bones[BONE.SPINE_1].getWorldPosition(this.bodyCapsules[0].a);
    bones[BONE.SPINE_3].getWorldPosition(this.bodyCapsules[0].b);
    this.bodyCapsules[0].radius = 0.215 * rScale;

    bones[BONE.PELVIS].getWorldPosition(this.bodyCapsules[1].a);
    this.bodyCapsules[1].a.y -= 0.04;
    bones[BONE.SPINE_1].getWorldPosition(this.bodyCapsules[1].b);
    this.bodyCapsules[1].radius = (isTemplar ? 0.21 : 0.145);

    bones[BONE.THIGH_L].getWorldPosition(this.bodyCapsules[2].a);
    bones[BONE.CALF_L].getWorldPosition(this.bodyCapsules[2].b);
    this.bodyCapsules[2].radius = (isTemplar ? 0.145 : 0.105);

    bones[BONE.THIGH_R].getWorldPosition(this.bodyCapsules[3].a);
    bones[BONE.CALF_R].getWorldPosition(this.bodyCapsules[3].b);
    this.bodyCapsules[3].radius = (isTemplar ? 0.145 : 0.105);

    bones[BONE.CALF_L].getWorldPosition(this.bodyCapsules[4].a);
    bones[BONE.FOOT_L].getWorldPosition(this.bodyCapsules[4].b);
    this.bodyCapsules[4].radius = (isTemplar ? 0.112 : 0.082);

    bones[BONE.CALF_R].getWorldPosition(this.bodyCapsules[5].a);
    bones[BONE.FOOT_R].getWorldPosition(this.bodyCapsules[5].b);
    this.bodyCapsules[5].radius = (isTemplar ? 0.112 : 0.082);

    // Read actual parent orientation of CAPE_1 (SPINE_3 on Templar, PELVIS on Aetherweaver coat!)
    const capeParent = bones[BONE.CAPE_1].parent ?? bones[BONE.SPINE_3];
    capeParent.getWorldQuaternion(this.tmpParentQuat);
    this.tmpHeroFwd.set(0, 0, 1).applyQuaternion(this.tmpParentQuat).normalize();
    this.tmpBackDir.copy(this.tmpHeroFwd).multiplyScalar(-1);

    this.prevNodes[0].copy(this.clothNodes[0]);
    this.clothNodes[0].copy(this.tmpAnchor);

    const worldVx = opts?.worldVx ?? 0;
    const worldVz = opts?.worldVz ?? 0;
    const damping = isDead ? 0.91 : isTemplar ? 0.955 : 0.935;
    const dtSq = safeDt * safeDt;
    const coatForceScale = isTemplar ? 1.0 : 0.58; // Keep Aetherweaver's sculpted coat graceful & controlled

    for (let i = 1; i <= 4; i++) {
      const cur = this.clothNodes[i];
      const prev = this.prevNodes[i];

      const vx = (cur.x - prev.x) * damping;
      const vy = (cur.y - prev.y) * damping;
      const vz = (cur.z - prev.z) * damping;
      prev.copy(cur);

      const gust = Math.sin(timeSec * 2.5 - i * 0.95) * 1.10 + Math.cos(timeSec * 4.3 - i * 1.3) * 0.50;
      const flutter = Math.sin(timeSec * 5.8 - i * 1.45) * (0.48 + Math.min(Math.hypot(worldVx, worldVz) * 0.22, 2.1));

      this.tmpAccel.set(
        (0.50 + gust * 0.42 - worldVx * 0.40 + this.tmpBackDir.x * (1.25 + flutter * 0.32)) * coatForceScale,
        -9.81 + Math.max(0, -localVy * 0.42) * coatForceScale,
        (-0.32 + gust * 0.32 - worldVz * 0.40 + this.tmpBackDir.z * (1.25 + flutter * 0.32)) * coatForceScale
      );

      if (physics) {
        physics.sampleForceFieldAt(cur, this.tmpFieldAccel);
        this.tmpAccel.addScaledVector(this.tmpFieldAccel, coatForceScale);
      }

      if (!isDead && Math.abs(yawRate) > 0.1) {
        const sideX = -this.tmpHeroFwd.z;
        const sideZ = this.tmpHeroFwd.x;
        const whip = THREE.MathUtils.clamp(yawRate * 1.05, -5.0, 5.0) * (0.35 + i * 0.20) * coatForceScale;
        this.tmpAccel.x += sideX * whip;
        this.tmpAccel.z += sideZ * whip;
      }

      cur.x += vx + this.tmpAccel.x * dtSq;
      cur.y += vy + this.tmpAccel.y * dtSq;
      cur.z += vz + this.tmpAccel.z * dtSq;
    }

    const heroGroundY = physics
      ? physics.sampleGroundHeight(this.tmpAnchor.x, this.tmpAnchor.z, this.tmpAnchor.y + 0.5)
      : rig.rootGroup.position.y;

    const firstActiveCap = isTemplar ? 0 : 1; // Pelvis-anchored mage coat only collides against pelvis/thighs/calves
    const bendStiffness = isTemplar ? 0.24 : 0.34;

    for (let iter = 0; iter < 4; iter++) {
      this.clothNodes[0].copy(this.tmpAnchor);

      // A. Distance constraints along P0 -> P4
      for (let i = 0; i < 4; i++) {
        const a = this.clothNodes[i];
        const b = this.clothNodes[i + 1];
        this.tmpDiff.copy(b).sub(a);
        const dist = this.tmpDiff.length();
        if (dist < 1e-5) {
          b.copy(a).addScaledVector(DOWN_Y, this.segLengths[i]);
          continue;
        }
        const err = (dist - this.segLengths[i]) / dist;
        if (i === 0) {
          b.addScaledVector(this.tmpDiff, -err);
        } else {
          a.addScaledVector(this.tmpDiff, err * 0.16);
          b.addScaledVector(this.tmpDiff, -err * 0.84);
        }
      }

      // A2. Cloth bend-stiffness preventing J-hook hem kinks
      if (!isDead) {
        for (let i = 1; i <= 3; i++) {
          const prevNode = this.clothNodes[i - 1];
          const midNode = this.clothNodes[i];
          const nextNode = this.clothNodes[i + 1];
          this.tmpAB.copy(midNode).sub(prevNode);
          const parentLen = this.tmpAB.length();
          if (parentLen > 1e-4) {
            this.tmpAB.divideScalar(parentLen);
            this.tmpClosest
              .copy(midNode)
              .addScaledVector(this.tmpAB, this.segLengths[i] * 0.88)
              .addScaledVector(DOWN_Y, this.segLengths[i] * 0.14);
            nextNode.lerp(this.tmpClosest, bendStiffness);
          }
        }
      }

      // B. 6 Live Anatomical Body-Capsule Collisions (Torso, Pelvis, Thighs & Calves!)
      for (let i = 1; i <= 4; i++) {
        const node = this.clothNodes[i];
        for (let c = firstActiveCap; c < this.bodyCapsules.length; c++) {
          const cap = this.bodyCapsules[c];
          this.tmpAB.copy(cap.b).sub(cap.a);
          const abLenSq = this.tmpAB.lengthSq();
          const t =
            abLenSq > 1e-6
              ? THREE.MathUtils.clamp(this.tmpAP.copy(node).sub(cap.a).dot(this.tmpAB) / abLenSq, 0, 1)
              : 0;
          this.tmpClosest.copy(cap.a).addScaledVector(this.tmpAB, t);
          this.tmpDiff.copy(node).sub(this.tmpClosest);
          const dist = this.tmpDiff.length();
          if (dist < cap.radius) {
            if (dist < 1e-4) {
              node.copy(this.tmpClosest).addScaledVector(this.tmpBackDir, cap.radius + 0.008);
            } else {
              this.tmpDiff.divideScalar(dist);
              const fwdDot = this.tmpDiff.dot(this.tmpHeroFwd);
              if (fwdDot > 0.25 && !isDead) {
                this.tmpDiff.addScaledVector(this.tmpBackDir, fwdDot * 1.45).normalize();
              }
              node.copy(this.tmpClosest).addScaledVector(this.tmpDiff, cap.radius + 0.006);
            }
          }
        }

        // C. Flagstone / Stair Floor Constraint
        const minFloorY = heroGroundY + 0.055;
        if (node.y < minFloorY) {
          node.y = minFloorY;
        }
      }
    }

    // Measure final post-constraint capsule clearance across all active capsules
    let minClear = 1.0;
    for (let i = 1; i <= 4; i++) {
      const node = this.clothNodes[i];
      for (let c = firstActiveCap; c < this.bodyCapsules.length; c++) {
        const cap = this.bodyCapsules[c];
        this.tmpAB.copy(cap.b).sub(cap.a);
        const abLenSq = this.tmpAB.lengthSq();
        const t =
          abLenSq > 1e-6
            ? THREE.MathUtils.clamp(this.tmpAP.copy(node).sub(cap.a).dot(this.tmpAB) / abLenSq, 0, 1)
            : 0;
        this.tmpClosest.copy(cap.a).addScaledVector(this.tmpAB, t);
        const clear = node.distanceTo(this.tmpClosest) - cap.radius;
        if (clear < minClear) minClear = clear;
      }
    }
    this.minCapsuleClearance = minClear;

    // 4. Convert world Verlet chain P0..P4 -> local CAPE_1..4 using exact bind rest directions!
    for (let i = 0; i < 4; i++) {
      const cb = bones[CAPE_BONES[i]];
      const parent = cb.parent;
      if (!parent) continue;
      parent.updateMatrixWorld(true);
      parent.getWorldQuaternion(this.tmpParentQuat);
      this.tmpInvParentQuat.copy(this.tmpParentQuat).invert();

      this.tmpDiff.copy(this.clothNodes[i + 1]).sub(this.clothNodes[i]);
      if (this.tmpDiff.lengthSq() < 1e-6) {
        this.tmpDiff.copy(DOWN_Y);
      } else {
        this.tmpDiff.normalize();
      }

      const restDir = rig.capeRestDirs[i] ?? DOWN_Y;
      this.tmpLocalDir.copy(this.tmpDiff).applyQuaternion(this.tmpInvParentQuat).normalize();
      this.tmpBoneQuat.setFromUnitVectors(restDir, this.tmpLocalDir);
      cb.quaternion.copy(this.tmpBoneQuat);
      cb.updateMatrixWorld(true);

      // Mirror exact quaternion onto attached sculpted 4-bone crimson damask cape SkinnedMesh!
      if (rig.capeMirrorBones && rig.capeMirrorBones[i]) {
        rig.capeMirrorBones[i].quaternion.copy(this.tmpBoneQuat);
      }
    }

    return this.gearSway;
  }
}
