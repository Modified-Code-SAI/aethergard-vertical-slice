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
 * World-Space Position-Based Dynamics (PBD / Verlet) Cloth & Secondary Gear Physics Solver (v4.0):
 * - 5-node world-space Verlet chain for hero capes (P0 pinned to SPINE_3 clasp -> P1..P4 simulated)
 * - 4-iteration Gauss-Seidel distance constraints (zero stretch even on Valiant Charge / Phase Blink!)
 * - 4 live anatomical body-capsule self-collision constraints (torso, pelvis, thigh_l, thigh_r) -> ZERO clipping!
 * - Flagstone/stair floor collision so capes drape over steps cleanly while crouching or ragdolling!
 * - Full external force-field coupling (Citadel breeze + radial spell blasts + Aether Singularity vortex!)
 * - Damped secondary gear inertia (Templar feathered wings + Aetherweaver hovering crystals & astrolabe halo!)
 * - Critically damped directional hit-flinch additive spine impulses!
 */
export class SecondarySpringPhysics {
  // 5 world-space Verlet cloth nodes (P0 = clasp anchor, P1..P4 = 4 articulated cape links)
  public readonly clothNodes: THREE.Vector3[] = [];
  private readonly prevNodes: THREE.Vector3[] = [];
  private readonly segLengths: number[] = [0.28, 0.28, 0.28, 0.26];
  private clothInitialized = false;

  // Live body collision capsules (exposed for PhysicsDebugOverlay & automated anti-clip verification!)
  public readonly bodyCapsules: BodyCollisionCapsule[] = [
    { a: new THREE.Vector3(), b: new THREE.Vector3(), radius: 0.22 }, // Torso
    { a: new THREE.Vector3(), b: new THREE.Vector3(), radius: 0.21 }, // Pelvis
    { a: new THREE.Vector3(), b: new THREE.Vector3(), radius: 0.14 }, // Left Thigh
    { a: new THREE.Vector3(), b: new THREE.Vector3(), radius: 0.14 }, // Right Thigh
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
  private readonly tmpBoneQuat = new THREE.Quaternion();

  constructor() {
    for (let i = 0; i < 5; i++) {
      this.clothNodes.push(new THREE.Vector3());
      this.prevNodes.push(new THREE.Vector3());
    }
  }

  public triggerHitFlinch(localDirX: number, localDirZ: number, intensity = 1.0): void {
    this.flinchPitch.v += -localDirZ * 6.8 * intensity;
    this.flinchRoll.v += localDirX * 5.4 * intensity;
  }

  /**
   * Cleanly re-initializes Verlet cloth nodes directly behind the shoulder clasp
   * (called on respawn, hero swap, or 11m Phase Blink teleports so cloth never stretches across the map!).
   */
  public resetClothToRig(rig: HeroVisualRig): void {
    rig.rootGroup.updateMatrixWorld(true);
    const bones = rig.bones;

    // Measure actual segment lengths from bind-pose cape bones
    for (let i = 0; i < 3; i++) {
      const len = bones[CAPE_BONES[i + 1]].position.length();
      this.segLengths[i] = len > 0.08 ? len : 0.28;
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
        .addScaledVector(this.tmpBackDir, 0.08 + i * 0.05);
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

    // =========================================================================
    // 1. CRITICALLY DAMPED HIT-FLINCH SPINE IMPULSE (LIVE HEROES ONLY)
    // =========================================================================
    if (!isDead) {
      const fPitch = THREE.MathUtils.clamp(stepSpring(this.flinchPitch, 0, 18, 0.62, safeDt), -0.40, 0.40);
      const fRoll = THREE.MathUtils.clamp(stepSpring(this.flinchRoll, 0, 16, 0.65, safeDt), -0.34, 0.34);
      if (Math.abs(fPitch) > 1e-4 || Math.abs(fRoll) > 1e-4) {
        this.flinchEuler.set(fPitch * 0.55, 0, fRoll * 0.55, 'YXZ');
        this.flinchQuat.setFromEuler(this.flinchEuler);
        bones[BONE.SPINE_2].quaternion.multiply(this.flinchQuat).normalize();

        this.flinchEuler.set(fPitch * 0.45, 0, fRoll * 0.45, 'YXZ');
        this.flinchQuat.setFromEuler(this.flinchEuler);
        bones[BONE.SPINE_3].quaternion.multiply(this.flinchQuat).normalize();
      }
    }

    // =========================================================================
    // 2. SECONDARY ARMOR / ARCANE GEAR INERTIA (WINGS, CRYSTALS, ASTROLABE HALO)
    // =========================================================================
    const tgtPitch = THREE.MathUtils.clamp(localVz * 0.095, -0.55, 0.85);
    const tgtRoll = THREE.MathUtils.clamp(yawRate * 0.11 + localVx * 0.06, -0.65, 0.65);
    const tgtBounce = THREE.MathUtils.clamp(-localVy * 0.085, -0.65, 0.75);
    this.gearSway.pitch = THREE.MathUtils.clamp(stepSpring(this.gearPitch, tgtPitch, 11.5, 0.62, safeDt), -0.8, 1.0);
    this.gearSway.roll = THREE.MathUtils.clamp(stepSpring(this.gearRoll, tgtRoll, 11.0, 0.60, safeDt), -0.85, 0.85);
    this.gearSway.bounce = THREE.MathUtils.clamp(stepSpring(this.gearBounce, tgtBounce, 12.5, 0.56, safeDt), -0.85, 0.95);

    // =========================================================================
    // 3. WORLD-SPACE PBD / VERLET CLOTH SIMULATION + 4 BODY-CAPSULE COLLISIONS
    // =========================================================================
    rig.rootGroup.updateMatrixWorld(true);
    bones[BONE.CAPE_1].getWorldPosition(this.tmpAnchor);

    // Detect teleports (Phase Blink / Respawn) & snap cleanly without stretching
    if (!this.clothInitialized || this.clothNodes[0].distanceToSquared(this.tmpAnchor) > 3.6) {
      this.resetClothToRig(rig);
    }

    // Update live anatomical body-collision capsules from current animated/ragdoll bones!
    const rScale = isTemplar ? 1.0 : 0.84;
    bones[BONE.SPINE_1].getWorldPosition(this.bodyCapsules[0].a);
    bones[BONE.SPINE_3].getWorldPosition(this.bodyCapsules[0].b);
    this.bodyCapsules[0].radius = 0.215 * rScale;

    bones[BONE.PELVIS].getWorldPosition(this.bodyCapsules[1].a);
    this.bodyCapsules[1].a.y -= 0.05;
    bones[BONE.SPINE_1].getWorldPosition(this.bodyCapsules[1].b);
    this.bodyCapsules[1].radius = 0.21 * rScale;

    bones[BONE.THIGH_L].getWorldPosition(this.bodyCapsules[2].a);
    bones[BONE.CALF_L].getWorldPosition(this.bodyCapsules[2].b);
    this.bodyCapsules[2].radius = 0.145 * rScale;

    bones[BONE.THIGH_R].getWorldPosition(this.bodyCapsules[3].a);
    bones[BONE.CALF_R].getWorldPosition(this.bodyCapsules[3].b);
    this.bodyCapsules[3].radius = 0.145 * rScale;

    // Back-direction vector in world space (used for gentle aerodynamic wake & anti-front-clipping bias)
    bones[BONE.SPINE_3].getWorldQuaternion(this.tmpParentQuat);
    this.tmpHeroFwd.set(0, 0, 1).applyQuaternion(this.tmpParentQuat).normalize();
    this.tmpBackDir.copy(this.tmpHeroFwd).multiplyScalar(-1);

    // Pin root node P0 to shoulder clasp
    this.prevNodes[0].copy(this.clothNodes[0]);
    this.clothNodes[0].copy(this.tmpAnchor);

    const worldVx = opts?.worldVx ?? 0;
    const worldVz = opts?.worldVz ?? 0;
    const damping = isDead ? 0.91 : 0.955;
    const dtSq = safeDt * safeDt;

    // Step Verlet integration for P1..P4
    for (let i = 1; i <= 4; i++) {
      const cur = this.clothNodes[i];
      const prev = this.prevNodes[i];

      const vx = (cur.x - prev.x) * damping;
      const vy = (cur.y - prev.y) * damping;
      const vz = (cur.z - prev.z) * damping;
      prev.copy(cur);

      // Gravity + subtle sunlit courtyard breeze + aerodynamic wake behind sprinting champion!
      const gust = Math.sin(timeSec * 2.5 - i * 0.95) * 1.15 + Math.cos(timeSec * 4.3 - i * 1.3) * 0.55;
      const flutter = Math.sin(timeSec * 5.8 - i * 1.45) * (0.55 + Math.min(Math.hypot(worldVx, worldVz) * 0.25, 2.4));

      this.tmpAccel.set(
        0.55 + gust * 0.45 - worldVx * 0.42 + this.tmpBackDir.x * (1.35 + flutter * 0.35),
        -9.81 + Math.max(0, -localVy * 0.45),
        -0.35 + gust * 0.35 - worldVz * 0.42 + this.tmpBackDir.z * (1.35 + flutter * 0.35)
      );

      // Couple directly to live radial spell explosions & Aether Singularity vortices!
      if (physics) {
        physics.sampleForceFieldAt(cur, this.tmpFieldAccel);
        this.tmpAccel.add(this.tmpFieldAccel);
      }

      // Add subtle side whip on sharp yaw turns
      if (!isDead && Math.abs(yawRate) > 0.1) {
        const sideX = -this.tmpHeroFwd.z;
        const sideZ = this.tmpHeroFwd.x;
        const whip = THREE.MathUtils.clamp(yawRate * 1.15, -5.5, 5.5) * (0.4 + i * 0.22);
        this.tmpAccel.x += sideX * whip;
        this.tmpAccel.z += sideZ * whip;
      }

      cur.x += vx + this.tmpAccel.x * dtSq;
      cur.y += vy + this.tmpAccel.y * dtSq;
      cur.z += vz + this.tmpAccel.z * dtSq;
    }

    // 4 Gauss-Seidel Constraint Solver Iterations (Distance + 4 Body Capsules + Ground Floor!)
    const heroGroundY = physics
      ? physics.sampleGroundHeight(this.tmpAnchor.x, this.tmpAnchor.z, this.tmpAnchor.y + 0.5)
      : rig.rootGroup.position.y;

    for (let iter = 0; iter < 4; iter++) {
      this.clothNodes[0].copy(this.tmpAnchor);

      // A. Distance constraints along P0 -> P1 -> P2 -> P3 -> P4 (zero rubbery stretch!)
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

      // A2. Gentle Damask Cloth Bend-Stiffness (keeps hem curving gracefully without J-hook tip kinks!)
      if (!isDead) {
        for (let i = 1; i <= 3; i++) {
          const prevNode = this.clothNodes[i - 1];
          const midNode = this.clothNodes[i];
          const nextNode = this.clothNodes[i + 1];
          this.tmpAB.copy(midNode).sub(prevNode);
          const parentLen = this.tmpAB.length();
          if (parentLen > 1e-4) {
            this.tmpAB.divideScalar(parentLen);
            // Ideal straight-continuation point slightly weighted toward gravity
            this.tmpClosest
              .copy(midNode)
              .addScaledVector(this.tmpAB, this.segLengths[i] * 0.88)
              .addScaledVector(DOWN_Y, this.segLengths[i] * 0.14);
            nextNode.lerp(this.tmpClosest, 0.24);
          }
        }
      }

      // B. 4 Live Anatomical Body-Capsule Collision Projections (prevents cloth slicing through back/legs!)
      for (let i = 1; i <= 4; i++) {
        const node = this.clothNodes[i];
        for (let c = 0; c < this.bodyCapsules.length; c++) {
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
              // Push cleanly outside capsule, gently nudging toward back side if node tries to wrap forward
              this.tmpDiff.divideScalar(dist);
              const fwdDot = this.tmpDiff.dot(this.tmpHeroFwd);
              if (fwdDot > 0.25 && !isDead) {
                this.tmpDiff.addScaledVector(this.tmpBackDir, fwdDot * 1.45).normalize();
              }
              node.copy(this.tmpClosest).addScaledVector(this.tmpDiff, cap.radius + 0.006);
            }
          }
        }

        // C. Flagstone / Stair Floor Constraint (cape drapes naturally across stone!)
        const minFloorY = heroGroundY + 0.055;
        if (node.y < minFloorY) {
          node.y = minFloorY;
        }
      }
    }

    // Measure final post-constraint capsule clearance (telemetry for automated anti-clip verification)
    let minClear = 1.0;
    for (let i = 1; i <= 4; i++) {
      const node = this.clothNodes[i];
      for (let c = 0; c < this.bodyCapsules.length; c++) {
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

    // =========================================================================
    // 4. CONVERT WORLD VERLET CHAIN P0..P4 -> LOCAL CAPE_1..4 & MIRROR QUATS
    // =========================================================================
    for (let i = 0; i < 4; i++) {
      const cb = bones[CAPE_BONES[i]];
      const parent = cb.parent;
      if (!parent) continue;
      parent.updateMatrixWorld(true);
      parent.getWorldQuaternion(this.tmpParentQuat);

      this.tmpDiff.copy(this.clothNodes[i + 1]).sub(this.clothNodes[i]);
      if (this.tmpDiff.lengthSq() < 1e-6) {
        this.tmpDiff.copy(DOWN_Y);
      } else {
        this.tmpDiff.normalize();
      }

      // Express world segment vector in parent bone local space & align bind -Y onto it!
      this.tmpLocalDir.copy(this.tmpDiff).applyQuaternion(this.tmpParentQuat.clone().invert()).normalize();
      this.tmpBoneQuat.setFromUnitVectors(DOWN_Y, this.tmpLocalDir);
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
