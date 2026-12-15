import * as THREE from 'three';
import { BONE, HeroVisualRig } from './heroRig';

interface Spring1D {
  x: number;
  v: number;
}

/**
 * Critically damped second-order spring integrator:
 *   x'' + 2 * zeta * omega * x' + omega^2 * (x - target) = 0
 */
function stepSpring(s: Spring1D, target: number, omega: number, zeta: number, dt: number): number {
  const acc = -omega * omega * (s.x - target) - 2 * zeta * omega * s.v;
  s.v += acc * dt;
  s.x += s.v * dt;
  return s.x;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function easeOutBounceCollapse(t: number): number {
  const u = clamp01(t);
  if (u < 0.72) {
    const k = u / 0.72;
    return k * k;
  }
  const b = (u - 0.72) / 0.28;
  return 1.0 - Math.sin(b * Math.PI) * 0.065 * (1.0 - b * 0.5);
}

/**
 * Drives physically grounded secondary motion for capes, split battlemage robes,
 * directional combat hit-flinch spine impulses, and articulated multi-joint ragdoll collapse!
 */
export class SecondarySpringPhysics {
  private readonly capePitch: Spring1D[] = [
    { x: 0.08, v: 0 },
    { x: 0.04, v: 0 },
    { x: 0.02, v: 0 },
    { x: 0.01, v: 0 },
  ];
  private readonly capeRoll: Spring1D[] = [
    { x: 0, v: 0 },
    { x: 0, v: 0 },
    { x: 0, v: 0 },
    { x: 0, v: 0 },
  ];

  private readonly flinchPitch: Spring1D = { x: 0, v: 0 };
  private readonly flinchRoll: Spring1D = { x: 0, v: 0 };

  // Articulated multi-joint ragdoll state on lethal impulse handoff
  private ragdollActive = false;
  private ragdollTime = 0;
  private readonly ragdollDir = new THREE.Vector3(0, 0, -1);
  private ragdollSpin = 0;
  private ragdollSideBias = 1;

  public triggerHitFlinch(localDirX: number, localDirZ: number, intensity = 1.0): void {
    // Impulse snaps upper torso opposite hit impact direction
    this.flinchPitch.v += -localDirZ * 6.5 * intensity;
    this.flinchRoll.v += localDirX * 5.2 * intensity;
  }

  public startRagdoll(localImpulseX: number, localImpulseZ: number): void {
    this.ragdollActive = true;
    this.ragdollTime = 0;
    this.ragdollDir.set(localImpulseX, 0, localImpulseZ);
    if (this.ragdollDir.lengthSq() < 0.001) {
      this.ragdollDir.set(0.22, 0, -1);
    }
    this.ragdollDir.normalize();
    this.ragdollSideBias = localImpulseX >= 0 ? 1 : -1;
    this.ragdollSpin = this.ragdollSideBias * (0.35 + Math.abs(this.ragdollDir.x) * 0.42);
  }

  public resetRagdoll(rig: HeroVisualRig): void {
    this.ragdollActive = false;
    this.ragdollTime = 0;
    rig.bones[BONE.ROOT].rotation.set(0, 0, 0);
    rig.bones[BONE.ROOT].position.set(0, 0, 0);
    if (rig.restPositions[BONE.PELVIS]) {
      rig.bones[BONE.PELVIS].position.copy(rig.restPositions[BONE.PELVIS]);
    }
    rig.bones[BONE.PELVIS].rotation.set(0, 0, 0);
    for (let i = 2; i < rig.bones.length; i++) {
      rig.bones[i].rotation.set(0, 0, 0);
    }
  }

  public update(
    rig: HeroVisualRig,
    dt: number,
    timeSec: number,
    localVx: number,
    localVy: number,
    localVz: number,
    yawRate: number
  ): void {
    const safeDt = Math.min(dt, 0.033);
    const bones = rig.bones;

    // 1. Articulated Multi-Joint Ragdoll Collapse (staggered knees -> pelvis -> spine -> head -> limbs -> cape drape)
    if (this.ragdollActive) {
      this.ragdollTime += safeDt;
      const fallSign = this.ragdollDir.z <= 0 ? -1 : 1; // -1 falls backward onto back, +1 collapses forward
      const s = this.ragdollSideBias;

      // Phase-staggered collapse curves for realistic biomechanical follow-through
      const tKnee = easeOutBounceCollapse(this.ragdollTime / 0.34);
      const tPelvis = easeOutBounceCollapse((this.ragdollTime - 0.04) / 0.56);
      const tSpine = easeOutBounceCollapse((this.ragdollTime - 0.11) / 0.58);
      const tHead = easeOutBounceCollapse((this.ragdollTime - 0.18) / 0.56);
      const tLimbs = easeOutBounceCollapse((this.ragdollTime - 0.14) / 0.62);

      // Keep root anchored to flagstones while dropping pelvis cleanly to ground height (~0.21m)
      bones[BONE.ROOT].rotation.set(0, this.ragdollSpin * tPelvis, 0);
      bones[BONE.ROOT].position.set(
        this.ragdollDir.x * 0.42 * tPelvis,
        0,
        this.ragdollDir.z * 0.48 * tPelvis
      );

      const restPelvisY = rig.restPositions[BONE.PELVIS]?.y ?? rig.hipHeight;
      bones[BONE.PELVIS].position.set(
        0,
        THREE.MathUtils.lerp(restPelvisY, 0.21, tPelvis),
        0
      );
      bones[BONE.PELVIS].rotation.order = 'YXZ';
      bones[BONE.PELVIS].rotation.x = fallSign * 1.46 * tPelvis;
      bones[BONE.PELVIS].rotation.z = this.ragdollDir.x * 0.46 * tPelvis;
      bones[BONE.PELVIS].rotation.y = s * 0.22 * tPelvis;

      // Staggered torso curl & whiplash along impact torque
      bones[BONE.SPINE_1].rotation.set(fallSign * 0.16 * tSpine, s * 0.12 * tSpine, this.ragdollDir.x * 0.14 * tSpine);
      bones[BONE.SPINE_2].rotation.set(fallSign * 0.18 * tSpine, s * 0.15 * tSpine, this.ragdollDir.x * 0.16 * tSpine);
      bones[BONE.SPINE_3].rotation.set(fallSign * 0.14 * tHead, s * 0.10 * tHead, this.ragdollDir.x * 0.12 * tHead);
      bones[BONE.NECK].rotation.set(-fallSign * 0.24 * tHead, s * 0.28 * tHead, s * 0.22 * tHead);
      bones[BONE.HEAD].rotation.set(-fallSign * 0.18 * tHead, s * 0.34 * tHead, s * 0.18 * tHead);

      // Asymmetric knee buckle & leg splay (legs fold naturally instead of sticking rigidly straight!)
      bones[BONE.THIGH_L].rotation.set(
        (fallSign < 0 ? -0.35 : 0.45) * tKnee,
        0.16 * tLimbs,
        (s > 0 ? 0.28 : 0.12) * tLimbs
      );
      bones[BONE.CALF_L].rotation.set((s > 0 ? 1.18 : 0.58) * tKnee, 0, 0);
      bones[BONE.FOOT_L].rotation.set(0.32 * tLimbs, 0, 0);

      bones[BONE.THIGH_R].rotation.set(
        (fallSign < 0 ? -0.52 : 0.28) * tKnee,
        -0.18 * tLimbs,
        (s > 0 ? -0.14 : -0.32) * tLimbs
      );
      bones[BONE.CALF_R].rotation.set((s > 0 ? 0.52 : 1.14) * tKnee, 0, 0);
      bones[BONE.FOOT_R].rotation.set(0.28 * tLimbs, 0, 0);

      // Relaxed splayed shoulders, arms & bent elbows resting across the stone
      bones[BONE.CLAVICLE_L].rotation.set(0, 0, 0.18 * tLimbs);
      bones[BONE.UPPERARM_L].rotation.set(-fallSign * 0.32 * tLimbs, 0.24 * tLimbs, 1.18 * tLimbs);
      bones[BONE.LOWERARM_L].rotation.set(-0.62 * tLimbs, 0.15 * tLimbs, 0.18 * tLimbs);

      bones[BONE.CLAVICLE_R].rotation.set(0, 0, -0.18 * tLimbs);
      bones[BONE.UPPERARM_R].rotation.set(-fallSign * 0.45 * tLimbs, -0.28 * tLimbs, -1.04 * tLimbs);
      bones[BONE.LOWERARM_R].rotation.set(-0.48 * tLimbs, -0.18 * tLimbs, -0.14 * tLimbs);

      // Drape cape smoothly flat over the stone flagstones
      const capeBones = [BONE.CAPE_1, BONE.CAPE_2, BONE.CAPE_3, BONE.CAPE_4];
      for (let i = 0; i < 4; i++) {
        const drapeX = fallSign < 0 ? 0.12 * tLimbs : (0.55 - i * 0.1) * tLimbs;
        const drapeZ = s * (0.08 + i * 0.04) * tLimbs;
        bones[capeBones[i]].rotation.set(drapeX, 0, drapeZ);
        if (rig.capeMirrorBones && rig.capeMirrorBones[i]) {
          rig.capeMirrorBones[i].rotation.set(drapeX, 0, drapeZ);
        }
      }
      return;
    }

    // 2. Critically Damped Hit-Flinch Additive Spine Impulse
    const fPitch = THREE.MathUtils.clamp(stepSpring(this.flinchPitch, 0, 18, 0.62, safeDt), -0.42, 0.42);
    const fRoll = THREE.MathUtils.clamp(stepSpring(this.flinchRoll, 0, 16, 0.65, safeDt), -0.35, 0.35);
    bones[BONE.SPINE_2].rotation.x += fPitch * 0.55;
    bones[BONE.SPINE_3].rotation.x += fPitch * 0.45;
    bones[BONE.SPINE_2].rotation.z += fRoll * 0.55;
    bones[BONE.SPINE_3].rotation.z += fRoll * 0.45;

    // 3. Multi-Bone Flowing Cape / Battlemage Mantle Spring Physics (cape_01..04)
    // Remember: cape hangs down (-Y). Positive rotation.x lifts cape backward (-Z)!
    const forwardBillow = THREE.MathUtils.clamp(localVz * 0.085, -0.06, 0.65);
    const fallUpdraft = THREE.MathUtils.clamp(-localVy * 0.055, -0.15, 0.42);
    const turnWhip = THREE.MathUtils.clamp(yawRate * 0.085 + localVx * 0.045, -0.45, 0.45);
    const windBase = 0.09 + Math.sin(timeSec * 2.4) * 0.045 + Math.cos(timeSec * 4.1) * 0.025;

    const capeBones = [BONE.CAPE_1, BONE.CAPE_2, BONE.CAPE_3, BONE.CAPE_4];
    for (let i = 0; i < 4; i++) {
      const segWave = Math.sin(timeSec * 4.2 - i * 1.15) * (0.04 + forwardBillow * 0.16);
      const targetPitch =
        (i === 0 ? 0.14 + forwardBillow * 0.85 + fallUpdraft * 0.65 : 0.05 + forwardBillow * 0.28 + fallUpdraft * 0.3) +
        windBase * (0.6 + i * 0.22) +
        segWave;
      const targetRoll = turnWhip * (0.55 + i * 0.2) + Math.cos(timeSec * 2.9 - i * 0.9) * 0.045;

      const omega = 13.5 - i * 1.6;
      const zeta = 0.58 + i * 0.06;
      const px = THREE.MathUtils.clamp(stepSpring(this.capePitch[i], targetPitch, omega, zeta, safeDt), -0.06, 1.05);
      const rz = THREE.MathUtils.clamp(stepSpring(this.capeRoll[i], targetRoll, omega * 0.9, zeta, safeDt), -0.58, 0.58);

      const cb = bones[capeBones[i]];
      cb.rotation.order = 'YXZ';
      cb.rotation.x = px;
      cb.rotation.z = rz;
      cb.rotation.y = rz * 0.35;

      // Mirror spring rotations onto attached sculpted 4-bone crimson cape SkinnedMesh!
      if (rig.capeMirrorBones && rig.capeMirrorBones[i]) {
        const mb = rig.capeMirrorBones[i];
        mb.rotation.order = 'YXZ';
        mb.rotation.x = px;
        mb.rotation.z = rz;
        mb.rotation.y = rz * 0.35;
      }
    }
  }
}
