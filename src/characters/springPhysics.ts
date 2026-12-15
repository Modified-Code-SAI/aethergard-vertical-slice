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

/**
 * Drives physically grounded secondary motion for capes, split battlemage robes,
 * directional combat hit-flinch spine impulses, and lethal ragdoll collapse dynamics!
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

  // Ragdoll state on lethal impulse handoff
  private ragdollActive = false;
  private ragdollTime = 0;
  private readonly ragdollDir = new THREE.Vector3(0, 0, -1);
  private ragdollSpin = 0;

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
      this.ragdollDir.set(0.2, 0, -1);
    }
    this.ragdollDir.normalize();
    this.ragdollSpin = (localImpulseX >= 0 ? 1 : -1) * 0.45;
  }

  public resetRagdoll(rig: HeroVisualRig): void {
    this.ragdollActive = false;
    this.ragdollTime = 0;
    rig.bones[BONE.ROOT].rotation.set(0, 0, 0);
    rig.bones[BONE.ROOT].position.set(0, 0, 0);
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

    // 1. Lethal Ragdoll Physics Handoff (joint-constrained collapse & ground bounce)
    if (this.ragdollActive) {
      this.ragdollTime += safeDt;
      const t = Math.min(1, this.ragdollTime / 0.58);
      // Gravity-accelerated topple with damped bounce on stone flagstones
      const easeFall = t < 0.72 ? (t / 0.72) * (t / 0.72) : 1 - Math.sin(((t - 0.72) / 0.28) * Math.PI) * 0.08;
      const fallSign = this.ragdollDir.z <= 0 ? -1 : 1; // fall backward (-X pitch) or forward (+X pitch)
      bones[BONE.ROOT].rotation.x = fallSign * (Math.PI * 0.48) * easeFall;
      bones[BONE.ROOT].rotation.z = this.ragdollDir.x * 0.52 * easeFall;
      bones[BONE.ROOT].rotation.y = this.ragdollSpin * easeFall;
      bones[BONE.ROOT].position.y = 0.14 * easeFall;

      // Limp joint relaxation during collapse
      bones[BONE.UPPERARM_L].rotation.z = THREE.MathUtils.lerp(bones[BONE.UPPERARM_L].rotation.z, 1.05, 0.12);
      bones[BONE.UPPERARM_R].rotation.z = THREE.MathUtils.lerp(bones[BONE.UPPERARM_R].rotation.z, -1.12, 0.12);
      bones[BONE.CALF_L].rotation.x = THREE.MathUtils.lerp(bones[BONE.CALF_L].rotation.x, 0.65, 0.12);
      bones[BONE.CALF_R].rotation.x = THREE.MathUtils.lerp(bones[BONE.CALF_R].rotation.x, 0.35, 0.12);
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
