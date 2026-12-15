import * as THREE from 'three';
import { AbilitySlot, HeroId } from '../types/game';
import { BONE, HeroVisualRig } from './heroRig';
import { QuaternionInertializer } from './inertializer';

export interface AnimInput {
  dt: number;
  timeSec: number;
  heroId: HeroId;
  massKg: number;
  /** World-space linear velocity (m/s) */
  worldVx: number;
  worldVy: number;
  worldVz: number;
  /** World-space linear acceleration (m/s^2) from 60 Hz physics */
  worldAx: number;
  worldAz: number;
  maxSpeed: number;
  grounded: boolean;
  /** Desired aim/camera yaw (rad) & aim pitch (rad, + = looking up) */
  aimYaw: number;
  aimPitch: number;
  /** Optional live 3D crosshair world point for upper-body aim convergence */
  aimWorldPoint?: THREE.Vector3;
  heroWorldPos?: THREE.Vector3;
  /** Current active ability cast, if any */
  activeAbility: AbilitySlot | null;
  abilityProgress: number; // 0..1 normalized over castDuration
  comboIndex: number; // 0, 1, 2 for alternating attacks
  shieldActive: boolean;
  isDashing: boolean;
  isDead: boolean;
  landImpact: number; // 0..1 decaying landing compression
}

export interface AnimOutput {
  /** Decoupled lower-body root facing yaw (rad) for Turn-in-Place & 8-way hip lead */
  resolvedRootYaw: number;
  /** Signed aim twist offset (aimYaw - resolvedRootYaw) carried by spine/neck/head */
  aimYawDelta: number;
  isTurningInPlace: boolean;
  turnPivotDir: -1 | 0 | 1;
  leftFootStance: number; // 1 when planted, 0 when mid-swing
  rightFootStance: number; // 1 when planted, 0 when mid-swing
  moveSpeedNorm: number;
  isCasting: boolean;
  isWeaponTrailActive: boolean;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function bellCurve(t: number, peakAt: number): number {
  if (t <= 0 || t >= 1) return 0;
  if (t < peakAt) {
    const u = t / peakAt;
    return u * u * (3 - 2 * u);
  }
  const u = (1 - t) / (1 - peakAt);
  return u * u * (3 - 2 * u);
}

function wrapAngle(a: number): number {
  let r = a;
  while (r > Math.PI) r -= Math.PI * 2;
  while (r < -Math.PI) r += Math.PI * 2;
  return r;
}

interface Spring1D {
  x: number;
  v: number;
}

function stepSpring(s: Spring1D, target: number, omega: number, zeta: number, dt: number): number {
  const acc = -omega * omega * (s.x - target) - 2 * zeta * omega * s.v;
  s.v += acc * dt;
  s.x += s.v * dt;
  return s.x;
}

/**
 * AAA Biomechanical Hero Animation Engine (v4.0):
 * - Critically damped Quaternion Inertialization (zero gimbal lock, zero pose pops!)
 * - Decoupled Lower-Body Facing with Upper/Lower Split Turn-in-Place Pivot Steps (+/-52 deg threshold)
 * - True 8-Way Directional Locomotion (hip lead into diagonal sprints/strafes + upper-body aim lock)
 * - Physics-Derived Acceleration Lean, Braking Brace & Centripetal Corner Banking
 * - Live 3D Aim-At / Look-At Spine & Arm Pitch/Yaw Tracking + Weapon/Shield Clash Recoil Springs
 * - Full 10-Ability Multi-Phase Choreography (Anticipation -> Hip-Torso-Arm Snap -> Follow-Through)
 */
export class HeroAnimationEngine {
  private stridePhase = 0;
  private smoothedSpeed = 0;
  private smoothedVx = 0;
  private smoothedVz = 0;
  private airBlend = 0;
  private shieldBlend = 0;

  // Decoupled lower-body facing & Turn-in-Place pivot step state
  private lowerBodyYaw = 0;
  private yawInitialized = false;
  private turnPivotActive = false;
  private turnPivotElapsed = 0;
  private readonly turnPivotDuration = 0.30;
  private turnPivotStartYaw = 0;
  private turnPivotTargetYaw = 0;
  private turnPivotSign: -1 | 0 | 1 = 0;

  // Physics-derived acceleration lean & banking springs
  private readonly leanPitchSpring: Spring1D = { x: 0, v: 0 };
  private readonly leanRollSpring: Spring1D = { x: 0, v: 0 };
  // Tactile combat weapon-hit / shield-block recoil springs
  private readonly weaponRecoilSpring: Spring1D = { x: 0, v: 0 };
  private readonly shieldRecoilSpring: Spring1D = { x: 0, v: 0 };

  // Quaternion Inertializer & state transition tracker
  private readonly inertializer: QuaternionInertializer;
  private lastStateSignature = '';

  // Scratch Euler & Quaternion buffers (zero per-frame GC allocation!)
  private readonly targetEuler: THREE.Euler[] = [];
  private readonly targetQuats: THREE.Quaternion[] = [];

  constructor(boneCount = 27) {
    this.inertializer = new QuaternionInertializer(boneCount);
    for (let i = 0; i < boneCount; i++) {
      this.targetEuler.push(new THREE.Euler(0, 0, 0, 'YXZ'));
      this.targetQuats.push(new THREE.Quaternion());
    }
  }

  public syncYawImmediate(yaw: number): void {
    this.lowerBodyYaw = yaw;
    this.yawInitialized = true;
    this.turnPivotActive = false;
    this.turnPivotElapsed = 0;
    this.turnPivotSign = 0;
    this.inertializer.reset();
  }

  /**
   * Injects physical impact recoil into the hero's sword arm (on melee hit)
   * or shield arm (when blocking incoming spells/greatsword strikes).
   */
  public triggerWeaponRecoil(intensity = 1.0, isShieldBlock = false): void {
    if (isShieldBlock) {
      this.shieldRecoilSpring.v += 9.5 * clamp(intensity, 0.25, 1.8);
    } else {
      this.weaponRecoilSpring.v -= 8.8 * clamp(intensity, 0.25, 1.8);
    }
  }

  public update(rig: HeroVisualRig, inp: AnimInput): AnimOutput {
    const dt = Math.min(Math.max(inp.dt, 0.001), 0.05);
    const bones = rig.bones;

    if (!this.yawInitialized) {
      this.lowerBodyYaw = inp.aimYaw;
      this.yawInitialized = true;
    }

    // If dead, ragdollSystem owns the entire skeleton — keep buffers clean without overwriting!
    if (inp.isDead) {
      return {
        resolvedRootYaw: this.lowerBodyYaw,
        aimYawDelta: 0,
        isTurningInPlace: false,
        turnPivotDir: 0,
        leftFootStance: 0,
        rightFootStance: 0,
        moveSpeedNorm: 0,
        isCasting: false,
        isWeaponTrailActive: false,
      };
    }

    // =========================================================================
    // 1. DECOUPLED LOWER-BODY FACING: TURN-IN-PLACE & 8-WAY LOCOMOTION HIP LEAD
    // =========================================================================
    const horizSpeed = Math.hypot(inp.worldVx, inp.worldVz);
    const normSpeed = clamp(horizSpeed / Math.max(inp.maxSpeed, 0.01), 0, 1.35);
    const isMoving = horizSpeed > 0.35;

    if (isMoving || inp.isDashing || this.airBlend > 0.35) {
      this.turnPivotActive = false;
      this.turnPivotElapsed = 0;
      this.turnPivotSign = 0;

      let desiredLowerYaw = inp.aimYaw;
      if (isMoving && !inp.shieldActive) {
        // Compute travel direction relative to aim heading for true 8-way leg alignment!
        const travelYaw = Math.atan2(inp.worldVx, inp.worldVz);
        const relTravel = wrapAngle(travelYaw - inp.aimYaw);
        if (Math.abs(relTravel) <= 2.02) {
          // Forward, diagonal forward, or pure sidestep: lead hips up to +/-44 deg into travel!
          desiredLowerYaw = inp.aimYaw + clamp(relTravel * 0.72, -0.76, 0.76);
        } else {
          // Backpedal or diagonal back: open hips softly opposite travel so strides stay natural
          const backDelta = wrapAngle(relTravel - Math.sign(relTravel || 1) * Math.PI);
          desiredLowerYaw = inp.aimYaw + clamp(backDelta * 0.48, -0.52, 0.52);
        }
      }

      const yawErr = wrapAngle(desiredLowerYaw - this.lowerBodyYaw);
      const alignRate = inp.isDashing ? 20 : inp.activeAbility ? 15 : 11.5;
      this.lowerBodyYaw = wrapAngle(this.lowerBodyYaw + yawErr * (1 - Math.exp(-alignRate * dt)));
    } else {
      // Stationary: plant boots on flagstones & track mouse with upper body up to +/-52 deg!
      const aimDelta = wrapAngle(inp.aimYaw - this.lowerBodyYaw);
      const pivotThreshold = inp.activeAbility ? 0.58 : 0.91; // ~52 deg idle, tighter when casting

      if (!this.turnPivotActive && Math.abs(aimDelta) > pivotThreshold) {
        this.turnPivotActive = true;
        this.turnPivotElapsed = 0;
        this.turnPivotStartYaw = this.lowerBodyYaw;
        this.turnPivotTargetYaw = inp.aimYaw;
        this.turnPivotSign = aimDelta >= 0 ? 1 : -1;
      }

      if (this.turnPivotActive) {
        this.turnPivotElapsed += dt;
        // Continuously track latest aimYaw smoothly if user keeps turning during pivot
        this.turnPivotTargetYaw = inp.aimYaw;
        const u = clamp(this.turnPivotElapsed / this.turnPivotDuration, 0, 1);
        const eased = u * u * (3 - 2 * u);
        const span = wrapAngle(this.turnPivotTargetYaw - this.turnPivotStartYaw);
        this.lowerBodyYaw = wrapAngle(this.turnPivotStartYaw + span * eased);
        if (u >= 1) {
          this.lowerBodyYaw = this.turnPivotTargetYaw;
          this.turnPivotActive = false;
          this.turnPivotSign = 0;
        }
      }
    }

    const aimYawDelta = clamp(wrapAngle(inp.aimYaw - this.lowerBodyYaw), -1.18, 1.18);

    // Project world velocity & world acceleration into resolved lower-body local frame (+Z fwd, +X left)
    const sinR = Math.sin(this.lowerBodyYaw);
    const cosR = Math.cos(this.lowerBodyYaw);
    const localVz = inp.worldVx * sinR + inp.worldVz * cosR;
    const localVx = inp.worldVx * cosR - inp.worldVz * sinR;
    const localAz = inp.worldAx * sinR + inp.worldAz * cosR;
    const localAx = inp.worldAx * cosR - inp.worldAz * sinR;

    // Reset target pose buffers cleanly
    for (let i = 0; i < this.targetEuler.length; i++) {
      this.targetEuler[i].set(0, 0, 0, 'YXZ');
    }

    const restPelvis = rig.restPositions[BONE.PELVIS];
    bones[BONE.PELVIS].position.x = restPelvis.x;
    bones[BONE.PELVIS].position.z = restPelvis.z;

    const smoothRate = 1 - Math.exp(-14 * dt);
    this.smoothedSpeed = lerp(this.smoothedSpeed, normSpeed, smoothRate);
    this.smoothedVx = lerp(this.smoothedVx, localVx / Math.max(inp.maxSpeed, 0.01), smoothRate);
    this.smoothedVz = lerp(this.smoothedVz, localVz / Math.max(inp.maxSpeed, 0.01), smoothRate);
    this.airBlend = lerp(this.airBlend, inp.grounded ? 0 : 1, 1 - Math.exp(-13 * dt));
    this.shieldBlend = lerp(this.shieldBlend, inp.shieldActive ? 1 : 0, 1 - Math.exp(-16 * dt));

    // =========================================================================
    // 2. PHYSICS-DERIVED ACCELERATION LEAN, BRAKING BRACE & CENTRIPETAL BANKING
    // =========================================================================
    const isTemplar = inp.heroId === 'templar';
    const massFactor = clamp(90 / Math.max(45, inp.massKg), 0.72, 1.25);
    const targetAccelPitch = clamp(localAz * 0.0085 * massFactor + this.smoothedVz * 0.095, -0.18, 0.24);
    const targetAccelRoll = clamp(-localAx * 0.009 * massFactor - this.smoothedVx * 0.095, -0.22, 0.22);
    const leanPitch = clamp(stepSpring(this.leanPitchSpring, targetAccelPitch, 11.5, 0.74, dt), -0.22, 0.28);
    const leanRoll = clamp(stepSpring(this.leanRollSpring, targetAccelRoll, 11.0, 0.76, dt), -0.24, 0.24);

    // Step combat recoil springs
    const wepRecoil = clamp(stepSpring(this.weaponRecoilSpring, 0, 22, 0.56, dt), -0.45, 0.35);
    const shdRecoil = clamp(stepSpring(this.shieldRecoilSpring, 0, 20, 0.60, dt), -0.35, 0.45);

    // Advance bipedal gait phase scaled proportionally to ground speed (zero skating!)
    const strideFreq = 1.42 + this.smoothedSpeed * 1.48;
    if (this.smoothedSpeed > 0.04 && inp.grounded) {
      const dirSign = this.smoothedVz < -0.28 ? -1 : 1;
      this.stridePhase = (this.stridePhase + dt * strideFreq * Math.PI * 2 * dirSign) % (Math.PI * 2);
      if (this.stridePhase < 0) this.stridePhase += Math.PI * 2;
    }

    const moveW = clamp(this.smoothedSpeed * 1.15, 0, 1) * (1 - this.airBlend * 0.85);
    const breath = Math.sin(inp.timeSec * 2.1);

    // =========================================================================
    // 3. LAYER 1: LOWER-BODY ANATOMICAL 8-WAY LOCOMOTION + TURN-IN-PLACE PIVOT
    // =========================================================================
    const phaseL = this.stridePhase;
    const phaseR = this.stridePhase + Math.PI;
    const sinL = Math.sin(phaseL);
    const cosL = Math.cos(phaseL);
    const sinPhR = Math.sin(phaseR);
    const cosPhR = Math.cos(phaseR);

    // Turn-in-Place foot-lift arc (alternates lifting outside pivot foot cleanly!)
    const pivotT = this.turnPivotActive ? clamp(this.turnPivotElapsed / this.turnPivotDuration, 0, 1) : 0;
    const pivotLiftL = this.turnPivotActive && this.turnPivotSign > 0 ? bellCurve(pivotT, 0.45) : 0;
    const pivotLiftR = this.turnPivotActive && this.turnPivotSign < 0 ? bellCurve(pivotT, 0.45) : 0;
    const pivotDrop = this.turnPivotActive ? -bellCurve(pivotT, 0.5) * 0.028 : 0;

    // Double-frequency pelvis vertical bounce + braking/landing knee squash + levitation
    const bobY = Math.abs(Math.cos(this.stridePhase)) * 0.062 * moveW;
    const idleStanceDrop = isTemplar ? -0.032 : -0.022;
    const landDrop = -inp.landImpact * 0.16;
    const ultLevitate =
      inp.heroId === 'aetherweaver' && inp.activeAbility === 'e'
        ? bellCurve(inp.abilityProgress, 0.45) * 0.88
        : 0;
    bones[BONE.PELVIS].position.y =
      restPelvis.y + idleStanceDrop - 0.042 * moveW + bobY + landDrop + pivotDrop + ultLevitate;
    // Trendelenburg lateral weight shift onto planted stance leg
    bones[BONE.PELVIS].position.x = restPelvis.x + sinL * 0.028 * moveW + (pivotLiftR - pivotLiftL) * 0.025;

    const pelvisYaw = -sinL * 0.16 * moveW + (isTemplar ? -0.10 : -0.06) * (1 - moveW);
    const pelvisRoll = sinL * 0.068 * moveW + leanRoll * 0.48;
    const pelvisPitch = 0.06 * moveW + leanPitch * 0.55 + inp.landImpact * 0.18;
    this.targetEuler[BONE.PELVIS].set(pelvisPitch, pelvisYaw, pelvisRoll);

    // 8-way stride leg arcs (remember: -X = hip flexion forward, +X = knee bend backward!)
    const isBackpedal = this.smoothedVz < -0.28;
    const strideAmp = (isTemplar ? 0.62 : 0.68) * (isBackpedal ? 0.78 : 1.0) * moveW;
    const strafeSpread = this.smoothedVx * 0.18 * moveW;

    // Left Leg (+X)
    const thighLX = -sinL * strideAmp - 0.11 * (1 - moveW) - inp.landImpact * 0.38 - pivotLiftL * 0.34;
    const calfLiftL = Math.max(0, cosL) * 0.96 * moveW + Math.max(0, -sinL) * 0.24 * moveW;
    const calfLX = calfLiftL + 0.18 * (1 - moveW) + inp.landImpact * 0.70 + pivotLiftL * 0.62;
    const footLX = clamp(-thighLX - calfLX * 0.54 + Math.max(0, -cosL) * 0.24 * moveW, -0.52, 0.58);
    const toeLX = -Math.max(0, -sinL) * 0.38 * moveW;

    // Right Leg (-X)
    const thighRX = -sinPhR * strideAmp - 0.07 * (1 - moveW) - inp.landImpact * 0.38 - pivotLiftR * 0.34;
    const calfLiftR = Math.max(0, cosPhR) * 0.96 * moveW + Math.max(0, -sinPhR) * 0.24 * moveW;
    const calfRX = calfLiftR + 0.15 * (1 - moveW) + inp.landImpact * 0.70 + pivotLiftR * 0.62;
    const footRX = clamp(-thighRX - calfRX * 0.54 + Math.max(0, -cosPhR) * 0.24 * moveW, -0.52, 0.58);
    const toeRX = -Math.max(0, -sinPhR) * 0.38 * moveW;

    // Airborne apex tuck -> descending landing brace
    const airTuck = this.airBlend;
    const vyNorm = clamp(inp.worldVy * 0.11, -0.45, 0.45);
    const fallBrace = clamp(-inp.worldVy / 14, 0, 1) * airTuck;

    this.targetEuler[BONE.THIGH_L].set(
      lerp(thighLX, -0.56 - vyNorm * 0.38 + fallBrace * 0.22, airTuck),
      lerp(0.06, 0.08, airTuck),
      lerp(strafeSpread + 0.04, 0.09, airTuck)
    );
    this.targetEuler[BONE.CALF_L].set(lerp(calfLX, 0.92 - fallBrace * 0.28, airTuck), 0, 0);
    this.targetEuler[BONE.FOOT_L].set(lerp(footLX, 0.34 - fallBrace * 0.22, airTuck), 0, 0);
    this.targetEuler[BONE.TOE_L].set(toeLX, 0, 0);

    this.targetEuler[BONE.THIGH_R].set(
      lerp(thighRX, -0.24 + vyNorm * 0.25 - fallBrace * 0.18, airTuck),
      lerp(-0.06, -0.08, airTuck),
      lerp(strafeSpread - 0.04, -0.09, airTuck)
    );
    this.targetEuler[BONE.CALF_R].set(lerp(calfRX, 0.46 + fallBrace * 0.22, airTuck), 0, 0);
    this.targetEuler[BONE.FOOT_R].set(lerp(footRX, 0.26 - fallBrace * 0.18, airTuck), 0, 0);
    this.targetEuler[BONE.TOE_R].set(toeRX, 0, 0);

    // =========================================================================
    // 4. LAYER 2: UPPER-BODY AIM-AT TRACKING, SPINE COUNTER-ROTATION & LEAN
    // =========================================================================
    let resolvedAimPitch = inp.aimPitch;
    if (inp.aimWorldPoint && inp.heroWorldPos) {
      const dx = inp.aimWorldPoint.x - inp.heroWorldPos.x;
      const dy = inp.aimWorldPoint.y - (inp.heroWorldPos.y + 1.42);
      const dz = inp.aimWorldPoint.z - inp.heroWorldPos.z;
      const horiz = Math.max(1.2, Math.hypot(dx, dz));
      resolvedAimPitch = lerp(inp.aimPitch, Math.atan2(dy, horiz), 0.65);
    }
    const aimPitchClamped = clamp(resolvedAimPitch, -0.78, 0.78);

    const counterYaw = sinL * 0.19 * moveW;
    const forwardLean = 0.04 + leanPitch * 0.85 + (isTemplar ? 0.035 : 0.01);

    // Distribute decoupled aimYawDelta smoothly across lumbar/thoracic spine, neck & head!
    this.targetEuler[BONE.SPINE_1].set(
      forwardLean * 0.46 + breath * 0.018,
      counterYaw * 0.42 + aimYawDelta * 0.24 + (isTemplar ? 0.05 : 0.02) * (1 - moveW),
      -pelvisRoll * 0.45 + leanRoll * 0.45
    );
    this.targetEuler[BONE.SPINE_2].set(
      forwardLean * 0.38 - aimPitchClamped * 0.24 + breath * 0.022,
      counterYaw * 0.38 + aimYawDelta * 0.28,
      -pelvisRoll * 0.28 + leanRoll * 0.32
    );
    this.targetEuler[BONE.SPINE_3].set(
      -aimPitchClamped * 0.28 + breath * 0.02,
      counterYaw * 0.32 + aimYawDelta * 0.24 + (isTemplar ? 0.06 : 0.03) * (1 - moveW),
      leanRoll * 0.16
    );
    this.targetEuler[BONE.NECK].set(-aimPitchClamped * 0.22, aimYawDelta * 0.12, -leanRoll * 0.14);
    this.targetEuler[BONE.HEAD].set(-aimPitchClamped * 0.28 - breath * 0.014, aimYawDelta * 0.14, -leanRoll * 0.12);

    // =========================================================================
    // 5. LAYER 3: HEROIC COMBAT ARM STANCES + LIVE AIM PITCH + WEAPON RECOIL
    // =========================================================================
    const armSwing = sinL * 0.44 * moveW;
    if (isTemplar) {
      this.targetEuler[BONE.CLAVICLE_L].set(0, 0, 0.02 + breath * 0.016 - shdRecoil * 0.18);
      this.targetEuler[BONE.UPPERARM_L].set(-0.38 + armSwing * 0.48 - aimPitchClamped * 0.18 + shdRecoil * 0.42, 0.14, -0.14);
      this.targetEuler[BONE.LOWERARM_L].set(-0.76 - shdRecoil * 0.38, 0.22, -0.06);
      this.targetEuler[BONE.HAND_L].set(0, 0, 0.08);

      this.targetEuler[BONE.CLAVICLE_R].set(0, 0, -0.02 - breath * 0.016 + wepRecoil * 0.15);
      this.targetEuler[BONE.UPPERARM_R].set(-0.30 - armSwing * 0.42 - aimPitchClamped * 0.14 + wepRecoil * 0.45, -0.14, 0.12);
      this.targetEuler[BONE.LOWERARM_R].set(-0.56 + wepRecoil * 0.35, -0.10, 0.05);
      this.targetEuler[BONE.HAND_R].set(0.14 + wepRecoil * 0.28, 0, -0.08);
    } else {
      // Aetherweaver: left arcane palm & right Astral Staff actively converge toward aim pitch!
      this.targetEuler[BONE.CLAVICLE_L].set(0, 0, 0.02 + breath * 0.016);
      this.targetEuler[BONE.UPPERARM_L].set(-0.44 + armSwing * 0.44 - aimPitchClamped * 0.32, 0.12, -0.16);
      this.targetEuler[BONE.LOWERARM_L].set(-0.72, 0.18, -0.04);
      this.targetEuler[BONE.HAND_L].set(-0.18 - aimPitchClamped * 0.18, 0, 0.12);

      this.targetEuler[BONE.CLAVICLE_R].set(0, 0, -0.02 - breath * 0.016);
      this.targetEuler[BONE.UPPERARM_R].set(-0.42 - armSwing * 0.32 - aimPitchClamped * 0.28 + wepRecoil * 0.38, -0.12, 0.16);
      this.targetEuler[BONE.LOWERARM_R].set(-0.66 + wepRecoil * 0.25, -0.12, 0.04);
      this.targetEuler[BONE.HAND_R].set(0.08 + wepRecoil * 0.22, 0, -0.04);
    }

    // =========================================================================
    // 6. LAYER 4: AEGIS BARRIER BRACE OVERLAY + PHYSICAL BLOCK RECOIL
    // =========================================================================
    if (this.shieldBlend > 0.01 && isTemplar) {
      const sb = this.shieldBlend;
      this.targetEuler[BONE.SPINE_2].y = lerp(this.targetEuler[BONE.SPINE_2].y, -0.24 + aimYawDelta * 0.25, sb);
      this.targetEuler[BONE.SPINE_3].y = lerp(this.targetEuler[BONE.SPINE_3].y, -0.20 + aimYawDelta * 0.22, sb);
      this.targetEuler[BONE.SPINE_2].x += shdRecoil * 0.24 * sb;
      this.targetEuler[BONE.UPPERARM_L].set(
        lerp(this.targetEuler[BONE.UPPERARM_L].x, -1.18 - aimPitchClamped * 0.35 + shdRecoil * 0.55, sb),
        lerp(this.targetEuler[BONE.UPPERARM_L].y, -0.22 - shdRecoil * 0.22, sb),
        lerp(this.targetEuler[BONE.UPPERARM_L].z, 0.08, sb)
      );
      this.targetEuler[BONE.LOWERARM_L].set(
        lerp(this.targetEuler[BONE.LOWERARM_L].x, -0.78 - shdRecoil * 0.35, sb),
        lerp(this.targetEuler[BONE.LOWERARM_L].y, -0.45, sb),
        0
      );
      this.targetEuler[BONE.UPPERARM_R].set(
        lerp(this.targetEuler[BONE.UPPERARM_R].x, 0.10, sb),
        lerp(this.targetEuler[BONE.UPPERARM_R].y, -0.18, sb),
        lerp(this.targetEuler[BONE.UPPERARM_R].z, -0.08, sb)
      );
      this.targetEuler[BONE.LOWERARM_R].x = lerp(this.targetEuler[BONE.LOWERARM_R].x, -0.88, sb);
    }

    // =========================================================================
    // 7. LAYER 5: FULL 10-ABILITY MULTI-PHASE CHOREOGRAPHY (KINETIC CHAIN WHIP)
    // =========================================================================
    let isCasting = false;
    let isWeaponTrailActive = false;

    if (inp.activeAbility && inp.abilityProgress > 0 && inp.abilityProgress < 1) {
      isCasting = true;
      const t = inp.abilityProgress;

      if (isTemplar) {
        if (inp.activeAbility === 'lmb') {
          const wind = smoothstep(0.0, 0.26, t) * (1 - smoothstep(0.26, 0.44, t));
          const slash = smoothstep(0.24, 0.54, t) * (1 - smoothstep(0.66, 1.0, t));
          const follow = smoothstep(0.50, 0.72, t) * (1 - smoothstep(0.72, 1.0, t));
          isWeaponTrailActive = t > 0.22 && t < 0.74;
          const step = inp.comboIndex % 3;

          if (step === 0) {
            // Diagonal Right-to-Left Heavy Greatsword Cleave (hip -> torso -> clavicle -> arm chain!)
            this.targetEuler[BONE.PELVIS].y += -wind * 0.26 + slash * 0.32;
            this.targetEuler[BONE.SPINE_1].y += -wind * 0.22 + slash * 0.28;
            this.targetEuler[BONE.SPINE_2].y += -wind * 0.60 + slash * 0.74;
            this.targetEuler[BONE.SPINE_3].y += -wind * 0.46 + slash * 0.62;
            this.targetEuler[BONE.SPINE_2].x += slash * 0.20 + follow * 0.08;
            this.targetEuler[BONE.CLAVICLE_R].y += -wind * 0.24 + slash * 0.34;
            this.targetEuler[BONE.UPPERARM_R].set(
              lerp(-0.34, -1.68, wind) + slash * 0.86 + wepRecoil * 0.45,
              -0.44 * wind + 0.96 * slash,
              -0.96 * wind - 0.22 * slash
            );
            this.targetEuler[BONE.LOWERARM_R].set(-0.45 - wind * 0.48 + slash * 0.28 + wepRecoil * 0.32, 0, 0);
            this.targetEuler[BONE.HAND_R].set(0.38 * slash + follow * 0.16, 0.26 * slash, -0.36 * slash);
            // Shield arm counter-balances cleave momentum
            this.targetEuler[BONE.UPPERARM_L].y += wind * 0.22 - slash * 0.34;
          } else if (step === 1) {
            // Reverse Left-to-Right Backhand Cleave
            this.targetEuler[BONE.PELVIS].y += wind * 0.28 - slash * 0.30;
            this.targetEuler[BONE.SPINE_2].y += wind * 0.66 - slash * 0.72;
            this.targetEuler[BONE.SPINE_3].y += wind * 0.50 - slash * 0.56;
            this.targetEuler[BONE.CLAVICLE_R].y += wind * 0.28 - slash * 0.32;
            this.targetEuler[BONE.UPPERARM_R].set(
              -1.18 * wind - 0.68 * slash + wepRecoil * 0.4,
              0.88 * wind - 0.68 * slash,
              0.18 * wind - 0.96 * slash
            );
            this.targetEuler[BONE.LOWERARM_R].set(-0.88 * wind - 0.28 * slash + wepRecoil * 0.28, 0, 0);
            this.targetEuler[BONE.HAND_R].set(0.24 * slash, -0.30 * slash, 0.26 * slash);
          } else {
            // 3rd Hit: Overhead Radiant Wave Two-Shoulder Slam!
            const raise = smoothstep(0.0, 0.32, t) * (1 - smoothstep(0.32, 0.50, t));
            const slam = smoothstep(0.32, 0.58, t) * (1 - smoothstep(0.72, 1.0, t));
            bones[BONE.PELVIS].position.y += raise * 0.05 - slam * 0.10;
            this.targetEuler[BONE.SPINE_1].x += -raise * 0.14 + slam * 0.22;
            this.targetEuler[BONE.SPINE_2].x += -raise * 0.26 + slam * 0.42;
            this.targetEuler[BONE.SPINE_3].x += -raise * 0.20 + slam * 0.28;
            this.targetEuler[BONE.UPPERARM_R].set(-2.52 * raise - 0.42 * slam + wepRecoil * 0.5, 0.16, -0.36 * raise - 0.22 * slam);
            this.targetEuler[BONE.LOWERARM_R].set(-0.62 * raise - 0.24 * slam, 0, 0);
            this.targetEuler[BONE.UPPERARM_L].set(-1.92 * raise - 0.56 * slam, -0.26, 0.26);
          }
        } else if (inp.activeAbility === 'q') {
          // Consecrated Sun-Ring: Plunges greatsword straight down into flagstones!
          const lift = smoothstep(0.0, 0.3, t) * (1 - smoothstep(0.3, 0.48, t));
          const plunge = smoothstep(0.32, 0.52, t) * (1 - smoothstep(0.75, 1.0, t));
          isWeaponTrailActive = t > 0.28 && t < 0.64;
          bones[BONE.PELVIS].position.y -= plunge * 0.20;
          this.targetEuler[BONE.THIGH_L].x -= plunge * 0.42;
          this.targetEuler[BONE.CALF_L].x += plunge * 0.68;
          this.targetEuler[BONE.SPINE_2].x += -lift * 0.22 + plunge * 0.48;
          this.targetEuler[BONE.UPPERARM_R].set(-2.42 * lift - 0.65 * plunge, 0.25 * plunge, -0.35);
          this.targetEuler[BONE.LOWERARM_R].set(-0.4, 0, 0);
          this.targetEuler[BONE.UPPERARM_L].set(-1.55 * lift - 0.82 * plunge, -0.3, 0.45);
        } else if (inp.activeAbility === 'f') {
          // Valiant Charge: Low bull-rush armored shoulder tackle!
          const dashW = bellCurve(t, 0.35);
          isWeaponTrailActive = dashW > 0.2;
          bones[BONE.PELVIS].position.y -= dashW * 0.12;
          this.targetEuler[BONE.SPINE_1].x += 0.30 * dashW;
          this.targetEuler[BONE.SPINE_2].x += 0.28 * dashW;
          this.targetEuler[BONE.SPINE_3].y += -0.48 * dashW;
          this.targetEuler[BONE.UPPERARM_L].set(-1.38 * dashW, -0.48 * dashW, 0.25);
          this.targetEuler[BONE.LOWERARM_L].set(-1.12 * dashW, 0, 0);
          this.targetEuler[BONE.UPPERARM_R].set(0.48 * dashW, -0.22, -0.68 * dashW);
        } else if (inp.activeAbility === 'e') {
          // Solar Judgment Ultimate: Soars skyward with blazing sword raised, then crashes earth!
          const ascend = smoothstep(0.0, 0.42, t) * (1 - smoothstep(0.48, 0.62, t));
          const slam = smoothstep(0.52, 0.68, t) * (1 - smoothstep(0.80, 1.0, t));
          isWeaponTrailActive = t > 0.14 && t < 0.82;
          bones[BONE.PELVIS].position.y -= slam * 0.22;
          this.targetEuler[BONE.SPINE_2].x += -0.40 * ascend + 0.58 * slam;
          this.targetEuler[BONE.SPINE_3].x += -0.30 * ascend + 0.36 * slam;
          this.targetEuler[BONE.UPPERARM_R].set(-2.72 * ascend - 0.55 * slam, 0.14, -0.42 * ascend - 0.16 * slam);
          this.targetEuler[BONE.LOWERARM_R].set(-0.35, 0, 0);
          this.targetEuler[BONE.UPPERARM_L].set(-2.35 * ascend - 0.42 * slam, 0, 0.62 * ascend + 0.35 * slam);
        }
      } else {
        // AETHERWEAVER EXPRESSIVE BATTLEMAGE CASTING (CONVERGED ON LIVE AIM PITCH!)
        if (inp.activeAbility === 'lmb') {
          const snap = bellCurve(t, 0.30);
          const leftHandCast = inp.comboIndex % 2 === 0;
          if (leftHandCast) {
            this.targetEuler[BONE.SPINE_2].y += -0.30 * snap;
            this.targetEuler[BONE.SPINE_3].y += -0.26 * snap;
            this.targetEuler[BONE.UPPERARM_L].set(-1.56 * snap - 0.35 * (1 - snap) - aimPitchClamped * 0.42, -0.18 * snap, 0.22);
            this.targetEuler[BONE.LOWERARM_L].set(-0.20 * snap - 0.70 * (1 - snap), 0, 0);
            this.targetEuler[BONE.HAND_L].set(-0.58 * snap, 0, 0);
          } else {
            this.targetEuler[BONE.SPINE_2].y += 0.30 * snap;
            this.targetEuler[BONE.SPINE_3].y += 0.24 * snap;
            this.targetEuler[BONE.UPPERARM_R].set(-1.54 * snap - 0.40 * (1 - snap) - aimPitchClamped * 0.42, 0.14 * snap, -0.25);
            this.targetEuler[BONE.LOWERARM_R].set(-0.30 * snap - 0.72 * (1 - snap), 0, 0);
          }
        } else if (inp.activeAbility === 'rmb') {
          // Pyroclasm Orb: Two-hand arcane gather inward, then explosive double-palm forward thrust!
          const gather = smoothstep(0.0, 0.36, t) * (1 - smoothstep(0.36, 0.52, t));
          const thrust = smoothstep(0.38, 0.58, t) * (1 - smoothstep(0.72, 1.0, t));
          this.targetEuler[BONE.SPINE_1].x += -0.12 * gather + 0.14 * thrust;
          this.targetEuler[BONE.SPINE_2].x += -0.22 * gather + 0.26 * thrust;
          this.targetEuler[BONE.UPPERARM_L].set(-0.92 * gather - 1.66 * thrust - aimPitchClamped * 0.45, 0.54 * gather - 0.18 * thrust, 0.42 * gather + 0.12 * thrust);
          this.targetEuler[BONE.LOWERARM_L].set(-1.46 * gather - 0.16 * thrust, 0, 0);
          this.targetEuler[BONE.UPPERARM_R].set(-0.92 * gather - 1.66 * thrust - aimPitchClamped * 0.45, -0.54 * gather + 0.18 * thrust, -0.42 * gather - 0.12 * thrust);
          this.targetEuler[BONE.LOWERARM_R].set(-1.46 * gather - 0.16 * thrust, 0, 0);
        } else if (inp.activeAbility === 'q') {
          // Aether Singularity: Sweeps Astral Staff majestically overhead & channels gravity vortex!
          const raise = bellCurve(t, 0.42);
          isWeaponTrailActive = raise > 0.24;
          this.targetEuler[BONE.SPINE_2].x += -0.20 * raise;
          this.targetEuler[BONE.UPPERARM_R].set(-2.36 * raise - 0.4 * (1 - raise), -0.18 * raise, -0.46 * raise);
          this.targetEuler[BONE.LOWERARM_R].set(-0.34, 0, 0);
          this.targetEuler[BONE.UPPERARM_L].set(-1.68 * raise - aimPitchClamped * 0.32, 0.26 * raise, 0.54 * raise);
          this.targetEuler[BONE.LOWERARM_L].set(-0.42 * raise, 0, 0);
        } else if (inp.activeAbility === 'f') {
          // Phase Blink: Sleek forward phase-lunge!
          const w = bellCurve(t, 0.3);
          this.targetEuler[BONE.SPINE_2].x += 0.34 * w;
          this.targetEuler[BONE.UPPERARM_L].set(0.58 * w, 0, 0.56 * w);
          this.targetEuler[BONE.UPPERARM_R].set(0.48 * w, 0, -0.56 * w);
        } else if (inp.activeAbility === 'e') {
          // Cataclysmic Supernova Ultimate: Levitates skyward summoning meteor, then hurls forward!
          const summon = smoothstep(0.0, 0.44, t) * (1 - smoothstep(0.52, 0.66, t));
          const hurl = smoothstep(0.54, 0.70, t) * (1 - smoothstep(0.82, 1.0, t));
          isWeaponTrailActive = t > 0.12 && t < 0.85;
          this.targetEuler[BONE.SPINE_2].x += -0.38 * summon + 0.40 * hurl;
          this.targetEuler[BONE.HEAD].x += -0.44 * summon + 0.16 * hurl;
          this.targetEuler[BONE.UPPERARM_L].set(-1.98 * summon - 1.56 * hurl - aimPitchClamped * 0.35, 0, 1.16 * summon + 0.15 * hurl);
          this.targetEuler[BONE.LOWERARM_L].set(-0.35 * summon - 0.12 * hurl, 0, 0);
          this.targetEuler[BONE.UPPERARM_R].set(-2.26 * summon - 1.56 * hurl - aimPitchClamped * 0.35, 0, -1.06 * summon - 0.15 * hurl);
          this.targetEuler[BONE.LOWERARM_R].set(-0.35 * summon - 0.12 * hurl, 0, 0);
        }
      }
    }

    // =========================================================================
    // 8. QUATERNION CONVERSION & CRITICALLY DAMPED INERTIALIZATION BLEND
    // =========================================================================
    const skipCape = (idx: number) => idx >= BONE.CAPE_1 && idx <= BONE.CAPE_4;
    for (let i = 1; i < bones.length; i++) {
      if (skipCape(i)) continue;
      this.targetQuats[i].setFromEuler(this.targetEuler[i]);
    }

    // Detect discrete state transitions to inject C1 smooth Quaternion Inertialization!
    const locoState = !inp.grounded ? 'air' : isMoving ? 'move' : this.turnPivotActive ? 'pivot' : 'idle';
    const stateSig = `${locoState}|${inp.activeAbility ?? 'none'}|${inp.comboIndex}|${inp.shieldActive ? 1 : 0}`;
    if (this.lastStateSignature && stateSig !== this.lastStateSignature) {
      this.inertializer.triggerTransition(this.targetQuats, skipCape);
    }
    this.lastStateSignature = stateSig;

    const halfLife = inp.activeAbility ? 0.085 : 0.115;
    this.inertializer.updateBones(bones, this.targetQuats, dt, halfLife, skipCape);

    // Compute exact foot stance weights (0 during swing or Turn-in-Place pivot lift, 1 when planted!)
    let leftStance = inp.grounded ? clamp(1 - Math.max(0, cosL) * moveW * 1.22, 0.05, 1) : 0;
    let rightStance = inp.grounded ? clamp(1 - Math.max(0, cosPhR) * moveW * 1.22, 0.05, 1) : 0;
    if (this.turnPivotActive && inp.grounded) {
      if (pivotLiftL > 0.15) leftStance = clamp(1 - pivotLiftL * 0.95, 0.05, 1);
      if (pivotLiftR > 0.15) rightStance = clamp(1 - pivotLiftR * 0.95, 0.05, 1);
    }

    return {
      resolvedRootYaw: this.lowerBodyYaw,
      aimYawDelta,
      isTurningInPlace: this.turnPivotActive,
      turnPivotDir: this.turnPivotSign,
      leftFootStance: leftStance,
      rightFootStance: rightStance,
      moveSpeedNorm: this.smoothedSpeed,
      isCasting,
      isWeaponTrailActive,
    };
  }
}
