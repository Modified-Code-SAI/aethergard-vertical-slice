import * as THREE from 'three';
import { AbilitySlot, HeroId } from '../types/game';
import { computeDynamicStrideLength, sampleBiomechanicalGait } from './gaitCurves';
import { BONE, BONE_COUNT, HeroVisualRig } from './heroRig';
import { QuaternionInertializer } from './inertializer';
import {
  applyScapulohumeralRhythm,
  clampAnatomicalEuler,
  composeBindAwareArmChain,
  enforceCumulativeSpineLimits,
  updateAnatomicalTwistBones,
} from './jointConstraints';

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
  /** Optional desired input direction in world XZ for Start/Stop/180-Pivot anticipation */
  wishDirX?: number;
  wishDirZ?: number;
  isWalking?: boolean;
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

export type LocoStateName = 'idle' | 'start' | 'move' | 'pivot' | 'stop' | 'turn_pivot' | 'air';

export interface AnimOutput {
  /** Decoupled lower-body root facing yaw (rad) for Turn-in-Place & 8-way hip lead */
  resolvedRootYaw: number;
  /** Signed aim twist offset (aimYaw - resolvedRootYaw) carried by spine/neck/head */
  aimYawDelta: number;
  isTurningInPlace: boolean;
  turnPivotDir: -1 | 0 | 1;
  leftFootStance: number; // 1 when planted, 0 when mid-swing
  rightFootStance: number; // 1 when planted, 0 when mid-swing
  /** 1 during flat mid-stance (align full sole to slope), 0 at heel-strike / toe-off roll */
  leftFootFlat: number;
  rightFootFlat: number;
  /** Exact displacement-coupled gait phase (rad) for 1:1 camera stride bob sync */
  stridePhase: number;
  locoState: LocoStateName;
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

function lerpEulerTo(dst: THREE.Euler, tx: number, ty: number, tz: number, w: number): void {
  dst.x = lerp(dst.x, tx, w);
  dst.y = lerp(dst.y, ty, w);
  dst.z = lerp(dst.z, tz, w);
}

/**
 * AAA Biomechanical Hero Animation Engine (v5.0 — 33-Bone Anatomical Rig):
 * - Displacement-coupled Winter/Inman cubic Hermite gait curves (Walk / Jog / Sprint / Strafe / Backpedal)
 * - Full Locomotion FSM: Alive Idle, Start Step, 8-Way Gait, 180° Cut Pivot, Braking Stop, 2-Step Turn-in-Place, 4-Phase Jump/Land
 * - Pure Anatomical Neutral Arm Authoring with Automatic A-Pose Bind-Frame Compensation (zero outward elbow winging!)
 * - Codman's Scapulohumeral Rhythm + Soft-Saturating Anatomical ROM Clamps + Cumulative Spine Twist Cap (<= 54 deg)
 * - Envelope-Blended, Kinetic-Chain Staggered 10-Ability Combat Choreography (ZERO A-pose snaps!)
 * - True C1 Quaternion + Pelvis-Position Inertializer + 6-Bone Swing-Twist Distribution
 */
export class HeroAnimationEngine {
  private stridePhase = 0;
  private smoothedSpeedMps = 0;
  private smoothedSpeedNorm = 0;
  private smoothedVx = 0;
  private smoothedVz = 0;
  private airBlend = 0;
  private shieldBlend = 0;
  private wasGrounded = true;
  private wasMoving = false;
  private takeoffPushSide: 1 | -1 = 1; // +1 = left leg pushed off, -1 = right leg pushed off

  // Start / Stop / 180-Pivot transient athletic step timers
  private startTimer = 0;
  private stopTimer = 0;
  private stopLeadSide: 1 | -1 = 1;
  private pivotCutTimer = 0;
  private pivotCutSign: 1 | -1 = 1;

  // Decoupled lower-body facing & 2-Step Turn-in-Place pivot state
  private lowerBodyYaw = 0;
  private yawInitialized = false;
  private turnPivotActive = false;
  private turnPivotElapsed = 0;
  private readonly turnPivotDuration = 0.36;
  private turnPivotStartYaw = 0;
  private turnPivotTargetYaw = 0;
  private turnPivotSign: -1 | 0 | 1 = 0;

  // Physics-derived acceleration lean & banking springs
  private readonly leanPitchSpring: Spring1D = { x: 0, v: 0 };
  private readonly leanRollSpring: Spring1D = { x: 0, v: 0 };
  // Tactile combat weapon-hit / shield-block recoil springs
  private readonly weaponRecoilSpring: Spring1D = { x: 0, v: 0 };
  private readonly shieldRecoilSpring: Spring1D = { x: 0, v: 0 };

  // True C1 Quaternion + Pelvis Inertializer & transition signature
  private readonly inertializer: QuaternionInertializer;
  private lastStateSignature = '';
  private lastLeftStance = 1;
  private lastRightStance = 1;

  // Zero-allocation scratch Euler, Quaternion & Pelvis buffers
  private readonly targetEuler: THREE.Euler[] = [];
  private readonly targetQuats: THREE.Quaternion[] = [];
  private readonly targetPelvisPos = new THREE.Vector3();

  constructor(boneCount = BONE_COUNT) {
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
    this.startTimer = 0;
    this.stopTimer = 0;
    this.pivotCutTimer = 0;
    this.inertializer.reset();
  }

  /**
   * Injects tactile impact recoil into the hero's weapon arm (on melee hit)
   * or shield arm (when blocking incoming strikes/projectiles).
   */
  public triggerWeaponRecoil(intensity = 1.0, isShieldBlock = false): void {
    if (isShieldBlock) {
      this.shieldRecoilSpring.v += 9.2 * clamp(intensity, 0.25, 1.8);
    } else {
      this.weaponRecoilSpring.v -= 8.4 * clamp(intensity, 0.25, 1.8);
    }
  }

  public update(rig: HeroVisualRig, inp: AnimInput): AnimOutput {
    const dt = Math.min(Math.max(inp.dt, 0.001), 0.05);
    const bones = rig.bones;

    if (!this.yawInitialized) {
      this.lowerBodyYaw = inp.aimYaw;
      this.yawInitialized = true;
    }

    if (inp.isDead) {
      return {
        resolvedRootYaw: this.lowerBodyYaw,
        aimYawDelta: 0,
        isTurningInPlace: false,
        turnPivotDir: 0,
        leftFootStance: 0,
        rightFootStance: 0,
        leftFootFlat: 0,
        rightFootFlat: 0,
        stridePhase: this.stridePhase,
        locoState: 'idle',
        moveSpeedNorm: 0,
        isCasting: false,
        isWeaponTrailActive: false,
      };
    }

    // =========================================================================
    // 1. DECOUPLED LOWER-BODY FACING: 2-STEP TURN-IN-PLACE & 8-WAY HIP LEAD
    // =========================================================================
    const horizSpeed = Math.hypot(inp.worldVx, inp.worldVz);
    const normSpeed = clamp(horizSpeed / Math.max(inp.maxSpeed, 0.01), 0, 1.35);
    const isMoving = horizSpeed > 0.32;

    const wishX = inp.wishDirX ?? 0;
    const wishZ = inp.wishDirZ ?? 0;
    const hasWish = Math.hypot(wishX, wishZ) > 0.1;

    // Detect grounded Start / Braking Stop / 180° Cut Pivot transitions
    if (inp.grounded && !inp.isDashing) {
      if (isMoving && !this.wasMoving && hasWish) {
        this.startTimer = 0.22;
        this.stopTimer = 0;
      } else if (!hasWish && this.wasMoving && horizSpeed > 1.8) {
        this.stopTimer = 0.26;
        this.stopLeadSide = this.lastLeftStance >= this.lastRightStance ? 1 : -1;
      }
      if (hasWish && horizSpeed > 2.4 && this.pivotCutTimer <= 0) {
        const velDotWish = (inp.worldVx * wishX + inp.worldVz * wishZ) / (horizSpeed * Math.hypot(wishX, wishZ));
        if (velDotWish < -0.40) {
          this.pivotCutTimer = 0.28;
          const crossY = inp.worldVz * wishX - inp.worldVx * wishZ;
          this.pivotCutSign = crossY >= 0 ? 1 : -1;
        }
      }
    }
    this.wasMoving = isMoving;
    this.startTimer = Math.max(0, this.startTimer - dt);
    this.stopTimer = Math.max(0, this.stopTimer - dt);
    this.pivotCutTimer = Math.max(0, this.pivotCutTimer - dt);

    // Record exact push-off foot at jump takeoff!
    if (this.wasGrounded && !inp.grounded) {
      this.takeoffPushSide = this.lastLeftStance >= this.lastRightStance ? 1 : -1;
    }
    this.wasGrounded = inp.grounded;

    if (isMoving || inp.isDashing || this.airBlend > 0.35) {
      this.turnPivotActive = false;
      this.turnPivotElapsed = 0;
      this.turnPivotSign = 0;

      let desiredLowerYaw = inp.aimYaw;
      if (isMoving && !inp.shieldActive) {
        const travelYaw = Math.atan2(inp.worldVx, inp.worldVz);
        const relTravel = wrapAngle(travelYaw - inp.aimYaw);
        if (Math.abs(relTravel) <= 1.98) {
          // Forward, diagonal, or sidestep: lead hips cleanly up to +/-38 deg while torso locks on crosshair!
          desiredLowerYaw = inp.aimYaw + clamp(relTravel * 0.62, -0.66, 0.66);
        } else {
          // Backpedal: angle hips subtly (~26 deg) so retreating stride stays balanced
          const backDelta = wrapAngle(relTravel - Math.sign(relTravel || 1) * Math.PI);
          desiredLowerYaw = inp.aimYaw + clamp(backDelta * 0.42, -0.45, 0.45);
        }
      }

      const yawErr = wrapAngle(desiredLowerYaw - this.lowerBodyYaw);
      const alignRate = inp.isDashing ? 20 : inp.activeAbility ? 14.5 : 11.0;
      this.lowerBodyYaw = wrapAngle(this.lowerBodyYaw + yawErr * (1 - Math.exp(-alignRate * dt)));
    } else {
      // Stationary: plant boots cleanly on flagstones & track mouse with spine/neck/head up to +/-52 deg!
      const aimDelta = wrapAngle(inp.aimYaw - this.lowerBodyYaw);
      const pivotThreshold = inp.activeAbility ? 0.58 : 0.91;

      if (!this.turnPivotActive && Math.abs(aimDelta) > pivotThreshold) {
        this.turnPivotActive = true;
        this.turnPivotElapsed = 0;
        this.turnPivotStartYaw = this.lowerBodyYaw;
        this.turnPivotTargetYaw = inp.aimYaw;
        this.turnPivotSign = aimDelta >= 0 ? 1 : -1;
      }

      if (this.turnPivotActive) {
        this.turnPivotElapsed += dt;
        this.turnPivotTargetYaw = inp.aimYaw;
        const u = clamp(this.turnPivotElapsed / this.turnPivotDuration, 0, 1);
        // Smooth S-curve root yaw synced to the 2-step foot lift arc!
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

    const aimYawDelta = clamp(wrapAngle(inp.aimYaw - this.lowerBodyYaw), -1.14, 1.14);

    // Project world velocity & acceleration into resolved lower-body local frame (+Z fwd, +X left)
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
    this.targetPelvisPos.copy(restPelvis);

    const smoothRate = 1 - Math.exp(-14 * dt);
    this.smoothedSpeedMps = lerp(this.smoothedSpeedMps, horizSpeed, smoothRate);
    this.smoothedSpeedNorm = lerp(this.smoothedSpeedNorm, normSpeed, smoothRate);
    this.smoothedVx = lerp(this.smoothedVx, localVx / Math.max(inp.maxSpeed, 0.01), smoothRate);
    this.smoothedVz = lerp(this.smoothedVz, localVz / Math.max(inp.maxSpeed, 0.01), smoothRate);
    this.airBlend = lerp(this.airBlend, inp.grounded ? 0 : 1, 1 - Math.exp(-14 * dt));
    this.shieldBlend = lerp(this.shieldBlend, inp.shieldActive ? 1 : 0, 1 - Math.exp(-16 * dt));

    // =========================================================================
    // 2. PHYSICS-DERIVED ACCELERATION LEAN, BRAKING BRACE & CENTRIPETAL BANKING
    // =========================================================================
    const isTemplar = inp.heroId === 'templar';
    const massFactor = clamp(90 / Math.max(45, inp.massKg), 0.72, 1.22);
    const targetAccelPitch = clamp(localAz * 0.0085 * massFactor, -0.18, 0.22);
    const targetAccelRoll = clamp(-localAx * 0.0095 * massFactor - this.smoothedVx * 0.075, -0.20, 0.20);
    const leanPitch = clamp(stepSpring(this.leanPitchSpring, targetAccelPitch, 11.5, 0.78, dt), -0.20, 0.24);
    const leanRoll = clamp(stepSpring(this.leanRollSpring, targetAccelRoll, 11.0, 0.78, dt), -0.22, 0.22);

    // Step tactile combat recoil springs
    const wepRecoil = clamp(stepSpring(this.weaponRecoilSpring, 0, 22, 0.58, dt), -0.40, 0.32);
    const shdRecoil = clamp(stepSpring(this.shieldRecoilSpring, 0, 20, 0.62, dt), -0.32, 0.40);

    // =========================================================================
    // 3. EXACT DISPLACEMENT-COUPLED BIOMECHANICAL GAIT PHASE (ZERO SKATING!)
    // =========================================================================
    const legLen = Math.max(0.72, rig.upperLegLen + rig.lowerLegLen);
    const backW = clamp((-this.smoothedVz - 0.18) / 0.52, 0, 1);
    const strafeW = clamp((Math.abs(this.smoothedVx) - Math.abs(this.smoothedVz) * 0.45 - 0.15) / 0.55, 0, 1);
    const dynamicStrideLen = computeDynamicStrideLength(this.smoothedSpeedMps, legLen, backW, strafeW);

    if (this.smoothedSpeedMps > 0.16 && inp.grounded) {
      const dPhase = (Math.PI * 2 * this.smoothedSpeedMps * dt) / dynamicStrideLen;
      this.stridePhase = (this.stridePhase + dPhase) % (Math.PI * 2);
      if (this.stridePhase < 0) this.stridePhase += Math.PI * 2;
    }

    const gait = sampleBiomechanicalGait(
      this.stridePhase,
      this.smoothedSpeedMps,
      this.smoothedVx,
      this.smoothedVz,
      isTemplar
    );

    const moveW = smoothstep(0.18, 1.05, this.smoothedSpeedMps) * (1 - this.airBlend * 0.90);
    const idleW = 1 - moveW;

    // Alive multi-harmonic breathing & organic idle weight shift
    const breathPrimary = Math.sin(inp.timeSec * 1.65); // ~0.26 Hz natural resting respiration
    const breathSub = Math.sin(inp.timeSec * 3.30 + 0.6) * 0.22;
    const breath = breathPrimary + breathSub;
    const idleSway = Math.sin(inp.timeSec * 0.92) * idleW * (1 - this.airBlend);

    // =========================================================================
    // 4. LAYER 1: ALIVE IDLE, 8-WAY GAIT, START/STOP/PIVOT & 2-STEP TURN-IN-PLACE
    // =========================================================================
    // 2-Step Turn-in-Place foot arcs: outside lead foot steps first (0..0.56), inside trailing closes (0.44..1.00)!
    const pivotT = this.turnPivotActive ? clamp(this.turnPivotElapsed / this.turnPivotDuration, 0, 1) : 0;
    const step1 = this.turnPivotActive ? bellCurve(clamp(pivotT / 0.56, 0, 1), 0.46) : 0;
    const step2 = this.turnPivotActive ? bellCurve(clamp((pivotT - 0.44) / 0.56, 0, 1), 0.48) : 0;
    const turnLiftL = this.turnPivotSign > 0 ? step1 : this.turnPivotSign < 0 ? step2 : 0;
    const turnLiftR = this.turnPivotSign < 0 ? step1 : this.turnPivotSign > 0 ? step2 : 0;
    const turnPelvisShift = (turnLiftR - turnLiftL) * 0.032; // Shift weight onto planted foot!
    const turnDrop = this.turnPivotActive ? -0.022 * (step1 * 0.6 + step2 * 0.5) : 0;

    // Start / Stop / 180-Cut transient envelopes
    const startW = this.startTimer > 0 ? bellCurve(1 - this.startTimer / 0.22, 0.35) : 0;
    const stopW = this.stopTimer > 0 ? bellCurve(1 - this.stopTimer / 0.26, 0.30) : 0;
    const cutW = this.pivotCutTimer > 0 ? bellCurve(1 - this.pivotCutTimer / 0.28, 0.38) : 0;

    // Asymmetric heroic idle guard stance (lead left foot forward, soft unlocked knees, rear foot splayed!)
    const idleHipLX = isTemplar ? -0.13 : -0.10;
    const idleKneeLX = isTemplar ? 0.24 : 0.19;
    const idleAnkLX = isTemplar ? -0.10 : -0.08;
    const idleHipRX = isTemplar ? 0.09 : 0.06;
    const idleKneeRX = isTemplar ? 0.20 : 0.16;
    const idleAnkRX = isTemplar ? -0.06 : -0.05;

    // Pelvis height & lateral shift (all smoothly combined and passed to C1 Pelvis Inertializer!)
    const idleStanceDrop = isTemplar ? -0.030 : -0.022;
    const landDrop = -inp.landImpact * 0.165;
    const ultLevitate =
      inp.heroId === 'aetherweaver' && inp.activeAbility === 'e'
        ? bellCurve(inp.abilityProgress, 0.45) * 0.88
        : 0;

    this.targetPelvisPos.y =
      restPelvis.y +
      idleStanceDrop * idleW +
      gait.pelvisBobY * moveW +
      landDrop +
      turnDrop -
      stopW * 0.045 -
      cutW * 0.062 +
      ultLevitate;
    this.targetPelvisPos.x =
      restPelvis.x +
      gait.pelvisShiftX * moveW +
      idleSway * 0.018 +
      turnPelvisShift -
      cutW * this.pivotCutSign * 0.038;

    const pelvisYaw =
      gait.pelvisYaw * moveW +
      (isTemplar ? -0.14 : -0.09) * idleW +
      cutW * this.pivotCutSign * 0.22;
    const pelvisRoll =
      gait.pelvisRoll * moveW +
      idleSway * 0.024 +
      leanRoll * 0.46 +
      cutW * this.pivotCutSign * 0.14;
    const pelvisPitch =
      0.04 * moveW +
      leanPitch * 0.48 +
      startW * 0.09 -
      stopW * 0.07 +
      inp.landImpact * 0.20;
    this.targetEuler[BONE.PELVIS].set(pelvisPitch, pelvisYaw, pelvisRoll);

    // Grounded leg blend (Idle Guard <-> Biomechanical Gait + Braking Stop + Turn-in-Place + Landing Squat!)
    const stopBrakeL = stopW * (this.stopLeadSide > 0 ? 1 : 0.35);
    const stopBrakeR = stopW * (this.stopLeadSide < 0 ? 1 : 0.35);

    const gHipLX =
      lerp(idleHipLX, gait.left.hipX, moveW) -
      inp.landImpact * 0.44 -
      turnLiftL * 0.36 -
      stopBrakeL * 0.24 -
      cutW * 0.16;
    const gKneeLX =
      lerp(idleKneeLX, gait.left.kneeX, moveW) +
      inp.landImpact * 0.78 +
      turnLiftL * 0.64 +
      stopBrakeL * 0.36 +
      cutW * 0.32;
    const gAnkLX =
      lerp(idleAnkLX, gait.left.ankleX, moveW) -
      inp.landImpact * 0.24 -
      turnLiftL * 0.16 -
      stopBrakeL * 0.12;
    const gToeLX = lerp(0, gait.left.toeX, moveW) - startW * 0.22;

    const gHipRX =
      lerp(idleHipRX, gait.right.hipX, moveW) -
      inp.landImpact * 0.44 -
      turnLiftR * 0.36 -
      stopBrakeR * 0.24 -
      cutW * 0.16;
    const gKneeRX =
      lerp(idleKneeRX, gait.right.kneeX, moveW) +
      inp.landImpact * 0.78 +
      turnLiftR * 0.64 +
      stopBrakeR * 0.36 +
      cutW * 0.32;
    const gAnkRX =
      lerp(idleAnkRX, gait.right.ankleX, moveW) -
      inp.landImpact * 0.24 -
      turnLiftR * 0.16 -
      stopBrakeR * 0.12;
    const gToeRX = lerp(0, gait.right.toeX, moveW) - startW * 0.22;

    // 4-Phase Airborne Jump Arc (Asymmetric Push-Off -> Apex Float -> Forefoot Landing Reach!)
    const airTuck = this.airBlend;
    const ascentT = clamp(inp.worldVy / 8.5, 0, 1);
    const descentT = clamp(-inp.worldVy / 13.0, 0, 1);
    const leftIsPush = this.takeoffPushSide > 0;

    // Push-off leg extends straighter during takeoff while opposite lead knee drives upward!
    const airHipL = leftIsPush
      ? lerp(-0.16, 0.20, ascentT) - descentT * 0.14
      : lerp(-0.46, -0.82, ascentT) + descentT * 0.24;
    const airKneeL = leftIsPush
      ? lerp(0.42, 0.16, ascentT) + descentT * 0.12
      : lerp(0.76, 1.24, ascentT) - descentT * 0.44;
    const airAnkL = leftIsPush
      ? lerp(0.18, 0.42, ascentT) - descentT * 0.06
      : lerp(0.08, -0.14, ascentT) + descentT * 0.26;

    const airHipR = !leftIsPush
      ? lerp(-0.16, 0.20, ascentT) - descentT * 0.14
      : lerp(-0.46, -0.82, ascentT) + descentT * 0.24;
    const airKneeR = !leftIsPush
      ? lerp(0.42, 0.16, ascentT) + descentT * 0.12
      : lerp(0.76, 1.24, ascentT) - descentT * 0.44;
    const airAnkR = !leftIsPush
      ? lerp(0.18, 0.42, ascentT) - descentT * 0.06
      : lerp(0.08, -0.14, ascentT) + descentT * 0.26;

    this.targetEuler[BONE.THIGH_L].set(
      lerp(gHipLX, airHipL, airTuck),
      lerp(lerp(0.10, gait.left.hipY, moveW), 0.08, airTuck),
      lerp(lerp(0.06, gait.left.hipZ, moveW), 0.10, airTuck)
    );
    this.targetEuler[BONE.CALF_L].set(lerp(gKneeLX, airKneeL, airTuck), 0, 0);
    this.targetEuler[BONE.FOOT_L].set(lerp(gAnkLX, airAnkL, airTuck), 0, 0);
    this.targetEuler[BONE.TOE_L].set(lerp(gToeLX, -0.12 * descentT, airTuck), 0, 0);

    this.targetEuler[BONE.THIGH_R].set(
      lerp(gHipRX, airHipR, airTuck),
      lerp(lerp(-0.18, gait.right.hipY, moveW), -0.08, airTuck),
      lerp(lerp(-0.07, gait.right.hipZ, moveW), -0.10, airTuck)
    );
    this.targetEuler[BONE.CALF_R].set(lerp(gKneeRX, airKneeR, airTuck), 0, 0);
    this.targetEuler[BONE.FOOT_R].set(lerp(gAnkRX, airAnkR, airTuck), 0, 0);
    this.targetEuler[BONE.TOE_R].set(lerp(gToeRX, -0.12 * descentT, airTuck), 0, 0);

    // =========================================================================
    // 5. LAYER 2: UPPER-BODY AIM CONVERGENCE, SPINE COUNTER-ROTATION & BREATHING
    // =========================================================================
    let resolvedAimPitch = inp.aimPitch;
    if (inp.aimWorldPoint && inp.heroWorldPos) {
      const dx = inp.aimWorldPoint.x - inp.heroWorldPos.x;
      const dy = inp.aimWorldPoint.y - (inp.heroWorldPos.y + 1.42);
      const dz = inp.aimWorldPoint.z - inp.heroWorldPos.z;
      const horiz = Math.max(1.2, Math.hypot(dx, dz));
      resolvedAimPitch = lerp(inp.aimPitch, Math.atan2(dy, horiz), 0.65);
    }
    const aimPitchClamped = clamp(resolvedAimPitch, -0.74, 0.74);

    const counterYaw = gait.thoraxCounterYaw * moveW;
    const forwardLean =
      lerp(isTemplar ? 0.045 : 0.025, gait.torsoLeanX, moveW) +
      leanPitch * 0.75 +
      startW * 0.12 -
      stopW * 0.08 +
      inp.landImpact * 0.16;

    // Distribute decoupled aimYawDelta naturally across lumbar, thoracic, cervical spine & head!
    this.targetEuler[BONE.SPINE_1].set(
      forwardLean * 0.42 + breath * 0.014,
      counterYaw * 0.34 + aimYawDelta * 0.22 + (isTemplar ? 0.06 : 0.03) * idleW,
      -pelvisRoll * 0.48 + leanRoll * 0.40 - idleSway * 0.016
    );
    this.targetEuler[BONE.SPINE_2].set(
      forwardLean * 0.36 - aimPitchClamped * 0.22 + breath * 0.022,
      counterYaw * 0.36 + aimYawDelta * 0.26 + (isTemplar ? 0.05 : 0.03) * idleW,
      -pelvisRoll * 0.28 + leanRoll * 0.28
    );
    this.targetEuler[BONE.SPINE_3].set(
      forwardLean * 0.18 - aimPitchClamped * 0.24 + breath * 0.024,
      counterYaw * 0.30 + aimYawDelta * 0.24 + (isTemplar ? 0.06 : 0.03) * idleW,
      leanRoll * 0.15
    );
    // Gaze-stabilized cervical neck & head counter-pitch slightly against breathing & gait bob!
    this.targetEuler[BONE.NECK].set(
      -aimPitchClamped * 0.24 - forwardLean * 0.22 - breath * 0.012,
      aimYawDelta * 0.14,
      -leanRoll * 0.14
    );
    this.targetEuler[BONE.HEAD].set(
      -aimPitchClamped * 0.30 - forwardLean * 0.28 - breath * 0.020,
      aimYawDelta * 0.16,
      -leanRoll * 0.12
    );

    // =========================================================================
    // 6. LAYER 3: ANATOMICAL NEUTRAL COMBAT ARM STANCES + DYNAMIC GAIT ARM PUMP
    //    (Authored in pure neutral space: 0 = arm at side, -X = forward raise,
    //     +Z/-Z = outward abduction; bind-frame A-pose compensation applied later!)
    // =========================================================================
    const armDrive = gait.armSwingDrive * moveW;
    const armAmpL = lerp(0.16, 0.62, moveW) * (isTemplar ? 0.72 : 0.92);
    const armAmpR = lerp(0.16, 0.56, moveW) * (isTemplar ? 0.62 : 0.76);
    const landFlare = inp.landImpact * 0.26 + airTuck * 0.22;

    if (isTemplar) {
      // Vaelor: Left arm bears Aegis Shield protectively forward; Right arm carries Dawnbreaker balanced at hip/ready!
      this.targetEuler[BONE.CLAVICLE_L].set(0, -0.04, 0.03 + breath * 0.020 - shdRecoil * 0.16);
      this.targetEuler[BONE.UPPERARM_L].set(
        -0.46 + armDrive * armAmpL - aimPitchClamped * 0.18 + shdRecoil * 0.38,
        0.16 + armDrive * 0.10,
        0.18 + landFlare + breath * 0.015
      );
      this.targetEuler[BONE.LOWERARM_L].set(
        lerp(-0.98, Math.min(-0.68, gait.armElbowBase - armDrive * gait.armElbowPump * 0.5), moveW * 0.45) - shdRecoil * 0.32,
        0,
        0
      );
      this.targetEuler[BONE.HAND_L].set(0.06, 0.34, 0.06);

      this.targetEuler[BONE.CLAVICLE_R].set(0, 0.04, -0.03 - breath * 0.020 + wepRecoil * 0.14);
      this.targetEuler[BONE.UPPERARM_R].set(
        -0.28 - armDrive * armAmpR - aimPitchClamped * 0.14 + wepRecoil * 0.40,
        -0.18 - armDrive * 0.10,
        -0.22 - landFlare - breath * 0.015
      );
      this.targetEuler[BONE.LOWERARM_R].set(
        lerp(-0.68, Math.min(-0.48, gait.armElbowBase + armDrive * gait.armElbowPump * 0.45), moveW * 0.42) + wepRecoil * 0.30,
        0,
        0
      );
      this.targetEuler[BONE.HAND_R].set(0.14 + wepRecoil * 0.24, -0.22, -0.06);
    } else {
      // Lyra: Agile poised battlemage stance — left weave palm elevated & responsive, right Astral Staff held gracefully!
      this.targetEuler[BONE.CLAVICLE_L].set(0, -0.03, 0.025 + breath * 0.020);
      this.targetEuler[BONE.UPPERARM_L].set(
        -0.42 + armDrive * armAmpL - aimPitchClamped * 0.30,
        0.14 + armDrive * 0.12,
        0.16 + landFlare + breath * 0.018
      );
      this.targetEuler[BONE.LOWERARM_L].set(
        lerp(-0.88, gait.armElbowBase - armDrive * gait.armElbowPump, moveW * 0.55),
        0,
        0
      );
      this.targetEuler[BONE.HAND_L].set(-0.18 - aimPitchClamped * 0.16, 0.46, 0.08);

      this.targetEuler[BONE.CLAVICLE_R].set(0, 0.03, -0.025 - breath * 0.020);
      this.targetEuler[BONE.UPPERARM_R].set(
        -0.36 - armDrive * armAmpR - aimPitchClamped * 0.26 + wepRecoil * 0.32,
        -0.14 - armDrive * 0.08,
        -0.20 - landFlare - breath * 0.015
      );
      this.targetEuler[BONE.LOWERARM_R].set(
        lerp(-0.76, Math.min(-0.52, gait.armElbowBase + armDrive * gait.armElbowPump * 0.5), moveW * 0.45) + wepRecoil * 0.22,
        0,
        0
      );
      this.targetEuler[BONE.HAND_R].set(0.08 + wepRecoil * 0.18, -0.18, -0.05);
    }

    // =========================================================================
    // 7. LAYER 4: AEGIS BARRIER BRACE OVERLAY + PHYSICAL BLOCK RECOIL
    // =========================================================================
    if (this.shieldBlend > 0.01 && isTemplar) {
      const sb = this.shieldBlend;
      this.targetEuler[BONE.SPINE_2].y = lerp(this.targetEuler[BONE.SPINE_2].y, -0.22 + aimYawDelta * 0.24, sb);
      this.targetEuler[BONE.SPINE_3].y = lerp(this.targetEuler[BONE.SPINE_3].y, -0.18 + aimYawDelta * 0.20, sb);
      this.targetEuler[BONE.SPINE_2].x += (0.08 + shdRecoil * 0.22) * sb;
      lerpEulerTo(
        this.targetEuler[BONE.UPPERARM_L],
        -1.22 - aimPitchClamped * 0.32 + shdRecoil * 0.46,
        -0.38 - shdRecoil * 0.18,
        0.16,
        sb
      );
      lerpEulerTo(this.targetEuler[BONE.LOWERARM_L], -0.96 - shdRecoil * 0.28, 0, 0, sb);
      lerpEulerTo(this.targetEuler[BONE.HAND_L], 0.04, 0.72, 0.04, sb);
      lerpEulerTo(this.targetEuler[BONE.UPPERARM_R], 0.08, -0.22, -0.28, sb);
      lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.92, 0, 0, sb);
    }

    // =========================================================================
    // 8. LAYER 5: ENVELOPE-BLENDED 10-ABILITY KINETIC CHAIN CHOREOGRAPHY
    //    (ZERO destructive .set() snaps to A-pose at t=0 or t=1! Every pose
    //     blends cleanly from base stance with proximal-to-distal whip stagger!)
    // =========================================================================
    let isCasting = false;
    let isWeaponTrailActive = false;

    if (inp.activeAbility && inp.abilityProgress > 0 && inp.abilityProgress < 1) {
      isCasting = true;
      const t = inp.abilityProgress;
      // Smooth entry/exit envelope guarantees ZERO A-pose drops at cast boundaries!
      const castEnv = smoothstep(0.0, 0.14, t) * (1 - smoothstep(0.84, 1.0, t));
      // Proximal-to-distal kinetic chain stagger (pelvis leads -> spine -> arm -> wrist!)
      const tPelvis = clamp((t + 0.045) / 1.045, 0, 1);
      const tSpine = clamp((t + 0.022) / 1.022, 0, 1);
      const tWrist = clamp((t - 0.025) / 0.975, 0, 1);

      if (isTemplar) {
        if (inp.activeAbility === 'lmb') {
          const windP = smoothstep(0.0, 0.25, tPelvis) * (1 - smoothstep(0.25, 0.44, tPelvis));
          const slashP = smoothstep(0.24, 0.54, tPelvis) * (1 - smoothstep(0.68, 1.0, tPelvis));
          const windS = smoothstep(0.0, 0.26, tSpine) * (1 - smoothstep(0.26, 0.45, tSpine));
          const slashS = smoothstep(0.25, 0.55, tSpine) * (1 - smoothstep(0.68, 1.0, tSpine));
          const windA = smoothstep(0.0, 0.28, t) * (1 - smoothstep(0.28, 0.46, t));
          const slashA = smoothstep(0.26, 0.58, t) * (1 - smoothstep(0.70, 1.0, t));
          const followW = smoothstep(0.48, 0.74, tWrist) * (1 - smoothstep(0.74, 1.0, tWrist));
          isWeaponTrailActive = t > 0.22 && t < 0.74;
          const step = inp.comboIndex % 3;

          if (step === 0) {
            // 1st Hit: Diagonal Right-to-Left Heavy Greatsword Cleave (physically grounded hip-spine-arm whip!)
            this.targetEuler[BONE.PELVIS].y += (-windP * 0.28 + slashP * 0.34) * castEnv;
            this.targetEuler[BONE.SPINE_1].y += (-windS * 0.16 + slashS * 0.20) * castEnv;
            this.targetEuler[BONE.SPINE_2].y += (-windS * 0.28 + slashS * 0.34) * castEnv;
            this.targetEuler[BONE.SPINE_3].y += (-windS * 0.24 + slashS * 0.30) * castEnv;
            this.targetEuler[BONE.SPINE_2].x += (slashS * 0.16 + followW * 0.06) * castEnv;
            this.targetEuler[BONE.CLAVICLE_R].y += (-windS * 0.18 + slashS * 0.26) * castEnv;

            // Right sword arm swings cleanly from high-right windup FORWARD across chest to low-left follow-through!
            const uRx = lerp(-0.34, -1.78, windA) * (1 - slashA) + (-1.05 + wepRecoil * 0.35) * slashA;
            const uRy = -0.45 * windA + 0.88 * slashA;
            const uRz = -0.92 * windA - 0.18 * slashA;
            lerpEulerTo(this.targetEuler[BONE.UPPERARM_R], uRx, uRy, uRz, castEnv);
            lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.68 - windA * 0.42 + slashA * 0.34 + wepRecoil * 0.25, 0, 0, castEnv);
            lerpEulerTo(this.targetEuler[BONE.HAND_R], 0.34 * slashA + followW * 0.18, -0.58 * windA + 0.65 * slashA, -0.22 * slashA, castEnv);
            // Shield arm counter-balances momentum smoothly
            this.targetEuler[BONE.UPPERARM_L].y += (windA * 0.20 - slashA * 0.32) * castEnv;
          } else if (step === 1) {
            // 2nd Hit: Rising Left-to-Right Backhand Return Cleave
            this.targetEuler[BONE.PELVIS].y += (windP * 0.28 - slashP * 0.30) * castEnv;
            this.targetEuler[BONE.SPINE_1].y += (windS * 0.18 - slashS * 0.20) * castEnv;
            this.targetEuler[BONE.SPINE_2].y += (windS * 0.30 - slashS * 0.32) * castEnv;
            this.targetEuler[BONE.SPINE_3].y += (windS * 0.24 - slashS * 0.28) * castEnv;
            this.targetEuler[BONE.CLAVICLE_R].y += (windS * 0.22 - slashS * 0.24) * castEnv;

            const uRx = -1.24 * windA - 0.78 * slashA - 0.32 * (1 - windA - slashA) + wepRecoil * 0.32;
            const uRy = 0.84 * windA - 0.62 * slashA;
            const uRz = 0.16 * windA - 0.88 * slashA - 0.20 * (1 - windA - slashA);
            lerpEulerTo(this.targetEuler[BONE.UPPERARM_R], uRx, uRy, uRz, castEnv);
            lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.94 * windA - 0.34 * slashA - 0.58 * (1 - windA - slashA) + wepRecoil * 0.24, 0, 0, castEnv);
            lerpEulerTo(this.targetEuler[BONE.HAND_R], 0.24 * slashA, 0.72 * windA - 0.64 * slashA, 0.18 * slashA, castEnv);
          } else {
            // 3rd Hit: Overhead Radiant Wave Two-Shoulder Slam (clamped shoulder/clavicle so wings stay clear!)
            const raise = smoothstep(0.0, 0.32, t) * (1 - smoothstep(0.32, 0.50, t));
            const slam = smoothstep(0.32, 0.58, t) * (1 - smoothstep(0.72, 1.0, t));
            this.targetPelvisPos.y += (raise * 0.045 - slam * 0.095) * castEnv;
            this.targetEuler[BONE.SPINE_1].x += (-raise * 0.12 + slam * 0.18) * castEnv;
            this.targetEuler[BONE.SPINE_2].x += (-raise * 0.20 + slam * 0.32) * castEnv;
            this.targetEuler[BONE.SPINE_3].x += (-raise * 0.16 + slam * 0.24) * castEnv;

            lerpEulerTo(
              this.targetEuler[BONE.UPPERARM_R],
              -2.38 * raise - 0.52 * slam - 0.30 * (1 - raise - slam) + wepRecoil * 0.36,
              0.14 * castEnv,
              -0.38 * raise - 0.22 * slam - 0.20 * (1 - raise - slam),
              castEnv
            );
            lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.72 * raise - 0.28 * slam - 0.58 * (1 - raise - slam), 0, 0, castEnv);
            lerpEulerTo(
              this.targetEuler[BONE.UPPERARM_L],
              -1.72 * raise - 0.56 * slam - 0.42 * (1 - raise - slam),
              -0.24 * raise,
              0.30 * raise + 0.18 * (1 - raise),
              castEnv
            );
          }
        } else if (inp.activeAbility === 'q') {
          // Consecrated Sun-Ring: Deep kneeling plunge driving Dawnbreaker into flagstones!
          const lift = smoothstep(0.0, 0.30, t) * (1 - smoothstep(0.30, 0.48, t));
          const plunge = smoothstep(0.32, 0.54, t) * (1 - smoothstep(0.74, 1.0, t));
          isWeaponTrailActive = t > 0.28 && t < 0.64;
          this.targetPelvisPos.y -= plunge * 0.18 * castEnv;
          this.targetEuler[BONE.THIGH_L].x -= plunge * 0.40 * castEnv;
          this.targetEuler[BONE.CALF_L].x += plunge * 0.66 * castEnv;
          this.targetEuler[BONE.SPINE_2].x += (-lift * 0.18 + plunge * 0.38) * castEnv;
          lerpEulerTo(
            this.targetEuler[BONE.UPPERARM_R],
            -2.28 * lift - 0.72 * plunge - 0.32 * (1 - lift - plunge),
            0.22 * plunge,
            -0.36 * lift - 0.22 * (1 - lift),
            castEnv
          );
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.46, 0, 0, castEnv);
          lerpEulerTo(
            this.targetEuler[BONE.UPPERARM_L],
            -1.44 * lift - 0.86 * plunge - 0.45 * (1 - lift - plunge),
            -0.26 * plunge,
            0.36 * lift + 0.20 * (1 - lift),
            castEnv
          );
        } else if (inp.activeAbility === 'f') {
          // Valiant Charge: Low armored shield-first bull-rush!
          const dashW = bellCurve(t, 0.36);
          isWeaponTrailActive = dashW > 0.2;
          this.targetPelvisPos.y -= dashW * 0.11;
          this.targetEuler[BONE.SPINE_1].x += 0.24 * dashW;
          this.targetEuler[BONE.SPINE_2].x += 0.24 * dashW;
          this.targetEuler[BONE.SPINE_3].y += -0.36 * dashW;
          lerpEulerTo(this.targetEuler[BONE.UPPERARM_L], -1.32, -0.44, 0.22, dashW);
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_L], -1.10, 0, 0, dashW);
          lerpEulerTo(this.targetEuler[BONE.UPPERARM_R], 0.42, -0.22, -0.62, dashW);
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.58, 0, 0, dashW);
        } else if (inp.activeAbility === 'e') {
          // Solar Judgment Ultimate: Skyward heroic ascent -> devastating earth-shattering slam!
          const ascend = smoothstep(0.0, 0.42, t) * (1 - smoothstep(0.48, 0.62, t));
          const slam = smoothstep(0.52, 0.68, t) * (1 - smoothstep(0.80, 1.0, t));
          isWeaponTrailActive = t > 0.14 && t < 0.82;
          this.targetPelvisPos.y -= slam * 0.20 * castEnv;
          this.targetEuler[BONE.SPINE_2].x += (-0.28 * ascend + 0.44 * slam) * castEnv;
          this.targetEuler[BONE.SPINE_3].x += (-0.22 * ascend + 0.30 * slam) * castEnv;
          lerpEulerTo(
            this.targetEuler[BONE.UPPERARM_R],
            -2.55 * ascend - 0.62 * slam - 0.32 * (1 - ascend - slam),
            0.14 * castEnv,
            -0.44 * ascend - 0.22 * (1 - ascend),
            castEnv
          );
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.38, 0, 0, castEnv);
          lerpEulerTo(
            this.targetEuler[BONE.UPPERARM_L],
            -2.15 * ascend - 0.52 * slam - 0.42 * (1 - ascend - slam),
            0,
            0.54 * ascend + 0.22 * (1 - ascend),
            castEnv
          );
        }
      } else {
        // AETHERWEAVER EXPRESSIVE BATTLEMAGE CASTING (ENVELOPE-BLENDED + FOREARM PRONATION/SUPINATION!)
        if (inp.activeAbility === 'lmb') {
          const snap = bellCurve(t, 0.30);
          const leftHandCast = inp.comboIndex % 2 === 0;
          if (leftHandCast) {
            this.targetEuler[BONE.SPINE_2].y += -0.24 * snap;
            this.targetEuler[BONE.SPINE_3].y += -0.20 * snap;
            lerpEulerTo(this.targetEuler[BONE.UPPERARM_L], -1.52 - aimPitchClamped * 0.42, -0.16, 0.18, snap);
            lerpEulerTo(this.targetEuler[BONE.LOWERARM_L], -0.22, 0, 0, snap);
            lerpEulerTo(this.targetEuler[BONE.HAND_L], -0.48, 0.82, 0.08, snap);
          } else {
            this.targetEuler[BONE.SPINE_2].y += 0.24 * snap;
            this.targetEuler[BONE.SPINE_3].y += 0.20 * snap;
            lerpEulerTo(this.targetEuler[BONE.UPPERARM_R], -1.48 - aimPitchClamped * 0.42, 0.14, -0.20, snap);
            lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.28, 0, 0, snap);
            lerpEulerTo(this.targetEuler[BONE.HAND_R], -0.24, -0.68, -0.06, snap);
          }
        } else if (inp.activeAbility === 'rmb') {
          // Pyroclasm Orb: Two-hand arcane inward gather -> explosive double-palm forward kinetic thrust!
          const gather = smoothstep(0.0, 0.36, t) * (1 - smoothstep(0.36, 0.52, t));
          const thrust = smoothstep(0.38, 0.58, t) * (1 - smoothstep(0.72, 1.0, t));
          this.targetEuler[BONE.SPINE_1].x += (-0.10 * gather + 0.12 * thrust) * castEnv;
          this.targetEuler[BONE.SPINE_2].x += (-0.18 * gather + 0.24 * thrust) * castEnv;
          lerpEulerTo(
            this.targetEuler[BONE.UPPERARM_L],
            -0.96 * gather - 1.62 * thrust - 0.40 * (1 - gather - thrust) - aimPitchClamped * 0.42,
            0.48 * gather - 0.14 * thrust,
            0.38 * gather + 0.14 * (1 - gather),
            castEnv
          );
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_L], -1.42 * gather - 0.18 * thrust - 0.72 * (1 - gather - thrust), 0, 0, castEnv);
          lerpEulerTo(this.targetEuler[BONE.HAND_L], -0.42 * thrust, 0.68 * gather - 0.25 * thrust, 0, castEnv);

          lerpEulerTo(
            this.targetEuler[BONE.UPPERARM_R],
            -0.96 * gather - 1.62 * thrust - 0.36 * (1 - gather - thrust) - aimPitchClamped * 0.42,
            -0.48 * gather + 0.14 * thrust,
            -0.38 * gather - 0.14 * (1 - gather),
            castEnv
          );
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -1.42 * gather - 0.18 * thrust - 0.72 * (1 - gather - thrust), 0, 0, castEnv);
          lerpEulerTo(this.targetEuler[BONE.HAND_R], -0.32 * thrust, -0.68 * gather + 0.25 * thrust, 0, castEnv);
        } else if (inp.activeAbility === 'q') {
          // Aether Singularity: Sweeps Astral Staff overhead & channels gravity vortex!
          const raise = bellCurve(t, 0.42);
          isWeaponTrailActive = raise > 0.24;
          this.targetEuler[BONE.SPINE_2].x += -0.18 * raise;
          lerpEulerTo(this.targetEuler[BONE.UPPERARM_R], -2.24, -0.18, -0.44, raise);
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.32, 0, 0, raise);
          lerpEulerTo(this.targetEuler[BONE.UPPERARM_L], -1.62 - aimPitchClamped * 0.32, 0.24, 0.48, raise);
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_L], -0.38, 0, 0, raise);
        } else if (inp.activeAbility === 'f') {
          // Phase Blink: Sleek streamlined forward phase-lunge!
          const w = bellCurve(t, 0.30);
          this.targetEuler[BONE.SPINE_2].x += 0.30 * w;
          lerpEulerTo(this.targetEuler[BONE.UPPERARM_L], 0.52, 0, 0.48, w);
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_L], -0.36, 0, 0, w);
          lerpEulerTo(this.targetEuler[BONE.UPPERARM_R], 0.46, 0, -0.48, w);
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.36, 0, 0, w);
        } else if (inp.activeAbility === 'e') {
          // Cataclysmic Supernova Ultimate: Levitates skyward summoning meteor, then hurls forward!
          const summon = smoothstep(0.0, 0.44, t) * (1 - smoothstep(0.52, 0.66, t));
          const hurl = smoothstep(0.54, 0.70, t) * (1 - smoothstep(0.82, 1.0, t));
          isWeaponTrailActive = t > 0.12 && t < 0.85;
          this.targetEuler[BONE.SPINE_2].x += (-0.30 * summon + 0.34 * hurl) * castEnv;
          this.targetEuler[BONE.HEAD].x += (-0.36 * summon + 0.14 * hurl) * castEnv;
          // Graceful levitation leg drape during skyward hover
          const hoverW = bellCurve(t, 0.45);
          lerpEulerTo(this.targetEuler[BONE.THIGH_L], -0.22, 0.10, 0.08, hoverW * 0.7);
          lerpEulerTo(this.targetEuler[BONE.CALF_L], 0.54, 0, 0, hoverW * 0.7);
          lerpEulerTo(this.targetEuler[BONE.FOOT_L], 0.36, 0, 0, hoverW * 0.7);
          lerpEulerTo(this.targetEuler[BONE.THIGH_R], 0.10, -0.10, -0.08, hoverW * 0.7);
          lerpEulerTo(this.targetEuler[BONE.CALF_R], 0.38, 0, 0, hoverW * 0.7);
          lerpEulerTo(this.targetEuler[BONE.FOOT_R], 0.36, 0, 0, hoverW * 0.7);

          lerpEulerTo(
            this.targetEuler[BONE.UPPERARM_L],
            -1.92 * summon - 1.54 * hurl - 0.40 * (1 - summon - hurl) - aimPitchClamped * 0.34,
            0,
            0.96 * summon + 0.18 * (1 - summon),
            castEnv
          );
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_L], -0.36 * summon - 0.16 * hurl - 0.72 * (1 - summon - hurl), 0, 0, castEnv);
          lerpEulerTo(
            this.targetEuler[BONE.UPPERARM_R],
            -2.16 * summon - 1.54 * hurl - 0.36 * (1 - summon - hurl) - aimPitchClamped * 0.34,
            0,
            -0.92 * summon - 0.18 * (1 - summon),
            castEnv
          );
          lerpEulerTo(this.targetEuler[BONE.LOWERARM_R], -0.36 * summon - 0.16 * hurl - 0.72 * (1 - summon - hurl), 0, 0, castEnv);
        }
      }
    }

    // =========================================================================
    // 9. SCAPULOHUMERAL RHYTHM, ANATOMICAL ROM CLAMPS & BIND-AWARE ARM CONVERSION
    // =========================================================================
    applyScapulohumeralRhythm(this.targetEuler[BONE.CLAVICLE_L], this.targetEuler[BONE.UPPERARM_L], 1);
    applyScapulohumeralRhythm(this.targetEuler[BONE.CLAVICLE_R], this.targetEuler[BONE.UPPERARM_R], -1);

    for (let i = 1; i <= BONE.TOE_R; i++) {
      if (i >= BONE.CAPE_1 && i <= BONE.CAPE_4) continue;
      clampAnatomicalEuler(i, this.targetEuler[i]);
    }
    enforceCumulativeSpineLimits(this.targetEuler);

    const skipMask = (idx: number) =>
      (idx >= BONE.CAPE_1 && idx <= BONE.CAPE_4) || idx >= BONE.UPPERARM_TWIST_L;

    // Convert non-arm core & leg bones to quaternions
    for (let i = 1; i < bones.length; i++) {
      if (skipMask(i)) continue;
      if (
        i === BONE.UPPERARM_L ||
        i === BONE.LOWERARM_L ||
        i === BONE.HAND_L ||
        i === BONE.UPPERARM_R ||
        i === BONE.LOWERARM_R ||
        i === BONE.HAND_R
      ) {
        continue;
      }
      this.targetQuats[i].setFromEuler(this.targetEuler[i]);
    }

    // Convert Left & Right arm chains via exact A-pose bind-frame compensation (ZERO elbow winging!)
    composeBindAwareArmChain(
      1,
      rig.armBindTiltL,
      rig.forearmBindTiltL,
      this.targetEuler[BONE.UPPERARM_L],
      this.targetEuler[BONE.LOWERARM_L],
      this.targetEuler[BONE.HAND_L],
      this.targetQuats[BONE.UPPERARM_L],
      this.targetQuats[BONE.LOWERARM_L],
      this.targetQuats[BONE.HAND_L]
    );
    composeBindAwareArmChain(
      -1,
      rig.armBindTiltR,
      rig.forearmBindTiltR,
      this.targetEuler[BONE.UPPERARM_R],
      this.targetEuler[BONE.LOWERARM_R],
      this.targetEuler[BONE.HAND_R],
      this.targetQuats[BONE.UPPERARM_R],
      this.targetQuats[BONE.LOWERARM_R],
      this.targetQuats[BONE.HAND_R]
    );

    // =========================================================================
    // 10. TRUE C1 QUATERNION + PELVIS-POSITION INERTIALIZATION & TWIST BONES
    // =========================================================================
    const locoState: LocoStateName = !inp.grounded
      ? 'air'
      : this.pivotCutTimer > 0
        ? 'pivot'
        : this.stopTimer > 0
          ? 'stop'
          : this.startTimer > 0
            ? 'start'
            : isMoving
              ? 'move'
              : this.turnPivotActive
                ? 'turn_pivot'
                : 'idle';

    const stateSig = `${locoState}|${inp.activeAbility ?? 'none'}|${inp.comboIndex}|${inp.shieldActive ? 1 : 0}`;
    if (this.lastStateSignature && stateSig !== this.lastStateSignature) {
      this.inertializer.triggerTransition(this.targetQuats, this.targetPelvisPos, skipMask);
    }
    this.lastStateSignature = stateSig;

    const halfLife = inp.activeAbility ? 0.075 : locoState === 'pivot' || locoState === 'stop' ? 0.095 : 0.11;
    this.inertializer.updateBones(bones, this.targetQuats, dt, halfLife, skipMask, this.targetPelvisPos);

    // Distribute exact axial Swing-Twist onto all 6 anatomical twist bones!
    updateAnatomicalTwistBones(rig);

    // Compute exact foot stance & flat-foot weights for 3D Foot IK & 1:1 Heel-Strike Foley!
    let leftStance = inp.grounded ? lerp(1.0, gait.left.stance, moveW) : 0;
    let rightStance = inp.grounded ? lerp(1.0, gait.right.stance, moveW) : 0;
    let leftFlat = inp.grounded ? lerp(0.95, gait.left.flatFoot, moveW) : 0;
    let rightFlat = inp.grounded ? lerp(0.95, gait.right.flatFoot, moveW) : 0;

    if (this.turnPivotActive && inp.grounded) {
      if (turnLiftL > 0.12) {
        leftStance = clamp(1 - turnLiftL * 0.96, 0.04, 1);
        leftFlat = leftStance * 0.6;
      }
      if (turnLiftR > 0.12) {
        rightStance = clamp(1 - turnLiftR * 0.96, 0.04, 1);
        rightFlat = rightStance * 0.6;
      }
    }
    this.lastLeftStance = leftStance;
    this.lastRightStance = rightStance;

    return {
      resolvedRootYaw: this.lowerBodyYaw,
      aimYawDelta,
      isTurningInPlace: this.turnPivotActive,
      turnPivotDir: this.turnPivotSign,
      leftFootStance: leftStance,
      rightFootStance: rightStance,
      leftFootFlat: leftFlat,
      rightFootFlat: rightFlat,
      stridePhase: this.stridePhase,
      locoState,
      moveSpeedNorm: this.smoothedSpeedNorm,
      isCasting,
      isWeaponTrailActive,
    };
  }
}
