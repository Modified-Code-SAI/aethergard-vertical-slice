import * as THREE from 'three';
import { AbilitySlot, HeroId } from '../types/game';
import { BONE, HeroVisualRig } from './heroRig';

export interface AnimInput {
  dt: number;
  timeSec: number;
  heroId: HeroId;
  /** Velocity in character-local space: vz = forward (+Z), vx = left (+X), vy = vertical (+Y) */
  localVx: number;
  localVy: number;
  localVz: number;
  maxSpeed: number;
  grounded: boolean;
  aimPitch: number; // radians, positive = looking up
  /** Current active ability cast, if any */
  activeAbility: AbilitySlot | null;
  abilityProgress: number; // 0..1 normalized over castDuration
  comboIndex: number; // 0, 1, 2 for alternating attacks
  shieldActive: boolean;
  isDead: boolean;
  landImpact: number; // 0..1 decaying landing compression
}

export interface AnimOutput {
  leftFootStance: number;  // 1 when planted, 0 when mid-swing
  rightFootStance: number; // 1 when planted, 0 when mid-swing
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

/** Smooth anticipation -> peak -> recovery curve */
function bellCurve(t: number, peakAt: number): number {
  if (t <= 0 || t >= 1) return 0;
  if (t < peakAt) {
    const u = t / peakAt;
    return u * u * (3 - 2 * u);
  }
  const u = (1 - t) / (1 - peakAt);
  return u * u * (3 - 2 * u);
}

export class HeroAnimationEngine {
  private stridePhase = 0;
  private smoothedSpeed = 0;
  private smoothedVx = 0;
  private smoothedVz = 0;
  private airBlend = 0;
  private shieldBlend = 0;

  // Target Euler buffers per bone to support smooth damping without snapping
  private targetEuler: THREE.Euler[] = [];

  constructor(boneCount = 27) {
    for (let i = 0; i < boneCount; i++) {
      this.targetEuler.push(new THREE.Euler(0, 0, 0, 'YXZ'));
    }
  }

  public update(rig: HeroVisualRig, inp: AnimInput): AnimOutput {
    const dt = Math.min(inp.dt, 0.05);
    const bones = rig.bones;

    // Reset target pose cleanly each tick before layering locomotion + aim + combat masks
    for (let i = 0; i < this.targetEuler.length; i++) {
      this.targetEuler[i].set(0, 0, 0, 'YXZ');
    }

    // Restore pelvis baseline X/Z (Y will be offset by stride bob & Foot IK)
    const restPelvis = rig.restPositions[BONE.PELVIS];
    bones[BONE.PELVIS].position.x = restPelvis.x;
    bones[BONE.PELVIS].position.z = restPelvis.z;

    const horizSpeed = Math.hypot(inp.localVx, inp.localVz);
    const normSpeed = clamp(horizSpeed / Math.max(inp.maxSpeed, 0.01), 0, 1.35);

    const smoothRate = 1 - Math.exp(-14 * dt);
    this.smoothedSpeed = lerp(this.smoothedSpeed, normSpeed, smoothRate);
    this.smoothedVx = lerp(this.smoothedVx, inp.localVx / Math.max(inp.maxSpeed, 0.01), smoothRate);
    this.smoothedVz = lerp(this.smoothedVz, inp.localVz / Math.max(inp.maxSpeed, 0.01), smoothRate);
    this.airBlend = lerp(this.airBlend, inp.grounded ? 0 : 1, 1 - Math.exp(-12 * dt));
    this.shieldBlend = lerp(this.shieldBlend, inp.shieldActive ? 1 : 0, 1 - Math.exp(-16 * dt));

    // Advance bipedal gait phase scaled proportionally to ground speed (zero foot skating!)
    const strideFreq = 1.45 + this.smoothedSpeed * 1.45;
    if (this.smoothedSpeed > 0.04 && inp.grounded) {
      const dirSign = this.smoothedVz < -0.25 ? -1 : 1;
      this.stridePhase = (this.stridePhase + dt * strideFreq * Math.PI * 2 * dirSign) % (Math.PI * 2);
      if (this.stridePhase < 0) this.stridePhase += Math.PI * 2;
    }

    const moveW = clamp(this.smoothedSpeed * 1.15, 0, 1) * (1 - this.airBlend * 0.85);
    const breath = Math.sin(inp.timeSec * 2.1);
    const isTemplar = inp.heroId === 'templar';

    // =========================================================================
    // LAYER 1: LOWER-BODY ANATOMICAL BIPEDAL LOCOMOTION & COMBAT STANCE
    // =========================================================================
    const phaseL = this.stridePhase;
    const phaseR = this.stridePhase + Math.PI;
    const sinL = Math.sin(phaseL);
    const cosL = Math.cos(phaseL);
    const sinR = Math.sin(phaseR);
    const cosR = Math.cos(phaseR);

    // Double-frequency pelvis vertical bounce + landing knee-compression squash
    const bobY = Math.abs(Math.cos(this.stridePhase)) * 0.065 * moveW;
    const idleStanceDrop = isTemplar ? -0.032 : -0.02;
    const landDrop = -inp.landImpact * 0.14;
    const ultLevitate =
      inp.heroId === 'aetherweaver' && inp.activeAbility === 'e'
        ? bellCurve(inp.abilityProgress, 0.45) * 0.85
        : 0;
    bones[BONE.PELVIS].position.y = restPelvis.y + idleStanceDrop - 0.045 * moveW + bobY + landDrop + ultLevitate;

    // Lateral hip shift onto supporting stance leg + pelvic yaw/roll (Trendelenburg gait realism)
    const pelvisYaw = -sinL * 0.16 * moveW + (isTemplar ? -0.14 : -0.08) * (1 - moveW);
    const pelvisRoll = sinL * 0.065 * moveW - this.smoothedVx * 0.09;
    const pelvisPitch = 0.08 * moveW + this.smoothedVz * 0.07 + inp.landImpact * 0.16;
    this.targetEuler[BONE.PELVIS].set(pelvisPitch, pelvisYaw, pelvisRoll);

    // Stride leg arcs (Remember: negative X = forward swing, positive X = knee bend backward!)
    const strideAmp = (isTemplar ? 0.62 : 0.68) * moveW;
    const strafeRoll = this.smoothedVx * 0.16 * moveW;

    // Left Leg (+X)
    const thighLX = -sinL * strideAmp - 0.12 * (1 - moveW) - inp.landImpact * 0.35;
    const calfLiftL = Math.max(0, cosL) * 0.95 * moveW + Math.max(0, -sinL) * 0.25 * moveW;
    const calfLX = calfLiftL + 0.18 * (1 - moveW) + inp.landImpact * 0.65;
    const footLX = clamp(-thighLX - calfLX * 0.55 + Math.max(0, -cosL) * 0.22 * moveW, -0.5, 0.55);
    const toeLX = -Math.max(0, -sinL) * 0.35 * moveW;

    // Right Leg (-X)
    const thighRX = -sinR * strideAmp - 0.06 * (1 - moveW) - inp.landImpact * 0.35;
    const calfLiftR = Math.max(0, cosR) * 0.95 * moveW + Math.max(0, -sinR) * 0.25 * moveW;
    const calfRX = calfLiftR + 0.14 * (1 - moveW) + inp.landImpact * 0.65;
    const footRX = clamp(-thighRX - calfRX * 0.55 + Math.max(0, -cosR) * 0.22 * moveW, -0.5, 0.55);
    const toeRX = -Math.max(0, -sinR) * 0.35 * moveW;

    // Airborne heroic jump tuck pose
    const airTuck = this.airBlend;
    const vySign = clamp(inp.localVy * 0.12, -0.35, 0.35);
    this.targetEuler[BONE.THIGH_L].set(
      lerp(thighLX, -0.52 - vySign * 0.4, airTuck),
      lerp(0.06, 0.08, airTuck),
      lerp(strafeRoll + 0.04, 0.08, airTuck)
    );
    this.targetEuler[BONE.CALF_L].set(lerp(calfLX, 0.88, airTuck), 0, 0);
    this.targetEuler[BONE.FOOT_L].set(lerp(footLX, 0.32, airTuck), 0, 0);
    this.targetEuler[BONE.TOE_L].set(toeLX, 0, 0);

    this.targetEuler[BONE.THIGH_R].set(
      lerp(thighRX, -0.22 + vySign * 0.25, airTuck),
      lerp(-0.06, -0.08, airTuck),
      lerp(strafeRoll - 0.04, -0.08, airTuck)
    );
    this.targetEuler[BONE.CALF_R].set(lerp(calfRX, 0.42, airTuck), 0, 0);
    this.targetEuler[BONE.FOOT_R].set(lerp(footRX, 0.25, airTuck), 0, 0);
    this.targetEuler[BONE.TOE_R].set(toeRX, 0, 0);

    // =========================================================================
    // LAYER 2: SPINE COUNTER-ROTATION, BREATHING & AIM PITCH TRACKING
    // =========================================================================
    const counterYaw = sinL * 0.19 * moveW;
    const forwardLean = 0.05 + 0.12 * this.smoothedVz + (isTemplar ? 0.04 : 0.01);
    const aimPitchClamped = clamp(inp.aimPitch, -0.75, 0.75);

    this.targetEuler[BONE.SPINE_1].set(
      forwardLean * 0.45 + breath * 0.018,
      counterYaw * 0.45 + (isTemplar ? 0.06 : 0.03) * (1 - moveW),
      -pelvisRoll * 0.5
    );
    this.targetEuler[BONE.SPINE_2].set(
      forwardLean * 0.4 - aimPitchClamped * 0.24 + breath * 0.022,
      counterYaw * 0.4,
      -pelvisRoll * 0.3
    );
    this.targetEuler[BONE.SPINE_3].set(
      -aimPitchClamped * 0.28 + breath * 0.02,
      counterYaw * 0.35 + (isTemplar ? 0.08 : 0.04) * (1 - moveW),
      0
    );
    this.targetEuler[BONE.NECK].set(-aimPitchClamped * 0.2, 0, 0);
    this.targetEuler[BONE.HEAD].set(-aimPitchClamped * 0.28 - breath * 0.014, 0, 0);

    // =========================================================================
    // LAYER 3: HEROIC DEFAULT COMBAT ARM STANCES (CALIBRATED FOR ~19° A-POSE BIND!)
    // Negative Z on Left / Positive Z on Right brings arms cleanly inward from A-pose.
    // =========================================================================
    const armSwing = sinL * 0.42 * moveW;
    if (isTemplar) {
      // Sunforged Templar: Left Aegis Shield braced forward-outward, Right Dawnbreaker Runeblade held diagonally ready!
      this.targetEuler[BONE.CLAVICLE_L].set(0, 0, 0.02 + breath * 0.015);
      this.targetEuler[BONE.UPPERARM_L].set(-0.38 + armSwing * 0.48, 0.14, -0.14);
      this.targetEuler[BONE.LOWERARM_L].set(-0.76, 0.22, -0.06);
      this.targetEuler[BONE.HAND_L].set(0, 0, 0.08);

      this.targetEuler[BONE.CLAVICLE_R].set(0, 0, -0.02 - breath * 0.015);
      this.targetEuler[BONE.UPPERARM_R].set(-0.30 - armSwing * 0.42, -0.14, 0.12);
      this.targetEuler[BONE.LOWERARM_R].set(-0.56, -0.10, 0.05);
      this.targetEuler[BONE.HAND_R].set(0.14, 0, -0.08);
    } else {
      // Aetherweaver: Left arcane-sigil palm poised for instant spell weaving, Right Astral Spire Staff held upright!
      this.targetEuler[BONE.CLAVICLE_L].set(0, 0, 0.02 + breath * 0.015);
      this.targetEuler[BONE.UPPERARM_L].set(-0.42 + armSwing * 0.46, 0.12, -0.16);
      this.targetEuler[BONE.LOWERARM_L].set(-0.74, 0.18, -0.04);
      this.targetEuler[BONE.HAND_L].set(-0.18, 0, 0.12);

      this.targetEuler[BONE.CLAVICLE_R].set(0, 0, -0.02 - breath * 0.015);
      this.targetEuler[BONE.UPPERARM_R].set(-0.40 - armSwing * 0.34, -0.12, 0.16);
      this.targetEuler[BONE.LOWERARM_R].set(-0.68, -0.12, 0.04);
      this.targetEuler[BONE.HAND_R].set(0.08, 0, -0.04);
    }

    // =========================================================================
    // LAYER 4: AEGIS BARRIER BRACE OVERLAY (TEMPLAR RMB)
    // =========================================================================
    if (this.shieldBlend > 0.01 && isTemplar) {
      const sb = this.shieldBlend;
      this.targetEuler[BONE.SPINE_2].y = lerp(this.targetEuler[BONE.SPINE_2].y, -0.24, sb);
      this.targetEuler[BONE.SPINE_3].y = lerp(this.targetEuler[BONE.SPINE_3].y, -0.20, sb);
      this.targetEuler[BONE.UPPERARM_L].set(
        lerp(this.targetEuler[BONE.UPPERARM_L].x, -1.18, sb),
        lerp(this.targetEuler[BONE.UPPERARM_L].y, -0.22, sb),
        lerp(this.targetEuler[BONE.UPPERARM_L].z, 0.08, sb)
      );
      this.targetEuler[BONE.LOWERARM_L].set(
        lerp(this.targetEuler[BONE.LOWERARM_L].x, -0.78, sb),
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
    // LAYER 5: FULL 10-ABILITY UPPER-BODY CHOREOGRAPHY (ANTICIPATION -> SNAP -> FOLLOW-THROUGH)
    // =========================================================================
    let isCasting = false;
    let isWeaponTrailActive = false;

    if (inp.activeAbility && inp.abilityProgress > 0 && inp.abilityProgress < 1) {
      isCasting = true;
      const t = inp.abilityProgress;

      if (isTemplar) {
        if (inp.activeAbility === 'lmb') {
          // 3-Hit Dawnbreaker Greatsword Cleave Combo (hip-driven torque + follow-through!)
          const wind = smoothstep(0.0, 0.28, t) * (1 - smoothstep(0.28, 0.46, t));
          const slash = smoothstep(0.26, 0.56, t) * (1 - smoothstep(0.65, 1.0, t));
          isWeaponTrailActive = t > 0.24 && t < 0.72;
          const step = inp.comboIndex % 3;

          if (step === 0) {
            // Diagonal Right-to-Left Heavy Cleave
            this.targetEuler[BONE.SPINE_2].y += -wind * 0.58 + slash * 0.72;
            this.targetEuler[BONE.SPINE_3].y += -wind * 0.45 + slash * 0.58;
            this.targetEuler[BONE.SPINE_2].x += slash * 0.18;
            this.targetEuler[BONE.UPPERARM_R].set(
              lerp(-0.34, -1.65, wind) + slash * 0.82,
              -0.42 * wind + 0.92 * slash,
              -0.95 * wind - 0.18 * slash
            );
            this.targetEuler[BONE.LOWERARM_R].set(-0.45 - wind * 0.45 + slash * 0.25, 0, 0);
            this.targetEuler[BONE.HAND_R].set(0.35 * slash, 0.25 * slash, -0.35 * slash);
          } else if (step === 1) {
            // Reverse Left-to-Right Backhand Cleave
            this.targetEuler[BONE.SPINE_2].y += wind * 0.64 - slash * 0.68;
            this.targetEuler[BONE.SPINE_3].y += wind * 0.48 - slash * 0.52;
            this.targetEuler[BONE.UPPERARM_R].set(
              -1.15 * wind - 0.68 * slash,
              0.85 * wind - 0.65 * slash,
              0.15 * wind - 0.92 * slash
            );
            this.targetEuler[BONE.LOWERARM_R].set(-0.85 * wind - 0.28 * slash, 0, 0);
          } else {
            // Overhead Radiant Wave Slam (Both shoulders drive blade straight down!)
            const raise = smoothstep(0.0, 0.34, t) * (1 - smoothstep(0.34, 0.52, t));
            const slam = smoothstep(0.34, 0.60, t) * (1 - smoothstep(0.70, 1.0, t));
            this.targetEuler[BONE.SPINE_2].x += -raise * 0.24 + slam * 0.38;
            this.targetEuler[BONE.SPINE_3].x += -raise * 0.18 + slam * 0.26;
            this.targetEuler[BONE.UPPERARM_R].set(-2.55 * raise - 0.45 * slam, 0.15, -0.35 * raise - 0.2 * slam);
            this.targetEuler[BONE.LOWERARM_R].set(-0.62 * raise - 0.25 * slam, 0, 0);
            this.targetEuler[BONE.UPPERARM_L].set(-1.9 * raise - 0.55 * slam, -0.25, 0.25);
          }
        } else if (inp.activeAbility === 'q') {
          // Consecrated Sun-Ring: Plunges greatsword straight down into flagstones!
          const lift = smoothstep(0.0, 0.3, t) * (1 - smoothstep(0.3, 0.48, t));
          const plunge = smoothstep(0.32, 0.52, t) * (1 - smoothstep(0.75, 1.0, t));
          isWeaponTrailActive = t > 0.28 && t < 0.62;
          bones[BONE.PELVIS].position.y -= plunge * 0.18;
          this.targetEuler[BONE.SPINE_2].x += -lift * 0.22 + plunge * 0.46;
          this.targetEuler[BONE.UPPERARM_R].set(-2.4 * lift - 0.65 * plunge, 0.25 * plunge, -0.35);
          this.targetEuler[BONE.LOWERARM_R].set(-0.4, 0, 0);
          this.targetEuler[BONE.UPPERARM_L].set(-1.5 * lift - 0.8 * plunge, -0.3, 0.45);
        } else if (inp.activeAbility === 'f') {
          // Valiant Charge: Low bull-rush armored shoulder tackle!
          const dashW = bellCurve(t, 0.35);
          isWeaponTrailActive = dashW > 0.2;
          this.targetEuler[BONE.SPINE_1].x += 0.28 * dashW;
          this.targetEuler[BONE.SPINE_2].x += 0.26 * dashW;
          this.targetEuler[BONE.SPINE_3].y += -0.45 * dashW;
          this.targetEuler[BONE.UPPERARM_L].set(-1.35 * dashW, -0.45 * dashW, 0.25);
          this.targetEuler[BONE.LOWERARM_L].set(-1.1 * dashW, 0, 0);
          this.targetEuler[BONE.UPPERARM_R].set(0.45 * dashW, -0.2, -0.65 * dashW);
        } else if (inp.activeAbility === 'e') {
          // Solar Judgment Ultimate: Soars skyward with blazing sword raised, then slams earth!
          const ascend = smoothstep(0.0, 0.42, t) * (1 - smoothstep(0.48, 0.62, t));
          const slam = smoothstep(0.52, 0.68, t) * (1 - smoothstep(0.80, 1.0, t));
          isWeaponTrailActive = t > 0.15 && t < 0.8;
          this.targetEuler[BONE.SPINE_2].x += -0.38 * ascend + 0.56 * slam;
          this.targetEuler[BONE.SPINE_3].x += -0.28 * ascend + 0.34 * slam;
          this.targetEuler[BONE.UPPERARM_R].set(-2.75 * ascend - 0.55 * slam, 0.12, -0.42 * ascend - 0.15 * slam);
          this.targetEuler[BONE.LOWERARM_R].set(-0.35, 0, 0);
          this.targetEuler[BONE.UPPERARM_L].set(-2.35 * ascend - 0.4 * slam, 0, 0.62 * ascend + 0.35 * slam);
        }
      } else {
        // =====================================================================
        // AETHERWEAVER SPELL CHOREOGRAPHY (EXPRESSIVE BATTLEMAGE CASTING!)
        // =====================================================================
        if (inp.activeAbility === 'lmb') {
          // Crisp alternating Astral Bolt palm/staff weave!
          const snap = bellCurve(t, 0.32);
          const leftHandCast = inp.comboIndex % 2 === 0;
          if (leftHandCast) {
            this.targetEuler[BONE.SPINE_2].y += -0.28 * snap;
            this.targetEuler[BONE.SPINE_3].y += -0.24 * snap;
            this.targetEuler[BONE.UPPERARM_L].set(-1.55 * snap - 0.35 * (1 - snap), -0.18 * snap, 0.22);
            this.targetEuler[BONE.LOWERARM_L].set(-0.22 * snap - 0.7 * (1 - snap), 0, 0);
            this.targetEuler[BONE.HAND_L].set(-0.55 * snap, 0, 0);
          } else {
            this.targetEuler[BONE.SPINE_2].y += 0.28 * snap;
            this.targetEuler[BONE.SPINE_3].y += 0.22 * snap;
            this.targetEuler[BONE.UPPERARM_R].set(-1.52 * snap - 0.4 * (1 - snap), 0.14 * snap, -0.25);
            this.targetEuler[BONE.LOWERARM_R].set(-0.32 * snap - 0.72 * (1 - snap), 0, 0);
          }
        } else if (inp.activeAbility === 'rmb') {
          // Pyroclasm Orb: Two-hand arcane gather inward, then explosive double-palm forward thrust!
          const gather = smoothstep(0.0, 0.36, t) * (1 - smoothstep(0.36, 0.52, t));
          const thrust = smoothstep(0.38, 0.58, t) * (1 - smoothstep(0.72, 1.0, t));
          this.targetEuler[BONE.SPINE_2].x += -0.2 * gather + 0.24 * thrust;
          this.targetEuler[BONE.UPPERARM_L].set(-0.9 * gather - 1.65 * thrust, 0.52 * gather - 0.18 * thrust, 0.4 * gather + 0.12 * thrust);
          this.targetEuler[BONE.LOWERARM_L].set(-1.45 * gather - 0.18 * thrust, 0, 0);
          this.targetEuler[BONE.UPPERARM_R].set(-0.9 * gather - 1.65 * thrust, -0.52 * gather + 0.18 * thrust, -0.4 * gather - 0.12 * thrust);
          this.targetEuler[BONE.LOWERARM_R].set(-1.45 * gather - 0.18 * thrust, 0, 0);
        } else if (inp.activeAbility === 'q') {
          // Aether Singularity: Sweeps staff majestically overhead & channels gravity vortex!
          const raise = bellCurve(t, 0.42);
          isWeaponTrailActive = raise > 0.25;
          this.targetEuler[BONE.SPINE_2].x += -0.18 * raise;
          this.targetEuler[BONE.UPPERARM_R].set(-2.35 * raise - 0.4 * (1 - raise), -0.18 * raise, -0.45 * raise);
          this.targetEuler[BONE.LOWERARM_R].set(-0.35, 0, 0);
          this.targetEuler[BONE.UPPERARM_L].set(-1.65 * raise, 0.25 * raise, 0.52 * raise);
          this.targetEuler[BONE.LOWERARM_L].set(-0.42 * raise, 0, 0);
        } else if (inp.activeAbility === 'f') {
          // Phase Blink: Sleek forward phase-lunge!
          const w = bellCurve(t, 0.3);
          this.targetEuler[BONE.SPINE_2].x += 0.32 * w;
          this.targetEuler[BONE.UPPERARM_L].set(0.55 * w, 0, 0.55 * w);
          this.targetEuler[BONE.UPPERARM_R].set(0.45 * w, 0, -0.55 * w);
        } else if (inp.activeAbility === 'e') {
          // Cataclysmic Supernova Ultimate: Levitates skyward, arms spread wide summoning meteor, then slams forward!
          const summon = smoothstep(0.0, 0.44, t) * (1 - smoothstep(0.52, 0.66, t));
          const hurl = smoothstep(0.54, 0.70, t) * (1 - smoothstep(0.82, 1.0, t));
          isWeaponTrailActive = t > 0.12 && t < 0.85;
          this.targetEuler[BONE.SPINE_2].x += -0.35 * summon + 0.38 * hurl;
          this.targetEuler[BONE.HEAD].x += -0.42 * summon + 0.15 * hurl;
          this.targetEuler[BONE.UPPERARM_L].set(-1.95 * summon - 1.55 * hurl, 0, 1.15 * summon + 0.15 * hurl);
          this.targetEuler[BONE.LOWERARM_L].set(-0.35 * summon - 0.12 * hurl, 0, 0);
          this.targetEuler[BONE.UPPERARM_R].set(-2.25 * summon - 1.55 * hurl, 0, -1.05 * summon - 0.15 * hurl);
          this.targetEuler[BONE.LOWERARM_R].set(-0.35 * summon - 0.12 * hurl, 0, 0);
        }
      }
    }

    // Smooth exponential interpolation into bones (skipping cape_01..04 owned by springPhysics!)
    const boneLerp = 1 - Math.exp(-22 * dt);
    for (let i = 1; i < bones.length; i++) {
      if (i >= BONE.CAPE_1 && i <= BONE.CAPE_4) continue;
      const b = bones[i];
      const tgt = this.targetEuler[i];
      b.rotation.order = 'YXZ';
      b.rotation.x = lerp(b.rotation.x, tgt.x, boneLerp);
      b.rotation.y = lerp(b.rotation.y, tgt.y, boneLerp);
      b.rotation.z = lerp(b.rotation.z, tgt.z, boneLerp);
    }

    // Foot stance weights for Foot Placement IK (1.0 when grounded & planted, lower when swinging)
    const leftStance = inp.grounded ? clamp(1 - Math.max(0, cosL) * moveW * 1.15, 0.1, 1) : 0;
    const rightStance = inp.grounded ? clamp(1 - Math.max(0, cosR) * moveW * 1.15, 0.1, 1) : 0;

    return {
      leftFootStance: leftStance,
      rightFootStance: rightStance,
      isCasting,
      isWeaponTrailActive,
    };
  }
}
