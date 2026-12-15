/**
 * Clinical Human Gait Kinematics & Periodic Cubic Hermite Curve Library.
 *
 * Phase Convention (u in [0, 1) per full gait cycle for a single leg):
 *   u = 0.00 : Heel Strike / Initial Contact (foot lands ahead of CoM)
 *   u = 0.12 : Loading Response (knee absorbs weight, foot rolls flat)
 *   u = 0.28 : Mid-Stance (body passes directly over planted foot; peak lateral CoM shift)
 *   u = 0.48 : Terminal Stance / Heel Off (hip extends behind pelvis)
 *   u = 0.58 : Pre-Swing / Toe Off (explosive ankle plantarflexion + metatarsal toe break)
 *   u = 0.76 : Mid-Swing (peak knee flexion for toe clearance as leg swings forward)
 *   u = 0.92 : Terminal Swing (shin extends forward, ankle dorsiflexes for next heel strike)
 *
 * Right leg operates at (u + 0.5) % 1.0 (180 deg anti-phase).
 * Rotation signs match Aethergard skeleton (+Y up, +Z forward, +X left):
 *   - hipX   < 0 : thigh swings FORWARD (+Z flexion); > 0 : thigh extends BACKWARD (-Z)
 *   - kneeX  > 0 : knee flexes BACKWARD (always >= +0.05 rad, zero hyperextension!)
 *   - ankleX < 0 : dorsiflexion (toe lifted UP); > 0 : plantarflexion (push-off toe DOWN)
 *   - toeX   < 0 : metatarsal toe dorsiflexion (toes flat on floor as heel rises)
 */

export interface GaitKeyframe {
  /** Normalized gait phase in [0, 1) */
  t: number;
  /** Value in radians or metres */
  v: number;
}

export interface LegKinematicsSample {
  hipX: number;
  hipZ: number; // outward abduction (+) / adduction (-) for left leg; mirror for right
  hipY: number; // subtle internal/external rotation
  kneeX: number;
  ankleX: number;
  toeX: number;
  /** 1.0 = firmly planted weight-bearing stance, 0.0 = airborne swing */
  stance: number;
  /** 1.0 = flat foot bearing load (strong ground-slope align), 0.0 = heel-strike / toe-off roll */
  flatFoot: number;
}

export interface FullGaitSample {
  left: LegKinematicsSample;
  right: LegKinematicsSample;
  /** Vertical pelvis CoM displacement relative to stance base (m) */
  pelvisBobY: number;
  /** Lateral pelvis CoM weight shift (+X toward left leg at left mid-stance, -X at right mid-stance) */
  pelvisShiftX: number;
  /** Pelvis axial yaw twist (+Y turns left hip forward as right leg drives) */
  pelvisYaw: number;
  /** Trendelenburg frontal-plane hip drop (+Z tilts left hip up / right hip slightly down at left mid-stance) */
  pelvisRoll: number;
  /** Forward torso pitch lean (+X leans chest forward) */
  torsoLeanX: number;
  /** Thoracic counter-rotation opposing pelvic yaw */
  thoraxCounterYaw: number;
  /** Contra-lateral shoulder swing drive (-1..+1, + = left arm back / right arm forward) */
  armSwingDrive: number;
  /** Dynamic elbow flexion baseline during arm swing (rad, negative = flexed) */
  armElbowBase: number;
  /** Dynamic elbow flexion modulation with swing phase */
  armElbowPump: number;
}

/**
 * Evaluates a periodic C1 Catmull-Rom / cubic Hermite spline on u in [0, 1).
 * Zero allocations; mathematically periodic across the u=1 -> u=0 seam!
 */
export function samplePeriodicSpline(keys: readonly GaitKeyframe[], phase01: number): number {
  const n = keys.length;
  if (n === 0) return 0;
  if (n === 1) return keys[0].v;

  let u = phase01 % 1;
  if (u < 0) u += 1;

  // Locate segment i where keys[i].t <= u < keys[i+1].t (wrapping last -> first)
  let i1 = n - 1;
  for (let i = 0; i < n; i++) {
    const nextT = i + 1 < n ? keys[i + 1].t : 1.0 + keys[0].t;
    if (u >= keys[i].t && u < nextT) {
      i1 = i;
      break;
    }
  }
  const i0 = (i1 - 1 + n) % n;
  const i2 = (i1 + 1) % n;
  const i3 = (i1 + 2) % n;

  const t1 = keys[i1].t;
  const t2 = i2 === 0 ? 1.0 + keys[0].t : keys[i2].t;
  const t0 = i1 === 0 ? keys[i0].t - 1.0 : keys[i0].t;
  const t3 = i3 <= i1 ? 1.0 + keys[i3].t : keys[i3].t;

  const dt12 = Math.max(1e-4, t2 - t1);
  const s = (u - t1) / dt12;

  const p0 = keys[i0].v;
  const p1 = keys[i1].v;
  const p2 = keys[i2].v;
  const p3 = keys[i3].v;

  // Non-uniform Catmull-Rom slopes scaled by segment length dt12
  const m1 = ((p2 - p0) / Math.max(1e-4, t2 - t0)) * dt12;
  const m2 = ((p3 - p1) / Math.max(1e-4, t3 - t1)) * dt12;

  const s2 = s * s;
  const s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1;
  const h10 = s3 - 2 * s2 + s;
  const h01 = -2 * s3 + 3 * s2;
  const h11 = s3 - s2;

  return h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2;
}

// ============================================================================
// 1. WALK GAIT (0.4 - 2.7 m/s): Inverted-Pendulum CoM, 56% Stance, 4-Rocker Foot
// ============================================================================
const WALK_HIP_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: -0.52 }, // Heel strike: 30 deg flexion forward
  { t: 0.14, v: -0.34 }, // Loading response
  { t: 0.30, v:  0.02 }, // Mid-stance vertical pass
  { t: 0.50, v:  0.36 }, // Terminal stance: 21 deg hip extension behind pelvis
  { t: 0.62, v:  0.22 }, // Toe-off begin swing forward
  { t: 0.78, v: -0.36 }, // Mid-swing thigh driving forward
  { t: 0.92, v: -0.54 }, // Terminal swing reach
];

const WALK_KNEE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.10 }, // Heel strike: soft 6 deg unlocked knee
  { t: 0.13, v: 0.32 }, // Loading response: 18 deg shock-absorption bend!
  { t: 0.32, v: 0.12 }, // Mid-stance: subtle extension over vault
  { t: 0.52, v: 0.24 }, // Pre-swing knee begins breaking
  { t: 0.64, v: 0.88 }, // Initial swing flexion
  { t: 0.74, v: 1.08 }, // Peak swing clearance (~62 deg)
  { t: 0.90, v: 0.22 }, // Terminal swing extension
];

const WALK_ANKLE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: -0.14 }, // Heel strike: +8 deg dorsiflexion (toes up, heel lands first!)
  { t: 0.10, v:  0.08 }, // Loading rocker: foot lowers smoothly flat onto stone
  { t: 0.34, v: -0.15 }, // Mid-stance tibial progression forward over fixed foot
  { t: 0.52, v:  0.12 }, // Heel lifts
  { t: 0.60, v:  0.34 }, // Toe-off push: 20 deg plantarflexion
  { t: 0.76, v: -0.06 }, // Swing dorsiflexion clearance (toes never drag!)
  { t: 0.92, v: -0.16 }, // Prepare heel strike
];

const WALK_TOE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v:  0.00 },
  { t: 0.42, v: -0.04 },
  { t: 0.54, v: -0.46 }, // Terminal stance heel-rise: toes stay planted on stone!
  { t: 0.61, v: -0.58 }, // Peak metatarsal break (~33 deg) at push-off
  { t: 0.70, v: -0.08 }, // Elastic snap neutral in swing
  { t: 0.88, v:  0.00 },
];

const WALK_STANCE: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.95 },
  { t: 0.08, v: 1.00 },
  { t: 0.46, v: 0.98 },
  { t: 0.56, v: 0.16 },
  { t: 0.68, v: 0.00 },
  { t: 0.92, v: 0.08 },
];

const WALK_FLAT_FOOT: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.20 }, // Heel-only contact (allow ankle pitch!)
  { t: 0.12, v: 0.95 }, // Foot flat on stone
  { t: 0.42, v: 0.92 }, // Still flat during mid-stance
  { t: 0.55, v: 0.18 }, // Heel peeling up -> preserve plantarflexion!
  { t: 0.75, v: 0.00 },
];

// ============================================================================
// 2. RUN / COMBAT JOG (2.7 - 7.2 m/s): Spring-Mass CoM, 40% Stance, Athletic Drive
// ============================================================================
const RUN_HIP_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: -0.64 }, // Athletic forefoot/midfoot strike
  { t: 0.14, v: -0.34 }, // Mid-stance weight absorption
  { t: 0.30, v:  0.16 }, // Drive-through extension
  { t: 0.44, v:  0.42 }, // Peak push-off hip extension (~24 deg)
  { t: 0.62, v: -0.14 }, // Fast forward knee-drive recovery
  { t: 0.80, v: -0.80 }, // High front swing peak (~46 deg)
  { t: 0.93, v: -0.68 }, // Active paw-back before landing (eliminates braking shock!)
];

const RUN_KNEE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.28 }, // Contact with bent absorbing knee (16 deg)
  { t: 0.16, v: 0.64 }, // Mid-stance spring compression (~37 deg!)
  { t: 0.38, v: 0.22 }, // Explosive extension at push-off
  { t: 0.56, v: 1.38 }, // Heel recovery tuck behind thigh (~79 deg)
  { t: 0.72, v: 1.56 }, // Peak folded swing recovery (~89 deg)
  { t: 0.88, v: 0.46 }, // Unfolding toward ground
];

const RUN_ANKLE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: -0.10 }, // Slight dorsiflexion on midfoot strike
  { t: 0.16, v: -0.24 }, // Deep mid-stance tibial dorsiflexion spring load
  { t: 0.38, v:  0.46 }, // Explosive calf push-off (~26 deg plantarflexion)
  { t: 0.54, v:  0.22 }, // Trail-off relax
  { t: 0.74, v: -0.12 }, // Dorsiflexed swing clearance
  { t: 0.92, v: -0.12 },
];

const RUN_TOE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: -0.04 },
  { t: 0.26, v: -0.12 },
  { t: 0.38, v: -0.66 }, // Strong push-off metatarsal break (~38 deg)
  { t: 0.48, v: -0.30 },
  { t: 0.64, v:  0.00 },
  { t: 0.90, v: -0.02 },
];

const RUN_STANCE: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.92 },
  { t: 0.07, v: 1.00 },
  { t: 0.31, v: 0.94 },
  { t: 0.40, v: 0.12 },
  { t: 0.54, v: 0.00 },
  { t: 0.92, v: 0.06 },
];

const RUN_FLAT_FOOT: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.30 },
  { t: 0.14, v: 0.88 },
  { t: 0.28, v: 0.70 },
  { t: 0.40, v: 0.08 },
  { t: 0.65, v: 0.00 },
];

// ============================================================================
// 3. SPRINT (7.2 - 9.6 m/s): High-Knee Drive, Deep Heel Recovery, Explosive Push
// ============================================================================
const SPRINT_HIP_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: -0.72 },
  { t: 0.12, v: -0.28 },
  { t: 0.28, v:  0.24 },
  { t: 0.40, v:  0.46 }, // Full athletic hip extension (~26 deg)
  { t: 0.58, v: -0.22 },
  { t: 0.78, v: -1.04 }, // High sprint knee drive (~60 deg)
  { t: 0.92, v: -0.82 }, // Aggressive paw-back
];

const SPRINT_KNEE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.32 },
  { t: 0.14, v: 0.72 }, // Spring-mass impact absorption (~41 deg)
  { t: 0.34, v: 0.18 }, // Full triple-extension drive
  { t: 0.52, v: 1.72 }, // High-speed folded recovery (~98 deg)
  { t: 0.68, v: 1.94 }, // Peak sprinter heel recovery (~111 deg)
  { t: 0.88, v: 0.48 },
];

const SPRINT_ANKLE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v:  0.04 }, // Forefoot strike
  { t: 0.14, v: -0.26 }, // Achilles tendon spring compression
  { t: 0.34, v:  0.58 }, // Explosive sprint plantarflexion (~33 deg)
  { t: 0.52, v:  0.18 },
  { t: 0.74, v: -0.18 }, // Crisp dorsiflexed high-knee posture
  { t: 0.92, v: -0.06 },
];

const SPRINT_TOE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: -0.14 },
  { t: 0.22, v: -0.22 },
  { t: 0.35, v: -0.74 }, // Explosive toe-off (~42 deg)
  { t: 0.46, v: -0.25 },
  { t: 0.64, v:  0.00 },
  { t: 0.90, v: -0.06 },
];

const SPRINT_STANCE: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.90 },
  { t: 0.06, v: 1.00 },
  { t: 0.26, v: 0.92 },
  { t: 0.35, v: 0.10 },
  { t: 0.48, v: 0.00 },
  { t: 0.92, v: 0.05 },
];

// ============================================================================
// 4. FOREFOOT BACKPEDAL (Balanced Combat Retreat: Bent Knees, Quick Forefoot Steps!)
// ============================================================================
const BACK_HIP_X: readonly GaitKeyframe[] = [
  { t: 0.00, v:  0.28 }, // Foot reaches behind pelvis to catch weight
  { t: 0.16, v:  0.00 }, // Weight shifts onto rear foot
  { t: 0.34, v: -0.40 }, // Pelvis moves behind stance foot (hip flexes as body retreats)
  { t: 0.48, v: -0.46 }, // Push backward off forefoot
  { t: 0.70, v: -0.12 }, // Knee lifts cleanly under hips to recover backward
  { t: 0.88, v:  0.24 }, // Reach back for next contact
];

const BACK_KNEE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.42 }, // Soft bent reception
  { t: 0.16, v: 0.62 }, // Athletic low center of gravity
  { t: 0.38, v: 0.46 }, // Push-off stays loaded
  { t: 0.64, v: 0.98 }, // Crisp swing clearance
  { t: 0.86, v: 0.56 },
];

const BACK_ANKLE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v:  0.26 }, // Forefoot-first touch!
  { t: 0.16, v: -0.08 }, // Settles toward midfoot
  { t: 0.40, v: -0.14 }, // Push backward
  { t: 0.66, v:  0.10 }, // Swing relaxation
  { t: 0.88, v:  0.24 },
];

const BACK_TOE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: -0.32 }, // Forefoot cushion
  { t: 0.20, v: -0.10 },
  { t: 0.42, v: -0.22 },
  { t: 0.70, v:  0.00 },
];

// Quick nimble athletic stance duty (~36%) matching high-speed combat retreat reach!
const BACK_STANCE: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.92 },
  { t: 0.06, v: 1.00 },
  { t: 0.30, v: 0.94 },
  { t: 0.39, v: 0.10 },
  { t: 0.52, v: 0.00 },
  { t: 0.92, v: 0.05 },
];

// ============================================================================
// 5. LATERAL COMBAT STRAFE (Frontal-Plane Athletic Sidestep Shuffle)
// ============================================================================
const STRAFE_LEAD_Z: readonly GaitKeyframe[] = [
  { t: 0.00, v:  0.46 }, // Lead leg abducts wide (+Z left) and plants!
  { t: 0.22, v:  0.14 }, // Body glides over planted lead leg
  { t: 0.44, v: -0.02 }, // Neutral under hip (never clips opposite leg!)
  { t: 0.70, v:  0.28 }, // Swing abduction step out
  { t: 0.92, v:  0.44 },
];

const STRAFE_TRAIL_Z: readonly GaitKeyframe[] = [
  { t: 0.00, v: -0.04 }, // Trailing leg drawn near midline
  { t: 0.22, v: -0.38 }, // Trailing leg pushes off powerfully outward (-Z right)!
  { t: 0.46, v: -0.40 }, // Lift off after push
  { t: 0.72, v: -0.14 }, // Draw cleanly beneath hip with knee lift
  { t: 0.92, v: -0.04 },
];

const STRAFE_KNEE_X: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.40 }, // Athletic guard knee flex
  { t: 0.20, v: 0.56 }, // Weight absorption
  { t: 0.44, v: 0.34 }, // Push-off extension
  { t: 0.70, v: 0.90 }, // Crisp vertical knee lift so feet clear flagstones!
  { t: 0.92, v: 0.46 },
];

// Crisp athletic sidestep stance duty (~34%) so planted boot never drags past lateral reach!
const STRAFE_STANCE: readonly GaitKeyframe[] = [
  { t: 0.00, v: 0.92 },
  { t: 0.06, v: 1.00 },
  { t: 0.28, v: 0.94 },
  { t: 0.37, v: 0.10 },
  { t: 0.50, v: 0.00 },
  { t: 0.92, v: 0.05 },
];

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Computes physically accurate full-cycle stride length (metres per 2*PI cycle = 2 steps)
 * calibrated to leg length and Froude speed so foot ground sweep matches travel speed 1:1!
 */
export function computeDynamicStrideLength(
  horizSpeedMps: number,
  legLengthM: number,
  backpedalWeight: number,
  strafeWeight: number
): number {
  const L = Math.max(0.65, legLengthM);
  // Clinical Froude stride scaling: ~1.58*L (~1.30m) at slow walk, ~2.85*L (~2.35m) at run, ~3.45*L at sprint
  const runRamp = clamp((horizSpeedMps - 2.2) / 3.8, 0, 1);
  const froude = Math.sqrt(Math.max(0.05, horizSpeedMps) / Math.sqrt(9.81 * L));
  const walkStride = L * clamp(0.95 + froude * 0.82, 1.05, 1.72);
  const runStride = L * clamp(1.10 + froude * 1.40, 1.45, 3.55);
  let stride = lerp(walkStride, runStride, runRamp * runRamp * (3 - 2 * runRamp));

  // Backpedaling and lateral combat shuffles take quicker, shorter athletic steps inside leg reach
  stride *= 1 - backpedalWeight * 0.34 - strafeWeight * 0.34;
  return Math.max(0.78, stride);
}

/**
 * Samples full biomechanical lower-body + pelvis + torso + arm-drive gait kinematics
 * seamlessly blended across Walk, Combat Jog, Sprint, Lateral Strafe, and Forefoot Backpedal.
 */
export function sampleBiomechanicalGait(
  phaseRad: number,
  horizSpeedMps: number,
  localVxNorm: number, // +1 = strafe left (+X), -1 = strafe right (-X)
  localVzNorm: number, // +1 = forward (+Z), -1 = backpedal (-Z)
  isTemplar: boolean
): FullGaitSample {
  const uL = ((phaseRad / (Math.PI * 2)) % 1 + 1) % 1;
  const uR = (uL + 0.5) % 1;

  // Smooth continuous speed regime weights: Walk (<=2.8 m/s) <-> Run (2.8..7.2 m/s) <-> Sprint (>=7.2 m/s)
  const runT = clamp((horizSpeedMps - 2.3) / 2.2, 0, 1);
  const sprintT = clamp((horizSpeedMps - 6.8) / 2.2, 0, 1);
  const smoothRun = runT * runT * (3 - 2 * runT);
  const smoothSprint = sprintT * sprintT * (3 - 2 * sprintT);

  // Directional archetype weights (Forward vs Backpedal vs Pure Lateral Strafe)
  const backW = clamp((-localVzNorm - 0.18) / 0.52, 0, 1);
  const absStrafe = Math.abs(localVxNorm);
  const strafeW = clamp((absStrafe - Math.abs(localVzNorm) * 0.45 - 0.15) / 0.55, 0, 1) * (1 - backW * 0.5);
  const fwdW = Math.max(0, 1 - backW - strafeW);
  const totalDirW = Math.max(1e-4, fwdW + backW + strafeW);
  const wFwd = fwdW / totalDirW;
  const wBack = backW / totalDirW;
  const wStrafe = strafeW / totalDirW;

  // Armored Templar moves with heavier, slightly more grounded/deliberate gait amplitude
  const armorScale = isTemplar ? 0.90 : 1.02;

  const sampleSingleLeg = (u: number, sideSign: 1 | -1): LegKinematicsSample => {
    // 1. Forward Walk <-> Run <-> Sprint blend
    const wHip = samplePeriodicSpline(WALK_HIP_X, u);
    const rHip = samplePeriodicSpline(RUN_HIP_X, u);
    const sHip = samplePeriodicSpline(SPRINT_HIP_X, u);
    const fwdHipX = lerp(lerp(wHip, rHip, smoothRun), sHip, smoothSprint);

    const wKnee = samplePeriodicSpline(WALK_KNEE_X, u);
    const rKnee = samplePeriodicSpline(RUN_KNEE_X, u);
    const sKnee = samplePeriodicSpline(SPRINT_KNEE_X, u);
    const fwdKneeX = lerp(lerp(wKnee, rKnee, smoothRun), sKnee, smoothSprint);

    const wAnk = samplePeriodicSpline(WALK_ANKLE_X, u);
    const rAnk = samplePeriodicSpline(RUN_ANKLE_X, u);
    const sAnk = samplePeriodicSpline(SPRINT_ANKLE_X, u);
    const fwdAnkleX = lerp(lerp(wAnk, rAnk, smoothRun), sAnk, smoothSprint);

    const wToe = samplePeriodicSpline(WALK_TOE_X, u);
    const rToe = samplePeriodicSpline(RUN_TOE_X, u);
    const sToe = samplePeriodicSpline(SPRINT_TOE_X, u);
    const fwdToeX = lerp(lerp(wToe, rToe, smoothRun), sToe, smoothSprint);

    const wSt = samplePeriodicSpline(WALK_STANCE, u);
    const rSt = samplePeriodicSpline(RUN_STANCE, u);
    const sSt = samplePeriodicSpline(SPRINT_STANCE, u);
    const fwdStance = clamp(lerp(lerp(wSt, rSt, smoothRun), sSt, smoothSprint), 0, 1);

    const wFlat = samplePeriodicSpline(WALK_FLAT_FOOT, u);
    const rFlat = samplePeriodicSpline(RUN_FLAT_FOOT, u);
    const fwdFlat = clamp(lerp(wFlat, rFlat, smoothRun), 0, 1);

    // 2. Forefoot Backpedal sample
    const backHipX = samplePeriodicSpline(BACK_HIP_X, u);
    const backKneeX = samplePeriodicSpline(BACK_KNEE_X, u);
    const backAnkleX = samplePeriodicSpline(BACK_ANKLE_X, u);
    const backToeX = samplePeriodicSpline(BACK_TOE_X, u);

    // 3. Frontal-Plane Lateral Strafe sample (lead leg vs trailing leg determined by strafe sign!)
    const strafeDir = localVxNorm >= 0 ? 1 : -1;
    const isLeadLeg = sideSign === strafeDir;
    const strafeAbductMag = isLeadLeg
      ? samplePeriodicSpline(STRAFE_LEAD_Z, u)
      : -samplePeriodicSpline(STRAFE_TRAIL_Z, u);
    const strafeHipZ = sideSign * strafeAbductMag * (0.72 + 0.28 * smoothRun);
    const strafeKneeX = samplePeriodicSpline(STRAFE_KNEE_X, u);
    const strafeHipX = -0.22 - strafeKneeX * 0.34; // Athletic low combat crouch
    const strafeAnkleX = -strafeKneeX * 0.36 + 0.08;
    const strafeToeX = -0.14 * Math.max(0, Math.sin(u * Math.PI * 2));

    // Blend directional components
    const hipX = (fwdHipX * wFwd + backHipX * wBack + strafeHipX * wStrafe) * armorScale;
    const kneeX = Math.max(
      0.06,
      (fwdKneeX * wFwd + backKneeX * wBack + strafeKneeX * wStrafe) * (isTemplar ? 0.94 : 1.0)
    );
    const ankleX = fwdAnkleX * wFwd + backAnkleX * wBack + strafeAnkleX * wStrafe;
    const toeX = fwdToeX * wFwd + backToeX * wBack + strafeToeX * wStrafe;

    // Subtle natural anatomical hip abduction clearance + external toe-out turnout (~6 deg)
    const baseHipZ = sideSign * (0.045 + 0.025 * smoothRun) + strafeHipZ * wStrafe;
    const hipY = sideSign * (0.08 + 0.05 * wStrafe);

    const backSt = samplePeriodicSpline(BACK_STANCE, u);
    const strafeSt = samplePeriodicSpline(STRAFE_STANCE, u);

    return {
      hipX,
      hipZ: baseHipZ,
      hipY,
      kneeX,
      ankleX,
      toeX,
      stance: clamp(fwdStance * wFwd + backSt * wBack + strafeSt * wStrafe, 0, 1),
      flatFoot: clamp(fwdFlat * wFwd + 0.65 * rFlat * (wBack + wStrafe), 0, 1),
    };
  };

  const left = sampleSingleLeg(uL, 1);
  const right = sampleSingleLeg(uR, -1);

  // ============================================================================
  // PELVIS CoM TRAJECTORY (EXACT BIOMECHANICAL PHASE ALIGNMENT!)
  // ============================================================================
  // Walk (inverted pendulum): HIGHEST at mid-stance (u = 0.25, 0.75 -> sin(4*PI*u - PI/2) = +1 -> -cos(4*PI*u) = +1!)
  // Run/Sprint (spring-mass): LOWEST at mid-stance loading (u = 0.18, 0.68), HIGHEST during flight (u = 0.46, 0.96)!
  const walkBobY = -Math.cos(uL * Math.PI * 4) * 0.024;
  const runBobY = Math.cos((uL - 0.16) * Math.PI * 4) * -0.044 * (1 + 0.35 * smoothSprint);
  const crouchDrop = -0.028 * smoothRun - 0.026 * smoothSprint - 0.045 * wStrafe - 0.032 * wBack;
  const pelvisBobY =
    crouchDrop + (lerp(walkBobY, runBobY, smoothRun) * wFwd + Math.cos(uL * Math.PI * 4) * 0.018 * (wBack + wStrafe));

  // Lateral CoM Weight Shift: peaks OVER LEFT LEG (+X) at left mid-stance (uL = 0.25 -> sin(2*PI*uL) = +1)!
  // And OVER RIGHT LEG (-X) at right mid-stance (uL = 0.75 -> sin(2*PI*uL) = -1)!
  const stanceShiftWave = Math.sin(uL * Math.PI * 2);
  const pelvisShiftX = stanceShiftWave * lerp(0.030, 0.018, smoothRun) * (1 - 0.45 * wStrafe);

  // Pelvis Axial Yaw: Left hip advances forward (+Z -> -Y rotation!) at left heel strike (uL = 0 -> -cos(2*PI*uL))!
  const pelvicTwistWave = -Math.cos(uL * Math.PI * 2);
  const pelvisYaw = pelvicTwistWave * lerp(0.095, 0.155, smoothRun) * (1 + 0.20 * smoothSprint) * (wFwd + 0.55 * wBack);

  // Trendelenburg Frontal-Plane Hip Drop: when left leg bears full weight (uL = 0.25 -> sin = +1),
  // unsupported right pelvis dips gently -> negative Z roll tilts -X slightly down and +X slightly up!
  const pelvisRoll = -stanceShiftWave * lerp(0.045, 0.068, smoothRun) * (1 - 0.5 * wStrafe);

  // Forward athletic torso lean (increases walk -> run -> sprint; stays slightly forward on backpedal for balance!)
  const torsoLeanX =
    (lerp(0.05, 0.16, smoothRun) + 0.11 * smoothSprint) * wFwd +
    0.12 * wBack +
    0.11 * wStrafe +
    (isTemplar ? 0.03 : 0.0);

  // Thoracic counter-rotation opposes pelvic yaw to keep shoulders/head stable & store elastic core torque
  const thoraxCounterYaw = -pelvisYaw * lerp(1.15, 1.35, smoothRun);

  // Contra-lateral arm drive: peaks when opposite leg strikes (uL = 0 -> left leg forward, left arm BACK = +1)
  const armSwingDrive = Math.cos(uL * Math.PI * 2) * (wFwd - 0.55 * wBack + 0.35 * wStrafe);
  const armElbowBase = lerp(-0.32, -1.28, smoothRun) - 0.32 * smoothSprint;
  const armElbowPump = lerp(0.14, 0.36, smoothRun);

  return {
    left,
    right,
    pelvisBobY,
    pelvisShiftX,
    pelvisYaw,
    pelvisRoll,
    torsoLeanX,
    thoraxCounterYaw,
    armSwingDrive,
    armElbowBase,
    armElbowPump,
  };
}
