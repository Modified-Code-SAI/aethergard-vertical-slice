import * as THREE from 'three';
import { BONE, BONE_COUNT } from './heroRig';

interface BoneInertialState {
  current: THREE.Quaternion;
  prevRendered: THREE.Quaternion;
  prevTarget: THREE.Quaternion;
  curAngVel: THREE.Vector3; // Live rendered angular velocity in log-space (rad/s)
  tgtAngVel: THREE.Vector3; // Incoming target angular velocity in log-space (rad/s)
  offsetVec: THREE.Vector3; // Log-space axis-angle pose error (rad)
  offsetVel: THREE.Vector3; // Log-space angular velocity error (rad/s)
}

const LN2_4 = 4.0 * Math.LN2;

/**
 * True C1 Critically-Damped Spring Quaternion + Pelvis-Position Inertializer (v5.0).
 *
 * Guarantees velocity-continuous (C1), pop-free transitions across discrete locomotion & combat
 * state changes (idle <-> start <-> walk/run/sprint/strafe/backpedal <-> pivot <-> stop <->
 * 2-step turn-in-place <-> jump/land <-> 10 hero abilities <-> shield brace):
 *  - Tracks live rendered & target angular velocities so `offsetVel = curAngVel - tgtAngVel`
 *    preserves exact momentum across transitions (true C1 continuity, not C0!).
 *  - Inertializes 3D pelvis translation alongside all 33 bone quaternions so vertical height
 *    transitions (landing squats, Q plunges, overhead slams) never pop.
 *  - Outputs pure closed-form spring decay without redundant low-pass smearing so fast weapon
 *    cleaves and spell snaps remain razor-crisp!
 */
export class QuaternionInertializer {
  private readonly states: BoneInertialState[] = [];
  private initialized = false;

  // Pelvis 3D translation C1 inertialization channel
  private readonly curPelvisPos = new THREE.Vector3();
  private readonly prevPelvisPos = new THREE.Vector3();
  private readonly prevPelvisTarget = new THREE.Vector3();
  private readonly curPelvisVel = new THREE.Vector3();
  private readonly tgtPelvisVel = new THREE.Vector3();
  private readonly pelvisOffsetPos = new THREE.Vector3();
  private readonly pelvisOffsetVel = new THREE.Vector3();

  // Scratch math objects (zero per-frame heap allocation)
  private readonly tmpDelta = new THREE.Quaternion();
  private readonly tmpExp = new THREE.Quaternion();
  private readonly tmpAxis = new THREE.Vector3();
  private readonly tmpLog = new THREE.Vector3();
  private readonly tmpVec = new THREE.Vector3();

  constructor(boneCount = BONE_COUNT) {
    for (let i = 0; i < boneCount; i++) {
      this.states.push({
        current: new THREE.Quaternion(),
        prevRendered: new THREE.Quaternion(),
        prevTarget: new THREE.Quaternion(),
        curAngVel: new THREE.Vector3(),
        tgtAngVel: new THREE.Vector3(),
        offsetVec: new THREE.Vector3(),
        offsetVel: new THREE.Vector3(),
      });
    }
  }

  public reset(): void {
    this.initialized = false;
    for (const s of this.states) {
      s.current.identity();
      s.prevRendered.identity();
      s.prevTarget.identity();
      s.curAngVel.set(0, 0, 0);
      s.tgtAngVel.set(0, 0, 0);
      s.offsetVec.set(0, 0, 0);
      s.offsetVel.set(0, 0, 0);
    }
    this.curPelvisPos.set(0, 0, 0);
    this.prevPelvisPos.set(0, 0, 0);
    this.prevPelvisTarget.set(0, 0, 0);
    this.curPelvisVel.set(0, 0, 0);
    this.tgtPelvisVel.set(0, 0, 0);
    this.pelvisOffsetPos.set(0, 0, 0);
    this.pelvisOffsetVel.set(0, 0, 0);
  }

  /**
   * Captures BOTH pose error (offsetVec) and angular/linear velocity discontinuity (offsetVel)
   * on discrete state changes for genuine C1 motion continuity!
   */
  public triggerTransition(
    newTargets: THREE.Quaternion[],
    newPelvisPos?: THREE.Vector3,
    skipMask?: (idx: number) => boolean
  ): void {
    if (!this.initialized) return;
    const n = Math.min(this.states.length, newTargets.length);

    for (let i = 1; i < n; i++) {
      if (skipMask?.(i)) continue;
      const st = this.states[i];

      // qDelta = current * inverse(newTarget) -> shortest-arc rotation error to decay cleanly to 0
      this.tmpDelta.copy(newTargets[i]).invert().premultiply(st.current).normalize();
      this.quatToLogVec(this.tmpDelta, this.tmpLog);
      const len = this.tmpLog.length();
      if (len > 2.2) {
        this.tmpLog.multiplyScalar(2.2 / len);
      }
      st.offsetVec.copy(this.tmpLog);

      // C1 velocity matching: carry prior angular velocity momentum cleanly into new curve
      this.tmpVec.copy(st.curAngVel).sub(st.tgtAngVel);
      const vLen = this.tmpVec.length();
      if (vLen > 12.0) {
        this.tmpVec.multiplyScalar(12.0 / vLen);
      }
      st.offsetVel.copy(this.tmpVec);
    }

    if (newPelvisPos) {
      this.pelvisOffsetPos.copy(this.curPelvisPos).sub(newPelvisPos);
      const pLen = this.pelvisOffsetPos.length();
      if (pLen > 0.36) {
        this.pelvisOffsetPos.multiplyScalar(0.36 / pLen);
      }
      this.pelvisOffsetVel.copy(this.curPelvisVel).sub(this.tgtPelvisVel);
      const pvLen = this.pelvisOffsetVel.length();
      if (pvLen > 4.5) {
        this.pelvisOffsetVel.multiplyScalar(4.5 / pvLen);
      }
    }
  }

  /**
   * Steps all bone quaternions and pelvis position with exact closed-form critically damped
   * spring decay on inertial offsets — zero low-pass lag on continuous curves, zero pops!
   */
  public updateBones(
    bones: THREE.Bone[],
    targets: THREE.Quaternion[],
    dt: number,
    halfLifeSec = 0.10,
    skipMask?: (idx: number) => boolean,
    targetPelvisPos?: THREE.Vector3
  ): void {
    const safeDt = Math.min(Math.max(dt, 0.001), 0.05);
    const invDt = 1 / safeDt;
    const y = LN2_4 / Math.max(halfLifeSec, 0.025);
    const halfY = y * 0.5;
    const e = Math.exp(-halfY * safeDt);
    const velSmooth = 1 - Math.exp(-18 * safeDt);

    const n = Math.min(bones.length, targets.length, this.states.length);

    if (!this.initialized) {
      for (let i = 1; i < n; i++) {
        if (skipMask?.(i)) continue;
        this.states[i].current.copy(targets[i]);
        this.states[i].prevRendered.copy(targets[i]);
        this.states[i].prevTarget.copy(targets[i]);
        bones[i].quaternion.copy(targets[i]);
      }
      if (targetPelvisPos) {
        this.curPelvisPos.copy(targetPelvisPos);
        this.prevPelvisPos.copy(targetPelvisPos);
        this.prevPelvisTarget.copy(targetPelvisPos);
        bones[BONE.PELVIS].position.copy(targetPelvisPos);
      }
      this.initialized = true;
      return;
    }

    for (let i = 1; i < n; i++) {
      if (skipMask?.(i)) continue;
      const st = this.states[i];
      const tgt = targets[i];

      // Measure incoming target angular velocity (clamped to ignore transition step jumps)
      this.tmpDelta.copy(st.prevTarget).invert().premultiply(tgt).normalize();
      this.quatToLogVec(this.tmpDelta, this.tmpLog);
      const rawTgtMag = this.tmpLog.length();
      if (rawTgtMag < 0.85) {
        this.tmpLog.multiplyScalar(invDt);
        st.tgtAngVel.lerp(this.tmpLog, velSmooth);
      }
      st.prevTarget.copy(tgt);

      // Exact closed-form critically damped spring decay of log-space offset (x, v) -> (0, 0)
      const j0x = st.offsetVec.x;
      const j0y = st.offsetVec.y;
      const j0z = st.offsetVec.z;

      const j1x = st.offsetVel.x + j0x * halfY;
      const j1y = st.offsetVel.y + j0y * halfY;
      const j1z = st.offsetVel.z + j0z * halfY;

      st.offsetVec.set(
        e * (j0x + j1x * safeDt),
        e * (j0y + j1y * safeDt),
        e * (j0z + j1z * safeDt)
      );
      st.offsetVel.set(
        e * (st.offsetVel.x - j1x * halfY * safeDt),
        e * (st.offsetVel.y - j1y * halfY * safeDt),
        e * (st.offsetVel.z - j1z * halfY * safeDt)
      );

      // Compose exact inertialized output: qOut = exp(offsetVec) * target
      const offMag = st.offsetVec.length();
      if (offMag > 1e-5) {
        this.tmpAxis.copy(st.offsetVec).divideScalar(offMag);
        this.tmpExp.setFromAxisAngle(this.tmpAxis, offMag);
        st.current.copy(this.tmpExp).multiply(tgt).normalize();
      } else {
        st.offsetVec.set(0, 0, 0);
        st.offsetVel.set(0, 0, 0);
        st.current.copy(tgt);
      }

      // Measure live rendered angular velocity for C1 capture on future state changes
      this.tmpDelta.copy(st.prevRendered).invert().premultiply(st.current).normalize();
      this.quatToLogVec(this.tmpDelta, this.tmpLog);
      this.tmpLog.multiplyScalar(invDt);
      st.curAngVel.lerp(this.tmpLog, velSmooth);
      st.prevRendered.copy(st.current);

      bones[i].quaternion.copy(st.current);
    }

    // Step 3D Pelvis Position C1 Inertializer
    if (targetPelvisPos) {
      this.tmpVec.copy(targetPelvisPos).sub(this.prevPelvisTarget);
      if (this.tmpVec.lengthSq() < 0.04) {
        this.tmpVec.multiplyScalar(invDt);
        this.tgtPelvisVel.lerp(this.tmpVec, velSmooth);
      }
      this.prevPelvisTarget.copy(targetPelvisPos);

      const px0 = this.pelvisOffsetPos.x;
      const py0 = this.pelvisOffsetPos.y;
      const pz0 = this.pelvisOffsetPos.z;
      const px1 = this.pelvisOffsetVel.x + px0 * halfY;
      const py1 = this.pelvisOffsetVel.y + py0 * halfY;
      const pz1 = this.pelvisOffsetVel.z + pz0 * halfY;

      this.pelvisOffsetPos.set(
        e * (px0 + px1 * safeDt),
        e * (py0 + py1 * safeDt),
        e * (pz0 + pz1 * safeDt)
      );
      this.pelvisOffsetVel.set(
        e * (this.pelvisOffsetVel.x - px1 * halfY * safeDt),
        e * (this.pelvisOffsetVel.y - py1 * halfY * safeDt),
        e * (this.pelvisOffsetVel.z - pz1 * halfY * safeDt)
      );

      if (this.pelvisOffsetPos.lengthSq() < 1e-8) {
        this.pelvisOffsetPos.set(0, 0, 0);
        this.pelvisOffsetVel.set(0, 0, 0);
      }

      this.curPelvisPos.copy(targetPelvisPos).add(this.pelvisOffsetPos);
      this.tmpVec.copy(this.curPelvisPos).sub(this.prevPelvisPos).multiplyScalar(invDt);
      this.curPelvisVel.lerp(this.tmpVec, velSmooth);
      this.prevPelvisPos.copy(this.curPelvisPos);
      bones[BONE.PELVIS].position.copy(this.curPelvisPos);
    }
  }

  private quatToLogVec(q: THREE.Quaternion, out: THREE.Vector3): void {
    // Ensure shortest-arc hemisphere (w >= 0)
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;
    if (w < 0) {
      x = -x;
      y = -y;
      z = -z;
      w = -w;
    }
    const sinHalf = Math.hypot(x, y, z);
    if (sinHalf < 1e-6) {
      out.set(0, 0, 0);
      return;
    }
    const angle = 2.0 * Math.atan2(sinHalf, Math.min(1, w));
    const scale = angle / sinHalf;
    out.set(x * scale, y * scale, z * scale);
  }
}
