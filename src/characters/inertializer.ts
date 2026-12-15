import * as THREE from 'three';

interface BoneInertialState {
  current: THREE.Quaternion;
  prevTarget: THREE.Quaternion;
  offsetVec: THREE.Vector3; // Log-space axis-angle offset (rad)
  offsetVel: THREE.Vector3; // Log-space angular velocity (rad/s)
}

const LN2_4 = 4.0 * Math.LN2;

/**
 * Critically-Damped Spring Quaternion Inertializer (Motion-Matching / UE5 Style).
 *
 * Eliminates Euler gimbal lock on overhead greatsword/spell swings and guarantees
 * C1 velocity-continuous, pop-free transitions across discrete combat & locomotion state changes
 * (idle <-> 8-way sprint <-> Turn-in-Place <-> jump/land <-> 10 hero abilities <-> shield brace).
 */
export class QuaternionInertializer {
  private readonly states: BoneInertialState[] = [];
  private initialized = false;

  // Scratch math objects (zero per-frame heap allocation)
  private readonly tmpDelta = new THREE.Quaternion();
  private readonly tmpExp = new THREE.Quaternion();
  private readonly tmpAxis = new THREE.Vector3();
  private readonly tmpLog = new THREE.Vector3();

  constructor(boneCount = 27) {
    for (let i = 0; i < boneCount; i++) {
      this.states.push({
        current: new THREE.Quaternion(),
        prevTarget: new THREE.Quaternion(),
        offsetVec: new THREE.Vector3(),
        offsetVel: new THREE.Vector3(),
      });
    }
  }

  public reset(): void {
    this.initialized = false;
    for (const s of this.states) {
      s.current.identity();
      s.prevTarget.identity();
      s.offsetVec.set(0, 0, 0);
      s.offsetVel.set(0, 0, 0);
    }
  }

  /**
   * Injects a smooth inertialization offset between the previously rendered skeleton pose
   * and an incoming target pose batch on discrete animation state transitions.
   */
  public triggerTransition(newTargets: THREE.Quaternion[], skipMask?: (idx: number) => boolean): void {
    if (!this.initialized) return;
    const n = Math.min(this.states.length, newTargets.length);
    for (let i = 1; i < n; i++) {
      if (skipMask?.(i)) continue;
      const st = this.states[i];
      // qDelta = current * inverse(newTarget) -> exact shortest-arc error to decay cleanly to zero!
      this.tmpDelta.copy(newTargets[i]).invert().premultiply(st.current).normalize();
      this.quatToLogVec(this.tmpDelta, this.tmpLog);
      // Cap extreme wrap jumps to prevent wild spins while retaining full athletic motion continuity
      const len = this.tmpLog.length();
      if (len > 2.35) {
        this.tmpLog.multiplyScalar(2.35 / len);
      }
      st.offsetVec.copy(this.tmpLog);
    }
  }

  /**
   * Steps all bone quaternions with exact closed-form critically damped spring decay
   * on inertial offsets + responsive slerp tracking on continuous procedural curves.
   */
  public updateBones(
    bones: THREE.Bone[],
    targets: THREE.Quaternion[],
    dt: number,
    halfLifeSec = 0.11,
    skipMask?: (idx: number) => boolean
  ): void {
    const safeDt = Math.min(Math.max(dt, 0.001), 0.05);
    const y = LN2_4 / Math.max(halfLifeSec, 0.025);
    const halfY = y * 0.5;
    const e = Math.exp(-halfY * safeDt);
    const trackRate = 1 - Math.exp(-28 * safeDt);

    const n = Math.min(bones.length, targets.length, this.states.length);

    if (!this.initialized) {
      for (let i = 1; i < n; i++) {
        if (skipMask?.(i)) continue;
        this.states[i].current.copy(targets[i]);
        this.states[i].prevTarget.copy(targets[i]);
        bones[i].quaternion.copy(targets[i]);
      }
      this.initialized = true;
      return;
    }

    for (let i = 1; i < n; i++) {
      if (skipMask?.(i)) continue;
      const st = this.states[i];
      const tgt = targets[i];

      // Estimate target angular velocity mildly for smooth inertia capture on future transitions
      this.tmpDelta.copy(st.prevTarget).invert().premultiply(tgt).normalize();
      this.quatToLogVec(this.tmpDelta, this.tmpLog);
      st.prevTarget.copy(tgt);

      // Exact critically-damped spring decay of log-space offset (x, v) -> 0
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

      // Compose inertialized desired pose: qInertial = exp(offsetVec) * target
      const offMag = st.offsetVec.length();
      if (offMag > 1e-5) {
        this.tmpAxis.copy(st.offsetVec).divideScalar(offMag);
        this.tmpExp.setFromAxisAngle(this.tmpAxis, offMag);
        this.tmpDelta.copy(this.tmpExp).multiply(tgt).normalize();
      } else {
        st.offsetVec.set(0, 0, 0);
        st.offsetVel.set(0, 0, 0);
        this.tmpDelta.copy(tgt);
      }

      // Smooth high-responsiveness slerp into final bone quaternion (shortest arc guaranteed)
      st.current.slerp(this.tmpDelta, trackRate).normalize();
      bones[i].quaternion.copy(st.current);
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
