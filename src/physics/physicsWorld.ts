import RAPIER from '@dimforge/rapier3d-compat';
import * as THREE from 'three';
import { StaticBoxCollider } from '../world/citadelArena';

export const COLLISION_GROUP = {
  WORLD: 0x0001,
  AGENT: 0x0002,
  RAGDOLL: 0x0004,
  DEBRIS: 0x0008,
} as const;

export function makeCollisionGroups(membership: number, filter: number): number {
  return ((membership & 0xffff) << 16) | (filter & 0xffff);
}

export type DynamicBodyKind = 'ragdoll' | 'weapon' | 'debris' | 'urnShard';

export interface DynamicBodyEntry {
  id: string;
  body: RAPIER.RigidBody;
  kind: DynamicBodyKind;
  radius: number;
}

export interface TransientForceField {
  kind: 'blast' | 'vortex';
  origin: THREE.Vector3;
  radius: number;
  strength: number;
  swirl: number;
  lift: number;
  age: number;
  maxAge: number;
}

export interface KinematicAgentBody {
  id: string;
  body: RAPIER.RigidBody | null;
  collider: RAPIER.Collider | null;
  controller: RAPIER.KinematicCharacterController | null;
  radius: number;
  halfHeight: number;
  footOffset: number; // distance from capsule center to feet bottom
  massKg: number;
  position: THREE.Vector3; // feet position in world space
  prevPosition: THREE.Vector3;
  velocity: THREE.Vector3;
  prevVelocity: THREE.Vector3;
  acceleration: THREE.Vector3;
  grounded: boolean;
  coyoteTimer: number;
  wasGrounded: boolean;
  landImpact: number;
  landingRecoverTimer: number;
  lastFallSpeed: number;
}

export interface AgentStepOptions {
  groundAccel?: number;
  groundDecel?: number;
  airAccel?: number;
  externalForce?: THREE.Vector3;
  ignoreLandingDrag?: boolean;
}

export class PhysicsWorld {
  public readonly world: RAPIER.World | null;
  public readonly collisionMesh: THREE.Mesh;
  public readonly activeForceFields: TransientForceField[] = [];
  private readonly boxColliders: StaticBoxCollider[];
  private readonly raycaster = new THREE.Raycaster();
  private readonly agents = new Map<string, KinematicAgentBody>();
  private readonly dynamicBodies = new Map<string, DynamicBodyEntry>();
  private readonly tmpForceVec = new THREE.Vector3();
  private readonly tmpBodyPos = new THREE.Vector3();

  private constructor(
    world: RAPIER.World | null,
    boxColliders: StaticBoxCollider[],
    collisionMesh: THREE.Mesh
  ) {
    this.world = world;
    this.boxColliders = boxColliders;
    this.collisionMesh = collisionMesh;
    (this.raycaster as THREE.Raycaster & { firstHitOnly?: boolean }).firstHitOnly = true;
  }

  public static async create(
    boxColliders: StaticBoxCollider[],
    collisionMesh: THREE.Mesh
  ): Promise<PhysicsWorld> {
    let world: RAPIER.World | null = null;
    try {
      await RAPIER.init();
      world = new RAPIER.World({ x: 0, y: -9.81, z: 0 });
      const worldGroups = makeCollisionGroups(
        COLLISION_GROUP.WORLD,
        COLLISION_GROUP.WORLD | COLLISION_GROUP.AGENT | COLLISION_GROUP.RAGDOLL | COLLISION_GROUP.DEBRIS
      );
      for (const box of boxColliders) {
        const desc = RAPIER.ColliderDesc.cuboid(box.hx, box.hy, box.hz)
          .setTranslation(box.cx, box.cy, box.cz)
          .setFriction(0.68)
          .setRestitution(0.12)
          .setCollisionGroups(worldGroups);
        world.createCollider(desc);
      }
    } catch {
      // Fallback cleanly to deterministic 60 Hz swept AABB/BVH capsule solver if iframe CSP blocks WASM
      world = null;
    }

    return new PhysicsWorld(world, boxColliders, collisionMesh);
  }

  public registerDynamicBody(
    id: string,
    body: RAPIER.RigidBody,
    kind: DynamicBodyKind,
    radius = 0.2
  ): void {
    this.dynamicBodies.set(id, { id, body, kind, radius });
  }

  public unregisterDynamicBody(id: string): void {
    this.dynamicBodies.delete(id);
  }

  public getDynamicBodies(): IterableIterator<DynamicBodyEntry> {
    return this.dynamicBodies.values();
  }

  public getDynamicBodyCount(): number {
    return this.dynamicBodies.size;
  }

  /**
   * Emits a physically attenuated 3D radial blast impulse (with BVH pillar LOS occlusion)
   * affecting ALL registered Rapier3D dynamic bodies (ragdolls, dropped weapons, masonry debris,
   * urn shards) AND broadcasts a short shockwave field to Verlet champion capes & floating gear!
   */
  public applyRadialBlastImpulse(
    origin: THREE.Vector3,
    radius: number,
    peakImpulse: number,
    liftBias = 0.55,
    checkLOS = true
  ): void {
    this.activeForceFields.push({
      kind: 'blast',
      origin: origin.clone(),
      radius: Math.max(radius, 1.5),
      strength: peakImpulse,
      swirl: 0,
      lift: liftBias,
      age: 0,
      maxAge: 0.24,
    });

    if (!this.world) return;
    const blastOrigin = this.tmpForceVec.copy(origin);
    blastOrigin.y += 0.35;

    for (const entry of this.dynamicBodies.values()) {
      if (!entry.body.isValid()) continue;
      const t = entry.body.translation();
      this.tmpBodyPos.set(t.x, t.y, t.z);
      const dx = t.x - origin.x;
      const dy = t.y - origin.y;
      const dz = t.z - origin.z;
      const dist = Math.hypot(dx, dy, dz);
      if (dist > radius || dist < 0.01) continue;

      if (checkLOS && dist > 1.35 && !this.hasLineOfSight(blastOrigin, this.tmpBodyPos)) {
        continue;
      }

      const falloff = Math.pow(1 - dist / radius, 1.35);
      const nx = dx / dist;
      const nz = dz / dist;
      const ny = Math.max(liftBias, dy / dist + liftBias * 0.65);
      const len = Math.hypot(nx, ny, nz) || 1;
      // Use true rigid-body mass & clamp delta-V so 17g stone shards and 135kg ragdolls both fly realistically!
      const mass = Math.max(0.005, entry.body.mass());
      const maxDeltaV = entry.kind === 'ragdoll' ? 9.5 : 15.5;
      const deltaV = Math.min(maxDeltaV, peakImpulse * falloff * (entry.kind === 'ragdoll' ? 0.62 : 1.05));
      const mag = deltaV * mass;

      entry.body.wakeUp();
      entry.body.applyImpulse(
        { x: (nx / len) * mag, y: (ny / len) * mag, z: (nz / len) * mag },
        true
      );
      entry.body.applyTorqueImpulse(
        {
          x: (nz * 0.5 - 0.15) * mag * 0.12,
          y: ((nx - nz) * 0.4) * mag * 0.10,
          z: (-nx * 0.5 + 0.15) * mag * 0.12,
        },
        true
      );
    }
  }

  /**
   * Continuous 3D centripetal suction + orbital swirl + arcane levitation force field
   * (driven by Aether Singularity) smoothly orbiting debris, dropped weapons, ragdolls & capes!
   */
  public applyVortexForceField(
    center: THREE.Vector3,
    radius: number,
    pullStrength: number,
    swirlStrength: number,
    liftStrength: number,
    dt: number
  ): void {
    // Refresh or insert active vortex field for Verlet cloth coupling
    const existing = this.activeForceFields.find(
      (f) => f.kind === 'vortex' && f.origin.distanceToSquared(center) < 0.5
    );
    if (existing) {
      existing.age = 0;
      existing.maxAge = 0.12;
      existing.strength = pullStrength;
      existing.swirl = swirlStrength;
      existing.lift = liftStrength;
    } else {
      this.activeForceFields.push({
        kind: 'vortex',
        origin: center.clone(),
        radius,
        strength: pullStrength,
        swirl: swirlStrength,
        lift: liftStrength,
        age: 0,
        maxAge: 0.12,
      });
    }

    if (!this.world) return;
    for (const entry of this.dynamicBodies.values()) {
      if (!entry.body.isValid()) continue;
      const t = entry.body.translation();
      const dx = center.x - t.x;
      const dz = center.z - t.z;
      const horizDist = Math.hypot(dx, dz);
      if (horizDist > radius) continue;

      const invR = horizDist > 0.12 ? 1 / horizDist : 0;
      const rx = dx * invR;
      const rz = dz * invR;
      // Tangential swirl perpendicular to radial vector
      const tx = -rz;
      const tz = rx;

      const falloff = 0.35 + 0.65 * (1 - horizDist / radius);
      // Aerodynamic velocity-coupled cyclone: converges smoothly into a 1.4-2.8m hovering swirl (never shoots into orbit!)
      const orbitRadiusTarget = entry.kind === 'ragdoll' ? 1.4 : 1.15;
      const radialBias = horizDist > orbitRadiusTarget ? 1.0 : -0.35;
      const targetHeight = center.y + 1.35 + Math.sin(horizDist * 1.6 + t.x) * 0.55;
      const desiredVx = (rx * pullStrength * 0.42 * radialBias + tx * swirlStrength * 0.62) * falloff;
      const desiredVz = (rz * pullStrength * 0.42 * radialBias + tz * swirlStrength * 0.62) * falloff;
      const desiredVy = THREE.MathUtils.clamp((targetHeight - t.y) * 3.8 + liftStrength * 0.14, -4.0, 5.5) * falloff;

      const curV = entry.body.linvel();
      const mass = Math.max(0.005, entry.body.mass());
      const coupling = (entry.kind === 'ragdoll' ? 3.2 : 6.2) * dt;
      const ix = THREE.MathUtils.clamp((desiredVx - curV.x) * coupling, -2.5, 2.5) * mass;
      const iy = THREE.MathUtils.clamp((desiredVy - curV.y) * coupling + 9.81 * dt * 0.85, -2.5, 3.0) * mass;
      const iz = THREE.MathUtils.clamp((desiredVz - curV.z) * coupling, -2.5, 2.5) * mass;

      entry.body.wakeUp();
      entry.body.applyImpulse({ x: ix, y: iy, z: iz }, true);
      entry.body.applyTorqueImpulse(
        { x: tx * 0.08 * mass * dt, y: 0.45 * mass * dt, z: tz * 0.08 * mass * dt },
        true
      );
    }
  }

  /**
   * Samples total transient world-space force field acceleration at an arbitrary 3D point
   * (used by Verlet capes & floating arcane gear to react to nearby explosions & vortices!).
   */
  public sampleForceFieldAt(pos: THREE.Vector3, outAccel: THREE.Vector3): void {
    outAccel.set(0, 0, 0);
    for (const f of this.activeForceFields) {
      const dx = pos.x - f.origin.x;
      const dy = pos.y - f.origin.y;
      const dz = pos.z - f.origin.z;
      const dist = Math.hypot(dx, dy, dz);
      if (dist > f.radius || dist < 0.05) continue;
      const falloff = 1 - dist / f.radius;
      if (f.kind === 'blast') {
        const env = 1 - f.age / Math.max(0.01, f.maxAge);
        const mag = f.strength * falloff * env * 2.1;
        outAccel.x += (dx / dist) * mag;
        outAccel.y += Math.max(f.lift, dy / dist) * mag * 0.65;
        outAccel.z += (dz / dist) * mag;
      } else {
        // Vortex inward suction + swirl
        const horiz = Math.hypot(dx, dz) || 1;
        const rx = -dx / horiz;
        const rz = -dz / horiz;
        const tx = -rz;
        const tz = rx;
        outAccel.x += (rx * f.strength + tx * f.swirl) * falloff * 0.95;
        outAccel.y += f.lift * falloff * 0.45;
        outAccel.z += (rz * f.strength + tz * f.swirl) * falloff * 0.95;
      }
    }
  }

  public createKinematicAgent(
    id: string,
    startPos: THREE.Vector3,
    radius = 0.36,
    totalHeight = 1.84,
    massKg = 80
  ): KinematicAgentBody {
    const halfHeight = Math.max(0.2, (totalHeight - radius * 2) * 0.5);
    const footOffset = halfHeight + radius;

    let body: RAPIER.RigidBody | null = null;
    let collider: RAPIER.Collider | null = null;
    let controller: RAPIER.KinematicCharacterController | null = null;

    if (this.world) {
      const bodyDesc = RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(
        startPos.x,
        startPos.y + footOffset,
        startPos.z
      );
      body = this.world.createRigidBody(bodyDesc);
      const agentGroups = makeCollisionGroups(
        COLLISION_GROUP.AGENT,
        COLLISION_GROUP.WORLD | COLLISION_GROUP.DEBRIS
      );
      const colliderDesc = RAPIER.ColliderDesc.capsule(halfHeight, radius).setCollisionGroups(
        agentGroups
      );
      collider = this.world.createCollider(colliderDesc, body);

      controller = this.world.createCharacterController(0.03);
      controller.setUp({ x: 0, y: 1, z: 0 });
      controller.setMaxSlopeClimbAngle((45 * Math.PI) / 180);
      controller.setMinSlopeSlideAngle((50 * Math.PI) / 180);
      controller.enableAutostep(0.32, 0.24, false);
      controller.enableSnapToGround(0.36);
      controller.setCharacterMass(massKg);
      controller.setApplyImpulsesToDynamicBodies(true);
    }

    const agent: KinematicAgentBody = {
      id,
      body,
      collider,
      controller,
      radius,
      halfHeight,
      footOffset,
      massKg,
      position: startPos.clone(),
      prevPosition: startPos.clone(),
      velocity: new THREE.Vector3(),
      prevVelocity: new THREE.Vector3(),
      acceleration: new THREE.Vector3(),
      grounded: true,
      coyoteTimer: 0.11,
      wasGrounded: true,
      landImpact: 0,
      landingRecoverTimer: 0,
      lastFallSpeed: 0,
    };
    this.agents.set(id, agent);
    return agent;
  }

  public removeAgent(id: string): void {
    const agent = this.agents.get(id);
    if (!agent) return;
    if (this.world && agent.controller && agent.body) {
      this.world.removeCharacterController(agent.controller);
      this.world.removeRigidBody(agent.body);
    }
    this.agents.delete(id);
  }

  public teleportAgent(agent: KinematicAgentBody, pos: THREE.Vector3): void {
    agent.position.copy(pos);
    agent.prevPosition.copy(pos);
    agent.velocity.set(0, 0, 0);
    agent.prevVelocity.set(0, 0, 0);
    agent.acceleration.set(0, 0, 0);
    agent.grounded = true;
    agent.wasGrounded = true;
    agent.landingRecoverTimer = 0;
    if (agent.body) {
      agent.body.setNextKinematicTranslation({
        x: pos.x,
        y: pos.y + agent.footOffset + 0.015,
        z: pos.z,
      });
      agent.body.setTranslation(
        { x: pos.x, y: pos.y + agent.footOffset + 0.015, z: pos.z },
        true
      );
    }
  }

  public snapshotPrevious(): void {
    for (const agent of this.agents.values()) {
      agent.prevPosition.copy(agent.position);
      agent.prevVelocity.copy(agent.velocity);
    }
  }

  /**
   * Steps one kinematic agent cleanly at fixed 60 Hz (dt = 1/60) with:
   * - Grounded inertia, hero mass/traction curves, counter-strafe foot-plant friction
   * - Restricted air-control that preserves horizontal takeoff momentum
   * - Landing compression recovery drag + measured touchdown speed for Foley/camera dip
   * - 110ms coyote time + grounded gravity (-19.5 ascending / -27.5 descending)
   */
  public stepAgent(
    agent: KinematicAgentBody,
    desiredDirX: number,
    desiredDirZ: number,
    maxSpeed: number,
    jumpRequested: boolean,
    jumpSpeed: number,
    dt: number,
    opts?: AgentStepOptions
  ): { jumped: boolean; landed: boolean; landSpeed: number } {
    let jumped = false;
    let landed = false;
    let landSpeed = 0;

    if (agent.landingRecoverTimer > 0) {
      agent.landingRecoverTimer = Math.max(0, agent.landingRecoverTimer - dt);
    }

    const landDragFactor =
      agent.landingRecoverTimer > 0 && !opts?.ignoreLandingDrag
        ? 1 - 0.24 * (agent.landingRecoverTimer / 0.16)
        : 1.0;
    const effectiveMaxSpeed = maxSpeed * landDragFactor;

    const inputMag = Math.hypot(desiredDirX, desiredDirZ);
    const hasInput = inputMag > 0.01;
    const targetVx = desiredDirX * effectiveMaxSpeed;
    const targetVz = desiredDirZ * effectiveMaxSpeed;

    const groundAccel = opts?.groundAccel ?? 30;
    const groundDecel = opts?.groundDecel ?? 34;
    const airAccel = opts?.airAccel ?? 9.5;

    if (agent.grounded) {
      let accelRate = groundDecel;
      if (hasInput) {
        const curSpeed = Math.hypot(agent.velocity.x, agent.velocity.z);
        if (curSpeed > 0.35) {
          const alignment =
            (agent.velocity.x * desiredDirX + agent.velocity.z * desiredDirZ) /
            (curSpeed * inputMag);
          // Crisp foot-plant counter-strafe traction when pivoting against momentum
          accelRate = alignment < -0.25 ? groundDecel * 1.28 : groundAccel;
        } else {
          accelRate = groundAccel;
        }
      }
      const maxDelta = accelRate * dt;
      const dvx = targetVx - agent.velocity.x;
      const dvz = targetVz - agent.velocity.z;
      const dvLen = Math.hypot(dvx, dvz);
      if (dvLen > maxDelta && dvLen > 0.0001) {
        agent.velocity.x += (dvx / dvLen) * maxDelta;
        agent.velocity.z += (dvz / dvLen) * maxDelta;
      } else {
        agent.velocity.x = targetVx;
        agent.velocity.z = targetVz;
      }
    } else {
      // Airborne: preserve horizontal takeoff momentum and apply gentle physical air-steering
      if (hasInput) {
        const prevSpeed = Math.hypot(agent.velocity.x, agent.velocity.z);
        const airMaxSpeed = Math.max(prevSpeed, effectiveMaxSpeed);
        const maxDelta = airAccel * dt;
        const dvx = targetVx - agent.velocity.x;
        const dvz = targetVz - agent.velocity.z;
        const dvLen = Math.hypot(dvx, dvz);
        if (dvLen > 0.0001) {
          const step = Math.min(dvLen, maxDelta);
          agent.velocity.x += (dvx / dvLen) * step;
          agent.velocity.z += (dvz / dvLen) * step;
        }
        const nextSpeed = Math.hypot(agent.velocity.x, agent.velocity.z);
        if (nextSpeed > airMaxSpeed && nextSpeed > 0.001) {
          const clampScale = airMaxSpeed / nextSpeed;
          agent.velocity.x *= clampScale;
          agent.velocity.z *= clampScale;
        }
      } else {
        // Subtle aerodynamic drag only (does not snap velocity to zero mid-air!)
        const airDrag = Math.exp(-0.45 * dt);
        agent.velocity.x *= airDrag;
        agent.velocity.z *= airDrag;
      }
    }

    if (opts?.externalForce) {
      agent.velocity.x += opts.externalForce.x * dt;
      agent.velocity.y += opts.externalForce.y * dt;
      agent.velocity.z += opts.externalForce.z * dt;
    }

    // Coyote time grace window (110ms)
    if (agent.grounded) {
      agent.coyoteTimer = 0.11;
    } else {
      agent.coyoteTimer = Math.max(0, agent.coyoteTimer - dt);
    }

    if (jumpRequested && agent.coyoteTimer > 0) {
      agent.velocity.y = jumpSpeed;
      agent.grounded = false;
      agent.coyoteTimer = 0;
      jumped = true;
    }

    // Realistic grounded gravity: crisp upward arc (-19.5 m/s^2) and weighty descent (-27.5 m/s^2)
    const grav = agent.velocity.y < 0 ? -27.5 : -19.5;
    agent.velocity.y = Math.max(-30, agent.velocity.y + grav * dt);
    const preImpactVy = agent.velocity.y;

    const safeDt = Math.max(dt, 0.001);
    const updateAcceleration = () => {
      const rawAx = THREE.MathUtils.clamp((agent.velocity.x - agent.prevVelocity.x) / safeDt, -55, 55);
      const rawAy = THREE.MathUtils.clamp((agent.velocity.y - agent.prevVelocity.y) / safeDt, -55, 55);
      const rawAz = THREE.MathUtils.clamp((agent.velocity.z - agent.prevVelocity.z) / safeDt, -55, 55);
      const blend = 1 - Math.exp(-16 * safeDt);
      agent.acceleration.x = THREE.MathUtils.lerp(agent.acceleration.x, rawAx, blend);
      agent.acceleration.y = THREE.MathUtils.lerp(agent.acceleration.y, rawAy, blend);
      agent.acceleration.z = THREE.MathUtils.lerp(agent.acceleration.z, rawAz, blend);
    };

    if (agent.controller && agent.collider && agent.body) {
      const desiredMove = {
        x: agent.velocity.x * dt,
        y: agent.velocity.y * dt,
        z: agent.velocity.z * dt,
      };
      // Collide champion controller strictly against WORLD architecture so tiny rubble/ragdolls never snag movement!
      const worldOnlyFilter = makeCollisionGroups(COLLISION_GROUP.AGENT, COLLISION_GROUP.WORLD);
      agent.controller.computeColliderMovement(
        agent.collider,
        desiredMove,
        RAPIER.QueryFilterFlags.EXCLUDE_KINEMATIC,
        worldOnlyFilter
      );
      const corrected = agent.controller.computedMovement();
      const curT = agent.body.translation();
      const nextX = curT.x + corrected.x;
      const nextY = curT.y + corrected.y;
      const nextZ = curT.z + corrected.z;

      agent.body.setNextKinematicTranslation({ x: nextX, y: nextY, z: nextZ });
      agent.body.setTranslation({ x: nextX, y: nextY, z: nextZ }, true);

      // Kill horizontal velocity component blocked by stone walls so inertia doesn't fight geometry
      if (Math.abs(desiredMove.x) > 0.001 && Math.abs(corrected.x) < Math.abs(desiredMove.x) * 0.25) {
        agent.velocity.x *= 0.25;
      }
      if (Math.abs(desiredMove.z) > 0.001 && Math.abs(corrected.z) < Math.abs(desiredMove.z) * 0.25) {
        agent.velocity.z *= 0.25;
      }

      agent.wasGrounded = agent.grounded;
      agent.grounded = agent.controller.computedGrounded() && agent.velocity.y <= 0.1;

      if (agent.grounded) {
        if (!agent.wasGrounded && preImpactVy < -3.4) {
          landSpeed = Math.abs(preImpactVy);
          agent.lastFallSpeed = landSpeed;
          agent.landImpact = Math.min(1, landSpeed / 13.5);
          if (landSpeed > 5.2) {
            agent.landingRecoverTimer = 0.16;
          }
          landed = true;
        }
        agent.velocity.y = Math.max(agent.velocity.y, -0.5);
      }

      agent.landImpact = Math.max(0, agent.landImpact - dt * 4.5);

      const footY = nextY - agent.footOffset;
      if (footY < -4) {
        agent.position.set(0, 0.5, 0);
        this.teleportAgent(agent, agent.position);
      } else {
        agent.position.set(nextX, footY, nextZ);
      }
      updateAcceleration();
      return { jumped, landed, landSpeed };
    }

    // Deterministic 60 Hz Swept AABB + BVH Fallback (when iframe CSP blocks WASM)
    let nx = THREE.MathUtils.clamp(agent.position.x + agent.velocity.x * dt, -26.2, 26.2);
    let nz = THREE.MathUtils.clamp(agent.position.z + agent.velocity.z * dt, -21.2, 21.2);
    let ny = agent.position.y + agent.velocity.y * dt;
    const r = agent.radius;
    const h = agent.footOffset * 2;
    const autoStepMax = 0.34;

    // Resolve horizontal collision against solid boxes taller than autoStepMax
    for (const box of this.boxColliders) {
      const boxTop = box.cy + box.hy;
      const boxBot = box.cy - box.hy;
      if (boxTop <= agent.position.y + autoStepMax || boxBot >= agent.position.y + h) continue;
      const minX = box.cx - box.hx - r;
      const maxX = box.cx + box.hx + r;
      const minZ = box.cz - box.hz - r;
      const maxZ = box.cz + box.hz + r;
      if (nx > minX && nx < maxX && nz > minZ && nz < maxZ) {
        const dxL = nx - minX;
        const dxR = maxX - nx;
        const dzT = nz - minZ;
        const dzB = maxZ - nz;
        const minPen = Math.min(dxL, dxR, dzT, dzB);
        if (minPen === dxL) {
          nx = minX;
          agent.velocity.x = Math.min(0, agent.velocity.x);
        } else if (minPen === dxR) {
          nx = maxX;
          agent.velocity.x = Math.max(0, agent.velocity.x);
        } else if (minPen === dzT) {
          nz = minZ;
          agent.velocity.z = Math.min(0, agent.velocity.z);
        } else {
          nz = maxZ;
          agent.velocity.z = Math.max(0, agent.velocity.z);
        }
      }
    }

    // BVH downward ground probe + stair auto-step & snap-to-ground
    const floorY = this.sampleGroundHeight(nx, nz, agent.position.y + 0.45);
    agent.wasGrounded = agent.grounded;
    if (ny <= floorY + (agent.grounded ? 0.28 : 0.04) && agent.velocity.y <= 0.15) {
      if (!agent.wasGrounded && preImpactVy < -3.4) {
        landSpeed = Math.abs(preImpactVy);
        agent.lastFallSpeed = landSpeed;
        agent.landImpact = Math.min(1, landSpeed / 13.5);
        if (landSpeed > 5.2) {
          agent.landingRecoverTimer = 0.16;
        }
        landed = true;
      }
      ny = floorY;
      agent.velocity.y = 0;
      agent.grounded = true;
    } else {
      agent.grounded = false;
    }

    agent.landImpact = Math.max(0, agent.landImpact - dt * 4.5);
    agent.position.set(nx, ny, nz);
    updateAcceleration();
    return { jumped, landed, landSpeed };
  }

  /**
   * 60 Hz Mass-Weighted Solid Capsule-vs-Capsule & Capsule-vs-Dummy Collision Resolution.
   * Eliminates ghost pass-through so heavy armored Templars physically body-block doorways
   * and exchange realistic momentum on collisions!
   */
  public resolveAgentCollisions(
    livingAgents: { body: KinematicAgentBody; alive: boolean }[],
    staticCylinders: { pos: THREE.Vector3; radius: number; height: number }[]
  ): void {
    const syncBody = (a: KinematicAgentBody): void => {
      a.position.x = THREE.MathUtils.clamp(a.position.x, -26.0, 26.0);
      a.position.z = THREE.MathUtils.clamp(a.position.z, -21.0, 21.0);
      if (a.body) {
        const tx = a.position.x;
        const ty = a.position.y + a.footOffset;
        const tz = a.position.z;
        a.body.setNextKinematicTranslation({ x: tx, y: ty, z: tz });
        a.body.setTranslation({ x: tx, y: ty, z: tz }, true);
      }
    };

    // 1. Living champion vs living champion mass-weighted solid separation
    for (let i = 0; i < livingAgents.length; i++) {
      const entA = livingAgents[i];
      if (!entA.alive) continue;
      const a = entA.body;
      const aHeight = a.footOffset * 2;

      for (let j = i + 1; j < livingAgents.length; j++) {
        const entB = livingAgents[j];
        if (!entB.alive) continue;
        const b = entB.body;
        const bHeight = b.footOffset * 2;

        // Vertical overlap check (allows leaping cleanly over another hero's head!)
        if (a.position.y >= b.position.y + bHeight - 0.12 || b.position.y >= a.position.y + aHeight - 0.12) {
          continue;
        }

        const dx = b.position.x - a.position.x;
        const dz = b.position.z - a.position.z;
        const distSq = dx * dx + dz * dz;
        const minDist = a.radius + b.radius + 0.08;

        if (distSq < minDist * minDist) {
          const dist = Math.sqrt(distSq);
          const nx = dist > 0.0005 ? dx / dist : i % 2 === 0 ? 1 : -1;
          const nz = dist > 0.0005 ? dz / dist : 0;
          const overlap = minDist - dist;

          const invA = 1 / Math.max(25, a.massKg);
          const invB = 1 / Math.max(25, b.massKg);
          const invSum = invA + invB;
          const shareA = invA / invSum;
          const shareB = invB / invSum;

          a.position.x -= nx * overlap * shareA;
          a.position.z -= nz * overlap * shareA;
          b.position.x += nx * overlap * shareB;
          b.position.z += nz * overlap * shareB;

          // Resolve inelastic closing velocity along collision normal (real momentum transfer!)
          const relVn = (b.velocity.x - a.velocity.x) * nx + (b.velocity.z - a.velocity.z) * nz;
          if (relVn < 0) {
            const impulse = -(1.08 * relVn) / invSum;
            a.velocity.x -= nx * impulse * invA;
            a.velocity.z -= nz * impulse * invA;
            b.velocity.x += nx * impulse * invB;
            b.velocity.z += nz * impulse * invB;
          }

          syncBody(a);
          syncBody(b);
        }
      }

      // 2. Living champion vs immovable iron training dummies
      for (const cyl of staticCylinders) {
        if (a.position.y >= cyl.pos.y + cyl.height || cyl.pos.y >= a.position.y + aHeight) {
          continue;
        }
        const dx = a.position.x - cyl.pos.x;
        const dz = a.position.z - cyl.pos.z;
        const distSq = dx * dx + dz * dz;
        const minDist = a.radius + cyl.radius;
        if (distSq < minDist * minDist) {
          const dist = Math.sqrt(distSq);
          const nx = dist > 0.0005 ? dx / dist : 1;
          const nz = dist > 0.0005 ? dz / dist : 0;
          const overlap = minDist - dist;
          a.position.x += nx * overlap;
          a.position.z += nz * overlap;
          const vn = a.velocity.x * nx + a.velocity.z * nz;
          if (vn < 0) {
            a.velocity.x -= nx * vn;
            a.velocity.z -= nz * vn;
          }
          syncBody(a);
        }
      }

      // 3. Running / dashing boots physically kick nearby masonry debris, pottery shards & fallen weapons!
      if (this.world && this.dynamicBodies.size > 0) {
        const horizSpd = Math.hypot(a.velocity.x, a.velocity.z);
        if (horizSpd > 1.2) {
          const kickRange = a.radius + 0.42;
          const kickRangeSq = kickRange * kickRange;
          for (const entry of this.dynamicBodies.values()) {
            if (!entry.body.isValid()) continue;
            const t = entry.body.translation();
            if (t.y < a.position.y - 0.15 || t.y > a.position.y + 1.15) continue;
            const dx = t.x - a.position.x;
            const dz = t.z - a.position.z;
            const dSq = dx * dx + dz * dz;
            if (dSq < kickRangeSq && dSq > 0.0004) {
              const dist = Math.sqrt(dSq);
              const nx = dx / dist;
              const nz = dz / dist;
              const mass = Math.min(entry.body.mass(), 8.0);
              const kickScale = (entry.kind === 'ragdoll' ? 0.18 : 0.65) * Math.min(horizSpd, 14) * mass * 0.06;
              entry.body.wakeUp();
              entry.body.applyImpulse(
                {
                  x: (nx * 0.65 + (a.velocity.x / horizSpd) * 0.55) * kickScale,
                  y: kickScale * 0.35,
                  z: (nz * 0.65 + (a.velocity.z / horizSpd) * 0.55) * kickScale,
                },
                true
              );
            }
          }
        }
      }
    }
  }

  public stepWorld(dt = 1 / 60): void {
    for (let i = this.activeForceFields.length - 1; i >= 0; i--) {
      const f = this.activeForceFields[i];
      f.age += dt;
      if (f.age >= f.maxAge) {
        this.activeForceFields.splice(i, 1);
      }
    }
    this.world?.step();
  }

  /**
   * Continuous Collision Detection (CCD) segment sweep against arena BVH geometry.
   */
  public sweepWorldSegment(
    from: THREE.Vector3,
    to: THREE.Vector3,
    outHitPoint: THREE.Vector3,
    outHitNormal: THREE.Vector3
  ): boolean {
    const dir = to.clone().sub(from);
    const dist = dir.length();
    if (dist < 0.0001) return false;
    dir.divideScalar(dist);

    this.raycaster.set(from, dir);
    this.raycaster.near = 0;
    this.raycaster.far = dist;
    const hits = this.raycaster.intersectObject(this.collisionMesh, false);
    if (hits.length === 0) return false;
    outHitPoint.copy(hits[0].point);
    if (hits[0].face) {
      outHitNormal.copy(hits[0].face.normal);
    } else {
      outHitNormal.set(0, 1, 0);
    }
    return true;
  }

  /**
   * Quick line-of-sight raycast (used for audio wall occlusion, blast cover, melee LOS & AI visibility).
   */
  public hasLineOfSight(from: THREE.Vector3, to: THREE.Vector3): boolean {
    const dir = to.clone().sub(from);
    const dist = dir.length();
    if (dist < 0.05) return true;
    dir.divideScalar(dist);
    this.raycaster.set(from, dir);
    this.raycaster.near = 0.08;
    this.raycaster.far = dist - 0.08;
    const hits = this.raycaster.intersectObject(this.collisionMesh, false);
    return hits.length === 0;
  }

  /**
   * Returns exact surface height beneath (x, z) from high Y downward (for spawning ground sigils/dummies cleanly).
   */
  public sampleGroundHeight(x: number, z: number, startY = 12): number {
    this.raycaster.set(new THREE.Vector3(x, startY, z), new THREE.Vector3(0, -1, 0));
    this.raycaster.near = 0;
    this.raycaster.far = startY + 5;
    const hits = this.raycaster.intersectObject(this.collisionMesh, false);
    return hits.length > 0 ? hits[0].point.y : 0;
  }
}

/**
 * Paladins-Style Over-the-Shoulder (OTS) Camera Rig with Sphere-Swept Collision Arm,
 * Grounded Stride Bob, Spring-Damped Landing Dip, Subtle Strafe Roll Banking,
 * Casting Recoil Kick, FOV Combat Punch, Micro-Screen-Shake & 360-Degree Hero Inspect Mode!
 */
export class OTSCameraRig {
  private currentDist = 3.55;
  private currentFov = 60;
  private shakeIntensity = 0;
  private landDip = 0;
  private landDipVel = 0;
  private recoilPitch = 0;
  private currentRoll = 0;
  private stridePhase = 0;

  private readonly raycaster = new THREE.Raycaster();
  private readonly currentLookAt = new THREE.Vector3();
  private readonly initialized = { done: false };
  private debugOverride: { pos: THREE.Vector3; lookAt: THREE.Vector3 } | null = null;

  constructor() {
    (this.raycaster as THREE.Raycaster & { firstHitOnly?: boolean }).firstHitOnly = true;
  }

  public addShake(amount: number): void {
    this.shakeIntensity = Math.min(0.45, this.shakeIntensity + amount);
  }

  /**
   * Triggers a spring-damped vertical camera dip when landing from a jump or elevated balcony drop.
   */
  public triggerLandingDip(intensity: number): void {
    const clamped = THREE.MathUtils.clamp(intensity, 0.1, 1.0);
    this.landDipVel -= 2.4 * clamped;
  }

  /**
   * Applies a tactile upward pitch recoil impulse on heavy casts (Pyroclasm / Supernova / Cleave).
   */
  public addRecoil(pitchKickRad: number): void {
    this.recoilPitch = Math.min(0.085, this.recoilPitch + pitchKickRad);
  }

  public setDebugOverride(pos: [number, number, number] | null, lookAt?: [number, number, number]): void {
    if (!pos || !lookAt) {
      this.debugOverride = null;
      return;
    }
    this.debugOverride = {
      pos: new THREE.Vector3(pos[0], pos[1], pos[2]),
      lookAt: new THREE.Vector3(lookAt[0], lookAt[1], lookAt[2]),
    };
  }

  public update(
    camera: THREE.PerspectiveCamera,
    heroPos: THREE.Vector3,
    yaw: number,
    pitch: number,
    collisionMesh: THREE.Mesh,
    dt: number,
    opts: {
      inspectMode: boolean;
      inspectYaw: number;
      inspectPitch: number;
      inspectZoom: number;
      isDashing: boolean;
      isShielding: boolean;
      isUltimate: boolean;
      heroHeight: number;
      horizSpeed?: number;
      maxSpeed?: number;
      localStrafeVel?: number;
      grounded?: boolean;
      stridePhase?: number;
    }
  ): void {
    const safeDt = Math.min(dt, 0.05);

    if (this.debugOverride) {
      camera.up.set(0, 1, 0);
      camera.position.copy(this.debugOverride.pos);
      camera.lookAt(this.debugOverride.lookAt);
      camera.fov = 52;
      camera.updateProjectionMatrix();
      return;
    }

    // 360-Degree Close-Up Armor & Spell Showcase Orbit Mode
    if (opts.inspectMode) {
      camera.up.set(0, 1, 0);
      const targetCenter = new THREE.Vector3(heroPos.x, heroPos.y + opts.heroHeight * 0.56, heroPos.z);
      const orbitDist = opts.inspectZoom;
      const cosP = Math.cos(opts.inspectPitch);
      const camX = targetCenter.x + Math.sin(opts.inspectYaw) * cosP * orbitDist;
      const camY = Math.max(heroPos.y + 0.35, targetCenter.y + Math.sin(opts.inspectPitch) * orbitDist);
      const camZ = targetCenter.z + Math.cos(opts.inspectYaw) * cosP * orbitDist;

      camera.position.lerp(new THREE.Vector3(camX, camY, camZ), 1 - Math.exp(-14 * safeDt));
      this.currentLookAt.lerp(targetCenter, 1 - Math.exp(-16 * safeDt));
      camera.lookAt(this.currentLookAt);
      camera.fov = THREE.MathUtils.lerp(camera.fov, 46, 1 - Math.exp(-8 * safeDt));
      camera.updateProjectionMatrix();
      return;
    }

    // Step critically damped landing camera dip spring (omega = 16, zeta = 0.72)
    const dipAcc = -256 * this.landDip - 23.0 * this.landDipVel;
    this.landDipVel += dipAcc * safeDt;
    this.landDip = THREE.MathUtils.clamp(this.landDip + this.landDipVel * safeDt, -0.24, 0.08);

    // Decay casting recoil smoothly
    this.recoilPitch *= Math.exp(-12.5 * safeDt);

    // Subtle 1:1 stride-synced vertical weight bob locked to HeroAnimationEngine.stridePhase!
    const hSpeed = opts.horizSpeed ?? 0;
    const maxSpd = Math.max(1, opts.maxSpeed ?? 7.2);
    const speedNorm = Math.min(1.25, hSpeed / maxSpd);
    if (opts.stridePhase !== undefined) {
      this.stridePhase = opts.stridePhase;
    } else if ((opts.grounded ?? true) && hSpeed > 0.6 && !opts.isDashing) {
      this.stridePhase += safeDt * (6.2 + speedNorm * 3.8);
    }
    const strideBobY =
      (opts.grounded ?? true) && !opts.isDashing && hSpeed > 0.35
        ? -Math.cos(this.stridePhase * 2.0) * 0.022 * Math.min(1, speedNorm)
        : 0;

    // Subtle grounded strafe/charge roll banking (~1.2 degrees max)
    const strafeNorm = THREE.MathUtils.clamp((opts.localStrafeVel ?? 0) / maxSpd, -1, 1);
    const targetRoll = -strafeNorm * 0.021 * (opts.isDashing ? 1.45 : 1.0);
    this.currentRoll = THREE.MathUtils.lerp(this.currentRoll, targetRoll, 1 - Math.exp(-10 * safeDt));

    // Standard Paladins Right-Over-the-Shoulder Camera Framing
    const effectivePitch = THREE.MathUtils.clamp(pitch + this.recoilPitch, -1.05, 0.98);
    const sinY = Math.sin(yaw);
    const cosY = Math.cos(yaw);
    const cosP = Math.cos(effectivePitch);
    const sinP = Math.sin(effectivePitch);

    const lookDir = new THREE.Vector3(sinY * cosP, sinP, cosY * cosP).normalize();
    const rightVec = new THREE.Vector3(-cosY, 0, sinY);

    const shoulderOffset = opts.isShielding ? 0.85 : 0.72;
    const pivotY = heroPos.y + opts.heroHeight * 0.82 + this.landDip + strideBobY;
    const pivot = new THREE.Vector3(heroPos.x, pivotY, heroPos.z).addScaledVector(
      rightVec,
      shoulderOffset
    );

    const targetArmDist = opts.isUltimate ? 4.4 : opts.isDashing ? 4.05 : opts.isShielding ? 3.85 : 3.45;
    const desiredCamPos = pivot.clone().addScaledVector(lookDir, -targetArmDist);
    desiredCamPos.y = Math.max(heroPos.y + 0.35, desiredCamPos.y + 0.16);

    // Sphere-swept multi-probe collision check (0.18m radius) from hero center head to desired camera
    const headOrigin = new THREE.Vector3(heroPos.x, pivotY, heroPos.z);
    const armVec = desiredCamPos.clone().sub(headOrigin);
    const fullDist = armVec.length();
    const armDir = armVec.clone().divideScalar(Math.max(fullDist, 0.001));

    const probeOffsets = [
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, 0.18, 0),
      new THREE.Vector3(0, -0.18, 0),
      rightVec.clone().multiplyScalar(0.18),
      rightVec.clone().multiplyScalar(-0.18),
    ];

    let safeDist = fullDist;
    for (const off of probeOffsets) {
      const origin = headOrigin.clone().add(off);
      this.raycaster.set(origin, armDir);
      this.raycaster.near = 0.05;
      this.raycaster.far = fullDist + 0.15;
      const hits = this.raycaster.intersectObject(collisionMesh, false);
      if (hits.length > 0) {
        safeDist = Math.min(safeDist, Math.max(0.65, hits[0].distance - 0.22));
      }
    }

    // Fast pull-in on occlusion (0.45), smooth ease-out once clear (0.12)
    const pullRate = safeDist < this.currentDist ? 0.45 : 0.12;
    this.currentDist = THREE.MathUtils.lerp(this.currentDist, safeDist, pullRate);

    const finalPos = headOrigin.clone().addScaledVector(armDir, this.currentDist);

    // Combat micro-shake (decays smoothly)
    if (this.shakeIntensity > 0.001) {
      const sx =
        (Math.sin(performance.now() * 0.075) * 0.6 + Math.cos(performance.now() * 0.13) * 0.4) *
        this.shakeIntensity;
      const sy =
        (Math.cos(performance.now() * 0.09) * 0.6 + Math.sin(performance.now() * 0.11) * 0.4) *
        this.shakeIntensity;
      finalPos.addScaledVector(rightVec, sx * 0.35);
      finalPos.y += sy * 0.35;
      this.shakeIntensity = Math.max(0, this.shakeIntensity - safeDt * 1.9);
    }

    // Apply subtle strafe roll by banking camera up-vector around forward axis
    camera.up
      .set(0, 1, 0)
      .addScaledVector(rightVec, Math.sin(this.currentRoll))
      .normalize();

    camera.position.copy(finalPos);
    const aimLookPoint = pivot.clone().addScaledVector(lookDir, 38);
    if (!this.initialized.done) {
      this.currentLookAt.copy(aimLookPoint);
      this.initialized.done = true;
    } else {
      this.currentLookAt.copy(aimLookPoint);
    }
    camera.lookAt(this.currentLookAt);

    // Dynamic combat FOV boost on dashes & ultimates
    const targetFov = opts.isUltimate ? 69 : opts.isDashing ? 67 : opts.isShielding ? 63 : 60;
    this.currentFov = THREE.MathUtils.lerp(this.currentFov, targetFov, 1 - Math.exp(-10 * safeDt));
    if (Math.abs(camera.fov - this.currentFov) > 0.05) {
      camera.fov = this.currentFov;
      camera.updateProjectionMatrix();
    }
  }

  /**
   * Computes the exact 3D world point under the center reticle so projectiles launched
   * from the hero's weapon/hand socket converge accurately onto what the player aims at!
   */
  public computeAimConvergencePoint(
    camera: THREE.PerspectiveCamera,
    collisionMesh: THREE.Mesh,
    maxRange = 75
  ): THREE.Vector3 {
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    this.raycaster.set(camera.position, dir);
    this.raycaster.near = 2.0; // Skip geometry behind the player
    this.raycaster.far = maxRange;
    const hits = this.raycaster.intersectObject(collisionMesh, false);
    if (hits.length > 0) {
      return hits[0].point.clone();
    }
    return camera.position.clone().addScaledVector(dir, maxRange);
  }
}
