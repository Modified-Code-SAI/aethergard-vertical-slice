import RAPIER from '@dimforge/rapier3d-compat';
import * as THREE from 'three';
import { SpatialSoundEngine } from '../audio/soundEngine';
import { PBRMaterialPack } from '../materials/pbrForge';
import { VFXManager } from '../vfx/vfxManager';
import { COLLISION_GROUP, makeCollisionGroups, PhysicsWorld } from './physicsWorld';

interface DebrisChunkSlot {
  id: string;
  active: boolean;
  age: number;
  maxAge: number;
  scale: THREE.Vector3;
  body: RAPIER.RigidBody | null;
  collider: RAPIER.Collider | null;
  // Deterministic fallback state when Rapier WASM is unavailable
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  quat: THREE.Quaternion;
  angVel: THREE.Vector3;
  lastSpeedY: number;
}

export interface DestructibleUrnSlot {
  index: number;
  pos: THREE.Vector3;
  rotY: number;
  scale: number;
  intact: boolean;
  radius: number;
  height: number;
}

const MAX_MASONRY_CHUNKS = 64;
const MAX_URN_SHARDS = 48;

const ZERO_MATRIX = new THREE.Matrix4().makeScale(0, 0, 0);

/**
 * Builds a low-poly faceted sandstone rock prism (~20 tris) for GPU-instanced blast debris.
 */
function buildRockChunkGeometry(): THREE.BufferGeometry {
  const geo = new THREE.DodecahedronGeometry(0.14, 0);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    // Subtle asymmetric chiseling so stone rubble reads like fractured Citadel masonry
    const jitter = 0.82 + 0.34 * Math.abs(Math.sin(x * 19.7 + y * 13.1 + z * 23.3));
    pos.setXYZ(i, x * jitter * 1.15, y * jitter * 0.78, z * jitter * 1.05);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a low-poly sculpted terracotta/sandstone Citadel Relic Amphora (~112 tris).
 */
function buildRelicAmphoraGeometry(): THREE.BufferGeometry {
  const pts: THREE.Vector2[] = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.19, 0.0),
    new THREE.Vector2(0.22, 0.08),
    new THREE.Vector2(0.18, 0.16),
    new THREE.Vector2(0.31, 0.44),
    new THREE.Vector2(0.34, 0.66),
    new THREE.Vector2(0.24, 0.88),
    new THREE.Vector2(0.15, 0.98),
    new THREE.Vector2(0.22, 1.08),
    new THREE.Vector2(0.17, 1.11),
    new THREE.Vector2(0.11, 0.98),
  ];
  const geo = new THREE.LatheGeometry(pts, 10);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a curved low-poly ceramic shard (~12 tris) ejected when a Relic Amphora shatters.
 */
function buildUrnShardGeometry(): THREE.BufferGeometry {
  const geo = new THREE.BoxGeometry(0.20, 0.24, 0.045, 1, 1, 1);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    // Slight vessel curvature and diagonal fracture edge
    const curveZ = z - x * x * 1.8;
    const taperX = y > 0 ? x * 0.72 : x * 1.08;
    pos.setXYZ(i, taperX, y, curveZ);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * GPU-Instanced Rapier3D Dynamic Arena Physics Layer:
 * - 64-chunk pooled tumbling sandstone masonry debris (1 InstancedMesh draw call, ~1,280 tris)
 * - 12 shatterable gilded Citadel Relic Amphorae around courtyard columns & stair landings (1 draw call, ~1,344 tris)
 * - 48-shard pooled fractured pottery chunks (1 InstancedMesh draw call, ~576 tris)
 * Total overhead: only +3 draw calls, ~3,200 tris, 100% Rapier3D dynamic physics + force-field reactive!
 */
export class DynamicPropsSystem {
  public readonly urns: DestructibleUrnSlot[] = [];
  private readonly scene: THREE.Scene;
  private readonly physics: PhysicsWorld;
  private readonly vfx: VFXManager;
  private readonly audio: SpatialSoundEngine;

  private readonly masonryMesh: THREE.InstancedMesh;
  private readonly urnMesh: THREE.InstancedMesh;
  private readonly shardMesh: THREE.InstancedMesh;

  private readonly masonrySlots: DebrisChunkSlot[] = [];
  private readonly shardSlots: DebrisChunkSlot[] = [];
  private nextMasonryCursor = 0;
  private nextShardCursor = 0;
  private lastBounceSfxTime = -10;

  private readonly tmpMat = new THREE.Matrix4();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpField = new THREE.Vector3();

  constructor(
    scene: THREE.Scene,
    physics: PhysicsWorld,
    materials: PBRMaterialPack,
    vfx: VFXManager,
    audio: SpatialSoundEngine
  ) {
    this.scene = scene;
    this.physics = physics;
    this.vfx = vfx;
    this.audio = audio;

    // 1. Pooled Masonry Impact Debris (1 draw call)
    const rockGeo = buildRockChunkGeometry();
    const rockMat = materials.citadelSandstone.clone();
    rockMat.color = new THREE.Color(0xd7c5a6);
    rockMat.roughness = 0.88;
    this.masonryMesh = new THREE.InstancedMesh(rockGeo, rockMat, MAX_MASONRY_CHUNKS);
    this.masonryMesh.name = 'DynamicMasonryDebris';
    this.masonryMesh.castShadow = false;
    this.masonryMesh.receiveShadow = true;
    this.masonryMesh.frustumCulled = false;
    for (let i = 0; i < MAX_MASONRY_CHUNKS; i++) {
      this.masonryMesh.setMatrixAt(i, ZERO_MATRIX);
      this.masonrySlots.push(this.createEmptySlot(`masonry_${i}`));
    }
    this.masonryMesh.instanceMatrix.needsUpdate = true;
    this.scene.add(this.masonryMesh);

    // 2. 12 Shatterable Gilded Citadel Relic Amphorae (1 draw call)
    const urnGeo = buildRelicAmphoraGeometry();
    const urnMat = materials.citadelSandstone.clone();
    urnMat.color = new THREE.Color(0xc98a5b);
    urnMat.roughness = 0.62;
    urnMat.metalness = 0.22;

    const urnCoords: [number, number, number][] = [
      // Flanking the 4 central courtyard fluted pillars (cleanly tucked at tactical bases)
      [-8.75, -8.55, 1.0],
      [8.75, -8.55, 1.0],
      [-8.75, 8.55, 1.0],
      [8.75, 8.55, 1.0],
      // Framing courtyard cover balustrades
      [-10.2, -3.25, 0.94],
      [10.2, -3.25, 0.94],
      [-10.2, 3.25, 0.94],
      [10.2, 3.25, 0.94],
      // Framing East & West grand stone staircase approaches on flat courtyard flagstones
      [-13.4, 6.6, 1.04],
      [13.4, 6.6, 1.04],
      [-13.4, -6.6, 1.04],
      [13.4, -6.6, 1.04],
    ];

    this.urnMesh = new THREE.InstancedMesh(urnGeo, urnMat, urnCoords.length);
    this.urnMesh.name = 'DestructibleRelicAmphorae';
    this.urnMesh.castShadow = false;
    this.urnMesh.receiveShadow = true;
    this.urnMesh.frustumCulled = false;

    for (let i = 0; i < urnCoords.length; i++) {
      const [ux, uz, sc] = urnCoords[i];
      const uy = physics.sampleGroundHeight(ux, uz, 6.0);
      this.urns.push({
        index: i,
        pos: new THREE.Vector3(ux, uy, uz),
        rotY: i * 1.17,
        scale: sc,
        intact: true,
        radius: 0.38 * sc,
        height: 1.12 * sc,
      });
    }
    this.syncUrnInstances();
    this.scene.add(this.urnMesh);

    // 3. Pooled Fractured Ceramic Urn Shards (1 draw call)
    const shardGeo = buildUrnShardGeometry();
    const shardMat = urnMat.clone();
    shardMat.color = new THREE.Color(0xb8764a);
    this.shardMesh = new THREE.InstancedMesh(shardGeo, shardMat, MAX_URN_SHARDS);
    this.shardMesh.name = 'DynamicUrnShards';
    this.shardMesh.castShadow = false;
    this.shardMesh.receiveShadow = true;
    this.shardMesh.frustumCulled = false;
    for (let i = 0; i < MAX_URN_SHARDS; i++) {
      this.shardMesh.setMatrixAt(i, ZERO_MATRIX);
      this.shardSlots.push(this.createEmptySlot(`urn_shard_${i}`));
    }
    this.shardMesh.instanceMatrix.needsUpdate = true;
    this.scene.add(this.shardMesh);
  }

  private createEmptySlot(id: string): DebrisChunkSlot {
    return {
      id,
      active: false,
      age: 0,
      maxAge: 8,
      scale: new THREE.Vector3(1, 1, 1),
      body: null,
      collider: null,
      pos: new THREE.Vector3(),
      vel: new THREE.Vector3(),
      quat: new THREE.Quaternion(),
      angVel: new THREE.Vector3(),
      lastSpeedY: 0,
    };
  }

  private releaseSlotBody(slot: DebrisChunkSlot): void {
    if (slot.body) {
      this.physics.unregisterDynamicBody(slot.id);
      if (this.physics.world && slot.body.isValid()) {
        this.physics.world.removeRigidBody(slot.body);
      }
      slot.body = null;
      slot.collider = null;
    }
    slot.active = false;
  }

  private syncUrnInstances(): void {
    for (const u of this.urns) {
      if (!u.intact) {
        this.urnMesh.setMatrixAt(u.index, ZERO_MATRIX);
      } else {
        this.tmpQuat.setFromAxisAngle(new THREE.Vector3(0, 1, 0), u.rotY);
        this.tmpScale.setScalar(u.scale);
        this.tmpMat.compose(u.pos, this.tmpQuat, this.tmpScale);
        this.urnMesh.setMatrixAt(u.index, this.tmpMat);
      }
    }
    this.urnMesh.instanceMatrix.needsUpdate = true;
  }

  /**
   * Restores all 12 courtyard Relic Amphorae intact and clears leftover dynamic shards
   * (called on Rematch or pressing `T` in Sandbox!).
   */
  public resetProps(): void {
    for (const u of this.urns) {
      u.intact = true;
    }
    this.syncUrnInstances();
    for (let i = 0; i < this.masonrySlots.length; i++) {
      this.releaseSlotBody(this.masonrySlots[i]);
      this.masonryMesh.setMatrixAt(i, ZERO_MATRIX);
    }
    this.masonryMesh.instanceMatrix.needsUpdate = true;
    for (let i = 0; i < this.shardSlots.length; i++) {
      this.releaseSlotBody(this.shardSlots[i]);
      this.shardMesh.setMatrixAt(i, ZERO_MATRIX);
    }
    this.shardMesh.instanceMatrix.needsUpdate = true;
  }

  /**
   * Erupts physically simulated Rapier3D masonry rubble chunks from spell impacts & slams!
   */
  public spawnImpactDebris(
    origin: THREE.Vector3,
    normal: THREE.Vector3,
    count: number,
    speedMin = 3.2,
    speedMax = 9.2
  ): void {
    const n = normal.lengthSq() > 0.01 ? normal.clone().normalize() : new THREE.Vector3(0, 1, 0);
    const debrisGroups = makeCollisionGroups(
      COLLISION_GROUP.DEBRIS,
      COLLISION_GROUP.WORLD | COLLISION_GROUP.RAGDOLL | COLLISION_GROUP.DEBRIS
    );

    for (let k = 0; k < count; k++) {
      const idx = this.nextMasonryCursor;
      this.nextMasonryCursor = (this.nextMasonryCursor + 1) % MAX_MASONRY_CHUNKS;
      const slot = this.masonrySlots[idx];
      this.releaseSlotBody(slot);

      const angle = (k / Math.max(1, count)) * Math.PI * 2 + Math.random() * 0.9;
      const radialSpread = 0.25 + Math.random() * 0.55;
      const sx = 0.72 + Math.random() * 0.88;
      const sy = 0.58 + Math.random() * 0.72;
      const sz = 0.72 + Math.random() * 0.88;
      slot.scale.set(sx, sy, sz);

      const spawnX = origin.x + Math.cos(angle) * radialSpread;
      const spawnY = origin.y + 0.18 + Math.random() * 0.35;
      const spawnZ = origin.z + Math.sin(angle) * radialSpread;

      const spd = speedMin + Math.random() * (speedMax - speedMin);
      const vx = (Math.cos(angle) * 0.65 + n.x * 0.45 + (Math.random() - 0.5) * 0.4) * spd;
      const vy = (Math.max(0.55, n.y) * 0.75 + 0.35 + Math.random() * 0.45) * spd;
      const vz = (Math.sin(angle) * 0.65 + n.z * 0.45 + (Math.random() - 0.5) * 0.4) * spd;

      const ax = (Math.random() - 0.5) * 14;
      const ay = (Math.random() - 0.5) * 14;
      const az = (Math.random() - 0.5) * 14;

      slot.active = true;
      slot.age = 0;
      slot.maxAge = 7.5 + Math.random() * 3.5;
      slot.pos.set(spawnX, spawnY, spawnZ);
      slot.vel.set(vx, vy, vz);
      slot.quat.setFromEuler(
        new THREE.Euler(Math.random() * Math.PI, Math.random() * Math.PI, Math.random() * Math.PI)
      );
      slot.angVel.set(ax, ay, az);
      slot.lastSpeedY = vy;

      if (this.physics.world) {
        const bodyDesc = RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(spawnX, spawnY, spawnZ)
          .setRotation({ x: slot.quat.x, y: slot.quat.y, z: slot.quat.z, w: slot.quat.w })
          .setLinvel(vx, vy, vz)
          .setAngvel({ x: ax, y: ay, z: az })
          .setLinearDamping(0.25)
          .setAngularDamping(0.35)
          .setCcdEnabled(true);
        const body = this.physics.world.createRigidBody(bodyDesc);
        const colDesc = RAPIER.ColliderDesc.cuboid(0.11 * sx, 0.08 * sy, 0.10 * sz)
          .setDensity(2.4)
          .setFriction(0.72)
          .setRestitution(0.28)
          .setCollisionGroups(debrisGroups);
        const collider = this.physics.world.createCollider(colDesc, body);
        slot.body = body;
        slot.collider = collider;
        this.physics.registerDynamicBody(slot.id, body, 'debris', 0.14);
      }
    }
  }

  /**
   * Checks whether a 3D hit point or blast radius intersects any intact courtyard Relic Amphorae
   * and shatters them into physically tumbling ceramic shards!
   */
  public checkAndShatterUrnsInRadius(
    impactPos: THREE.Vector3,
    radius: number,
    impulseDir: THREE.Vector3,
    strength = 7.5,
    timeSec = 0
  ): number {
    let shatteredCount = 0;
    for (const u of this.urns) {
      if (!u.intact) continue;
      const urnCenterY = u.pos.y + u.height * 0.5;
      const dx = u.pos.x - impactPos.x;
      const dy = urnCenterY - impactPos.y;
      const dz = u.pos.z - impactPos.z;
      const dist = Math.hypot(dx, dy, dz);
      if (dist <= radius + u.radius) {
        this.shatterUrn(u, impactPos, impulseDir, strength, timeSec);
        shatteredCount++;
      }
    }
    return shatteredCount;
  }

  private shatterUrn(
    urn: DestructibleUrnSlot,
    impactPos: THREE.Vector3,
    impulseDir: THREE.Vector3,
    strength: number,
    timeSec: number
  ): void {
    urn.intact = false;
    this.syncUrnInstances();

    const center = urn.pos.clone().add(new THREE.Vector3(0, urn.height * 0.5, 0));
    const pushDir = center.clone().sub(impactPos);
    pushDir.y = 0.25;
    if (pushDir.lengthSq() < 0.01) pushDir.copy(impulseDir);
    pushDir.normalize();

    const shardGroups = makeCollisionGroups(
      COLLISION_GROUP.DEBRIS,
      COLLISION_GROUP.WORLD | COLLISION_GROUP.RAGDOLL | COLLISION_GROUP.DEBRIS
    );

    // Eject 5 physical tumbling ceramic shards per shattered Relic Amphora!
    const shardCount = 5;
    for (let s = 0; s < shardCount; s++) {
      const idx = this.nextShardCursor;
      this.nextShardCursor = (this.nextShardCursor + 1) % MAX_URN_SHARDS;
      const slot = this.shardSlots[idx];
      this.releaseSlotBody(slot);

      const ang = (s / shardCount) * Math.PI * 2 + Math.random() * 0.6;
      const sy = 0.22 + (s / shardCount) * 0.72;
      const sx = urn.pos.x + Math.cos(ang) * 0.22;
      const sz = urn.pos.z + Math.sin(ang) * 0.22;
      const spY = urn.pos.y + sy * urn.scale;

      const scaleMag = (0.85 + Math.random() * 0.45) * urn.scale;
      slot.scale.set(scaleMag, scaleMag, scaleMag);

      const spd = strength * (0.55 + Math.random() * 0.65);
      const vx = (Math.cos(ang) * 0.55 + pushDir.x * 0.7) * spd;
      const vy = (0.5 + Math.random() * 0.65) * Math.max(4.5, spd * 0.68);
      const vz = (Math.sin(ang) * 0.55 + pushDir.z * 0.7) * spd;

      const ax = (Math.random() - 0.5) * 16;
      const ay = (Math.random() - 0.5) * 16;
      const az = (Math.random() - 0.5) * 16;

      slot.active = true;
      slot.age = 0;
      slot.maxAge = 11.0 + Math.random() * 3.0;
      slot.pos.set(sx, spY, sz);
      slot.vel.set(vx, vy, vz);
      slot.quat.setFromEuler(new THREE.Euler(Math.random() * 3, ang, Math.random() * 3));
      slot.angVel.set(ax, ay, az);
      slot.lastSpeedY = vy;

      if (this.physics.world) {
        const bodyDesc = RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(sx, spY, sz)
          .setRotation({ x: slot.quat.x, y: slot.quat.y, z: slot.quat.z, w: slot.quat.w })
          .setLinvel(vx, vy, vz)
          .setAngvel({ x: ax, y: ay, z: az })
          .setLinearDamping(0.22)
          .setAngularDamping(0.32)
          .setCcdEnabled(true);
        const body = this.physics.world.createRigidBody(bodyDesc);
        const colDesc = RAPIER.ColliderDesc.cuboid(0.09 * scaleMag, 0.11 * scaleMag, 0.03 * scaleMag)
          .setDensity(1.9)
          .setFriction(0.65)
          .setRestitution(0.32)
          .setCollisionGroups(shardGroups);
        const collider = this.physics.world.createCollider(colDesc, body);
        slot.body = body;
        slot.collider = collider;
        this.physics.registerDynamicBody(slot.id, body, 'urnShard', 0.12);
      }
    }

    // Terracotta dust + golden relic spark burst + crisp ceramic shatter sound!
    this.vfx.particles.spawnBurst(center, 18, {
      speedMin: 1.4,
      speedMax: 5.2,
      sizeMin: 0.12,
      sizeMax: 0.28,
      lifeMin: 0.28,
      lifeMax: 0.62,
      spreadRadius: 0.28,
      upBias: 0.45,
      gravity: -3.2,
      colorStart: [1.15, 0.88, 0.62],
      colorEnd: [0.55, 0.44, 0.34],
    });
    if (timeSec - this.lastBounceSfxTime > 0.06) {
      this.lastBounceSfxTime = timeSec;
      this.audio.play3D('land_plate', center, { gain: 0.52, pitchBias: 1.48 });
    }
  }

  public stepAndSync(dt: number, timeSec: number): void {
    this.syncPool(this.masonrySlots, this.masonryMesh, dt, timeSec, 0.08);
    this.syncPool(this.shardSlots, this.shardMesh, dt, timeSec, 0.05);
  }

  private syncPool(
    slots: DebrisChunkSlot[],
    mesh: THREE.InstancedMesh,
    dt: number,
    timeSec: number,
    groundHalfH: number
  ): void {
    let dirty = false;

    for (let i = 0; i < slots.length; i++) {
      const s = slots[i];
      if (!s.active) continue;
      dirty = true;
      s.age += dt;
      if (s.age >= s.maxAge) {
        this.releaseSlotBody(s);
        mesh.setMatrixAt(i, ZERO_MATRIX);
        continue;
      }

      // Smooth fade-out sink scale during final 0.85s
      const fadeStart = s.maxAge - 0.85;
      const lifeScale = s.age > fadeStart ? Math.max(0.001, 1 - (s.age - fadeStart) / 0.85) : 1.0;

      if (s.body && s.body.isValid()) {
        const t = s.body.translation();
        const r = s.body.rotation();
        const lv = s.body.linvel();
        // Detect hard stone bounce for subtle spatial Foley
        if (s.lastSpeedY < -3.8 && lv.y > -0.6 && timeSec - this.lastBounceSfxTime > 0.14) {
          this.lastBounceSfxTime = timeSec;
          this.tmpPos.set(t.x, t.y, t.z);
          this.audio.play3D('step_boot', this.tmpPos, {
            gain: THREE.MathUtils.clamp(Math.abs(s.lastSpeedY) * 0.032, 0.12, 0.32),
            pitchBias: 1.35 + Math.random() * 0.3,
          });
        }
        s.lastSpeedY = lv.y;
        s.pos.set(t.x, t.y, t.z);
        s.quat.set(r.x, r.y, r.z, r.w);
      } else {
        // Fallback deterministic gravity + force-field + BVH floor bounce when WASM disabled
        this.physics.sampleForceFieldAt(s.pos, this.tmpField);
        s.vel.x += this.tmpField.x * dt;
        s.vel.y += (-9.81 + this.tmpField.y) * dt;
        s.vel.z += this.tmpField.z * dt;
        s.pos.addScaledVector(s.vel, dt);
        const floorY = this.physics.sampleGroundHeight(s.pos.x, s.pos.z, s.pos.y + 0.6) + groundHalfH;
        if (s.pos.y < floorY) {
          s.pos.y = floorY;
          if (s.vel.y < -1.2) {
            s.vel.y = -s.vel.y * 0.28;
            s.vel.x *= 0.68;
            s.vel.z *= 0.68;
            s.angVel.multiplyScalar(0.65);
          } else {
            s.vel.set(s.vel.x * 0.85, 0, s.vel.z * 0.85);
            s.angVel.multiplyScalar(0.75);
          }
        }
        const angMag = s.angVel.length();
        if (angMag > 0.01) {
          const dq = new THREE.Quaternion().setFromAxisAngle(
            s.angVel.clone().divideScalar(angMag),
            angMag * dt
          );
          s.quat.premultiply(dq).normalize();
        }
      }

      this.tmpScale.copy(s.scale).multiplyScalar(lifeScale);
      this.tmpMat.compose(s.pos, s.quat, this.tmpScale);
      mesh.setMatrixAt(i, this.tmpMat);
    }

    if (dirty) {
      mesh.instanceMatrix.needsUpdate = true;
    }
  }

  public getStats(): {
    activeMasonry: number;
    activeUrnShards: number;
    intactUrns: number;
    shatteredUrns: number;
    maxDebrisSpeed: number;
    maxDebrisHeight: number;
  } {
    let activeMasonry = 0;
    let activeUrnShards = 0;
    let maxDebrisSpeed = 0;
    let maxDebrisHeight = 0;

    for (const s of this.masonrySlots) {
      if (!s.active) continue;
      activeMasonry++;
      const spd =
        s.body && s.body.isValid()
          ? Math.hypot(s.body.linvel().x, s.body.linvel().y, s.body.linvel().z)
          : s.vel.length();
      maxDebrisSpeed = Math.max(maxDebrisSpeed, spd);
      maxDebrisHeight = Math.max(maxDebrisHeight, s.pos.y);
    }
    for (const s of this.shardSlots) {
      if (!s.active) continue;
      activeUrnShards++;
      const spd =
        s.body && s.body.isValid()
          ? Math.hypot(s.body.linvel().x, s.body.linvel().y, s.body.linvel().z)
          : s.vel.length();
      maxDebrisSpeed = Math.max(maxDebrisSpeed, spd);
      maxDebrisHeight = Math.max(maxDebrisHeight, s.pos.y);
    }
    const intactUrns = this.urns.filter((u) => u.intact).length;
    return {
      activeMasonry,
      activeUrnShards,
      intactUrns,
      shatteredUrns: this.urns.length - intactUrns,
      maxDebrisSpeed,
      maxDebrisHeight,
    };
  }
}
