import RAPIER from '@dimforge/rapier3d-compat';
import * as THREE from 'three';
import { SpatialSoundEngine } from '../audio/soundEngine';
import { BONE, HeroVisualRig } from '../characters/heroRig';
import { clampAnatomicalEuler, measureHingeFlexionX, updateAnatomicalTwistBones } from '../characters/jointConstraints';
import { HeroId } from '../types/game';
import { COLLISION_GROUP, makeCollisionGroups, PhysicsWorld } from './physicsWorld';

interface RagdollSegment {
  name: string;
  boneIdx: number;
  body: RAPIER.RigidBody | null;
  collider: RAPIER.Collider | null;
  regId: string;
  halfHeight: number;
  radius: number;
  /** Offset from bone origin to rigid-body center in bone-local space */
  localCenterOffset: THREE.Vector3;
  // Deterministic Verlet fallback pose when Rapier WASM is unavailable
  fallbackPos: THREE.Vector3;
  fallbackVel: THREE.Vector3;
  fallbackQuat: THREE.Quaternion;
  fallbackAngVel: THREE.Vector3;
  lastVelY: number;
}

interface DroppedWeaponBody {
  id: string;
  mesh: THREE.Group;
  sourceGroup: THREE.Group;
  body: RAPIER.RigidBody | null;
  collider: RAPIER.Collider | null;
  halfExtents: THREE.Vector3;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  quat: THREE.Quaternion;
  angVel: THREE.Vector3;
  lastVelY: number;
  isMetal: boolean;
}

export interface ActiveRagdoll {
  champId: string;
  heroId: HeroId;
  rig: HeroVisualRig;
  segments: Map<string, RagdollSegment>;
  joints: RAPIER.ImpulseJoint[];
  droppedWeapons: DroppedWeaponBody[];
  age: number;
  lastThudTime: number;
  isWasmRapier: boolean;
}

const UP_Y = new THREE.Vector3(0, 1, 0);
const IDENTITY_QUAT = new THREE.Quaternion();

/**
 * True 11-Body Articulated Rapier3D Ragdoll & Physical Dropped Weapon System.
 *
 * On champion elimination:
 * 1. Reads exact live world-space transforms of every bone in the 27-bone HeroVisualRig (zero pop!).
 * 2. Spawns 11 mass-calibrated Rapier3D dynamic bodies (pelvis, chest, head, 4 arm & 4 leg limbs)
 *    connected by 10 anatomical spherical + revolute joints with strict physiological knee/elbow limits.
 * 3. Transfers the hero's live linear velocity + directional lethal impulse (chest/head impact point).
 * 4. Detaches visual weapons (Dawnbreaker, Aegis Shield, Astral Staff) into dynamic Rapier3D bodies
 *    that spin, bounce, and clatter across stone flagstones and staircases.
 * 5. Registers all bodies with PhysicsWorld so explosions & Aether Singularity vortices launch/swirl them!
 * 6. Syncs all 11 dynamic transforms cleanly back into the existing 27-bone SkinnedMesh (0 extra tris!).
 */
export class RagdollSystem {
  private readonly scene: THREE.Scene;
  private readonly physics: PhysicsWorld;
  private readonly audio: SpatialSoundEngine;
  private readonly activeRagdolls = new Map<string, ActiveRagdoll>();

  private readonly tmpPosA = new THREE.Vector3();
  private readonly tmpPosB = new THREE.Vector3();
  private readonly tmpMid = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpQuatA = new THREE.Quaternion();
  private readonly tmpQuatParent = new THREE.Quaternion();
  private readonly tmpQuatLocal = new THREE.Quaternion();
  private readonly tmpQuatChestRel = new THREE.Quaternion();
  private readonly tmpQuatStep = new THREE.Quaternion();
  private readonly tmpInvRoot = new THREE.Matrix4();
  private readonly tmpLocalPelvis = new THREE.Vector3();
  private readonly tmpWorldOff = new THREE.Vector3();
  private readonly tmpField = new THREE.Vector3();

  constructor(scene: THREE.Scene, physics: PhysicsWorld, audio: SpatialSoundEngine) {
    this.scene = scene;
    this.physics = physics;
    this.audio = audio;
  }

  public isActive(champId: string): boolean {
    return this.activeRagdolls.has(champId);
  }

  public getActiveRagdolls(): IterableIterator<ActiveRagdoll> {
    return this.activeRagdolls.values();
  }

  public activateRagdoll(opts: {
    champId: string;
    heroId: HeroId;
    rig: HeroVisualRig;
    massKg: number;
    linearVelWorld: THREE.Vector3;
    lethalImpulseWorld: THREE.Vector3;
    isHeadshot: boolean;
  }): void {
    this.disposeRagdoll(opts.champId);

    const { champId, heroId, rig, massKg, linearVelWorld, lethalImpulseWorld, isHeadshot } = opts;
    const bones = rig.bones;
    rig.rootGroup.updateMatrixWorld(true);

    const ragdollGroups = makeCollisionGroups(
      COLLISION_GROUP.RAGDOLL,
      COLLISION_GROUP.WORLD | COLLISION_GROUP.DEBRIS
    );
    const segments = new Map<string, RagdollSegment>();
    const joints: RAPIER.ImpulseJoint[] = [];

    const spawnSegment = (
      name: string,
      boneIdx: number,
      endBoneIdx: number | null,
      fallbackLocalEnd: THREE.Vector3,
      radius: number,
      massFrac: number,
      useSphere = false
    ): RagdollSegment => {
      bones[boneIdx].getWorldPosition(this.tmpPosA);
      bones[boneIdx].getWorldQuaternion(this.tmpQuatA);

      if (endBoneIdx !== null) {
        bones[endBoneIdx].getWorldPosition(this.tmpPosB);
      } else {
        this.tmpPosB.copy(fallbackLocalEnd).applyQuaternion(this.tmpQuatA).add(this.tmpPosA);
      }

      // Compute exact bone-local vector from start joint to end joint
      const localEnd = this.tmpPosB
        .clone()
        .sub(this.tmpPosA)
        .applyQuaternion(this.tmpQuatA.clone().invert());
      const segLen = Math.max(0.14, localEnd.length());
      const localCenterOffset = localEnd.clone().multiplyScalar(0.5);
      const midWorld = this.tmpMid
        .copy(localCenterOffset)
        .applyQuaternion(this.tmpQuatA)
        .add(this.tmpPosA)
        .clone();

      // Keep spawn cleanly above flagstones so colliders don't start embedded in stone
      const minY = this.physics.sampleGroundHeight(midWorld.x, midWorld.z, midWorld.y + 0.8) + radius + 0.02;
      if (midWorld.y < minY) midWorld.y = minY;

      const halfHeight = Math.max(0.03, segLen * 0.5 - radius * 0.65);
      const segMass = Math.max(1.8, massKg * massFrac);
      const regId = `rag_${champId}_${name}`;

      let body: RAPIER.RigidBody | null = null;
      let collider: RAPIER.Collider | null = null;

      if (this.physics.world) {
        const bodyDesc = RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(midWorld.x, midWorld.y, midWorld.z)
          .setRotation({ x: this.tmpQuatA.x, y: this.tmpQuatA.y, z: this.tmpQuatA.z, w: this.tmpQuatA.w })
          .setLinvel(
            THREE.MathUtils.clamp(linearVelWorld.x, -16, 16),
            THREE.MathUtils.clamp(linearVelWorld.y + 0.6, -12, 12),
            THREE.MathUtils.clamp(linearVelWorld.z, -16, 16)
          )
          .setLinearDamping(0.32)
          .setAngularDamping(2.6)
          .setCcdEnabled(true);
        body = this.physics.world.createRigidBody(bodyDesc);

        let colDesc: RAPIER.ColliderDesc;
        if (useSphere) {
          colDesc = RAPIER.ColliderDesc.ball(radius);
        } else {
          const axisLocal = localEnd.clone().normalize();
          const qAlign = new THREE.Quaternion().setFromUnitVectors(UP_Y, axisLocal);
          colDesc = RAPIER.ColliderDesc.capsule(halfHeight, radius).setRotation({
            x: qAlign.x,
            y: qAlign.y,
            z: qAlign.z,
            w: qAlign.w,
          });
        }
        colDesc
          .setMass(segMass)
          .setFriction(0.68)
          .setRestitution(0.14)
          .setCollisionGroups(ragdollGroups);
        collider = this.physics.world.createCollider(colDesc, body);
        this.physics.registerDynamicBody(regId, body, 'ragdoll', radius);
      }

      const seg: RagdollSegment = {
        name,
        boneIdx,
        body,
        collider,
        regId,
        halfHeight,
        radius,
        localCenterOffset,
        fallbackPos: midWorld.clone(),
        fallbackVel: linearVelWorld.clone().add(new THREE.Vector3(0, 0.7, 0)),
        fallbackQuat: this.tmpQuatA.clone(),
        fallbackAngVel: new THREE.Vector3((Math.random() - 0.5) * 3, (Math.random() - 0.5) * 3, (Math.random() - 0.5) * 3),
        lastVelY: linearVelWorld.y,
      };
      segments.set(name, seg);
      return seg;
    };

    const s = heroId === 'templar' ? 1.06 : 0.96;

    // 1. Spawn all 11 anatomical segments aligned 1:1 with live SkinnedMesh bones!
    const pelvis = spawnSegment('pelvis', BONE.PELVIS, BONE.SPINE_1, new THREE.Vector3(0, 0.16, 0), 0.13 * s, 0.22);
    const chest = spawnSegment('chest', BONE.SPINE_2, BONE.NECK, new THREE.Vector3(0, 0.34, 0), 0.15 * s, 0.26);
    const head = spawnSegment('head', BONE.HEAD, null, new THREE.Vector3(0, 0.22 * s, 0), 0.125 * s, 0.08, true);

    const upperArmL = spawnSegment('upperArmL', BONE.UPPERARM_L, BONE.LOWERARM_L, new THREE.Vector3(0.08, -0.26, 0), 0.068 * s, 0.045);
    const lowerArmL = spawnSegment('lowerArmL', BONE.LOWERARM_L, BONE.HAND_L, new THREE.Vector3(0.06, -0.24, 0), 0.056 * s, 0.035);
    const upperArmR = spawnSegment('upperArmR', BONE.UPPERARM_R, BONE.LOWERARM_R, new THREE.Vector3(-0.08, -0.26, 0), 0.068 * s, 0.045);
    const lowerArmR = spawnSegment('lowerArmR', BONE.LOWERARM_R, BONE.HAND_R, new THREE.Vector3(-0.06, -0.24, 0), 0.056 * s, 0.035);

    const thighL = spawnSegment('thighL', BONE.THIGH_L, BONE.CALF_L, new THREE.Vector3(0, -0.42, 0), 0.086 * s, 0.09);
    const calfL = spawnSegment('calfL', BONE.CALF_L, BONE.FOOT_L, new THREE.Vector3(0, -0.40, 0), 0.070 * s, 0.05);
    const thighR = spawnSegment('thighR', BONE.THIGH_R, BONE.CALF_R, new THREE.Vector3(0, -0.42, 0), 0.086 * s, 0.09);
    const calfR = spawnSegment('calfR', BONE.CALF_R, BONE.FOOT_R, new THREE.Vector3(0, -0.40, 0), 0.070 * s, 0.05);

    // 2. Connect all 10 anatomical Rapier3D joints using exact world anchor projection!
    const connectJoint = (
      parentSeg: RagdollSegment,
      childSeg: RagdollSegment,
      jointBoneIdx: number,
      kind: 'spherical' | 'revolute',
      limits?: [number, number]
    ) => {
      if (!this.physics.world || !parentSeg.body || !childSeg.body) return;
      bones[jointBoneIdx].getWorldPosition(this.tmpPosA);

      const pT = parentSeg.body.translation();
      const pR = parentSeg.body.rotation();
      const qPInv = new THREE.Quaternion(pR.x, pR.y, pR.z, pR.w).invert();
      const anchor1 = this.tmpPosA
        .clone()
        .sub(new THREE.Vector3(pT.x, pT.y, pT.z))
        .applyQuaternion(qPInv);

      const cT = childSeg.body.translation();
      const cR = childSeg.body.rotation();
      const qCInv = new THREE.Quaternion(cR.x, cR.y, cR.z, cR.w).invert();
      const anchor2 = this.tmpPosA
        .clone()
        .sub(new THREE.Vector3(cT.x, cT.y, cT.z))
        .applyQuaternion(qCInv);

      let jData: RAPIER.JointData;
      let shiftedLimits: [number, number] | undefined = limits;
      if (kind === 'revolute') {
        if (limits) {
          // Rapier revolute limits are relative to initial spawn relative angle (0 = pose at death)!
          // Offset physiological limits [minPhys, maxPhys] by current flexion angle theta0 so knees/elbows
          // can NEVER hyperextend past 0 deg or fold 180 deg through the parent limb!
          const rawTheta0 = measureHingeFlexionX(bones[jointBoneIdx].quaternion);
          const theta0 = THREE.MathUtils.clamp(rawTheta0, limits[0] + 0.01, limits[1] - 0.01);
          shiftedLimits = [limits[0] - theta0, limits[1] - theta0];
        }
        // Local +X axis is exact anatomical knee/elbow hinge axis across our 33-bone rig!
        jData = RAPIER.JointData.revolute(
          { x: anchor1.x, y: anchor1.y, z: anchor1.z },
          { x: anchor2.x, y: anchor2.y, z: anchor2.z },
          { x: 1, y: 0, z: 0 }
        );
        if (shiftedLimits) {
          jData.limitsEnabled = true;
          jData.limits = [shiftedLimits[0], shiftedLimits[1]];
        }
      } else {
        jData = RAPIER.JointData.spherical(
          { x: anchor1.x, y: anchor1.y, z: anchor1.z },
          { x: anchor2.x, y: anchor2.y, z: anchor2.z }
        );
      }

      const j = this.physics.world.createImpulseJoint(jData, parentSeg.body, childSeg.body, true);
      j.setContactsEnabled(false);
      if (kind === 'revolute' && shiftedLimits) {
        const rev = j as RAPIER.RevoluteImpulseJoint;
        rev.setLimits(shiftedLimits[0], shiftedLimits[1]);
        rev.configureMotorVelocity(0, 0.55); // Realistic anatomical joint resistance
      }
      joints.push(j);
    };

    connectJoint(pelvis, chest, BONE.SPINE_1, 'spherical');
    connectJoint(chest, head, BONE.NECK, 'spherical');
    connectJoint(chest, upperArmL, BONE.UPPERARM_L, 'spherical');
    connectJoint(upperArmL, lowerArmL, BONE.LOWERARM_L, 'revolute', [-2.28, -0.04]);
    connectJoint(chest, upperArmR, BONE.UPPERARM_R, 'spherical');
    connectJoint(upperArmR, lowerArmR, BONE.LOWERARM_R, 'revolute', [-2.28, -0.04]);
    connectJoint(pelvis, thighL, BONE.THIGH_L, 'spherical');
    connectJoint(thighL, calfL, BONE.CALF_L, 'revolute', [0.04, 2.28]);
    connectJoint(pelvis, thighR, BONE.THIGH_R, 'spherical');
    connectJoint(thighR, calfR, BONE.CALF_R, 'revolute', [0.04, 2.28]);

    // 3. Apply lethal directional impulse & spin torque onto chest / head so eliminations fly dramatically!
    const impDir = lethalImpulseWorld.clone();
    const rawMag = impDir.length();
    if (rawMag < 1.2) {
      // Guarantee visible physical collapse momentum even on quiet DoT eliminations
      rig.bones[BONE.PELVIS].getWorldQuaternion(this.tmpQuatA);
      impDir.set(0.25, 0.35, -1).applyQuaternion(this.tmpQuatA).normalize().multiplyScalar(5.8);
    }
    const clampedImpulse = impDir.clampLength(4.8, 17.5);
    const impactSeg = isHeadshot ? head : chest;
    if (this.physics.world && impactSeg.body && pelvis.body) {
      const mImpact = impactSeg.body.mass();
      const mPelvis = pelvis.body.mass();
      const pt = impactSeg.body.translation();
      impactSeg.body.applyImpulseAtPoint(
        {
          x: clampedImpulse.x * mImpact * 0.62,
          y: Math.max(1.8, clampedImpulse.y + 2.2) * mImpact * 0.45,
          z: clampedImpulse.z * mImpact * 0.62,
        },
        { x: pt.x, y: pt.y + 0.08, z: pt.z },
        true
      );
      pelvis.body.applyImpulse(
        {
          x: clampedImpulse.x * mPelvis * 0.38,
          y: Math.max(0.8, clampedImpulse.y) * mPelvis * 0.28,
          z: clampedImpulse.z * mPelvis * 0.38,
        },
        true
      );
      pelvis.body.applyTorqueImpulse(
        {
          x: clampedImpulse.z * mPelvis * 0.08,
          y: (Math.random() > 0.5 ? 1 : -1) * mPelvis * 0.16,
          z: -clampedImpulse.x * mPelvis * 0.08,
        },
        true
      );
    } else {
      for (const seg of segments.values()) {
        seg.fallbackVel.addScaledVector(clampedImpulse, seg.name === 'chest' || seg.name === 'head' ? 0.58 : 0.32);
      }
    }

    // 4. Detach physical weapons (Dawnbreaker / Aegis Shield / Astral Staff) onto dynamic Rapier3D bodies!
    const droppedWeapons: DroppedWeaponBody[] = [];
    const spawnDroppedWeapon = (
      sourceGroup: THREE.Group,
      suffix: string,
      halfExtents: THREE.Vector3,
      mass: number,
      isMetal: boolean
    ) => {
      const worldPos = new THREE.Vector3();
      const worldQuat = new THREE.Quaternion();
      const worldScale = new THREE.Vector3();
      sourceGroup.updateMatrixWorld(true);
      sourceGroup.matrixWorld.decompose(worldPos, worldQuat, worldScale);

      // Hide in-hand weapon while dead (zero net draw-call / triangle increase!)
      sourceGroup.visible = false;

      const clone = sourceGroup.clone(true);
      clone.visible = true;
      clone.position.copy(worldPos);
      clone.quaternion.copy(worldQuat);
      clone.scale.copy(worldScale);
      this.scene.add(clone);

      const dropVel = linearVelWorld
        .clone()
        .multiplyScalar(0.65)
        .addScaledVector(clampedImpulse, 0.28)
        .add(new THREE.Vector3((Math.random() - 0.5) * 3.2, 2.6 + Math.random() * 1.4, (Math.random() - 0.5) * 3.2));
      const angVel = new THREE.Vector3(
        (Math.random() - 0.5) * 9.5,
        (Math.random() - 0.5) * 9.5,
        (Math.random() - 0.5) * 9.5
      );

      const id = `drop_${champId}_${suffix}`;
      let body: RAPIER.RigidBody | null = null;
      let collider: RAPIER.Collider | null = null;
      if (this.physics.world) {
        const dropGroups = makeCollisionGroups(
          COLLISION_GROUP.DEBRIS,
          COLLISION_GROUP.WORLD | COLLISION_GROUP.RAGDOLL | COLLISION_GROUP.DEBRIS
        );
        const bodyDesc = RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(worldPos.x, Math.max(worldPos.y, 0.35), worldPos.z)
          .setRotation({ x: worldQuat.x, y: worldQuat.y, z: worldQuat.z, w: worldQuat.w })
          .setLinvel(dropVel.x, dropVel.y, dropVel.z)
          .setAngvel({ x: angVel.x, y: angVel.y, z: angVel.z })
          .setLinearDamping(0.24)
          .setAngularDamping(0.45)
          .setCcdEnabled(true);
        body = this.physics.world.createRigidBody(bodyDesc);
        const colDesc = RAPIER.ColliderDesc.cuboid(halfExtents.x, halfExtents.y, halfExtents.z)
          .setMass(mass)
          .setFriction(0.62)
          .setRestitution(0.28)
          .setCollisionGroups(dropGroups);
        collider = this.physics.world.createCollider(colDesc, body);
        this.physics.registerDynamicBody(id, body, 'weapon', Math.max(halfExtents.x, halfExtents.y));
      }

      droppedWeapons.push({
        id,
        mesh: clone,
        sourceGroup,
        body,
        collider,
        halfExtents,
        pos: worldPos.clone(),
        vel: dropVel,
        quat: worldQuat.clone(),
        angVel,
        lastVelY: dropVel.y,
        isMetal,
      });
    };

    if (heroId === 'templar') {
      spawnDroppedWeapon(rig.weaponMeshGroup, 'sword', new THREE.Vector3(0.08, 0.65, 0.05), 4.2, true);
      if (rig.offhandMeshGroup) {
        spawnDroppedWeapon(rig.offhandMeshGroup, 'shield', new THREE.Vector3(0.32, 0.44, 0.08), 5.8, true);
      }
    } else {
      spawnDroppedWeapon(rig.weaponMeshGroup, 'staff', new THREE.Vector3(0.09, 0.85, 0.09), 2.8, false);
    }

    this.activeRagdolls.set(champId, {
      champId,
      heroId,
      rig,
      segments,
      joints,
      droppedWeapons,
      age: 0,
      lastThudTime: -10,
      isWasmRapier: this.physics.world !== null,
    });
  }

  /**
   * Syncs every active Rapier3D ragdoll & physical dropped weapon back to its 27-bone SkinnedMesh.
   */
  public syncAll(dt: number, timeSec: number): void {
    for (const rag of this.activeRagdolls.values()) {
      rag.age += dt;
      this.syncSingleRagdoll(rag, dt, timeSec);
    }
  }

  private syncSingleRagdoll(rag: ActiveRagdoll, dt: number, timeSec: number): void {
    const bones = rag.rig.bones;
    const pelvisSeg = rag.segments.get('pelvis');
    const chestSeg = rag.segments.get('chest');
    const headSeg = rag.segments.get('head');
    if (!pelvisSeg || !chestSeg || !headSeg) return;

    // 1. Update fallback kinematics if WASM Rapier isn't active
    if (!rag.isWasmRapier) {
      for (const seg of rag.segments.values()) {
        this.physics.sampleForceFieldAt(seg.fallbackPos, this.tmpField);
        seg.fallbackVel.x += this.tmpField.x * dt;
        seg.fallbackVel.y += (-9.81 + this.tmpField.y) * dt;
        seg.fallbackVel.z += this.tmpField.z * dt;
        seg.fallbackPos.addScaledVector(seg.fallbackVel, dt);
        const floorY = this.physics.sampleGroundHeight(seg.fallbackPos.x, seg.fallbackPos.z, seg.fallbackPos.y + 0.8) + seg.radius;
        if (seg.fallbackPos.y < floorY) {
          seg.fallbackPos.y = floorY;
          seg.fallbackVel.y = Math.max(0, -seg.fallbackVel.y * 0.18);
          seg.fallbackVel.x *= 0.72;
          seg.fallbackVel.z *= 0.72;
          seg.fallbackAngVel.multiplyScalar(0.75);
        }
        const aMag = seg.fallbackAngVel.length();
        if (aMag > 0.01) {
          const dq = new THREE.Quaternion().setFromAxisAngle(seg.fallbackAngVel.clone().divideScalar(aMag), aMag * dt);
          seg.fallbackQuat.premultiply(dq).normalize();
        }
      }
    }

    const readSegPose = (seg: RagdollSegment, outPos: THREE.Vector3, outQuat: THREE.Quaternion) => {
      if (seg.body && seg.body.isValid()) {
        const t = seg.body.translation();
        const r = seg.body.rotation();
        const lv = seg.body.linvel();
        if (seg.name === 'pelvis' || seg.name === 'chest') {
          if (seg.lastVelY < -3.8 && lv.y > -0.7 && timeSec - rag.lastThudTime > 0.25) {
            rag.lastThudTime = timeSec;
            this.audio.play3D(rag.heroId === 'templar' ? 'land_plate' : 'land_boot', new THREE.Vector3(t.x, t.y, t.z), {
              gain: THREE.MathUtils.clamp(Math.abs(seg.lastVelY) * 0.05, 0.22, 0.65),
              pitchBias: 0.85,
            });
          }
          seg.lastVelY = lv.y;
        }
        outPos.set(t.x, t.y, t.z);
        outQuat.set(r.x, r.y, r.z, r.w).normalize();
      } else {
        outPos.copy(seg.fallbackPos);
        outQuat.copy(seg.fallbackQuat);
      }
    };

    // Keep root bone neutral; pelvis drives the hero body directly in rootGroup-local space!
    bones[BONE.ROOT].position.set(0, 0, 0);
    bones[BONE.ROOT].quaternion.identity();
    rag.rig.rootGroup.updateMatrixWorld(true);
    this.tmpInvRoot.copy(rag.rig.rootGroup.matrixWorld).invert();
    rag.rig.rootGroup.getWorldQuaternion(this.tmpQuatParent);
    const invRootQuat = this.tmpQuatParent.clone().invert();

    // 2. Sync Pelvis world position & rotation into BONE.PELVIS
    const pelvisWorldPos = new THREE.Vector3();
    const pelvisWorldQuat = new THREE.Quaternion();
    readSegPose(pelvisSeg, pelvisWorldPos, pelvisWorldQuat);

    // Recover exact bone origin from rigid-body center: boneOrigin = bodyCenter - qBody * localCenterOffset
    this.tmpWorldOff.copy(pelvisSeg.localCenterOffset).applyQuaternion(pelvisWorldQuat);
    this.tmpLocalPelvis.copy(pelvisWorldPos).sub(this.tmpWorldOff).applyMatrix4(this.tmpInvRoot);
    bones[BONE.PELVIS].position.copy(this.tmpLocalPelvis);
    bones[BONE.PELVIS].quaternion.copy(invRootQuat).multiply(pelvisWorldQuat).normalize();

    const clampBoneQuat = (boneIdx: number, q: THREE.Quaternion, outQ: THREE.Quaternion) => {
      const e = new THREE.Euler().setFromQuaternion(q, 'YXZ');
      clampAnatomicalEuler(boneIdx, e);
      outQ.setFromEuler(e).normalize();
    };

    // 3. Distribute Chest world rotation smoothly across SPINE_1 -> SPINE_2 -> SPINE_3 within human cone!
    const chestWorldPos = new THREE.Vector3();
    const chestWorldQuat = new THREE.Quaternion();
    readSegPose(chestSeg, chestWorldPos, chestWorldQuat);

    this.tmpQuatChestRel.copy(pelvisWorldQuat).invert().multiply(chestWorldQuat).normalize();
    if (this.tmpQuatChestRel.w < 0) {
      this.tmpQuatChestRel.set(-this.tmpQuatChestRel.x, -this.tmpQuatChestRel.y, -this.tmpQuatChestRel.z, -this.tmpQuatChestRel.w);
    }
    // Enforce physiological total spine cone (<= ~46 deg bend, <= ~40 deg twist) so fallen bodies never fold in half!
    const spineEuler = new THREE.Euler().setFromQuaternion(this.tmpQuatChestRel, 'YXZ');
    spineEuler.x = THREE.MathUtils.clamp(spineEuler.x, -0.52, 0.78);
    spineEuler.y = THREE.MathUtils.clamp(spineEuler.y, -0.68, 0.68);
    spineEuler.z = THREE.MathUtils.clamp(spineEuler.z, -0.55, 0.55);
    this.tmpQuatChestRel.setFromEuler(spineEuler).normalize();

    this.tmpQuatStep.copy(IDENTITY_QUAT).slerp(this.tmpQuatChestRel, 0.34);
    bones[BONE.SPINE_1].quaternion.copy(this.tmpQuatStep);
    bones[BONE.SPINE_2].quaternion.copy(this.tmpQuatStep);
    const qS12 = this.tmpQuatStep.clone().multiply(this.tmpQuatStep);
    bones[BONE.SPINE_3].quaternion.copy(qS12.invert()).multiply(this.tmpQuatChestRel).normalize();

    // 4. Distribute Head world rotation cleanly across NECK (35%) and HEAD (65%) within physiological neck cone!
    const headWorldPos = new THREE.Vector3();
    const headWorldQuat = new THREE.Quaternion();
    readSegPose(headSeg, headWorldPos, headWorldQuat);
    const headRel = chestWorldQuat.clone().invert().multiply(headWorldQuat).normalize();
    if (headRel.w < 0) headRel.set(-headRel.x, -headRel.y, -headRel.z, -headRel.w);
    const neckEuler = new THREE.Euler().setFromQuaternion(headRel, 'YXZ');
    neckEuler.x = THREE.MathUtils.clamp(neckEuler.x, -0.68, 0.72);
    neckEuler.y = THREE.MathUtils.clamp(neckEuler.y, -0.95, 0.95);
    neckEuler.z = THREE.MathUtils.clamp(neckEuler.z, -0.52, 0.52);
    headRel.setFromEuler(neckEuler).normalize();
    bones[BONE.NECK].quaternion.copy(IDENTITY_QUAT).slerp(headRel, 0.35);
    bones[BONE.HEAD].quaternion.copy(bones[BONE.NECK].quaternion).invert().multiply(headRel).normalize();

    // Neutralize clavicles & wrists softly so armor follows torso cleanly
    bones[BONE.CLAVICLE_L].quaternion.identity();
    bones[BONE.CLAVICLE_R].quaternion.identity();
    bones[BONE.HAND_L].quaternion.identity();
    bones[BONE.HAND_R].quaternion.identity();

    // Update upper hierarchy world matrices before syncing child limbs
    rag.rig.rootGroup.updateMatrixWorld(true);

    const syncLimbBone = (segName: string, boneIdx: number, parentBoneIdx: number) => {
      const seg = rag.segments.get(segName);
      if (!seg) return;
      readSegPose(seg, this.tmpPosA, this.tmpQuatA);
      bones[parentBoneIdx].getWorldQuaternion(this.tmpQuatParent);
      this.tmpQuatLocal.copy(this.tmpQuatParent).invert().multiply(this.tmpQuatA).normalize();
      clampBoneQuat(boneIdx, this.tmpQuatLocal, bones[boneIdx].quaternion);
      bones[boneIdx].updateMatrixWorld(true);
    };

    syncLimbBone('upperArmL', BONE.UPPERARM_L, BONE.CLAVICLE_L);
    syncLimbBone('lowerArmL', BONE.LOWERARM_L, BONE.UPPERARM_L);
    syncLimbBone('upperArmR', BONE.UPPERARM_R, BONE.CLAVICLE_R);
    syncLimbBone('lowerArmR', BONE.LOWERARM_R, BONE.UPPERARM_R);
    syncLimbBone('thighL', BONE.THIGH_L, BONE.PELVIS);
    syncLimbBone('calfL', BONE.CALF_L, BONE.THIGH_L);
    syncLimbBone('thighR', BONE.THIGH_R, BONE.PELVIS);
    syncLimbBone('calfR', BONE.CALF_R, BONE.THIGH_R);

    // Relax ankles gently on stone & distribute smooth twist across all 6 anatomical twist bones!
    bones[BONE.FOOT_L].rotation.set(0.28, 0, 0);
    bones[BONE.FOOT_R].rotation.set(0.28, 0, 0);
    bones[BONE.TOE_L].rotation.set(0, 0, 0);
    bones[BONE.TOE_R].rotation.set(0, 0, 0);
    updateAnatomicalTwistBones(rag.rig);

    // 5. Sync Dropped Physical Weapons (Dawnbreaker / Aegis Shield / Astral Staff!)
    for (const dw of rag.droppedWeapons) {
      if (dw.body && dw.body.isValid()) {
        const t = dw.body.translation();
        const r = dw.body.rotation();
        const lv = dw.body.linvel();
        if (dw.lastVelY < -2.8 && lv.y > -0.5 && timeSec - rag.lastThudTime > 0.16) {
          rag.lastThudTime = timeSec;
          this.audio.play3D(dw.isMetal ? 'shield_block' : 'step_boot', new THREE.Vector3(t.x, t.y, t.z), {
            gain: THREE.MathUtils.clamp(Math.abs(dw.lastVelY) * 0.055, 0.18, 0.52),
            pitchBias: dw.isMetal ? 1.24 : 0.92,
          });
        }
        dw.lastVelY = lv.y;
        dw.pos.set(t.x, t.y, t.z);
        dw.quat.set(r.x, r.y, r.z, r.w);
      } else {
        this.physics.sampleForceFieldAt(dw.pos, this.tmpField);
        dw.vel.x += this.tmpField.x * dt;
        dw.vel.y += (-9.81 + this.tmpField.y) * dt;
        dw.vel.z += this.tmpField.z * dt;
        dw.pos.addScaledVector(dw.vel, dt);
        const fy = this.physics.sampleGroundHeight(dw.pos.x, dw.pos.z, dw.pos.y + 0.8) + 0.08;
        if (dw.pos.y < fy) {
          dw.pos.y = fy;
          dw.vel.y = Math.max(0, -dw.vel.y * 0.28);
          dw.vel.x *= 0.68;
          dw.vel.z *= 0.68;
          dw.angVel.multiplyScalar(0.65);
        }
        const am = dw.angVel.length();
        if (am > 0.01) {
          dw.quat.premultiply(new THREE.Quaternion().setFromAxisAngle(dw.angVel.clone().divideScalar(am), am * dt)).normalize();
        }
      }
      dw.mesh.position.copy(dw.pos);
      dw.mesh.quaternion.copy(dw.quat);
    }
  }

  /**
   * Cleanly destroys all 11 Rapier bodies, 10 impulse joints, and dropped weapons on respawn/swap!
   */
  public disposeRagdoll(champId: string): void {
    const rag = this.activeRagdolls.get(champId);
    if (!rag) return;

    if (this.physics.world) {
      for (const j of rag.joints) {
        if (j.isValid()) {
          this.physics.world.removeImpulseJoint(j, true);
        }
      }
      for (const seg of rag.segments.values()) {
        this.physics.unregisterDynamicBody(seg.regId);
        if (seg.body && seg.body.isValid()) {
          this.physics.world.removeRigidBody(seg.body);
        }
      }
    }

    for (const dw of rag.droppedWeapons) {
      this.physics.unregisterDynamicBody(dw.id);
      if (this.physics.world && dw.body && dw.body.isValid()) {
        this.physics.world.removeRigidBody(dw.body);
      }
      this.scene.remove(dw.mesh);
      dw.sourceGroup.visible = true;
    }

    // Restore clean bind positions on hero skeleton
    const bones = rag.rig.bones;
    bones[BONE.ROOT].position.set(0, 0, 0);
    bones[BONE.ROOT].quaternion.identity();
    if (rag.rig.restPositions[BONE.PELVIS]) {
      bones[BONE.PELVIS].position.copy(rag.rig.restPositions[BONE.PELVIS]);
    }
    for (let i = 1; i < bones.length; i++) {
      bones[i].quaternion.identity();
    }

    this.activeRagdolls.delete(champId);
  }

  public getTelemetry(champId?: string): {
    activeCount: number;
    segmentBodyCount: number;
    jointCount: number;
    droppedWeaponCount: number;
    samplePelvisPos: [number, number, number] | null;
    sampleWeaponPos: [number, number, number] | null;
    sampleJointAngles: { kneeL: number; kneeR: number; elbowL: number; elbowR: number } | null;
  } {
    let segmentBodyCount = 0;
    let jointCount = 0;
    let droppedWeaponCount = 0;
    let samplePelvisPos: [number, number, number] | null = null;
    let sampleWeaponPos: [number, number, number] | null = null;
    let sampleJointAngles: { kneeL: number; kneeR: number; elbowL: number; elbowR: number } | null = null;

    for (const rag of this.activeRagdolls.values()) {
      segmentBodyCount += rag.segments.size;
      jointCount += rag.joints.length;
      droppedWeaponCount += rag.droppedWeapons.length;
      if (!champId || rag.champId === champId) {
        const p = rag.segments.get('pelvis');
        if (p) {
          if (p.body && p.body.isValid()) {
            const t = p.body.translation();
            samplePelvisPos = [t.x, t.y, t.z];
          } else {
            samplePelvisPos = [p.fallbackPos.x, p.fallbackPos.y, p.fallbackPos.z];
          }
        }
        if (rag.droppedWeapons.length > 0) {
          const w = rag.droppedWeapons[0];
          sampleWeaponPos = [w.pos.x, w.pos.y, w.pos.z];
        }
        const b = rag.rig.bones;
        sampleJointAngles = {
          kneeL: Number(measureHingeFlexionX(b[BONE.CALF_L].quaternion).toFixed(4)),
          kneeR: Number(measureHingeFlexionX(b[BONE.CALF_R].quaternion).toFixed(4)),
          elbowL: Number(measureHingeFlexionX(b[BONE.LOWERARM_L].quaternion).toFixed(4)),
          elbowR: Number(measureHingeFlexionX(b[BONE.LOWERARM_R].quaternion).toFixed(4)),
        };
      }
    }

    return {
      activeCount: this.activeRagdolls.size,
      segmentBodyCount,
      jointCount,
      droppedWeaponCount,
      samplePelvisPos,
      sampleWeaponPos,
      sampleJointAngles,
    };
  }
}
