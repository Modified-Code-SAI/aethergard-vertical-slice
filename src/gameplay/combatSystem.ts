import * as THREE from 'three';
import { SpatialSoundEngine } from '../audio/soundEngine';
import { HeroAnimationEngine, LocoStateName } from '../characters/animationEngine';
import { AnalyticalFootIK } from '../characters/footIK';
import { BONE_COUNT, createHeroVisualRig, createTrainingDummyMesh, HeroVisualRig } from '../characters/heroRig';
import { SecondarySpringPhysics } from '../characters/springPhysics';
import { PBRMaterialPack } from '../materials/pbrForge';
import { DynamicPropsSystem } from '../physics/dynamicProps';
import { KinematicAgentBody, PhysicsWorld } from '../physics/physicsWorld';
import { RagdollSystem } from '../physics/ragdollSystem';
import {
  AbilityRuntimeState,
  AbilitySlot,
  FloatingDamageNumber,
  HeroConfig,
  HeroId,
  KillFeedEntry,
  TeamId,
  UnitPlateData,
} from '../types/game';
import { VFXManager } from '../vfx/vfxManager';
import { createAegisBarrierMaterial, RibbonTrail } from '../vfx/volumetricShaders';
import { HERO_CONFIGS } from './heroConfigs';

export interface ActiveProjectile {
  id: number;
  ownerId: string;
  team: TeamId;
  kind: 'astral' | 'pyroclasm' | 'supernova' | 'solar_wave' | 'enemy_astral';
  abilityName: string;
  pos: THREE.Vector3;
  prevPos: THREE.Vector3;
  vel: THREE.Vector3;
  radius: number;
  damage: number;
  splashRadius: number;
  knockback: number;
  age: number;
  maxAge: number;
  mesh: THREE.Mesh;
  mat: THREE.ShaderMaterial;
  ribbon: RibbonTrail;
}

export interface ActiveZone {
  id: number;
  ownerId: string;
  team: TeamId;
  kind: 'consecration' | 'singularity';
  pos: THREE.Vector3;
  radius: number;
  age: number;
  maxAge: number;
  tickTimer: number;
}

export interface TrainingDummyEntity {
  id: string;
  name: string;
  pos: THREE.Vector3;
  hp: number;
  maxHp: number;
  root: THREE.Group;
  wobblePivot: THREE.Group;
  wobbleX: number;
  wobbleZ: number;
  wobbleVx: number;
  wobbleVz: number;
  twistY: number;
  twistVy: number;
  bounceY: number;
  bounceVy: number;
  recentDamage: { time: number; amount: number }[];
  dps: number;
}

export interface ChampionEntity {
  id: string;
  displayName: string;
  isPlayer: boolean;
  team: TeamId;
  heroId: HeroId;
  config: HeroConfig;
  body: KinematicAgentBody;
  rig: HeroVisualRig;
  anim: HeroAnimationEngine;
  footIK: AnalyticalFootIK;
  springs: SecondarySpringPhysics;
  weaponTrail: RibbonTrail;
  // Fresnel Hex Energy Barrier (Templar RMB)
  barrierMesh: THREE.Mesh | null;
  barrierMat: THREE.ShaderMaterial | null;
  barrierHitCursor: number;

  // Live orientation & combat state
  yaw: number;
  prevYaw: number;
  resolvedRootYaw: number;
  aimYawDelta: number;
  isTurningInPlace: boolean;
  wishDirX: number;
  wishDirZ: number;
  isWalking: boolean;
  stridePhase: number;
  locoState: LocoStateName;
  leftFootStance: number;
  rightFootStance: number;
  aimPitch: number;
  hp: number;
  maxHp: number;
  shield: number;
  maxShield: number;
  ultCharge: number; // 0..100
  alive: boolean;
  respawnTimer: number;
  lastCombatTime: number;
  shieldActive: boolean;
  shieldRegenDelay: number;

  // Active ability timeline
  cooldowns: Record<AbilitySlot, number>;
  activeAbility: AbilitySlot | null;
  abilityElapsed: number;
  abilityReleased: boolean;
  comboIndex: number;
  comboResetTimer: number;
  meleeHitIds: Set<string>;
  meleeComboStep: number;
  meleeHitPlayed: boolean;
  dashTimer: number;
  dashDir: THREE.Vector3;
  dashHitIds: Set<string>;
  pendingUltTarget: THREE.Vector3;
  footstepDistAccum: number;
  kills: number;
  deaths: number;
  damageDealt: number;
}

export interface CombatCallbacks {
  onPlayerShake: (amount: number) => void;
  onPlayerRecoil: (pitchKickRad: number) => void;
  onPlayerHitConfirm: (kind: 'normal' | 'crit' | 'shield' | 'kill') => void;
  onPlayerDamaged: () => void;
  onHitstop: (durationSec: number) => void;
}

export class CombatSystem {
  public readonly champions: ChampionEntity[] = [];
  public readonly projectiles: ActiveProjectile[] = [];
  public readonly zones: ActiveZone[] = [];
  public readonly dummies: TrainingDummyEntity[] = [];
  public readonly floatingNumbers: FloatingDamageNumber[] = [];
  public readonly killFeed: KillFeedEntry[] = [];
  public readonly ragdolls: RagdollSystem;
  public readonly dynamicProps: DynamicPropsSystem;

  public zeroCooldownMode = false;
  public captureProgress = 0; // -100..+100
  public captureOwner: TeamId = 'neutral';
  public allyScore = 0;
  public enemyScore = 0;
  public matchWinner: TeamId | null = null;

  private nextId = 1;
  private readonly scene: THREE.Scene;
  private readonly physics: PhysicsWorld;
  private readonly materials: PBRMaterialPack;
  private readonly vfx: VFXManager;
  private readonly audio: SpatialSoundEngine;
  private readonly callbacks: CombatCallbacks;

  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpNormal = new THREE.Vector3();

  constructor(
    scene: THREE.Scene,
    physics: PhysicsWorld,
    materials: PBRMaterialPack,
    vfx: VFXManager,
    audio: SpatialSoundEngine,
    callbacks: CombatCallbacks
  ) {
    this.scene = scene;
    this.physics = physics;
    this.materials = materials;
    this.vfx = vfx;
    this.audio = audio;
    this.callbacks = callbacks;
    this.ragdolls = new RagdollSystem(scene, physics, audio);
    this.dynamicProps = new DynamicPropsSystem(scene, physics, materials, vfx, audio);
  }

  /**
   * Plays 3D HRTF Foley & spawns a subtle flagstone dust puff on the exact frame
   * AnalyticalFootIK registers a real boot heel-strike (replacing distance-timer footsteps!).
   */
  public emitHeelStrikeFoley(
    champ: ChampionEntity,
    footWorldPos: THREE.Vector3,
    listenerPos: THREE.Vector3
  ): void {
    const horizSpeed = Math.hypot(champ.body.velocity.x, champ.body.velocity.z);
    const occ = !this.physics.hasLineOfSight(listenerPos, footWorldPos);
    const stepSound = champ.heroId === 'templar' ? 'step_plate' : 'step_boot';
    const speedGain = champ.isTurningInPlace
      ? 0.48
      : THREE.MathUtils.clamp(horizSpeed / Math.max(1, champ.config.moveSpeed), 0.52, 1.15);
    this.audio.play3D(stepSound, footWorldPos, {
      gain: (champ.isPlayer ? 0.36 : 0.26) * speedGain,
      occluded: occ,
    });

    if (horizSpeed > 3.6 && champ.body.grounded) {
      this.vfx.particles.spawnBurst(footWorldPos.clone().add(new THREE.Vector3(0, 0.04, 0)), 3, {
        speedMin: 0.3,
        speedMax: 1.1,
        sizeMin: 0.07,
        sizeMax: 0.16,
        lifeMin: 0.18,
        lifeMax: 0.34,
        spreadRadius: 0.08,
        upBias: 0.4,
        gravity: -1.6,
        colorStart: [0.85, 0.78, 0.68],
        colorEnd: [0.46, 0.42, 0.38],
      });
    }
  }

  public spawnChampion(opts: {
    id: string;
    displayName: string;
    isPlayer: boolean;
    team: TeamId;
    heroId: HeroId;
    spawnPos: THREE.Vector3;
    yaw: number;
  }): ChampionEntity {
    const config = HERO_CONFIGS[opts.heroId];
    const body = this.physics.createKinematicAgent(
      opts.id,
      opts.spawnPos,
      config.capsuleRadius,
      config.height,
      config.massKg
    );
    const rig = createHeroVisualRig(opts.heroId, opts.team, this.materials);
    rig.rootGroup.position.copy(opts.spawnPos);
    rig.rootGroup.rotation.y = opts.yaw;
    this.scene.add(rig.rootGroup);

    const trailColor =
      opts.heroId === 'templar'
        ? opts.team === 'enemy'
          ? 0xf43f5e
          : 0xfbbf24
        : opts.team === 'enemy'
          ? 0xf43f5e
          : 0x38bdf8;
    const weaponTrail = new RibbonTrail(14, trailColor, 3.4);
    this.scene.add(weaponTrail.mesh);

    let barrierMesh: THREE.Mesh | null = null;
    let barrierMat: THREE.ShaderMaterial | null = null;
    if (opts.heroId === 'templar') {
      // Curved heroic Fresnel Hex Energy Shield arcing +/-53 deg in front of Vaelor (flankable from behind!)
      const shieldGeo = new THREE.CylinderGeometry(2.15, 2.15, 2.30, 24, 1, true, -0.92, 1.84);
      barrierMat = createAegisBarrierMaterial(opts.team === 'enemy' ? 0xf43f5e : 0xfbbf24);
      barrierMesh = new THREE.Mesh(shieldGeo, barrierMat);
      barrierMesh.visible = false;
      barrierMesh.renderOrder = 9;
      this.scene.add(barrierMesh);
    }

    const anim = new HeroAnimationEngine(BONE_COUNT);
    anim.syncYawImmediate(opts.yaw);
    const springs = new SecondarySpringPhysics();
    springs.resetClothToRig(rig);

    const champ: ChampionEntity = {
      id: opts.id,
      displayName: opts.displayName,
      isPlayer: opts.isPlayer,
      team: opts.team,
      heroId: opts.heroId,
      config,
      body,
      rig,
      anim,
      footIK: new AnalyticalFootIK(),
      springs,
      weaponTrail,
      barrierMesh,
      barrierMat,
      barrierHitCursor: 0,
      yaw: opts.yaw,
      prevYaw: opts.yaw,
      resolvedRootYaw: opts.yaw,
      aimYawDelta: 0,
      isTurningInPlace: false,
      wishDirX: 0,
      wishDirZ: 0,
      isWalking: false,
      stridePhase: 0,
      locoState: 'idle',
      leftFootStance: 1,
      rightFootStance: 1,
      aimPitch: 0,
      hp: config.maxHp,
      maxHp: config.maxHp,
      shield: config.maxShield,
      maxShield: config.maxShield,
      ultCharge: opts.isPlayer ? 45 : 20, // Give player nice starting charge to test rapidly!
      alive: true,
      respawnTimer: 0,
      lastCombatTime: -10,
      shieldActive: false,
      shieldRegenDelay: 0,
      cooldowns: { lmb: 0, rmb: 0, q: 0, f: 0, e: 0 },
      activeAbility: null,
      abilityElapsed: 0,
      abilityReleased: false,
      comboIndex: 0,
      comboResetTimer: 0,
      meleeHitIds: new Set(),
      meleeComboStep: 0,
      meleeHitPlayed: false,
      dashTimer: 0,
      dashDir: new THREE.Vector3(0, 0, -1),
      dashHitIds: new Set(),
      pendingUltTarget: new THREE.Vector3(),
      footstepDistAccum: 0,
      kills: 0,
      deaths: 0,
      damageDealt: 0,
    };

    this.champions.push(champ);
    return champ;
  }

  /**
   * Hot-swaps a champion (e.g. Player switching live between Aetherweaver & Sunforged Templar!).
   */
  public swapChampionHero(champ: ChampionEntity, nextHeroId: HeroId): void {
    if (champ.heroId === nextHeroId) return;
    this.ragdolls.disposeRagdoll(champ.id);
    this.scene.remove(champ.rig.rootGroup);
    this.scene.remove(champ.weaponTrail.mesh);
    champ.weaponTrail.dispose();
    if (champ.barrierMesh) {
      this.scene.remove(champ.barrierMesh);
      champ.barrierMesh.geometry.dispose();
      champ.barrierMat?.dispose();
    }

    const cfg = HERO_CONFIGS[nextHeroId];
    const rig = createHeroVisualRig(nextHeroId, champ.team, this.materials);
    rig.rootGroup.position.copy(champ.body.position);
    rig.rootGroup.rotation.y = champ.yaw;
    this.scene.add(rig.rootGroup);

    const trailColor = nextHeroId === 'templar' ? 0xfbbf24 : 0x38bdf8;
    const weaponTrail = new RibbonTrail(14, trailColor, 3.4);
    this.scene.add(weaponTrail.mesh);

    let barrierMesh: THREE.Mesh | null = null;
    let barrierMat: THREE.ShaderMaterial | null = null;
    if (nextHeroId === 'templar') {
      const shieldGeo = new THREE.CylinderGeometry(2.15, 2.15, 2.30, 24, 1, true, -0.92, 1.84);
      barrierMat = createAegisBarrierMaterial(0xfbbf24);
      barrierMesh = new THREE.Mesh(shieldGeo, barrierMat);
      barrierMesh.visible = false;
      barrierMesh.renderOrder = 9;
      this.scene.add(barrierMesh);
    }

    champ.heroId = nextHeroId;
    champ.config = cfg;
    champ.displayName = cfg.name;
    champ.body.massKg = cfg.massKg;
    champ.body.radius = cfg.capsuleRadius;
    champ.rig = rig;
    champ.weaponTrail = weaponTrail;
    champ.barrierMesh = barrierMesh;
    champ.barrierMat = barrierMat;
    champ.hp = cfg.maxHp;
    champ.maxHp = cfg.maxHp;
    champ.shield = cfg.maxShield;
    champ.maxShield = cfg.maxShield;
    champ.activeAbility = null;
    champ.shieldActive = false;
    champ.meleeHitIds.clear();
    champ.cooldowns = { lmb: 0, rmb: 0, q: 0, f: 0, e: 0 };
    champ.ultCharge = Math.max(champ.ultCharge, 50);
    champ.anim.syncYawImmediate(champ.yaw);
    champ.footIK.resetLocks();
    champ.springs.resetClothToRig(rig);

    this.vfx.spawnShockwave(champ.body.position, trailColor, 0.3, 2.2, 0.28);
    this.vfx.particles.spawnBurst(champ.body.position.clone().add(new THREE.Vector3(0, 0.9, 0)), 24, {
      speedMin: 2.2,
      speedMax: 4.8,
      sizeMin: 0.04,
      sizeMax: 0.10,
      lifeMin: 0.18,
      lifeMax: 0.32,
      spreadRadius: 0.48,
      colorStart: nextHeroId === 'templar' ? [3.6, 2.6, 0.7] : [0.8, 2.8, 4.2],
      colorEnd: [0.9, 0.7, 0.35],
    });
    this.audio.play3D('phase_blink', champ.body.position, { gain: 0.65 });
  }

  public clearActiveEffects(): void {
    for (const p of this.projectiles) {
      this.scene.remove(p.mesh);
      p.mesh.geometry.dispose();
      p.mat.dispose();
      this.scene.remove(p.ribbon.mesh);
      p.ribbon.dispose();
    }
    this.projectiles.length = 0;
    this.zones.length = 0;
  }

  public spawnSandboxDummies(): void {
    this.clearDummies();
    this.clearActiveEffects();
    this.dynamicProps.resetProps();
    const spots: [string, number, number][] = [
      ['Iron Vanguard Dummy', 0, -2.5],
      ['Flank Target Dummy', -4.2, -5.5],
      ['High-Ground Dummy', 14.5, -1.5],
    ];
    for (const [name, x, z] of spots) {
      const y = this.physics.sampleGroundHeight(x, z);
      const built = createTrainingDummyMesh(this.materials);
      built.root.position.set(x, y, z);
      this.scene.add(built.root);
      this.dummies.push({
        id: `dummy_${this.nextId++}`,
        name,
        pos: new THREE.Vector3(x, y, z),
        hp: 4000,
        maxHp: 4000,
        root: built.root,
        wobblePivot: built.wobblePivot,
        wobbleX: 0,
        wobbleZ: 0,
        wobbleVx: 0,
        wobbleVz: 0,
        twistY: 0,
        twistVy: 0,
        bounceY: 0,
        bounceVy: 0,
        recentDamage: [],
        dps: 0,
      });
    }
  }

  public clearDummies(): void {
    for (const d of this.dummies) {
      this.scene.remove(d.root);
    }
    this.dummies.length = 0;
  }

  public resetMatch(): void {
    this.captureProgress = 0;
    this.captureOwner = 'neutral';
    this.allyScore = 0;
    this.enemyScore = 0;
    this.matchWinner = null;
    this.clearActiveEffects();
    this.dynamicProps.resetProps();
    for (const c of this.champions) {
      this.respawnChampion(c);
    }
  }

  public getSpawnPoint(team: TeamId, slotOffset = 0): THREE.Vector3 {
    const z = team === 'ally' ? 16.5 : -16.5;
    const x = slotOffset * 3.8;
    const y = this.physics.sampleGroundHeight(x, z);
    return new THREE.Vector3(x, y + 0.05, z);
  }

  public respawnChampion(champ: ChampionEntity): void {
    this.ragdolls.disposeRagdoll(champ.id);
    const idx = this.champions.filter((c) => c.team === champ.team).indexOf(champ);
    const offset = idx === 0 ? 0 : idx % 2 === 1 ? -1 : 1;
    const sp = this.getSpawnPoint(champ.team, offset);
    this.physics.teleportAgent(champ.body, sp);
    champ.alive = true;
    champ.hp = champ.maxHp;
    champ.shield = champ.maxShield;
    champ.respawnTimer = 0;
    champ.activeAbility = null;
    champ.shieldActive = false;
    champ.dashTimer = 0;
    champ.yaw = champ.team === 'ally' ? Math.PI : 0;
    champ.resolvedRootYaw = champ.yaw;
    champ.rig.rootGroup.position.copy(sp);
    champ.rig.rootGroup.rotation.y = champ.yaw;
    champ.anim.syncYawImmediate(champ.yaw);
    champ.footIK.resetLocks();
    champ.springs.resetClothToRig(champ.rig);
    champ.weaponTrail.clear();
  }

  /**
   * Deterministic helper used by Playwright verification to trigger a real lethal blast ragdoll
   * & dropped weapon test on a target champion.
   */
  public triggerDeterministicElimination(
    attacker: ChampionEntity,
    victim: ChampionEntity,
    impulseWorld: THREE.Vector3,
    timeSec: number,
    isHeadshot = false
  ): void {
    if (!victim.alive) this.respawnChampion(victim);
    this.applyDamage(attacker, victim, victim.hp + 500, 'Solar Judgment', isHeadshot, impulseWorld, timeSec);
  }

  /**
   * Attempts to trigger a Paladins ability slot (LMB, RMB, Q, F, E).
   */
  public tryTriggerAbility(
    champ: ChampionEntity,
    slot: AbilitySlot,
    aimPoint: THREE.Vector3,
    moveDirWorld: THREE.Vector3,
    timeSec: number
  ): boolean {
    if (!champ.alive) return false;
    const def = champ.config.abilities[slot];

    // Templar RMB is a hold-to-project Aegis Barrier handled continuously
    if (champ.heroId === 'templar' && slot === 'rmb') {
      return false;
    }

    if (champ.activeAbility && champ.abilityElapsed < champ.config.abilities[champ.activeAbility].castDuration * 0.72) {
      return false;
    }
    if (!this.zeroCooldownMode) {
      if (def.isUltimate && champ.ultCharge < 100) return false;
      if (champ.cooldowns[slot] > 0.01) return false;
    }

    champ.activeAbility = slot;
    champ.abilityElapsed = 0;
    champ.abilityReleased = false;
    champ.lastCombatTime = timeSec;
    champ.cooldowns[slot] = this.zeroCooldownMode ? Math.min(def.cooldown, 0.35) : def.cooldown;

    if (slot === 'lmb' && champ.heroId === 'templar') {
      // Prepare multi-frame continuous swept blade hitbox & grounded forward step-in lunge
      champ.meleeHitIds.clear();
      champ.meleeHitPlayed = false;
      champ.meleeComboStep = champ.comboIndex % 3;
      if (champ.body.grounded) {
        const lungeFwd = new THREE.Vector3(Math.sin(champ.yaw), 0, Math.cos(champ.yaw));
        const lungeSpeed = champ.meleeComboStep === 2 ? 3.2 : 2.1;
        champ.body.velocity.x += lungeFwd.x * lungeSpeed;
        champ.body.velocity.z += lungeFwd.z * lungeSpeed;
      }
    }

    if (def.isUltimate) {
      champ.ultCharge = this.zeroCooldownMode ? 100 : 0;
      champ.pendingUltTarget.copy(aimPoint);
      if (champ.heroId === 'templar') {
        // Solar Judgment heroic launch skyward toward aim target!
        const toTarget = aimPoint.clone().sub(champ.body.position);
        const horiz = new THREE.Vector3(toTarget.x, 0, toTarget.z);
        const dist = Math.min(13.5, horiz.length());
        if (dist > 0.2) horiz.normalize().multiplyScalar(dist / 0.68);
        champ.body.velocity.set(horiz.x, 12.6, horiz.z);
        champ.body.grounded = false;
        this.audio.play3D('valiant_charge', champ.body.position, { gain: 0.9, pitchBias: 0.82 });
      } else {
        // Aetherweaver Supernova levitation & skyward gather!
        champ.body.velocity.y = 5.4;
        this.audio.play3D('supernova_cast', champ.body.position, { gain: 0.95 });
        this.vfx.particles.spawnBurst(
          champ.body.position.clone().add(new THREE.Vector3(0, 2.2, 0)),
          45,
          {
            speedMin: 1.5,
            speedMax: 4.5,
            sizeMin: 0.22,
            sizeMax: 0.55,
            lifeMin: 0.5,
            lifeMax: 0.85,
            colorStart: [2.8, 4.4, 6.0],
            colorEnd: [3.2, 0.4, 3.8],
            gravity: 1.2,
          }
        );
      }
      if (champ.isPlayer) this.callbacks.onPlayerShake(0.14);
    }

    if (slot === 'f') {
      // Immediate Mobility Ability activation!
      const forward = new THREE.Vector3(Math.sin(champ.yaw), 0, Math.cos(champ.yaw));
      const dashVec = moveDirWorld.lengthSq() > 0.05 ? moveDirWorld.clone().normalize() : forward;
      if (champ.heroId === 'aetherweaver') {
        // Phase Blink: Instantaneous 11m teleport safely checked via BVH!
        const startPos = champ.body.position.clone();
        this.vfx.spawnPhaseAfterimage(startPos, champ.team === 'enemy' ? 0xf43f5e : 0x38bdf8);
        this.vfx.particles.spawnBurst(startPos.clone().add(new THREE.Vector3(0, 1.0, 0)), 32, {
          speedMin: 1.2,
          speedMax: 5.5,
          sizeMin: 0.16,
          sizeMax: 0.38,
          lifeMin: 0.28,
          lifeMax: 0.55,
          colorStart: [1.5, 4.2, 5.5],
          colorEnd: [0.5, 0.2, 2.5],
        });

        const eyeStart = startPos.clone().add(new THREE.Vector3(0, 1.0, 0));
        const desiredEnd = eyeStart.clone().addScaledVector(dashVec, 10.5);
        const hitPt = new THREE.Vector3();
        const hitN = new THREE.Vector3();
        let blinkDist = 10.5;
        if (this.physics.sweepWorldSegment(eyeStart, desiredEnd, hitPt, hitN)) {
          blinkDist = Math.max(0.5, eyeStart.distanceTo(hitPt) - 0.75);
        }
        const destX = THREE.MathUtils.clamp(startPos.x + dashVec.x * blinkDist, -25.5, 25.5);
        const destZ = THREE.MathUtils.clamp(startPos.z + dashVec.z * blinkDist, -20.5, 20.5);
        const destY = Math.max(startPos.y, this.physics.sampleGroundHeight(destX, destZ, startPos.y + 1.8));
        this.physics.teleportAgent(champ.body, new THREE.Vector3(destX, destY + 0.05, destZ));
        champ.rig.rootGroup.position.copy(champ.body.position);
        champ.footIK.resetLocks();
        champ.springs.resetClothToRig(champ.rig);
        this.physics.applyRadialBlastImpulse(champ.body.position, 4.2, 4.5, 0.4, false);
        this.vfx.spawnShockwave(champ.body.position, 0x38bdf8, 0.2, 2.4, 0.3);
        this.audio.play3D('phase_blink', champ.body.position, { gain: 0.85 });
        champ.abilityReleased = true;
      } else {
        // Templar Valiant Charge: Explosive armored rush!
        champ.dashTimer = 0.44;
        champ.dashDir.copy(dashVec);
        champ.dashHitIds.clear();
        this.audio.play3D('valiant_charge', champ.body.position, { gain: 0.9 });
        this.vfx.spawnShockwave(champ.body.position, 0xfbbf24, 0.3, 2.5, 0.3);
        champ.abilityReleased = true;
      }
    }

    if (slot === 'rmb' && champ.heroId === 'aetherweaver') {
      this.audio.play3D('pyroclasm_cast', champ.body.position, { gain: 0.8 });
    }

    return true;
  }

  /**
   * Executes the active hitbox / projectile spawn when a champion's ability reaches its releaseTime.
   */
  private executeAbilityRelease(
    champ: ChampionEntity,
    slot: AbilitySlot,
    aimPoint: THREE.Vector3,
    timeSec: number,
    listenerPos: THREE.Vector3
  ): void {
    const def = champ.config.abilities[slot];
    const occluded = !this.physics.hasLineOfSight(listenerPos, champ.body.position);

    const spawnOrigin = new THREE.Vector3();
    champ.rig.weaponTipPoint.getWorldPosition(spawnOrigin);
    if (spawnOrigin.y < champ.body.position.y + 0.5) {
      spawnOrigin.copy(champ.body.position).add(new THREE.Vector3(0, 1.35, 0));
    }
    const aimDir = aimPoint.clone().sub(spawnOrigin);
    if (aimDir.lengthSq() < 0.01) {
      aimDir.set(Math.sin(champ.yaw), 0, Math.cos(champ.yaw));
    } else {
      aimDir.normalize();
    }

    if (champ.heroId === 'aetherweaver') {
      if (slot === 'lmb') {
        champ.comboIndex = (champ.comboIndex + 1) % 2;
        const projStyle = champ.team === 'enemy' ? 'enemy_astral' : 'astral';
        this.spawnProjectile({
          owner: champ,
          kind: projStyle,
          abilityName: def.name,
          origin: spawnOrigin,
          velocity: aimDir.clone().multiplyScalar(48),
          radius: 0.24,
          damage: 280,
          splashRadius: 0,
          knockback: 2.4,
          maxAge: 2.2,
        });
        this.audio.play3D('astral_bolt', spawnOrigin, { gain: 0.72, occluded });
        if (champ.isPlayer) this.callbacks.onPlayerRecoil(0.011);
        this.vfx.particles.spawnBurst(spawnOrigin, 10, {
          speedMin: 1.0,
          speedMax: 4.0,
          sizeMin: 0.1,
          sizeMax: 0.22,
          lifeMin: 0.16,
          lifeMax: 0.3,
          colorStart: champ.team === 'enemy' ? [4.5, 0.9, 1.8] : [1.4, 3.8, 5.2],
          colorEnd: [0.4, 0.2, 2.0],
        });
      } else if (slot === 'rmb') {
        // Weighted volcanic ballistics (-5.2 m/s^2 gravity) with slight upward launch loft & caster recoil!
        const launchVel = aimDir.clone().multiplyScalar(25.5);
        launchVel.y += 1.45;
        this.spawnProjectile({
          owner: champ,
          kind: 'pyroclasm',
          abilityName: def.name,
          origin: spawnOrigin,
          velocity: launchVel,
          radius: 0.56,
          damage: 640,
          splashRadius: 4.8,
          knockback: 8.8,
          maxAge: 3.4,
        });
        // Grounded opposite-direction physical casting recoil impulse
        champ.body.velocity.x -= aimDir.x * 1.45;
        champ.body.velocity.z -= aimDir.z * 1.45;
        this.vfx.spawnLightFlash(spawnOrigin, 0xff7b29, 18, 0.28);
        if (champ.isPlayer) {
          this.callbacks.onPlayerShake(0.12);
          this.callbacks.onPlayerRecoil(0.036);
        }
      } else if (slot === 'q') {
        // Place Aether Singularity vortex cleanly on ground under crosshair (max 24m)
        const target = aimPoint.clone();
        const dist = target.distanceTo(champ.body.position);
        if (dist > 24) {
          target.copy(champ.body.position).addScaledVector(aimDir, 24);
        }
        const groundY = this.physics.sampleGroundHeight(target.x, target.z, target.y + 4);
        const zonePos = new THREE.Vector3(target.x, groundY, target.z);
        this.zones.push({
          id: this.nextId++,
          ownerId: champ.id,
          team: champ.team,
          kind: 'singularity',
          pos: zonePos,
          radius: 4.6,
          age: 0,
          maxAge: 3.6,
          tickTimer: 0.1,
        });
        this.vfx.spawnRunicSigil(
          zonePos,
          4.6,
          3.6,
          champ.team === 'enemy' ? 0xf43f5e : 0xa855f7,
          champ.team === 'enemy' ? 0x9f1239 : 0x38bdf8,
          true
        );
        this.vfx.spawnShockwave(zonePos, 0xa855f7, 0.5, 4.8, 0.42);
        this.audio.play3D('singularity_open', zonePos, { gain: 0.9, occluded });
      } else if (slot === 'e') {
        // Cataclysmic Supernova Meteor (accelerating meteor ballistics + heavy caster recoil!)
        const meteorOrigin = champ.body.position.clone().add(new THREE.Vector3(0, 3.2, 0));
        const dirToTarget = aimPoint.clone().sub(meteorOrigin).normalize();
        const meteorVel = dirToTarget.clone().multiplyScalar(32);
        meteorVel.y += 1.6;
        this.spawnProjectile({
          owner: champ,
          kind: 'supernova',
          abilityName: def.name,
          origin: meteorOrigin,
          velocity: meteorVel,
          radius: 1.05,
          damage: 1350,
          splashRadius: 8.2,
          knockback: 14.5,
          maxAge: 4.2,
        });
        champ.body.velocity.x -= dirToTarget.x * 2.6;
        champ.body.velocity.z -= dirToTarget.z * 2.6;
        if (champ.isPlayer) {
          this.callbacks.onPlayerShake(0.24);
          this.callbacks.onPlayerRecoil(0.055);
        }
      }
    } else {
      // SUNFORGED TEMPLAR RELEASES
      if (slot === 'lmb') {
        const hitStep = champ.meleeComboStep;
        champ.comboIndex = (champ.comboIndex + 1) % 3;
        champ.comboResetTimer = 1.65;
        this.audio.play3D('sword_cleave', champ.body.position, {
          gain: 0.85,
          pitchBias: hitStep === 2 ? 0.86 : 0.98 + hitStep * 0.05,
          occluded,
        });
        if (champ.isPlayer) {
          this.callbacks.onPlayerRecoil(hitStep === 2 ? 0.026 : 0.015);
        }

        // Perform initial active blade sweep sample immediately (continued through active frames in stepFixed!)
        const progress = champ.abilityElapsed / Math.max(0.01, def.castDuration);
        this.stepSweptMeleeArc(champ, Math.max(0.24, progress), timeSec);

        // Every 3rd swing fires a blazing golden Radiant Crescent Wave!
        if (hitStep === 2) {
          const forward = new THREE.Vector3(Math.sin(champ.yaw), 0, Math.cos(champ.yaw));
          const waveOrigin = champ.body.position
            .clone()
            .add(new THREE.Vector3(0, 1.35, 0))
            .addScaledVector(forward, 0.9);
          this.spawnProjectile({
            owner: champ,
            kind: 'solar_wave',
            abilityName: 'Radiant Wave',
            origin: waveOrigin,
            velocity: aimDir.clone().multiplyScalar(32),
            radius: 0.65,
            damage: 380,
            splashRadius: 2.2,
            knockback: 5.5,
            maxAge: 1.4,
          });
        }
      } else if (slot === 'q') {
        // Consecrated Sun-Ring around Templar!
        const groundPos = champ.body.position.clone();
        this.zones.push({
          id: this.nextId++,
          ownerId: champ.id,
          team: champ.team,
          kind: 'consecration',
          pos: groundPos,
          radius: 5.4,
          age: 0,
          maxAge: 5.2,
          tickTimer: 0.05,
        });
        this.vfx.spawnRunicSigil(
          groundPos,
          5.4,
          5.2,
          champ.team === 'enemy' ? 0xf43f5e : 0xfbbf24,
          champ.team === 'enemy' ? 0x991b1b : 0xf59e0b,
          false
        );
        this.vfx.spawnShockwave(groundPos, 0xfbbf24, 0.5, 5.6, 0.45);
        this.physics.applyRadialBlastImpulse(groundPos, 6.2, 8.2, 0.62, true);
        this.dynamicProps.spawnImpactDebris(groundPos, new THREE.Vector3(0, 1, 0), 8, 2.8, 6.4);
        this.dynamicProps.checkAndShatterUrnsInRadius(groundPos, 4.8, new THREE.Vector3(0, 1, 0), 6.8, timeSec);
        this.vfx.particles.spawnBurst(groundPos.clone().add(new THREE.Vector3(0, 0.25, 0)), 55, {
          speedMin: 2.5,
          speedMax: 8.5,
          sizeMin: 0.2,
          sizeMax: 0.48,
          lifeMin: 0.4,
          lifeMax: 0.95,
          colorStart: [5.2, 3.8, 0.9],
          colorEnd: [2.8, 0.7, 0.05],
          upBias: 0.8,
        });
        this.audio.play3D('consecrate_slam', groundPos, { gain: 0.95, occluded });
        if (champ.isPlayer) this.callbacks.onPlayerShake(0.16);
      } else if (slot === 'e') {
        // Solar Judgment Ultimate Impact with Stone-Pillar LOS Blast Cover & Dynamic Crater Rubble!
        const impactPos = champ.body.position.clone();
        impactPos.y = this.physics.sampleGroundHeight(impactPos.x, impactPos.z, impactPos.y + 3);
        const blastOrigin = impactPos.clone().add(new THREE.Vector3(0, 0.5, 0));
        this.vfx.spawnSpellImpactExplosion(impactPos, 'solar');
        this.physics.applyRadialBlastImpulse(impactPos, 9.6, 13.5, 0.72, true);
        this.dynamicProps.spawnImpactDebris(impactPos, new THREE.Vector3(0, 1, 0), 18, 4.2, 9.5);
        this.dynamicProps.checkAndShatterUrnsInRadius(impactPos, 7.8, new THREE.Vector3(0, 1, 0), 9.2, timeSec);
        this.audio.play3D('solar_judgment', impactPos, { gain: 1.0, occluded });
        champ.shield = Math.min(champ.maxShield + 900, champ.shield + 900);

        const blastRadius = 7.8;
        for (const other of this.champions) {
          if (!other.alive || other.team === champ.team) continue;
          const victimChest = other.body.position.clone().add(new THREE.Vector3(0, 1.05, 0));
          const dist = other.body.position.distanceTo(impactPos);
          if (dist <= blastRadius && (dist < 1.35 || this.physics.hasLineOfSight(blastOrigin, victimChest))) {
            const falloff = 1 - (dist / blastRadius) * 0.45;
            const push = other.body.position.clone().sub(impactPos);
            push.y = 0;
            if (push.lengthSq() < 0.01) push.set(1, 0, 0);
            push.normalize().multiplyScalar(12.8);
            push.y = 7.8;
            this.applyDamage(champ, other, Math.round(1250 * falloff), def.name, true, push, timeSec);
          }
        }
        for (const dummy of this.dummies) {
          const dummyChest = dummy.pos.clone().add(new THREE.Vector3(0, 1.05, 0));
          const dist = dummy.pos.distanceTo(impactPos);
          if (dist <= blastRadius && (dist < 1.35 || this.physics.hasLineOfSight(blastOrigin, dummyChest))) {
            const push = dummy.pos.clone().sub(impactPos).normalize();
            this.damageDummy(champ, dummy, 1250, push, timeSec, true);
          }
        }
        if (champ.isPlayer) {
          this.callbacks.onPlayerShake(0.36);
          this.callbacks.onHitstop(0.045);
        }
      }
    }
  }

  private spawnProjectile(opts: {
    owner: ChampionEntity;
    kind: ActiveProjectile['kind'];
    abilityName: string;
    origin: THREE.Vector3;
    velocity: THREE.Vector3;
    radius: number;
    damage: number;
    splashRadius: number;
    knockback: number;
    maxAge: number;
  }): void {
    const visual = this.vfx.createVolumetricProjectileMesh(opts.radius, opts.kind);
    visual.mesh.position.copy(opts.origin);
    const ribbonColor =
      opts.kind === 'pyroclasm'
        ? 0xff7b29
        : opts.kind === 'supernova'
          ? 0xd946ef
          : opts.kind === 'solar_wave'
            ? 0xfbbf24
            : opts.kind === 'enemy_astral'
              ? 0xf43f5e
              : 0x38bdf8;
    const ribbon = new RibbonTrail(12, ribbonColor, 3.0);
    this.scene.add(ribbon.mesh);

    this.projectiles.push({
      id: this.nextId++,
      ownerId: opts.owner.id,
      team: opts.owner.team,
      kind: opts.kind,
      abilityName: opts.abilityName,
      pos: opts.origin.clone(),
      prevPos: opts.origin.clone(),
      vel: opts.velocity.clone(),
      radius: opts.radius,
      damage: opts.damage,
      splashRadius: opts.splashRadius,
      knockback: opts.knockback,
      age: 0,
      maxAge: opts.maxAge,
      mesh: visual.mesh,
      mat: visual.mat,
      ribbon,
    });
  }

  public stepFixed(
    dt: number,
    timeSec: number,
    aimPointsByChamp: Map<string, THREE.Vector3>,
    listenerPos: THREE.Vector3,
    isSandbox: boolean
  ): void {
    // 1. Update Champions: cooldowns, ability timelines, shields, dashes, out-of-combat Paladins regen!
    for (const c of this.champions) {
      if (!c.alive) {
        c.respawnTimer -= dt;
        if (c.respawnTimer <= 0) {
          this.respawnChampion(c);
        }
        continue;
      }

      // Passive ultimate tick (+1.6%/sec)
      c.ultCharge = Math.min(100, c.ultCharge + dt * 1.6);

      for (const slot of ['lmb', 'rmb', 'q', 'f', 'e'] as AbilitySlot[]) {
        if (c.cooldowns[slot] > 0) {
          c.cooldowns[slot] = Math.max(0, c.cooldowns[slot] - dt);
        }
      }

      if (c.comboResetTimer > 0) {
        c.comboResetTimer -= dt;
        if (c.comboResetTimer <= 0) c.comboIndex = 0;
      }

      // Paladins Out-of-Combat Auto-Regeneration after 4.2s out of combat!
      if (timeSec - c.lastCombatTime > 4.2 && c.hp < c.maxHp) {
        c.hp = Math.min(c.maxHp, c.hp + 195 * dt);
      }

      // Templar Aegis Barrier positioning (hugs raised shield heroically) & shield pool recharge
      if (c.barrierMesh && c.barrierMat) {
        if (c.shieldActive && c.shield > 10 && !c.activeAbility) {
          c.barrierMesh.visible = true;
          const forward = new THREE.Vector3(Math.sin(c.yaw), 0, Math.cos(c.yaw));
          c.barrierMesh.position
            .copy(c.body.position)
            .add(new THREE.Vector3(0, 1.22, 0))
            .addScaledVector(forward, 0.15);
          c.barrierMesh.rotation.y = c.yaw;
          c.barrierMat.uniforms.uTime.value = timeSec;
          c.barrierMat.uniforms.uOpacity.value = 0.55 + 0.4 * (c.shield / Math.max(1, c.maxShield));
          c.shieldRegenDelay = 1.6;
        } else {
          c.barrierMesh.visible = false;
          c.shieldActive = false;
          if (c.shieldRegenDelay > 0) {
            c.shieldRegenDelay -= dt;
          } else if (c.shield < c.maxShield) {
            c.shield = Math.min(c.maxShield, c.shield + 280 * dt);
          }
        }
      }

      // Templar Valiant Charge active bull-rush surge!
      if (c.dashTimer > 0) {
        c.dashTimer -= dt;
        c.body.velocity.x = c.dashDir.x * 23.5;
        c.body.velocity.z = c.dashDir.z * 23.5;
        // Golden sparks streaming off armored pauldrons
        this.vfx.particles.spawn({
          pos: c.body.position.clone().add(new THREE.Vector3((Math.random() - 0.5) * 0.7, 1.2, (Math.random() - 0.5) * 0.7)),
          vel: c.dashDir.clone().multiplyScalar(-4.0).add(new THREE.Vector3(0, 1.2, 0)),
          size: 0.24,
          life: 0.35,
          colorStart: [5.0, 3.6, 0.8],
          colorEnd: [2.2, 0.5, 0.05],
        });

        // Knockback collision check during Valiant Charge
        for (const other of this.champions) {
          if (!other.alive || other.team === c.team || c.dashHitIds.has(other.id)) continue;
          if (other.body.position.distanceTo(c.body.position) < 1.75) {
            c.dashHitIds.add(other.id);
            const push = c.dashDir.clone().multiplyScalar(13.5);
            push.y = 5.5;
            this.applyDamage(c, other, 420, 'Valiant Charge', false, push, timeSec);
            this.audio.play3D('sword_hit', other.body.position, { gain: 0.95 });
            if (c.isPlayer) this.callbacks.onPlayerShake(0.2);
          }
        }
        for (const dummy of this.dummies) {
          if (c.dashHitIds.has(dummy.id)) continue;
          if (dummy.pos.distanceTo(c.body.position) < 1.75) {
            c.dashHitIds.add(dummy.id);
            this.damageDummy(c, dummy, 420, c.dashDir, timeSec);
          }
        }
        // Shatter any Relic Amphorae smashed during Valiant Charge bull-rush!
        this.dynamicProps.checkAndShatterUrnsInRadius(
          c.body.position.clone().add(new THREE.Vector3(0, 0.7, 0)),
          1.35,
          c.dashDir,
          10.5,
          timeSec
        );
      }

      // Advance active ability cast timeline + continuous multi-frame swept blade hitboxes!
      if (c.activeAbility) {
        const def = c.config.abilities[c.activeAbility];
        c.abilityElapsed += dt;
        if (!c.abilityReleased && c.abilityElapsed >= def.releaseTime) {
          c.abilityReleased = true;
          const aimPt = aimPointsByChamp.get(c.id) ?? c.pendingUltTarget;
          this.executeAbilityRelease(c, c.activeAbility, aimPt, timeSec, listenerPos);
        }
        // Continuous blade-swept melee active frames for Dawnbreaker Cleave
        if (c.heroId === 'templar' && c.activeAbility === 'lmb' && c.abilityReleased) {
          const progress = c.abilityElapsed / Math.max(0.01, def.castDuration);
          if (progress >= 0.22 && progress <= 0.64) {
            this.stepSweptMeleeArc(c, progress, timeSec);
          }
        }
        if (c.abilityElapsed >= def.castDuration) {
          c.activeAbility = null;
          c.abilityElapsed = 0;
          c.abilityReleased = false;
        }
      }
      // Note: Exact heel-strike footsteps are now emitted 1:1 by AnalyticalFootIK via emitHeelStrikeFoley()!
    }

    // 2. Step CCD Projectiles!
    this.stepProjectiles(dt, timeSec, listenerPos);

    // 3. Step Persistent Runic Zones (Consecration & Singularity!)
    this.stepZones(dt, timeSec);

    // 4. Step Sandbox Target Dummy Multi-Axis Spring Wobble (Tilt + Twist Torque + Vertical Bounce!)
    for (const d of this.dummies) {
      const k = 112;
      const damp = 9.2;
      d.wobbleVx += (-k * d.wobbleX - damp * d.wobbleVx) * dt;
      d.wobbleVz += (-k * d.wobbleZ - damp * d.wobbleVz) * dt;
      d.wobbleX += d.wobbleVx * dt;
      d.wobbleZ += d.wobbleVz * dt;

      d.twistVy += (-88 * d.twistY - 7.5 * d.twistVy) * dt;
      d.twistY += d.twistVy * dt;

      d.bounceVy += (-180 * d.bounceY - 14 * d.bounceVy) * dt;
      d.bounceY += d.bounceVy * dt;

      d.wobblePivot.rotation.set(d.wobbleZ, d.twistY, -d.wobbleX);
      d.wobblePivot.position.y = 0.16 + Math.max(-0.04, d.bounceY);

      // Compute rolling 3-second DPS window
      const cutoff = timeSec - 3.0;
      while (d.recentDamage.length > 0 && d.recentDamage[0].time < cutoff) {
        d.recentDamage.shift();
      }
      const sum = d.recentDamage.reduce((acc, e) => acc + e.amount, 0);
      d.dps = Math.round(sum / 3.0);
      if (d.hp < d.maxHp && d.recentDamage.length === 0) {
        d.hp = Math.min(d.maxHp, d.hp + 900 * dt);
      }
    }

    // 5. Update Floating Damage Numbers
    for (let i = this.floatingNumbers.length - 1; i >= 0; i--) {
      const fn = this.floatingNumbers[i];
      fn.age += dt;
      fn.worldPos.y += dt * 1.15;
      if (fn.age >= fn.maxAge) {
        this.floatingNumbers.splice(i, 1);
      }
    }

    // 6. Central Sanctum Capture Point Logic (Skirmish Mode)
    if (!isSandbox && !this.matchWinner) {
      let allyOnPoint = 0;
      let enemyOnPoint = 0;
      for (const c of this.champions) {
        if (!c.alive) continue;
        const dx = c.body.position.x;
        const dz = c.body.position.z;
        if (dx * dx + dz * dz <= 6.2 * 6.2) {
          if (c.team === 'ally') allyOnPoint++;
          else if (c.team === 'enemy') enemyOnPoint++;
        }
      }

      if (allyOnPoint > 0 && enemyOnPoint === 0) {
        this.captureProgress = Math.min(100, this.captureProgress + (12 + allyOnPoint * 4) * dt);
      } else if (enemyOnPoint > 0 && allyOnPoint === 0) {
        this.captureProgress = Math.max(-100, this.captureProgress - (12 + enemyOnPoint * 4) * dt);
      }

      if (this.captureProgress >= 100) {
        this.captureOwner = 'ally';
        this.allyScore = Math.min(100, this.allyScore + 10 * dt);
      } else if (this.captureProgress <= -100) {
        this.captureOwner = 'enemy';
        this.enemyScore = Math.min(100, this.enemyScore + 10 * dt);
      } else if (Math.abs(this.captureProgress) < 5) {
        this.captureOwner = 'neutral';
      }

      if (this.allyScore >= 100) this.matchWinner = 'ally';
      else if (this.enemyScore >= 100) this.matchWinner = 'enemy';
    }
  }

  /**
   * Continuous swept 3D blade-arc melee hit resolution across Dawnbreaker's active swing frames.
   * Respects stone-pillar line-of-sight occlusion and clashes with sparks against enemy Aegis shields!
   */
  private stepSweptMeleeArc(champ: ChampionEntity, progress: number, timeSec: number): void {
    const hitStep = champ.meleeComboStep;
    const cleaveDamage = hitStep === 2 ? 440 : 340;
    const defName = champ.config.abilities.lmb.name;

    const forward = new THREE.Vector3(Math.sin(champ.yaw), 0, Math.cos(champ.yaw));
    const attackerChest = champ.body.position.clone().add(new THREE.Vector3(0, 1.25, 0));

    // Swept horizontal blade arc angle synced to current swing progress (alternating L->R, R->L, wide finisher)
    const arcT = THREE.MathUtils.clamp((progress - 0.22) / 0.40, 0, 1);
    const sweepSign = hitStep === 1 ? -1 : 1;
    const sweepAngle = champ.yaw + sweepSign * THREE.MathUtils.lerp(-1.08, 1.08, arcT);
    const sweepTip = attackerChest
      .clone()
      .add(new THREE.Vector3(Math.sin(sweepAngle) * 3.75, hitStep === 2 ? -0.1 : 0.05, Math.cos(sweepAngle) * 3.75));

    // Also sample live animated 3D sword grip-to-tip segment for tight visual parity
    const liveGrip = new THREE.Vector3();
    const liveTip = new THREE.Vector3();
    champ.rig.weaponGripPoint.getWorldPosition(liveGrip);
    champ.rig.weaponTipPoint.getWorldPosition(liveTip);
    // Extend live blade slightly along blade axis to include glowing solar edge
    const bladeAxis = liveTip.clone().sub(liveGrip);
    if (bladeAxis.lengthSq() > 0.04) {
      liveTip.addScaledVector(bladeAxis.normalize(), 0.55);
    }

    // Shatter any Relic Amphorae caught in Dawnbreaker's blade arc!
    const sweepMid = attackerChest.clone().lerp(sweepTip, 0.62);
    this.dynamicProps.checkAndShatterUrnsInRadius(sweepMid, 1.45, forward, hitStep === 2 ? 9.5 : 7.0, timeSec);

    let hitAnyNew = false;

    for (const other of this.champions) {
      if (!other.alive || other.team === champ.team || champ.meleeHitIds.has(other.id)) continue;
      const victimChest = other.body.position.clone().add(new THREE.Vector3(0, other.config.height * 0.55, 0));
      const horizDist = Math.hypot(other.body.position.x - champ.body.position.x, other.body.position.z - champ.body.position.z);
      if (horizDist > 4.15) continue;

      const dSweep = closestPointOnSegment(victimChest, attackerChest, sweepTip).distanceTo(victimChest);
      const dLive = closestPointOnSegment(victimChest, liveGrip, liveTip).distanceTo(victimChest);
      const hitThreshold = other.config.capsuleRadius + 0.72;
      if (Math.min(dSweep, dLive) > hitThreshold) continue;

      // Stone pillar & wall occlusion check: swords cannot cleave straight through solid Citadel columns!
      if (horizDist > 1.1 && !this.physics.hasLineOfSight(attackerChest, victimChest)) continue;

      champ.meleeHitIds.add(other.id);

      // Check directional enemy Aegis Shield clash (flanking behind them still lands full melee damage!)
      if (other.shieldActive && other.shield > 10 && other.barrierMat) {
        const otherFwd = new THREE.Vector3(Math.sin(other.yaw), 0, Math.cos(other.yaw));
        const toAttacker = attackerChest.clone().sub(victimChest);
        toAttacker.y = 0;
        if (toAttacker.lengthSq() > 0.001 && toAttacker.normalize().dot(otherFwd) > 0.37) {
          const clashPos = victimChest.clone().addScaledVector(otherFwd, 1.35);
          this.absorbAegisShieldHit(champ, other, clashPos, cleaveDamage, timeSec);
          // Physical steel-on-shield recoil nudges attacker back & triggers weapon arm clash spring!
          champ.body.velocity.x -= forward.x * 3.4;
          champ.body.velocity.z -= forward.z * 3.4;
          champ.anim.triggerWeaponRecoil(1.35, false);
          if (champ.isPlayer) this.callbacks.onPlayerShake(0.14);
          continue;
        }
      }

      const knockDir = victimChest.clone().sub(attackerChest);
      knockDir.y = 0;
      if (knockDir.lengthSq() < 0.01) knockDir.copy(forward);
      knockDir.normalize().multiplyScalar(hitStep === 2 ? 7.2 : 5.2);
      knockDir.y = hitStep === 2 ? 2.4 : 1.0;

      this.applyDamage(champ, other, cleaveDamage, defName, hitStep === 2, knockDir, timeSec);
      hitAnyNew = true;
    }

    for (const dummy of this.dummies) {
      if (champ.meleeHitIds.has(dummy.id)) continue;
      const dummyChest = dummy.pos.clone().add(new THREE.Vector3(0, 1.05, 0));
      const horizDist = Math.hypot(dummy.pos.x - champ.body.position.x, dummy.pos.z - champ.body.position.z);
      if (horizDist > 4.2) continue;

      const dSweep = closestPointOnSegment(dummyChest, attackerChest, sweepTip).distanceTo(dummyChest);
      const dLive = closestPointOnSegment(dummyChest, liveGrip, liveTip).distanceTo(dummyChest);
      if (Math.min(dSweep, dLive) > 1.15) continue;
      if (horizDist > 1.1 && !this.physics.hasLineOfSight(attackerChest, dummyChest)) continue;

      champ.meleeHitIds.add(dummy.id);
      this.damageDummy(champ, dummy, cleaveDamage, forward, timeSec, hitStep === 2);
      hitAnyNew = true;
    }

    if (hitAnyNew) {
      if (!champ.meleeHitPlayed) {
        champ.meleeHitPlayed = true;
        champ.anim.triggerWeaponRecoil(hitStep === 2 ? 1.25 : 0.85, false);
        this.audio.play3D('sword_hit', champ.body.position, { gain: 0.92 });
        if (champ.isPlayer) {
          this.callbacks.onPlayerShake(hitStep === 2 ? 0.16 : 0.09);
          if (hitStep === 2) this.callbacks.onHitstop(0.032);
        }
      }
    }
  }

  /**
   * True directional frontal-arc curved Aegis Shield intersection test (flankable from behind!).
   */
  private isProjectileBlockedByAegis(defender: ChampionEntity, p: ActiveProjectile): boolean {
    if (!defender.alive || !defender.shieldActive || !defender.barrierMesh || !defender.barrierMat) return false;
    if (defender.shield <= 0) return false;

    const shieldForwardX = Math.sin(defender.yaw);
    const shieldForwardZ = Math.cos(defender.yaw);

    // 1. Incoming direction check: must travel INTO front face of barrier (shots from behind pass straight through!)
    const vLen = Math.hypot(p.vel.x, p.vel.y, p.vel.z);
    if (vLen < 0.001) return false;
    const incomingDot = (p.vel.x * shieldForwardX + p.vel.z * shieldForwardZ) / vLen;
    if (incomingDot > -0.15) return false;

    // 2. Vertical shield height band check
    if (p.pos.y < defender.body.position.y - 0.15 || p.pos.y > defender.body.position.y + 2.48 + p.radius) {
      return false;
    }

    // 3. Curved frontal arc (+/-62 deg) & radial shell intersection around the visual barrier cylinder (R = 2.15m)
    const axisX = defender.barrierMesh.position.x;
    const axisZ = defender.barrierMesh.position.z;
    const toCurX = p.pos.x - axisX;
    const toCurZ = p.pos.z - axisZ;
    const rCur = Math.hypot(toCurX, toCurZ);
    const rPrev = Math.hypot(p.prevPos.x - axisX, p.prevPos.z - axisZ);

    const shellMin = 1.55 - p.radius;
    const shellMax = 2.32 + p.radius;
    const crossesShell = Math.min(rPrev, rCur) <= shellMax && Math.max(rPrev, rCur) >= shellMin;
    if (!crossesShell) return false;

    const cosBearing = (toCurX * shieldForwardX + toCurZ * shieldForwardZ) / Math.max(0.001, rCur);
    return cosBearing >= 0.469; // cos(62 deg)
  }

  private absorbAegisShieldHit(
    attacker: ChampionEntity | null,
    defender: ChampionEntity,
    hitPos: THREE.Vector3,
    damage: number,
    timeSec: number
  ): void {
    if (defender.barrierMat) {
      const hits = defender.barrierMat.uniforms.uHitPoints.value as THREE.Vector4[];
      hits[defender.barrierHitCursor].set(hitPos.x, hitPos.y, hitPos.z, timeSec);
      defender.barrierHitCursor = (defender.barrierHitCursor + 1) % 4;
    }

    const shieldNormal = new THREE.Vector3(Math.sin(defender.yaw), 0.22, Math.cos(defender.yaw)).normalize();
    defender.shield = Math.max(0, defender.shield - damage);
    defender.shieldRegenDelay = 2.2;
    defender.anim.triggerWeaponRecoil(THREE.MathUtils.clamp(damage / 350, 0.55, 1.55), true);

    if (defender.shield <= 0) {
      // Dramatic Aegis Shield Break!
      defender.shieldActive = false;
      defender.shieldRegenDelay = 4.2;
      if (defender.barrierMesh) defender.barrierMesh.visible = false;
      this.audio.play3D('shield_break', hitPos, { gain: 1.0 });
      this.vfx.spawnShockwave(hitPos, 0xfbbf24, 0.35, 3.8, 0.42);
      this.physics.applyRadialBlastImpulse(hitPos, 5.5, 6.5, 0.45, false);
      this.vfx.particles.spawnBurst(hitPos, 48, {
        speedMin: 3.0,
        speedMax: 9.5,
        sizeMin: 0.14,
        sizeMax: 0.36,
        lifeMin: 0.32,
        lifeMax: 0.72,
        upBias: 0.4,
        colorStart: [5.5, 4.2, 1.4],
        colorEnd: [2.4, 0.7, 0.1],
      });
      defender.springs.triggerHitFlinch(0, -1, 1.55);
      if (defender.isPlayer) this.callbacks.onPlayerShake(0.28);
    } else {
      this.audio.play3D('shield_block', hitPos, { gain: 0.92 });
      this.vfx.spawnSpellImpactExplosion(hitPos, 'shield');
      // Reflected sparks spraying off the angled shield normal!
      for (let s = 0; s < 10; s++) {
        this.vfx.particles.spawn({
          pos: hitPos.clone(),
          vel: shieldNormal
            .clone()
            .multiplyScalar(3.5 + Math.random() * 4.5)
            .add(new THREE.Vector3((Math.random() - 0.5) * 4.5, Math.random() * 2.5, (Math.random() - 0.5) * 4.5)),
          size: 0.16,
          life: 0.28,
          colorStart: [5.2, 4.0, 1.2],
          colorEnd: [2.0, 0.6, 0.1],
        });
      }
    }

    if (attacker?.isPlayer) this.callbacks.onPlayerHitConfirm('shield');
    this.spawnFloatingNumber(hitPos, damage, false, false, true);
  }

  private stepProjectiles(dt: number, timeSec: number, listenerPos: THREE.Vector3): void {
    for (let i = this.projectiles.length - 1; i >= 0; i--) {
      const p = this.projectiles[i];
      p.age += dt;
      p.prevPos.copy(p.pos);
      // Realistic ballistic arcs for heavy elemental projectiles
      if (p.kind === 'pyroclasm') {
        p.vel.y -= 5.2 * dt; // Weighted parabolic volcanic arc
      } else if (p.kind === 'supernova') {
        p.vel.y -= 6.5 * dt; // Accelerating falling meteor arc
      }
      p.pos.addScaledVector(p.vel, dt);
      p.mesh.position.copy(p.pos);
      p.mat.uniforms.uTime.value = timeSec;

      if (p.kind === 'solar_wave') {
        p.mesh.lookAt(p.pos.clone().add(p.vel));
      }

      // Push curving projectile ribbon sample
      const sideOff = new THREE.Vector3(0, p.radius * 0.72, 0);
      p.ribbon.pushSample(p.pos.clone().sub(sideOff), p.pos.clone().add(sideOff));

      // Streaming ember/arcane sparks behind heavy spells
      if (p.kind === 'pyroclasm' || p.kind === 'supernova') {
        this.vfx.particles.spawn({
          pos: p.pos.clone(),
          vel: p.vel.clone().multiplyScalar(-0.15).add(new THREE.Vector3((Math.random() - 0.5) * 2.5, (Math.random() - 0.5) * 2.5, (Math.random() - 0.5) * 2.5)),
          size: p.kind === 'supernova' ? 0.55 : 0.34,
          life: 0.32,
          colorStart: p.kind === 'supernova' ? [2.8, 4.2, 6.0] : [5.2, 2.8, 0.6],
          colorEnd: p.kind === 'supernova' ? [2.5, 0.3, 3.4] : [2.0, 0.15, 0.04],
        });
      }

      let exploded = false;
      const owner = this.champions.find((c) => c.id === p.ownerId) ?? null;

      // A. Check True Directional Frontal-Arc Templar Aegis Barrier Interception FIRST!
      for (const c of this.champions) {
        if (c.team === p.team) continue;
        if (this.isProjectileBlockedByAegis(c, p)) {
          this.absorbAegisShieldHit(owner, c, p.pos, p.damage, timeSec);
          exploded = true;
          break;
        }
      }

      // B. Check Direct Champion Hitboxes (Segment vs Capsule!)
      if (!exploded) {
        for (const c of this.champions) {
          if (!c.alive || c.team === p.team) continue;
          const capBot = this.tmpVecA.set(c.body.position.x, c.body.position.y + 0.35, c.body.position.z);
          const capTop = this.tmpVecB.set(c.body.position.x, c.body.position.y + c.config.height - 0.15, c.body.position.z);
          const closest = closestPointOnSegment(p.pos, capBot, capTop);
          const dist = closest.distanceTo(p.pos);
          if (dist <= c.config.capsuleRadius + p.radius + 0.15) {
            const isHeadshot = closest.y > c.body.position.y + c.config.height * 0.74 && p.splashRadius === 0;
            if (p.splashRadius > 0) {
              this.detonateSplash(owner, p, p.pos, timeSec, listenerPos);
            } else if (owner) {
              const dmg = isHeadshot ? Math.round(p.damage * 1.45) : p.damage;
              const knock = p.vel.clone().normalize().multiplyScalar(p.knockback);
              this.applyDamage(owner, c, dmg, p.abilityName, isHeadshot, knock, timeSec);
              this.vfx.spawnSpellImpactExplosion(p.pos, p.kind === 'enemy_astral' ? 'enemy' : 'astral');
            }
            exploded = true;
            break;
          }
        }
      }

      // C. Check Sandbox Target Dummies!
      if (!exploded) {
        for (const d of this.dummies) {
          const capBot = this.tmpVecA.set(d.pos.x, d.pos.y + 0.25, d.pos.z);
          const capTop = this.tmpVecB.set(d.pos.x, d.pos.y + 1.82, d.pos.z);
          const closest = closestPointOnSegment(p.pos, capBot, capTop);
          if (closest.distanceTo(p.pos) <= 0.48 + p.radius) {
            if (p.splashRadius > 0) {
              this.detonateSplash(owner, p, p.pos, timeSec, listenerPos);
            } else if (owner) {
              const isHead = closest.y > d.pos.y + 1.4;
              this.damageDummy(owner, d, isHead ? Math.round(p.damage * 1.45) : p.damage, p.vel.clone().normalize(), timeSec, isHead);
              this.vfx.spawnSpellImpactExplosion(p.pos, 'astral');
            }
            exploded = true;
            break;
          }
        }
      }

      // D. Continuous Collision Detection (CCD) Segment Sweep Against Arena Geometry & Relic Urns!
      if (!exploded) {
        const hitUrns = this.dynamicProps.checkAndShatterUrnsInRadius(
          p.pos,
          p.radius + 0.25,
          p.vel.clone().normalize(),
          p.splashRadius > 0 ? 10.5 : 6.8,
          timeSec
        );
        if (hitUrns > 0) {
          if (p.splashRadius > 0) {
            this.detonateSplash(owner, p, p.pos, timeSec, listenerPos);
          } else {
            this.vfx.spawnSpellImpactExplosion(p.pos, p.kind === 'enemy_astral' ? 'enemy' : 'astral');
          }
          exploded = true;
        } else if (this.physics.sweepWorldSegment(p.prevPos, p.pos, this.tmpVecA, this.tmpNormal)) {
          if (p.splashRadius > 0) {
            this.detonateSplash(owner, p, this.tmpVecA, timeSec, listenerPos);
          } else {
            this.vfx.spawnSpellImpactExplosion(this.tmpVecA, p.kind === 'enemy_astral' ? 'enemy' : 'astral');
            this.dynamicProps.spawnImpactDebris(this.tmpVecA, this.tmpNormal, 3, 2.2, 5.4);
            this.audio.play3D('astral_bolt', this.tmpVecA, { gain: 0.38, pitchBias: 1.35 });
          }
          exploded = true;
        }
      }

      if (exploded || p.age >= p.maxAge) {
        this.scene.remove(p.mesh);
        p.mesh.geometry.dispose();
        p.mat.dispose();
        this.scene.remove(p.ribbon.mesh);
        p.ribbon.dispose();
        this.projectiles.splice(i, 1);
      }
    }
  }

  private detonateSplash(
    owner: ChampionEntity | null,
    p: ActiveProjectile,
    hitPos: THREE.Vector3,
    timeSec: number,
    listenerPos: THREE.Vector3
  ): void {
    const expKind =
      p.kind === 'supernova'
        ? 'supernova'
        : p.kind === 'pyroclasm'
          ? 'pyroclasm'
          : p.kind === 'solar_wave'
            ? 'solar'
            : 'astral';
    this.vfx.spawnSpellImpactExplosion(hitPos, expKind);

    // Blast existing dynamic Rapier bodies FIRST, then erupt fresh masonry rubble & shatter courtyard amphorae!
    const debrisCount = p.kind === 'supernova' ? 18 : p.kind === 'pyroclasm' ? 10 : 5;
    const peakBlast = p.kind === 'supernova' ? 14.5 : p.kind === 'pyroclasm' ? 9.5 : 6.0;
    this.physics.applyRadialBlastImpulse(hitPos, p.splashRadius + 2.2, peakBlast, 0.68, true);
    this.dynamicProps.spawnImpactDebris(
      hitPos,
      new THREE.Vector3(0, 1, 0),
      debrisCount,
      p.kind === 'supernova' ? 4.2 : 2.8,
      p.kind === 'supernova' ? 10.2 : 7.2
    );
    this.dynamicProps.checkAndShatterUrnsInRadius(
      hitPos,
      p.splashRadius * 0.95,
      new THREE.Vector3(0, 1, 0),
      peakBlast * 0.8,
      timeSec
    );

    const occ = !this.physics.hasLineOfSight(listenerPos, hitPos);
    if (p.kind === 'supernova') {
      this.audio.play3D('supernova_impact', hitPos, { gain: 1.0, occluded: occ });
      if (owner?.isPlayer) {
        this.callbacks.onPlayerShake(0.38);
        this.callbacks.onHitstop(0.048);
      }
    } else if (p.kind === 'pyroclasm') {
      this.audio.play3D('pyroclasm_boom', hitPos, { gain: 0.95, occluded: occ });
      if (owner?.isPlayer) this.callbacks.onPlayerShake(0.2);
    }

    if (!owner) return;
    // Lift blast LOS probe slightly off floor so bevels/stairs don't falsely block open blasts, while stone columns DO!
    const blastOrigin = hitPos.clone().add(new THREE.Vector3(0, 0.42, 0));

    for (const c of this.champions) {
      if (!c.alive || c.team === p.team) continue;
      const center = c.body.position.clone().add(new THREE.Vector3(0, 1.05, 0));
      const dist = center.distanceTo(hitPos);
      if (dist <= p.splashRadius && (dist < 1.35 || this.physics.hasLineOfSight(blastOrigin, center))) {
        const falloff = 1 - (dist / p.splashRadius) * 0.42;
        const push = center.sub(hitPos);
        push.y = Math.max(0.35, push.y);
        push.normalize().multiplyScalar(p.knockback * falloff);
        this.applyDamage(owner, c, Math.round(p.damage * falloff), p.abilityName, p.kind === 'supernova', push, timeSec);
      }
    }
    for (const d of this.dummies) {
      const center = d.pos.clone().add(new THREE.Vector3(0, 1.05, 0));
      const dist = center.distanceTo(hitPos);
      if (dist <= p.splashRadius && (dist < 1.35 || this.physics.hasLineOfSight(blastOrigin, center))) {
        const falloff = 1 - (dist / p.splashRadius) * 0.35;
        this.damageDummy(owner, d, Math.round(p.damage * falloff), center.sub(hitPos).normalize(), timeSec, p.kind === 'supernova');
      }
    }
  }

  private stepZones(dt: number, timeSec: number): void {
    for (let i = this.zones.length - 1; i >= 0; i--) {
      const z = this.zones[i];
      z.age += dt;
      z.tickTimer -= dt;
      const owner = this.champions.find((c) => c.id === z.ownerId) ?? null;

      // Singularity continuous 3D gravity vortex: pulls champions AND lifts/swirls rubble, weapons, ragdolls & capes!
      if (z.kind === 'singularity') {
        this.physics.applyVortexForceField(z.pos, z.radius + 1.8, 16.5, 11.5, 11.0, dt);
        for (const c of this.champions) {
          if (!c.alive || c.team === z.team) continue;
          const toCenter = z.pos.clone().sub(c.body.position);
          toCenter.y = 0;
          const dist = toCenter.length();
          if (dist < z.radius && dist > 0.65) {
            toCenter.normalize();
            const massScale = c.config.knockbackResist * (80 / Math.max(40, c.config.massKg));
            c.body.velocity.x += toCenter.x * 16.5 * massScale * dt;
            c.body.velocity.z += toCenter.z * 16.5 * massScale * dt;
          }
        }
      }

      if (z.tickTimer <= 0) {
        z.tickTimer = 0.45;
        if (z.kind === 'consecration') {
          for (const c of this.champions) {
            if (!c.alive) continue;
            if (c.body.position.distanceTo(z.pos) <= z.radius) {
              if (c.team === z.team) {
                const heal = Math.min(c.maxHp - c.hp, 155);
                if (heal > 1) {
                  c.hp += heal;
                  this.spawnFloatingNumber(c.body.position.clone().add(new THREE.Vector3(0, 2.0, 0)), Math.round(heal), false, true, false);
                }
              } else if (owner) {
                this.applyDamage(owner, c, 115, 'Consecrated Sun-Ring', false, new THREE.Vector3(), timeSec);
              }
            }
          }
          if (owner) {
            for (const d of this.dummies) {
              if (d.pos.distanceTo(z.pos) <= z.radius) {
                this.damageDummy(owner, d, 115, new THREE.Vector3(0, 0, 1), timeSec);
              }
            }
          }
        } else if (z.kind === 'singularity' && owner) {
          for (const c of this.champions) {
            if (!c.alive || c.team === z.team) continue;
            if (c.body.position.distanceTo(z.pos) <= z.radius) {
              this.applyDamage(owner, c, 125, 'Aether Singularity', false, new THREE.Vector3(), timeSec);
            }
          }
          for (const d of this.dummies) {
            if (d.pos.distanceTo(z.pos) <= z.radius) {
              this.damageDummy(owner, d, 125, new THREE.Vector3(0, 0, 1), timeSec);
            }
          }
        }
      }

      if (z.age >= z.maxAge) {
        this.zones.splice(i, 1);
      }
    }
  }

  private applyDamage(
    attacker: ChampionEntity,
    victim: ChampionEntity,
    amount: number,
    abilityName: string,
    isCrit: boolean,
    knockbackWorld: THREE.Vector3,
    timeSec: number
  ): void {
    if (!victim.alive || amount <= 0) return;
    victim.lastCombatTime = timeSec;
    attacker.lastCombatTime = timeSec;

    victim.hp = Math.max(0, victim.hp - amount);
    attacker.damageDealt += amount;
    // Charge attacker ultimate from damage dealt + slight charge for victim
    attacker.ultCharge = Math.min(100, attacker.ultCharge + amount * 0.016);
    victim.ultCharge = Math.min(100, victim.ultCharge + amount * 0.005);

    // Apply mass-weighted physical knockback impulse (heavy armored Vaelor resists much more than agile Lyra!)
    const massScale = victim.config.knockbackResist * (80 / Math.max(40, victim.config.massKg));
    const scaledKnock = new THREE.Vector3(
      knockbackWorld.x * massScale,
      knockbackWorld.y * Math.sqrt(massScale),
      knockbackWorld.z * massScale
    );
    victim.body.velocity.add(scaledKnock);
    if (scaledKnock.y > 1.6) victim.body.grounded = false;

    // Trigger directional spine hit-flinch spring in victim's local frame!
    const invQ = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), -victim.resolvedRootYaw);
    const localHit = scaledKnock.clone().applyQuaternion(invQ);
    if (localHit.lengthSq() < 0.01) localHit.set(0, 0, -1);
    localHit.normalize();
    victim.springs.triggerHitFlinch(localHit.x, localHit.z, isCrit ? 1.45 : 0.9);

    this.spawnFloatingNumber(
      victim.body.position.clone().add(new THREE.Vector3((Math.random() - 0.5) * 0.45, victim.config.height + 0.15, 0)),
      amount,
      isCrit,
      false,
      false
    );

    if (victim.isPlayer) {
      this.callbacks.onPlayerDamaged();
      this.callbacks.onPlayerShake(isCrit ? 0.18 : 0.09);
    }

    if (victim.hp <= 0) {
      victim.alive = false;
      victim.respawnTimer = 4.5;
      victim.deaths++;
      victim.shieldActive = false;
      if (victim.barrierMesh) victim.barrierMesh.visible = false;
      victim.weaponTrail.clear();

      // Seamless live-pose handoff into true 11-body Rapier3D articulated ragdoll + physical dropped weapons!
      this.ragdolls.activateRagdoll({
        champId: victim.id,
        heroId: victim.heroId,
        rig: victim.rig,
        massKg: victim.config.massKg,
        linearVelWorld: victim.body.velocity.clone(),
        lethalImpulseWorld: scaledKnock.clone(),
        isHeadshot: isCrit,
      });
      attacker.kills++;

      this.killFeed.unshift({
        id: this.nextId++,
        killerName: attacker.displayName,
        killerTeam: attacker.team,
        victimName: victim.displayName,
        victimTeam: victim.team,
        abilityName,
        timestamp: timeSec,
      });
      if (this.killFeed.length > 5) this.killFeed.pop();

      if (attacker.isPlayer) {
        this.callbacks.onPlayerHitConfirm('kill');
        this.audio.playUI('elim_chime', 0.65);
      }
    } else if (attacker.isPlayer) {
      this.callbacks.onPlayerHitConfirm(isCrit ? 'crit' : 'normal');
      this.audio.playUI(isCrit ? 'crit_confirm' : 'hit_confirm', isCrit ? 0.56 : 0.42);
    }
  }

  private damageDummy(
    attacker: ChampionEntity,
    dummy: TrainingDummyEntity,
    amount: number,
    hitDir: THREE.Vector3,
    timeSec: number,
    isCrit = false
  ): void {
    dummy.hp -= amount;
    if (dummy.hp <= 0) dummy.hp = dummy.maxHp;
    dummy.recentDamage.push({ time: timeSec, amount });
    const mult = isCrit ? 1.45 : 1.0;
    dummy.wobbleVx += hitDir.x * 7.6 * mult;
    dummy.wobbleVz += hitDir.z * 7.6 * mult;
    dummy.twistVy += (hitDir.x * 0.7 - hitDir.z * 0.4) * 9.5 * mult;
    dummy.bounceVy += (isCrit ? 1.15 : 0.55);
    attacker.damageDealt += amount;
    attacker.ultCharge = Math.min(100, attacker.ultCharge + amount * 0.025);

    this.spawnFloatingNumber(
      dummy.pos.clone().add(new THREE.Vector3((Math.random() - 0.5) * 0.4, 2.0, 0)),
      amount,
      isCrit,
      false,
      false
    );
    if (attacker.isPlayer) {
      this.callbacks.onPlayerHitConfirm(isCrit ? 'crit' : 'normal');
      this.audio.playUI(isCrit ? 'crit_confirm' : 'hit_confirm', isCrit ? 0.56 : 0.44);
    }
  }

  private spawnFloatingNumber(
    worldPos: THREE.Vector3,
    value: number,
    isCrit: boolean,
    isHeal: boolean,
    isShield: boolean
  ): void {
    if (this.floatingNumbers.length > 36) {
      this.floatingNumbers.shift();
    }
    this.floatingNumbers.push({
      id: this.nextId++,
      worldPos,
      value,
      isCrit,
      isHeal,
      isShield,
      age: 0,
      maxAge: isCrit ? 1.05 : 0.85,
    });
  }

  public getAbilityRuntimeStates(champ: ChampionEntity): Record<AbilitySlot, AbilityRuntimeState> {
    const out = {} as Record<AbilitySlot, AbilityRuntimeState>;
    for (const slot of ['lmb', 'rmb', 'q', 'f', 'e'] as AbilitySlot[]) {
      const def = champ.config.abilities[slot];
      const rem = champ.cooldowns[slot];
      const ready = def.isUltimate
        ? champ.ultCharge >= 100 || this.zeroCooldownMode
        : rem <= 0.01 && (slot !== 'rmb' || champ.heroId !== 'templar' || champ.shield > 30);
      out[slot] = {
        cooldownRemaining: rem,
        maxCooldown: def.cooldown,
        active:
          champ.activeAbility === slot ||
          (slot === 'rmb' && champ.heroId === 'templar' && champ.shieldActive),
        ready,
      };
    }
    return out;
  }

  public collectUnitPlates(playerId: string): UnitPlateData[] {
    const plates: UnitPlateData[] = [];
    for (const c of this.champions) {
      if (c.id === playerId) continue;
      plates.push({
        id: c.id,
        name: `${c.displayName} · ${c.config.role}`,
        team: c.team,
        worldPos: c.body.position.clone().add(new THREE.Vector3(0, c.config.height + 0.34, 0)),
        hp: c.hp,
        maxHp: c.maxHp,
        shield: c.shield,
        maxShield: c.maxShield,
        alive: c.alive,
        isDummy: false,
      });
    }
    for (const d of this.dummies) {
      plates.push({
        id: d.id,
        name: d.name,
        team: 'neutral',
        worldPos: d.pos.clone().add(new THREE.Vector3(0, 2.08, 0)),
        hp: d.hp,
        maxHp: d.maxHp,
        shield: 0,
        maxShield: 0,
        alive: true,
        isDummy: true,
        dps: d.dps,
      });
    }
    return plates;
  }
}

function closestPointOnSegment(p: THREE.Vector3, a: THREE.Vector3, b: THREE.Vector3): THREE.Vector3 {
  const ab = b.clone().sub(a);
  const lenSq = ab.lengthSq();
  if (lenSq < 0.00001) return a.clone();
  const t = THREE.MathUtils.clamp(p.clone().sub(a).dot(ab) / lenSq, 0, 1);
  return a.clone().addScaledVector(ab, t);
}
