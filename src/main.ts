import * as THREE from 'three';
import './styles/hud.css';
import { SpatialSoundEngine } from './audio/soundEngine';
import { BONE, preloadHeroModels } from './characters/heroRig';
import { measureHingeFlexionX, measureTwistY } from './characters/jointConstraints';
import { InputManager } from './engine/input';
import { createAAARenderer } from './engine/renderer';
import { AIDirector } from './gameplay/aiDirector';
import { ChampionEntity, CombatSystem } from './gameplay/combatSystem';
import { createPBRMaterialPack } from './materials/pbrForge';
import { PhysicsDebugOverlay } from './physics/physicsDebug';
import { OTSCameraRig, PhysicsWorld } from './physics/physicsWorld';
import { AbilitySlot, HeroId, HudSnapshot, MatchMode, MinimapEntity } from './types/game';
import { NeoDarkHUD } from './ui/hud';
import { VFXManager } from './vfx/vfxManager';
import { buildCitadelArena } from './world/citadelArena';
import { preloadEnvironmentModels } from './world/envAssets';

declare global {
  interface Window {
    __AAA_RENDERER__?: THREE.WebGLRenderer;
    __AAA_READY__?: boolean;
    __AAA_DEBUG_CAMERA__?: {
      camera: THREE.PerspectiveCamera;
      setPose: (pos: [number, number, number], lookAt: [number, number, number], name?: string) => void;
      clear: () => void;
      swapHero: (heroId: HeroId) => void;
      setMode: (mode: MatchMode) => void;
      triggerShowcaseCast: (slot: AbilitySlot) => void;
      setPhysicsDebug: (enabled: boolean) => void;
      teleportPlayer: (x: number, y: number, z: number, yaw?: number) => void;
      setPlayerYaw: (yaw: number) => void;
      setSyntheticKey: (code: string, down: boolean) => void;
      triggerTestElimination: (targetId?: string, pos?: [number, number, number]) => void;
      respawnAll: () => void;
      triggerTestUrnBlast: (urnIndex?: number) => [number, number, number];
      triggerTestVortexAt: (x: number, y: number, z: number) => void;
      stepSimulationTicks: (ticks: number) => void;
      getPhysicsTelemetry: () => {
        rapierWasmActive: boolean;
        dynamicBodyCount: number;
        boneCount: number;
        locoState: string;
        stridePhase: number;
        playerPos: [number, number, number];
        playerAimYaw: number;
        playerRootYaw: number;
        playerAimYawDelta: number;
        playerTurningInPlace: boolean;
        leftFootY: number;
        rightFootY: number;
        leftFootWorld: [number, number, number];
        rightFootWorld: [number, number, number];
        leftFootStance: number;
        rightFootStance: number;
        leftFootLocked: boolean;
        rightFootLocked: boolean;
        pelvisDrop: number;
        kneeAngleL: number;
        kneeAngleR: number;
        elbowAngleL: number;
        elbowAngleR: number;
        upperArmAngleR: number;
        cumulativeSpineYaw: number;
        twistMagSum: number;
        minClothClearance: number;
        heelStrikesCount: number;
        ragdoll: ReturnType<CombatSystem['ragdolls']['getTelemetry']>;
        props: ReturnType<CombatSystem['dynamicProps']['getStats']>;
      };
    };
  }
}

async function bootAethergard(): Promise<void> {
  window.__AAA_READY__ = false;

  const canvas = document.getElementById('game-canvas') as HTMLCanvasElement;
  const hudRoot = document.getElementById('hud-root') as HTMLElement;

  // 1. HDR Renderer, Golden-Hour Sky HDRI IBL, 3-Point Shadows & Selective Bloom
  const gfx = createAAARenderer(canvas);
  window.__AAA_RENDERER__ = gfx.renderer;

  // 2. Load 1K Hand-Painted PBR Materials + All 20 Sculpted Hero & Environment GLBs in parallel!
  const materials = createPBRMaterialPack(gfx.renderer);
  const [envModels] = await Promise.all([
    preloadEnvironmentModels(gfx.renderer),
    preloadHeroModels(gfx.renderer),
  ]);

  // 3. Assemble GPU-Instanced Sculpted Sunlit Citadel Arena & Initialize 60 Hz Rapier3D Physics World
  const arena = buildCitadelArena(materials, envModels);
  gfx.scene.add(arena.group);
  const physics = await PhysicsWorld.create(arena.boxColliders, arena.collisionMesh);

  // 4. Initialize GPU Soft Particles, Volumetric VFX Manager, Studio 3D HRTF Audio & Opt-In Physics Debug
  const vfx = new VFXManager(gfx.scene, arena.brazierPositions);
  const audio = new SpatialSoundEngine();
  void audio.preloadAudio();
  const otsCam = new OTSCameraRig();
  const physicsDebug = new PhysicsDebugOverlay(gfx.scene);

  // Combat feedback state
  let hitConfirmType: HudSnapshot['hitConfirmType'] = 'none';
  let hitConfirmAge = 99;
  let damageFlashAlpha = 0;
  let hitstopTimer = 0;
  let matchMode: MatchMode = 'skirmish';
  let inspectMode = false;
  let playerHeelStrikeCount = 0;

  const combat = new CombatSystem(gfx.scene, physics, materials, vfx, audio, {
    onPlayerShake: (amt) => otsCam.addShake(amt),
    onPlayerRecoil: (pitchKickRad) => otsCam.addRecoil(pitchKickRad),
    onPlayerHitConfirm: (kind) => {
      hitConfirmType = kind;
      hitConfirmAge = 0;
    },
    onPlayerDamaged: () => {
      damageFlashAlpha = Math.min(1.0, damageFlashAlpha + 0.65);
    },
    onHitstop: (dur) => {
      hitstopTimer = Math.max(hitstopTimer, dur);
    },
  });

  const aiDirector = new AIDirector();

  // Spawn Player cleanly in the open sunlit central plaza with unobstructed sightline to the Sanctum Dais!
  const playerStartPos = new THREE.Vector3(
    0,
    physics.sampleGroundHeight(0, 12.6) + 0.05,
    12.6
  );
  const player = combat.spawnChampion({
    id: 'player',
    displayName: 'LYRA',
    isPlayer: true,
    team: 'ally',
    heroId: 'aetherweaver',
    spawnPos: playerStartPos,
    yaw: Math.PI,
  });

  // Spawn Ally Sunforged Templar Vanguard & 2 Enemy Dominion Champions (Templar + Aetherweaver)
  combat.spawnChampion({
    id: 'ally_templar',
    displayName: 'SEREN',
    isPlayer: false,
    team: 'ally',
    heroId: 'templar',
    spawnPos: new THREE.Vector3(-4.2, physics.sampleGroundHeight(-4.2, 8.8) + 0.05, 8.8),
    yaw: Math.PI,
  });

  combat.spawnChampion({
    id: 'enemy_templar',
    displayName: 'MALAKOR',
    isPlayer: false,
    team: 'enemy',
    heroId: 'templar',
    spawnPos: new THREE.Vector3(2.8, physics.sampleGroundHeight(2.8, -8.5) + 0.05, -8.5),
    yaw: 0,
  });

  combat.spawnChampion({
    id: 'enemy_mage',
    displayName: 'VEXIA',
    isPlayer: false,
    team: 'enemy',
    heroId: 'aetherweaver',
    spawnPos: new THREE.Vector3(-3.8, physics.sampleGroundHeight(-3.8, -11.5) + 0.05, -11.5),
    yaw: 0,
  });

  const selectHeroByIndex = (idx: 0 | 1) => {
    const targetHero: HeroId = idx === 0 ? 'aetherweaver' : 'templar';
    combat.swapChampionHero(player, targetHero);
  };

  const setMatchMode = (nextMode: MatchMode) => {
    matchMode = nextMode;
    if (matchMode === 'sandbox') {
      combat.spawnSandboxDummies();
      combat.zeroCooldownMode = true;
      player.ultCharge = 100;
      player.hp = player.maxHp;
      player.shield = player.maxShield;
    } else {
      combat.clearDummies();
      combat.zeroCooldownMode = false;
    }
  };

  const toggleMode = () => {
    setMatchMode(matchMode === 'skirmish' ? 'sandbox' : 'skirmish');
  };

  let input: InputManager;

  const toggleInspect = () => {
    inspectMode = !inspectMode;
    input.setInspectMode(inspectMode);
    if (inspectMode) {
      input.state.inspectOrbitYaw = player.yaw + 0.42;
      input.state.inspectOrbitPitch = 0.14;
      input.state.inspectZoom = 2.95;
    }
  };

  const toggleZeroCooldown = () => {
    combat.zeroCooldownMode = !combat.zeroCooldownMode;
    if (combat.zeroCooldownMode) {
      player.ultCharge = 100;
    }
  };

  const triggerShowcaseSpell = (slot: AbilitySlot) => {
    const forward = new THREE.Vector3(Math.sin(player.yaw), 0, Math.cos(player.yaw));
    const aimPt = player.body.position.clone().add(new THREE.Vector3(0, 1.35, 0)).addScaledVector(forward, 12);
    if (player.heroId === 'templar' && slot === 'rmb') {
      player.shieldActive = !player.shieldActive;
      if (player.shieldActive) audio.play3D('shield_raise', player.body.position, { gain: 0.8 });
      return;
    }
    const prevZero = combat.zeroCooldownMode;
    combat.zeroCooldownMode = true;
    player.ultCharge = 100;
    combat.tryTriggerAbility(player, slot, aimPt, forward, simTime);
    combat.zeroCooldownMode = prevZero;
  };

  input = new InputManager(canvas, {
    onSwapHero: selectHeroByIndex,
    onToggleMode: toggleMode,
    onToggleInspect: toggleInspect,
    onToggleZeroCooldown: toggleZeroCooldown,
    onTogglePhysicsDebug: () => {
      physicsDebug.toggle();
    },
    onResetDummies: () => {
      if (matchMode === 'sandbox') combat.spawnSandboxDummies();
    },
    onAudioUnlock: () => audio.unlock(),
  });

  const hud = new NeoDarkHUD(
    hudRoot,
    arena.minimapRects,
    arena.bounds.halfWidth + 1.8,
    arena.bounds.halfDepth + 1.8,
    {
      onSelectHero: selectHeroByIndex,
      onToggleMode: toggleMode,
      onToggleInspect: toggleInspect,
      onToggleZeroCooldown: toggleZeroCooldown,
      onPreviewSpell: triggerShowcaseSpell,
      onRequestPlay: () => input.requestPointerLock(),
      onRematch: () => combat.resetMatch(),
    }
  );

  // Expose Automated Stage 7 Visual Critic, Physics/IK Telemetry & Debug Camera Hooks
  window.__AAA_DEBUG_CAMERA__ = {
    camera: gfx.camera,
    setPose: (pos, lookAt, name) => {
      hud.setDebugAuditMode(true);
      const hp = player.body.position;
      const sinY = Math.sin(player.yaw);
      const cosY = Math.cos(player.yaw);
      const rightX = -cosY;
      const rightZ = sinY;

      if (name === 'front') {
        // Heroic Front 3/4 Portrait of Active Hero Armor, Pauldrons, Staff/Blade & Sunlit Citadel!
        otsCam.setDebugOverride(
          [hp.x + sinY * 2.95 + rightX * 0.85, hp.y + 1.48, hp.z + cosY * 2.95 + rightZ * 0.85],
          [hp.x, hp.y + 1.05, hp.z]
        );
      } else if (name === 'iso') {
        // Monumental Elevated Isometric Citadel Courtyard, Staircases, Capture Dais & Battling Champions!
        otsCam.setDebugOverride([17.5, 13.5, 19.5], [0, 1.2, -1.0]);
      } else if (name === 'close') {
        // Tight PBR Armor Filigree, Pauldron Crest, Visor/Hood & Emissive Crystal Close-Up!
        otsCam.setDebugOverride(
          [hp.x + sinY * 1.48 + rightX * 0.45, hp.y + 1.54, hp.z + cosY * 1.48 + rightZ * 0.45],
          [hp.x, hp.y + 1.38, hp.z]
        );
      } else {
        otsCam.setDebugOverride(pos, lookAt);
      }
    },
    clear: () => {
      hud.setDebugAuditMode(false);
      otsCam.setDebugOverride(null);
    },
    swapHero: (heroId) => combat.swapChampionHero(player, heroId),
    setMode: (mode) => setMatchMode(mode),
    triggerShowcaseCast: (slot) => triggerShowcaseSpell(slot),
    setPhysicsDebug: (enabled) => physicsDebug.setEnabled(enabled),
    teleportPlayer: (x, y, z, yaw) => {
      const groundY = Number.isFinite(y) ? y : physics.sampleGroundHeight(x, z, 8);
      physics.teleportAgent(player.body, new THREE.Vector3(x, groundY, z));
      player.rig.rootGroup.position.copy(player.body.position);
      if (yaw !== undefined) {
        input.state.yaw = yaw;
        player.yaw = yaw;
        player.resolvedRootYaw = yaw;
        player.rig.rootGroup.rotation.y = yaw;
        player.anim.syncYawImmediate(yaw);
      }
      player.footIK.resetLocks();
      player.springs.resetClothToRig(player.rig);
    },
    setPlayerYaw: (yaw) => {
      input.state.yaw = yaw;
      player.yaw = yaw;
    },
    setSyntheticKey: (code, down) => {
      input.setSyntheticKey(code, down);
    },
    triggerTestElimination: (targetId = 'enemy_templar', pos) => {
      const victim = combat.champions.find((c) => c.id === targetId) ?? combat.champions[2];
      if (!victim) return;
      if (pos) {
        const py = Number.isFinite(pos[1]) ? pos[1] : physics.sampleGroundHeight(pos[0], pos[2], 8);
        physics.teleportAgent(victim.body, new THREE.Vector3(pos[0], py, pos[2]));
        victim.rig.rootGroup.position.copy(victim.body.position);
        victim.rig.rootGroup.updateMatrixWorld(true);
      }
      combat.triggerDeterministicElimination(player, victim, new THREE.Vector3(-7.5, 4.8, 6.2), simTime, false);
    },
    respawnAll: () => {
      combat.resetMatch();
    },
    triggerTestUrnBlast: (urnIndex = 0) => {
      const u = combat.dynamicProps.urns[urnIndex] ?? combat.dynamicProps.urns[0];
      const origin = u.pos.clone().add(new THREE.Vector3(0.15, 0.45, 0.15));
      vfx.spawnSpellImpactExplosion(origin, 'pyroclasm');
      physics.applyRadialBlastImpulse(origin, 7.0, 10.0, 0.65, false);
      combat.dynamicProps.spawnImpactDebris(origin, new THREE.Vector3(0, 1, 0), 12, 3.0, 7.2);
      combat.dynamicProps.checkAndShatterUrnsInRadius(origin, 2.5, new THREE.Vector3(0, 1, 0), 7.8, simTime);
      return [origin.x, origin.y, origin.z];
    },
    triggerTestVortexAt: (x, y, z) => {
      const groundY = physics.sampleGroundHeight(x, z, y + 4);
      const zonePos = new THREE.Vector3(x, groundY, z);
      combat.zones.push({
        id: Math.floor(Math.random() * 99999) + 1000,
        ownerId: player.id,
        team: player.team,
        kind: 'singularity',
        pos: zonePos,
        radius: 5.2,
        age: 0,
        maxAge: 3.6,
        tickTimer: 0.2,
      });
      vfx.spawnRunicSigil(zonePos, 5.2, 3.6, 0xa855f7, 0x38bdf8, true);
    },
    stepSimulationTicks: (ticks) => {
      const count = Math.max(1, Math.min(360, Math.round(ticks)));
      for (let i = 0; i < count; i++) {
        stepSimulation(FIXED_DT);
        combat.dynamicProps.stepAndSync(FIXED_DT, simTime);
        combat.ragdolls.syncAll(FIXED_DT, simTime);
        for (const champ of combat.champions) {
          updateCharacterVisuals(champ, 1.0, FIXED_DT);
        }
        vfx.update(FIXED_DT, simTime);
      }
      physicsDebug.update(combat.champions, physics);
    },
    getPhysicsTelemetry: () => {
      const b = player.rig.bones;
      const twistIndices = [
        BONE.UPPERARM_TWIST_L,
        BONE.LOWERARM_TWIST_L,
        BONE.UPPERARM_TWIST_R,
        BONE.LOWERARM_TWIST_R,
        BONE.THIGH_TWIST_L,
        BONE.THIGH_TWIST_R,
      ];
      let twistMagSum = 0;
      for (const ti of twistIndices) {
        if (b[ti]) {
          twistMagSum += 2 * Math.acos(Math.min(1, Math.abs(b[ti].quaternion.w)));
        }
      }
      const spineYaw =
        measureTwistY(b[BONE.SPINE_1].quaternion) +
        measureTwistY(b[BONE.SPINE_2].quaternion) +
        measureTwistY(b[BONE.SPINE_3].quaternion);

      return {
        rapierWasmActive: physics.world !== null,
        dynamicBodyCount: physics.getDynamicBodyCount(),
        boneCount: b.length,
        locoState: player.locoState,
        stridePhase: player.stridePhase,
        playerPos: [player.body.position.x, player.body.position.y, player.body.position.z],
        playerAimYaw: player.yaw,
        playerRootYaw: player.resolvedRootYaw,
        playerAimYawDelta: player.aimYawDelta,
        playerTurningInPlace: player.isTurningInPlace,
        leftFootY: player.footIK.lastResult.leftFootWorld.y,
        rightFootY: player.footIK.lastResult.rightFootWorld.y,
        leftFootWorld: [
          player.footIK.lastResult.leftFootWorld.x,
          player.footIK.lastResult.leftFootWorld.y,
          player.footIK.lastResult.leftFootWorld.z,
        ],
        rightFootWorld: [
          player.footIK.lastResult.rightFootWorld.x,
          player.footIK.lastResult.rightFootWorld.y,
          player.footIK.lastResult.rightFootWorld.z,
        ],
        leftFootStance: player.leftFootStance,
        rightFootStance: player.rightFootStance,
        leftFootLocked: player.footIK.lastResult.leftLocked,
        rightFootLocked: player.footIK.lastResult.rightLocked,
        pelvisDrop: player.footIK.lastResult.pelvisDrop,
        kneeAngleL: measureHingeFlexionX(b[BONE.CALF_L].quaternion),
        kneeAngleR: measureHingeFlexionX(b[BONE.CALF_R].quaternion),
        elbowAngleL: measureHingeFlexionX(b[BONE.LOWERARM_L].quaternion),
        elbowAngleR: measureHingeFlexionX(b[BONE.LOWERARM_R].quaternion),
        upperArmAngleR: measureHingeFlexionX(b[BONE.UPPERARM_R].quaternion),
        cumulativeSpineYaw: spineYaw,
        twistMagSum,
        minClothClearance: player.springs.minCapsuleClearance,
        heelStrikesCount: playerHeelStrikeCount,
        ragdoll: combat.ragdolls.getTelemetry(),
        props: combat.dynamicProps.getStats(),
      };
    },
  };

  window.addEventListener('resize', () => gfx.resize());

  // =========================================================================
  // LOCKED 60 HZ DETERMINISTIC SIMULATION LOOP + ALPHA VISUAL INTERPOLATION
  // =========================================================================
  const FIXED_DT = 1 / 60;
  const MAX_FRAME_DT = 0.1;
  let accumulator = 0;
  let simTime = 0;
  let lastMs = performance.now();
  let smoothedFps = 60;

  const aimPointsMap = new Map<string, THREE.Vector3>();
  const tmpGripWorld = new THREE.Vector3();
  const tmpTipWorld = new THREE.Vector3();
  const tmpInterpPos = new THREE.Vector3();

  // Warm up one initial camera pose before signaling ready
  otsCam.update(gfx.camera, player.body.position, input.state.yaw, input.state.pitch, arena.collisionMesh, FIXED_DT, {
    inspectMode,
    inspectYaw: input.state.inspectOrbitYaw,
    inspectPitch: input.state.inspectOrbitPitch,
    inspectZoom: input.state.inspectZoom,
    isDashing: false,
    isShielding: false,
    isUltimate: false,
    heroHeight: player.config.height,
  });

  window.__AAA_READY__ = true;

  function stepSimulation(dt: number): void {
    simTime += dt;
    physics.snapshotPrevious();
    input.update(dt);

    for (const c of combat.champions) {
      c.prevYaw = c.yaw;
    }

    // 1. Player Control & Paladins Abilities
    if (player.alive) {
      if (!inspectMode) {
        player.yaw = input.state.yaw;
        player.aimPitch = input.state.pitch;
      }

      const sinY = Math.sin(player.yaw);
      const cosY = Math.cos(player.yaw);
      // Forward = (sinY, 0, cosY), Right = (-cosY, 0, sinY)
      let wishX = sinY * input.state.forward - cosY * input.state.right;
      let wishZ = cosY * input.state.forward + sinY * input.state.right;
      const wishLen = Math.hypot(wishX, wishZ);
      if (wishLen > 1) {
        wishX /= wishLen;
        wishZ /= wishLen;
      }

      // Templar Hold-RMB Aegis Barrier
      const prevShield = player.shieldActive;
      if (player.heroId === 'templar' && !inspectMode) {
        player.shieldActive = input.state.rmb && player.shield > 30 && !player.activeAbility;
        if (player.shieldActive && !prevShield) {
          audio.play3D('shield_raise', player.body.position, { gain: 0.78 });
        }
      }

      // Realistic directional movement scaling: 100% forward, ~86% strafe, ~72% backpedal + optional Alt slow-walk!
      let dirSpeedScale = 1.0;
      if (input.state.forward < 0) {
        dirSpeedScale = player.config.backpedalScale;
      } else if (input.state.right !== 0 && input.state.forward === 0) {
        dirSpeedScale = player.config.strafeScale;
      } else if (input.state.right !== 0 && input.state.forward > 0) {
        dirSpeedScale = 0.5 * (1.0 + player.config.strafeScale);
      }

      const walkScale = input.state.walk ? 0.29 : 1.0;
      const sprintMult =
        !input.state.walk &&
        input.state.sprint &&
        input.state.forward > 0 &&
        !player.shieldActive &&
        !player.activeAbility
          ? player.config.sprintMultiplier
          : 1.0;
      const speedCap =
        player.config.moveSpeed * dirSpeedScale * walkScale * sprintMult * (player.shieldActive ? 0.65 : 1.0);

      player.wishDirX = player.dashTimer > 0 ? player.dashDir.x : wishX;
      player.wishDirZ = player.dashTimer > 0 ? player.dashDir.z : wishZ;
      player.isWalking = input.state.walk;

      const moveRes = physics.stepAgent(
        player.body,
        player.wishDirX,
        player.wishDirZ,
        player.dashTimer > 0 ? 23.5 : speedCap,
        input.state.jumpQueued && !inspectMode,
        player.config.jumpSpeed,
        dt,
        {
          groundAccel: player.config.groundAccel,
          groundDecel: player.config.groundDecel,
          airAccel: player.config.airAccel,
          ignoreLandingDrag: player.dashTimer > 0,
        }
      );
      if (moveRes.jumped) {
        input.consumeJump();
        audio.play3D('jump_effort', player.body.position, {
          gain: 0.48,
          pitchBias: player.heroId === 'templar' ? 0.88 : 1.12,
        });
      }
      if (moveRes.landed) {
        const landIntensity = THREE.MathUtils.clamp(moveRes.landSpeed / 12.5, 0.2, 1.0);
        audio.play3D(player.heroId === 'templar' ? 'land_plate' : 'land_boot', player.body.position, {
          gain: 0.4 + landIntensity * 0.44,
        });
        otsCam.triggerLandingDip(landIntensity * (player.heroId === 'templar' ? 1.12 : 0.84));
        if (moveRes.landSpeed > 5.0) {
          vfx.particles.spawnBurst(player.body.position.clone().add(new THREE.Vector3(0, 0.12, 0)), 14, {
            speedMin: 1.0,
            speedMax: 3.4,
            sizeMin: 0.14,
            sizeMax: 0.34,
            lifeMin: 0.25,
            lifeMax: 0.55,
            spreadRadius: 0.35,
            upBias: 0.35,
            gravity: -2.2,
            colorStart: [0.85, 0.78, 0.68],
            colorEnd: [0.45, 0.42, 0.38],
          });
        }
      }

      // Compute exact 3D crosshair aim convergence point
      const aimTarget = inspectMode
        ? player.body.position
            .clone()
            .add(new THREE.Vector3(0, 1.35, 0))
            .add(new THREE.Vector3(sinY * 14, 0, cosY * 14))
        : otsCam.computeAimConvergencePoint(gfx.camera, arena.collisionMesh, 78);
      aimPointsMap.set(player.id, aimTarget);

      if (!inspectMode) {
        const moveVec = new THREE.Vector3(wishX, 0, wishZ);
        if (input.state.e) combat.tryTriggerAbility(player, 'e', aimTarget, moveVec, simTime);
        else if (input.state.f) combat.tryTriggerAbility(player, 'f', aimTarget, moveVec, simTime);
        else if (input.state.q) combat.tryTriggerAbility(player, 'q', aimTarget, moveVec, simTime);
        else if (input.state.rmb && player.heroId === 'aetherweaver') {
          combat.tryTriggerAbility(player, 'rmb', aimTarget, moveVec, simTime);
        } else if (input.state.lmb) {
          combat.tryTriggerAbility(player, 'lmb', aimTarget, moveVec, simTime);
        }
      }
    }
    input.clearEdgeTriggers();

    // 2. Step AI Bot Champions
    aiDirector.stepBots(combat, physics, dt, simTime, matchMode === 'sandbox', aimPointsMap);

    // 3. Mass-Weighted Solid Champion-vs-Champion & Champion-vs-Dummy Capsule Separation
    physics.resolveAgentCollisions(
      combat.champions,
      combat.dummies.map((d) => ({ pos: d.pos, radius: 0.48, height: 1.92 }))
    );

    // 4. Step Rapier3D World (Dynamic Ragdolls, Debris, Force Fields) & Combat Resolution
    physics.stepWorld(dt);
    combat.stepFixed(dt, simTime, aimPointsMap, gfx.camera.position, matchMode === 'sandbox');
  }

  function updateCharacterVisuals(champ: ChampionEntity, alpha: number, frameDt: number): void {
    // Eliminated champion with active 11-body Rapier3D ragdoll: ragdolls.syncAll() owns body bones,
    // while Verlet cloth continues draping physically over stone stairs & reacting to blasts/vortices!
    if (!champ.alive && combat.ragdolls.isActive(champ.id)) {
      champ.springs.update(champ.rig, frameDt, simTime, 0, 0, 0, 0, {
        heroId: champ.heroId,
        isDead: true,
        physics,
        worldVx: 0,
        worldVz: 0,
      });
      champ.weaponTrail.decay();
      return;
    }

    // Interpolated render position (zero 60Hz jitter on 120/144Hz monitors!)
    tmpInterpPos.lerpVectors(champ.body.prevPosition, champ.body.position, alpha);
    champ.rig.rootGroup.position.copy(tmpInterpPos);

    const activeDur = champ.activeAbility
      ? champ.config.abilities[champ.activeAbility].castDuration
      : 1;
    const abilityProgress = champ.activeAbility ? champ.abilityElapsed / Math.max(0.01, activeDur) : 0;

    // Layer 1: v5.0 Biomechanical 33-Bone Gait, Start/Stop/Pivot, 2-Step Turn-in-Place & C1 Inertializer!
    const animOut = champ.anim.update(champ.rig, {
      dt: frameDt,
      timeSec: simTime,
      heroId: champ.heroId,
      massKg: champ.config.massKg,
      worldVx: champ.body.velocity.x,
      worldVy: champ.body.velocity.y,
      worldVz: champ.body.velocity.z,
      worldAx: champ.body.acceleration.x,
      worldAz: champ.body.acceleration.z,
      wishDirX: champ.wishDirX,
      wishDirZ: champ.wishDirZ,
      isWalking: champ.isWalking,
      maxSpeed: champ.config.moveSpeed,
      grounded: champ.body.grounded,
      aimYaw: champ.yaw,
      aimPitch: champ.aimPitch,
      aimWorldPoint: aimPointsMap.get(champ.id),
      heroWorldPos: tmpInterpPos,
      activeAbility: champ.activeAbility,
      abilityProgress,
      comboIndex: champ.comboIndex,
      shieldActive: champ.shieldActive,
      isDashing: champ.dashTimer > 0,
      isDead: !champ.alive,
      landImpact: champ.body.landImpact,
    });

    champ.resolvedRootYaw = animOut.resolvedRootYaw;
    champ.aimYawDelta = animOut.aimYawDelta;
    champ.isTurningInPlace = animOut.isTurningInPlace;
    champ.stridePhase = animOut.stridePhase;
    champ.locoState = animOut.locoState;
    champ.leftFootStance = animOut.leftFootStance;
    champ.rightFootStance = animOut.rightFootStance;
    champ.rig.rootGroup.rotation.y = animOut.resolvedRootYaw;

    // Layer 2: True 3D Two-Bone Pole-Vector Foot IK with Roll Preservation & Soft-Leash Foot Locking!
    if (champ.alive) {
      const ikRes = champ.footIK.solve(
        champ.rig,
        arena.collisionMesh,
        champ.body.grounded,
        animOut.leftFootStance,
        animOut.rightFootStance,
        frameDt,
        {
          timeSec: simTime,
          moveSpeedNorm: animOut.moveSpeedNorm,
          isTurningInPlace: animOut.isTurningInPlace,
          isDashing: champ.dashTimer > 0,
          leftFootFlat: animOut.leftFootFlat,
          rightFootFlat: animOut.rightFootFlat,
        }
      );
      if (ikRes.leftHeelStrike) {
        if (champ.isPlayer) playerHeelStrikeCount++;
        combat.emitHeelStrikeFoley(champ, ikRes.leftFootWorld, gfx.camera.position);
      }
      if (ikRes.rightHeelStrike) {
        if (champ.isPlayer) playerHeelStrikeCount++;
        combat.emitHeelStrikeFoley(champ, ikRes.rightFootWorld, gfx.camera.position);
      }
    }

    // Project world velocity into resolved lower-body frame (+Z fwd, +X left) for secondary gear & cloth inertia
    const sinR = Math.sin(animOut.resolvedRootYaw);
    const cosR = Math.cos(animOut.resolvedRootYaw);
    const vxWorld = champ.body.velocity.x;
    const vzWorld = champ.body.velocity.z;
    const localVz = vxWorld * sinR + vzWorld * cosR;
    const localVx = vxWorld * cosR - vzWorld * sinR;
    const yawRate = (champ.yaw - champ.prevYaw) / Math.max(frameDt, 0.008);

    // Layer 3: World-Space Verlet/PBD Cloth with 6 Live Body Capsules (Torso/Pelvis/Thighs/Calves) & Force Fields
    const gearSway = champ.springs.update(
      champ.rig,
      frameDt,
      simTime,
      localVx,
      champ.body.velocity.y,
      localVz,
      yawRate,
      {
        heroId: champ.heroId,
        isDead: !champ.alive,
        physics,
        worldVx: vxWorld,
        worldVz: vzWorld,
      }
    );

    // Layer 4: Physics-Lagged Arcane Crystals / Astrolabe Halo / Clavicle-Mounted Pauldron Wings
    champ.rig.updateAccents(simTime, animOut.isCasting, champ.shieldActive, gearSway);

    // Layer 5: Velocity-Gated Weapon Blade / Staff Ribbon Trail
    champ.rig.rootGroup.updateMatrixWorld(true);
    if (animOut.isWeaponTrailActive && champ.alive) {
      champ.rig.weaponGripPoint.getWorldPosition(tmpGripWorld);
      champ.rig.weaponTipPoint.getWorldPosition(tmpTipWorld);
      champ.weaponTrail.pushSample(tmpGripWorld, tmpTipWorld);
    } else {
      champ.weaponTrail.decay();
    }
  }

  function animate(nowMs: number): void {
    requestAnimationFrame(animate);

    const rawDt = Math.min(Math.max((nowMs - lastMs) / 1000, 0.001), MAX_FRAME_DT);
    lastMs = nowMs;
    smoothedFps = smoothedFps * 0.92 + (1 / rawDt) * 0.08;

    // Tactile micro-hitstop on heavy crits & ultimates (briefly slows time for punchy weight!)
    let effectiveDt = rawDt;
    if (hitstopTimer > 0) {
      hitstopTimer = Math.max(0, hitstopTimer - rawDt);
      effectiveDt = rawDt * 0.14;
    }

    accumulator += effectiveDt;
    let substeps = 0;
    while (accumulator >= FIXED_DT && substeps < 5) {
      stepSimulation(FIXED_DT);
      accumulator -= FIXED_DT;
      substeps++;
    }

    const alpha = Math.min(1, accumulator / FIXED_DT);

    // Sync Rapier3D dynamic debris, shatterable amphora shards & 11-body articulated ragdolls!
    combat.dynamicProps.stepAndSync(rawDt, simTime);
    combat.ragdolls.syncAll(rawDt, simTime);

    // Update character skeletons, 3D Foot IK, Verlet capes, and weapon ribbons
    for (const champ of combat.champions) {
      updateCharacterVisuals(champ, alpha, rawDt);
    }

    // Update opt-in P-key Physics & IK Debug Visualizer (0 draw calls when disabled)
    physicsDebug.update(combat.champions, physics);

    // Update OTS / Inspect / Debug Camera with 1:1 displacement-locked stride bob & subtle strafe banking
    const playerRenderPos = new THREE.Vector3().lerpVectors(
      player.body.prevPosition,
      player.body.position,
      alpha
    );
    const pSinY = Math.sin(player.yaw);
    const pCosY = Math.cos(player.yaw);
    const playerHorizSpeed = Math.hypot(player.body.velocity.x, player.body.velocity.z);
    // Character-local right speed (+right = (-cosY, 0, sinY))
    const playerRightVel = -player.body.velocity.x * pCosY + player.body.velocity.z * pSinY;

    otsCam.update(
      gfx.camera,
      playerRenderPos,
      input.state.yaw,
      input.state.pitch,
      arena.collisionMesh,
      rawDt,
      {
        inspectMode,
        inspectYaw: input.state.inspectOrbitYaw,
        inspectPitch: input.state.inspectOrbitPitch,
        inspectZoom: input.state.inspectZoom,
        isDashing: player.dashTimer > 0,
        isShielding: player.shieldActive,
        isUltimate: player.activeAbility === 'e',
        heroHeight: player.config.height,
        horizSpeed: playerHorizSpeed,
        maxSpeed: player.config.moveSpeed,
        localStrafeVel: playerRightVel,
        grounded: player.body.grounded,
        stridePhase: player.stridePhase,
      }
    );

    // Update Arena Sky, Shadows, Banners, Capture Ring, Volumetric VFX & 3D HRTF Audio Listener
    gfx.updateSky(simTime, playerRenderPos);
    arena.update(simTime, combat.captureOwner, combat.captureProgress);
    vfx.update(rawDt, simTime);
    audio.syncListener(gfx.camera);

    // Decay screen hit indicators
    hitConfirmAge += rawDt;
    damageFlashAlpha = Math.max(0, damageFlashAlpha - rawDt * 2.4);
    gfx.setDamageFlash(damageFlashAlpha);

    // Render HDR ACES Filmic Frame!
    gfx.render();

    // Update Event-Isolated NeoDark HUD
    const minimapEntities: MinimapEntity[] = [
      ...combat.champions.map((c) => ({
        id: c.id,
        x: c.body.position.x,
        z: c.body.position.z,
        yaw: c.yaw,
        team: c.team,
        isPlayer: c.isPlayer,
        alive: c.alive,
      })),
      ...combat.dummies.map((d) => ({
        id: d.id,
        x: d.pos.x,
        z: d.pos.z,
        yaw: 0,
        team: 'neutral' as const,
        isPlayer: false,
        isDummy: true,
        alive: true,
      })),
    ];

    const snap: HudSnapshot = {
      mode: matchMode,
      heroId: player.heroId,
      heroName: player.config.name,
      heroTitle: player.config.title,
      hp: player.hp,
      maxHp: player.maxHp,
      shield: player.shield,
      maxShield: player.maxShield,
      ultCharge: player.ultCharge,
      alive: player.alive,
      respawnTimer: player.respawnTimer,
      zeroCooldown: combat.zeroCooldownMode,
      inspectMode,
      pointerLocked: input.state.pointerLocked,
      outOfCombatRegen: simTime - player.lastCombatTime > 4.2 && player.hp < player.maxHp,
      abilities: combat.getAbilityRuntimeStates(player),
      captureProgress: combat.captureProgress,
      captureOwner: combat.captureOwner,
      allyScore: combat.allyScore,
      enemyScore: combat.enemyScore,
      matchWinner: combat.matchWinner,
      hitConfirmType,
      hitConfirmAge,
      damageFlashAlpha,
      fps: smoothedFps,
      drawCalls: gfx.renderer.info.render.calls,
      triangles: gfx.renderer.info.render.triangles,
      playerX: player.body.position.x,
      playerZ: player.body.position.z,
      cameraYaw: input.state.yaw,
      minimapEntities,
      killFeed: combat.killFeed,
      kills: player.kills,
      deaths: player.deaths,
      damageDealt: player.damageDealt,
    };

    hud.update(
      snap,
      gfx.camera,
      combat.collectUnitPlates(player.id),
      combat.floatingNumbers,
      arena.bounds.halfWidth + 1.8,
      arena.bounds.halfDepth + 1.8,
      rawDt
    );
  }

  requestAnimationFrame(animate);
}

bootAethergard().catch((err) => {
  console.error('[Aethergard Boot Failure]', err);
});
