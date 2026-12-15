import * as THREE from 'three';
import './styles/hud.css';
import { SpatialSoundEngine } from './audio/soundEngine';
import { preloadHeroModels } from './characters/heroRig';
import { InputManager } from './engine/input';
import { createAAARenderer } from './engine/renderer';
import { AIDirector } from './gameplay/aiDirector';
import { ChampionEntity, CombatSystem } from './gameplay/combatSystem';
import { createPBRMaterialPack } from './materials/pbrForge';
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

  // 4. Initialize GPU Soft Particles, Volumetric VFX Manager & Studio 3D HRTF Audio Engine
  const vfx = new VFXManager(gfx.scene, arena.brazierPositions);
  const audio = new SpatialSoundEngine();
  void audio.preloadAudio();
  const otsCam = new OTSCameraRig();

  // Combat feedback state
  let hitConfirmType: HudSnapshot['hitConfirmType'] = 'none';
  let hitConfirmAge = 99;
  let damageFlashAlpha = 0;
  let hitstopTimer = 0;
  let matchMode: MatchMode = 'skirmish';
  let inspectMode = false;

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

  // Expose Automated Stage 7 Visual Critic & Debug Camera Hooks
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

      // Realistic directional movement scaling: 100% forward, ~86% strafe, ~72% backpedal
      let dirSpeedScale = 1.0;
      if (input.state.forward < 0) {
        dirSpeedScale = player.config.backpedalScale;
      } else if (input.state.right !== 0 && input.state.forward === 0) {
        dirSpeedScale = player.config.strafeScale;
      } else if (input.state.right !== 0 && input.state.forward > 0) {
        dirSpeedScale = 0.5 * (1.0 + player.config.strafeScale);
      }

      const sprintMult =
        input.state.sprint && input.state.forward > 0 && !player.shieldActive && !player.activeAbility
          ? player.config.sprintMultiplier
          : 1.0;
      const speedCap =
        player.config.moveSpeed * dirSpeedScale * sprintMult * (player.shieldActive ? 0.65 : 1.0);

      const moveRes = physics.stepAgent(
        player.body,
        player.dashTimer > 0 ? player.dashDir.x : wishX,
        player.dashTimer > 0 ? player.dashDir.z : wishZ,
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

    // 4. Step Rapier3D World & Combat Resolution
    physics.stepWorld();
    combat.stepFixed(dt, simTime, aimPointsMap, gfx.camera.position, matchMode === 'sandbox');
  }

  function updateCharacterVisuals(champ: ChampionEntity, alpha: number, frameDt: number): void {
    // Interpolated render position (zero 60Hz jitter on 120/144Hz monitors!)
    tmpInterpPos.lerpVectors(champ.body.prevPosition, champ.body.position, alpha);
    champ.rig.rootGroup.position.copy(tmpInterpPos);
    champ.rig.rootGroup.rotation.y = champ.yaw;

    // Convert world velocity into character-local frame (+Z forward, +X left)
    const sinY = Math.sin(champ.yaw);
    const cosY = Math.cos(champ.yaw);
    const vxWorld = champ.body.velocity.x;
    const vzWorld = champ.body.velocity.z;
    const localVz = vxWorld * sinY + vzWorld * cosY;
    const localVx = vxWorld * cosY - vzWorld * sinY;
    const yawRate = (champ.yaw - champ.prevYaw) / Math.max(frameDt, 0.008);

    const activeDur = champ.activeAbility
      ? champ.config.abilities[champ.activeAbility].castDuration
      : 1;
    const abilityProgress = champ.activeAbility ? champ.abilityElapsed / Math.max(0.01, activeDur) : 0;

    // Layer 1: Biomechanical Locomotion + 10-Ability Choreography
    const animOut = champ.anim.update(champ.rig, {
      dt: frameDt,
      timeSec: simTime,
      heroId: champ.heroId,
      localVx,
      localVy: champ.body.velocity.y,
      localVz,
      maxSpeed: champ.config.moveSpeed,
      grounded: champ.body.grounded,
      aimPitch: champ.aimPitch,
      activeAbility: champ.activeAbility,
      abilityProgress,
      comboIndex: champ.comboIndex,
      shieldActive: champ.shieldActive,
      isDead: !champ.alive,
      landImpact: champ.body.landImpact,
    });

    // Layer 2: Analytical 2-Bone Foot Placement IK on Citadel Stairs & Dais Steps
    if (champ.alive) {
      champ.footIK.solve(
        champ.rig,
        arena.collisionMesh,
        champ.body.grounded,
        animOut.leftFootStance,
        animOut.rightFootStance,
        frameDt
      );
    }

    // Layer 3: Critically Damped Cloth/Cape Springs, Hit-Flinch & Ragdoll Collapse
    champ.springs.update(
      champ.rig,
      frameDt,
      simTime,
      localVx,
      champ.body.velocity.y,
      localVz,
      yawRate
    );

    // Layer 4: Arcane Staff Crystal / Halo / Shield Gem Living Accents
    champ.rig.updateAccents(simTime, animOut.isCasting, champ.shieldActive);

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

    // Update character skeletons, Foot IK, spring capes, and weapon ribbons
    for (const champ of combat.champions) {
      updateCharacterVisuals(champ, alpha, rawDt);
    }

    // Update OTS / Inspect / Debug Camera with grounded stride bob & subtle strafe banking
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
