#!/usr/bin/env node
const fs = require('fs');
const path = require('path');

function loadBrowserDriver() {
  for (const pkg of ['playwright', 'playwright-core', 'puppeteer']) {
    try {
      return { name: pkg, lib: require(pkg) };
    } catch (_) {}
  }
  throw new Error('No headless browser driver found.');
}

async function runPhysicsAnimVerification({ url, outDir }) {
  const driver = loadBrowserDriver();
  const executablePath = fs.existsSync('/usr/bin/google-chrome') ? '/usr/bin/google-chrome' : undefined;
  fs.mkdirSync(outDir, { recursive: true });

  const browser = await driver.lib.chromium.launch({
    headless: true,
    executablePath,
    args: [
      '--no-sandbox',
      '--disable-setuid-sandbox',
      '--disable-dev-shm-usage',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-unsafe-swiftshader',
    ],
  });

  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
    const runtimeErrors = [];
    page.on('pageerror', (err) => runtimeErrors.push(`PageError: ${err.message}`));
    page.on('console', (msg) => {
      if (msg.type() === 'error' || /THREE\.WebGLProgram: Shader Error/i.test(msg.text())) {
        runtimeErrors.push(`ConsoleError: ${msg.text()}`);
      }
    });

    await page.goto(url, { waitUntil: 'load', timeout: 45000 });
    await page.evaluate(async () => {
      const deadline = performance.now() + 20000;
      while (window.__AAA_READY__ !== true && performance.now() < deadline) {
        await new Promise((r) => setTimeout(r, 100));
      }
      for (let i = 0; i < 6; i++) {
        await new Promise((r) => requestAnimationFrame(r));
      }
    });

    const results = await page.evaluate(async () => {
      const api = window.__AAA_DEBUG_CAMERA__;
      api.setMode('sandbox');
      api.respawnAll();
      api.swapHero('templar');
      api.stepSimulationTicks(20);

      const report = {};

      // 1. Rapier3D WASM Active Check
      const t0 = api.getPhysicsTelemetry();
      report.rapierWasmActive = t0.rapierWasmActive;

      // 2. 33-Bone Anatomical Rig & Active Twist-Bone Articulation Check (Both Heroes!)
      const templarBones = t0.boneCount;
      api.triggerShowcaseCast('lmb');
      let templarPeakTwist = 0;
      for (let f = 0; f < 24; f++) {
        api.stepSimulationTicks(1);
        templarPeakTwist = Math.max(templarPeakTwist, api.getPhysicsTelemetry().twistMagSum);
      }
      api.swapHero('aetherweaver');
      api.stepSimulationTicks(12);
      const mageBones = api.getPhysicsTelemetry().boneCount;
      api.triggerShowcaseCast('rmb');
      let magePeakTwist = 0;
      for (let f = 0; f < 24; f++) {
        api.stepSimulationTicks(1);
        magePeakTwist = Math.max(magePeakTwist, api.getPhysicsTelemetry().twistMagSum);
      }
      report.rig33AndTwist = {
        templarBones,
        mageBones,
        templarPeakTwist: Number(templarPeakTwist.toFixed(4)),
        magePeakTwist: Number(magePeakTwist.toFixed(4)),
        passed: templarBones === 33 && mageBones === 33 && templarPeakTwist > 0.2 && magePeakTwist > 0.2,
      };

      // Switch back to Templar for Staircase & Turn-in-Place checks
      api.swapHero('templar');
      api.stepSimulationTicks(12);

      // 3. Staircase 3D Pole-Vector Foot IK Check (East South staircase: x=17.85, steps run z=7.5..13.66!)
      api.teleportPlayer(17.85, NaN, 10.6, Math.PI * 0.5);
      api.stepSimulationTicks(32);
      const tStair = api.getPhysicsTelemetry();
      const footDiffY = Math.abs(tStair.leftFootY - tStair.rightFootY);
      report.stairFootIK = {
        leftFootY: Number(tStair.leftFootY.toFixed(4)),
        rightFootY: Number(tStair.rightFootY.toFixed(4)),
        footDiffY: Number(footDiffY.toFixed(4)),
        pelvisDrop: Number(tStair.pelvisDrop.toFixed(4)),
        leftLocked: tStair.leftFootLocked,
        rightLocked: tStair.rightFootLocked,
        passed: footDiffY >= 0.12 && tStair.pelvisDrop < -0.01 && (tStair.leftFootLocked || tStair.rightFootLocked),
      };

      // 4. Turn-in-Place Decoupling & 2-Step Completion Check
      const wrap = (a) => {
        let r = a;
        while (r > Math.PI) r -= Math.PI * 2;
        while (r < -Math.PI) r += Math.PI * 2;
        return r;
      };
      api.teleportPlayer(0, NaN, 12.2, Math.PI);
      api.stepSimulationTicks(14);
      const tBeforeTurn = api.getPhysicsTelemetry();
      api.setPlayerYaw(Math.PI + 0.61); // +35 deg (< 52 deg threshold)
      api.stepSimulationTicks(18);
      const tSmallTurn = api.getPhysicsTelemetry();
      const smallRootDrift = Math.abs(wrap(tSmallTurn.playerRootYaw - tBeforeTurn.playerRootYaw));

      api.setPlayerYaw(Math.PI + 1.32); // +75.6 deg (> 52 deg threshold)
      api.stepSimulationTicks(6);
      const tMidPivot = api.getPhysicsTelemetry();
      api.stepSimulationTicks(34);
      const tAfterPivot = api.getPhysicsTelemetry();
      const postPivotErr = Math.abs(wrap(tAfterPivot.playerAimYaw - tAfterPivot.playerRootYaw));
      report.turnInPlace = {
        smallRootDrift: Number(smallRootDrift.toFixed(4)),
        smallAimYawDelta: Number(tSmallTurn.playerAimYawDelta.toFixed(4)),
        midPivotActive: tMidPivot.playerTurningInPlace,
        postPivotErr: Number(postPivotErr.toFixed(4)),
        passed:
          smallRootDrift < 0.05 &&
          Math.abs(tSmallTurn.playerAimYawDelta) > 0.45 &&
          tMidPivot.playerTurningInPlace === true &&
          postPivotErr < 0.08,
      };

      // 5. Multi-Mode Locomotion Foot-Skating & Stride-Lock Check (Walk / Run / Sprint / Strafe / Backpedal)
      const measureModeSlip = (keys, ticks) => {
        api.teleportPlayer(0, NaN, 11.5, Math.PI);
        api.stepSimulationTicks(10);
        for (const k of keys) api.setSyntheticKey(k, true);
        let slipSum = 0;
        let slipSamples = 0;
        let prevL = null;
        let prevR = null;
        let prevLockedL = false;
        let prevLockedR = false;
        let seenStates = new Set();

        for (let f = 0; f < ticks; f++) {
          api.stepSimulationTicks(1);
          const tc = api.getPhysicsTelemetry();
          seenStates.add(tc.locoState);
          if (f >= 12) {
            if (tc.leftFootLocked && prevLockedL && tc.leftFootStance > 0.85 && prevL) {
              slipSum += Math.hypot(tc.leftFootWorld[0] - prevL[0], tc.leftFootWorld[2] - prevL[2]);
              slipSamples++;
            }
            if (tc.rightFootLocked && prevLockedR && tc.rightFootStance > 0.85 && prevR) {
              slipSum += Math.hypot(tc.rightFootWorld[0] - prevR[0], tc.rightFootWorld[2] - prevR[2]);
              slipSamples++;
            }
          }
          prevL = tc.leftFootWorld;
          prevR = tc.rightFootWorld;
          prevLockedL = tc.leftFootLocked;
          prevLockedR = tc.rightFootLocked;
        }
        for (const k of keys) api.setSyntheticKey(k, false);
        api.stepSimulationTicks(12);
        return {
          avgPerTickSlipM: Number((slipSamples > 0 ? slipSum / slipSamples : 0).toFixed(4)),
          samples: slipSamples,
          states: Array.from(seenStates),
        };
      };

      const walkSlip = measureModeSlip(['AltLeft', 'KeyW'], 58);
      const runSlip = measureModeSlip(['KeyW'], 58);
      const sprintSlip = measureModeSlip(['ShiftLeft', 'KeyW'], 58);
      const strafeSlip = measureModeSlip(['KeyD'], 52);
      const backSlip = measureModeSlip(['KeyS'], 52);

      report.footSkatingAndModes = {
        walk: walkSlip,
        run: runSlip,
        sprint: sprintSlip,
        strafe: strafeSlip,
        backpedal: backSlip,
        passed:
          walkSlip.samples >= 10 &&
          walkSlip.avgPerTickSlipM < 0.015 &&
          runSlip.samples >= 6 &&
          runSlip.avgPerTickSlipM < 0.032 &&
          sprintSlip.avgPerTickSlipM < 0.042 &&
          strafeSlip.avgPerTickSlipM < 0.032 &&
          backSlip.avgPerTickSlipM < 0.030,
      };

      // 6. Anatomical Joint ROM & Anti-A-Pose-Snap Audit across BOTH Heroes & ALL Abilities!
      let minKnee = 99;
      let maxKnee = -99;
      let maxSpineYaw = 0;
      let maxArmJumpPerTick = 0;

      const auditAbilities = (heroId, slots) => {
        api.swapHero(heroId);
        api.teleportPlayer(0, NaN, 10.0, Math.PI);
        api.stepSimulationTicks(12);
        for (const slot of slots) {
          api.triggerShowcaseCast(slot);
          let prevArm = api.getPhysicsTelemetry().upperArmAngleR;
          for (let f = 0; f < 40; f++) {
            api.stepSimulationTicks(1);
            const tc = api.getPhysicsTelemetry();
            minKnee = Math.min(minKnee, tc.kneeAngleL, tc.kneeAngleR);
            maxKnee = Math.max(maxKnee, tc.kneeAngleL, tc.kneeAngleR);
            maxSpineYaw = Math.max(maxSpineYaw, Math.abs(tc.cumulativeSpineYaw));
            const jump = Math.abs(tc.upperArmAngleR - prevArm);
            if (jump > maxArmJumpPerTick) maxArmJumpPerTick = jump;
            prevArm = tc.upperArmAngleR;
          }
          api.stepSimulationTicks(10);
        }
      };

      auditAbilities('templar', ['lmb', 'lmb', 'lmb', 'q', 'f', 'e']);
      auditAbilities('aetherweaver', ['lmb', 'lmb', 'rmb', 'q', 'f', 'e']);

      report.anatomicalROMAndSmoothness = {
        minKneeRad: Number(minKnee.toFixed(4)),
        maxKneeRad: Number(maxKnee.toFixed(4)),
        maxCumulativeSpineYawRad: Number(maxSpineYaw.toFixed(4)),
        maxArmJumpPerTickRad: Number(maxArmJumpPerTick.toFixed(4)),
        passed:
          minKnee >= -0.02 &&
          maxKnee <= 2.58 &&
          maxSpineYaw <= 1.08 &&
          maxArmJumpPerTick <= 0.55,
      };

      // 7. 6-Capsule Verlet Cloth Backpedal Anti-Clipping + Exact Heel-Strike Event Check
      api.swapHero('templar');
      api.teleportPlayer(0, NaN, 11.0, Math.PI);
      api.stepSimulationTicks(10);
      const strikesBefore = api.getPhysicsTelemetry().heelStrikesCount;
      api.setSyntheticKey('KeyS', true);
      let minClearanceSeen = 1.0;
      for (let f = 0; f < 64; f++) {
        api.stepSimulationTicks(1);
        const tc = api.getPhysicsTelemetry();
        if (tc.minClothClearance < minClearanceSeen) minClearanceSeen = tc.minClothClearance;
      }
      api.setSyntheticKey('KeyS', false);
      api.stepSimulationTicks(10);
      const strikesAfter = api.getPhysicsTelemetry().heelStrikesCount;
      report.verletClothAndFootsteps = {
        minClothClearance: Number(minClearanceSeen.toFixed(4)),
        heelStrikesFired: strikesAfter - strikesBefore,
        passed: minClearanceSeen >= -0.008 && strikesAfter - strikesBefore >= 2,
      };

      // 8. True 11-Body Rapier3D Articulated Ragdoll + Anatomical Limit Check + Zero-Leak Respawn!
      api.teleportPlayer(0, NaN, 8.0, Math.PI);
      const bodiesBeforeRagdoll = api.getPhysicsTelemetry().dynamicBodyCount;
      api.triggerTestElimination('enemy_templar', [-17.5, NaN, 8.2]);
      api.stepSimulationTicks(2);
      const tRagStart = api.getPhysicsTelemetry();

      let ragMinKnee = 99;
      let ragMaxElbow = -99;
      for (let f = 0; f < 75; f++) {
        api.stepSimulationTicks(1);
        const ja = api.getPhysicsTelemetry().ragdoll.sampleJointAngles;
        if (ja) {
          ragMinKnee = Math.min(ragMinKnee, ja.kneeL, ja.kneeR);
          ragMaxElbow = Math.max(ragMaxElbow, ja.elbowL, ja.elbowR);
        }
      }
      const tRagSettled = api.getPhysicsTelemetry();

      let pelvisDisp = 0;
      if (tRagStart.ragdoll.samplePelvisPos && tRagSettled.ragdoll.samplePelvisPos) {
        const a = tRagStart.ragdoll.samplePelvisPos;
        const b = tRagSettled.ragdoll.samplePelvisPos;
        pelvisDisp = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      }

      api.respawnAll();
      api.stepSimulationTicks(6);
      const tAfterRespawn = api.getPhysicsTelemetry();

      report.ragdollAndDroppedWeapons = {
        segmentBodyCount: tRagStart.ragdoll.segmentBodyCount,
        jointCount: tRagStart.ragdoll.jointCount,
        droppedWeaponCount: tRagStart.ragdoll.droppedWeaponCount,
        pelvisDisplacementM: Number(pelvisDisp.toFixed(3)),
        ragMinKneeRad: Number(ragMinKnee.toFixed(4)),
        ragMaxElbowRad: Number(ragMaxElbow.toFixed(4)),
        bodiesBefore: bodiesBeforeRagdoll,
        bodiesAfterRespawn: tAfterRespawn.dynamicBodyCount,
        ragdollActiveAfterRespawn: tAfterRespawn.ragdoll.activeCount,
        passed:
          tRagStart.ragdoll.segmentBodyCount === 11 &&
          tRagStart.ragdoll.jointCount === 10 &&
          tRagStart.ragdoll.droppedWeaponCount === 2 &&
          pelvisDisp > 0.45 &&
          ragMinKnee >= 0.0 &&
          ragMaxElbow <= 0.02 &&
          tAfterRespawn.ragdoll.activeCount === 0 &&
          tAfterRespawn.dynamicBodyCount === 0,
      };

      // 9. Shatterable Relic Amphora + Dynamic Masonry Debris + Aether Singularity 3D Vortex Lift!
      const blastPos = api.triggerTestUrnBlast(0);
      api.stepSimulationTicks(24);
      const tPostBlast = api.getPhysicsTelemetry();
      api.triggerTestVortexAt(blastPos[0], blastPos[1], blastPos[2]);
      let peakVortexHeight = 0;
      let peakVortexSpeed = 0;
      for (let f = 0; f < 60; f++) {
        api.stepSimulationTicks(1);
        const tv = api.getPhysicsTelemetry();
        peakVortexHeight = Math.max(peakVortexHeight, tv.props.maxDebrisHeight);
        peakVortexSpeed = Math.max(peakVortexSpeed, tv.props.maxDebrisSpeed);
      }
      report.dynamicPropsAndVortex = {
        shatteredUrns: tPostBlast.props.shatteredUrns,
        activeMasonry: tPostBlast.props.activeMasonry,
        activeUrnShards: tPostBlast.props.activeUrnShards,
        peakVortexHeightM: Number(peakVortexHeight.toFixed(3)),
        peakVortexSpeedMps: Number(peakVortexSpeed.toFixed(3)),
        passed:
          tPostBlast.props.shatteredUrns >= 1 &&
          tPostBlast.props.activeMasonry >= 8 &&
          tPostBlast.props.activeUrnShards >= 5 &&
          peakVortexHeight > 0.65 &&
          peakVortexHeight < 8.5 &&
          peakVortexSpeed > 2.0 &&
          peakVortexSpeed < 22.0,
      };

      return report;
    });

    const allPassed =
      runtimeErrors.length === 0 &&
      results.rapierWasmActive === true &&
      results.rig33AndTwist.passed &&
      results.stairFootIK.passed &&
      results.turnInPlace.passed &&
      results.footSkatingAndModes.passed &&
      results.anatomicalROMAndSmoothness.passed &&
      results.verletClothAndFootsteps.passed &&
      results.ragdollAndDroppedWeapons.passed &&
      results.dynamicPropsAndVortex.passed;

    const fullReport = {
      timestamp: new Date().toISOString(),
      passed: allPassed,
      runtimeErrors,
      results,
    };

    const reportPath = path.join(path.resolve(outDir), 'physics_anim_report.json');
    fs.writeFileSync(reportPath, JSON.stringify(fullReport, null, 2), 'utf-8');
    console.log(JSON.stringify(fullReport, null, 2));
    return fullReport;
  } finally {
    await browser.close();
  }
}

const args = process.argv.slice(2);
const getArg = (flag, fallback) => {
  const idx = args.indexOf(flag);
  return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
};

runPhysicsAnimVerification({
  url: getArg('--url', 'http://127.0.0.1:5173'),
  outDir: getArg('--out', './audit_artifacts/v5'),
})
  .then((r) => process.exit(r.passed ? 0 : 1))
  .catch((err) => {
    console.error(`[Physics/Anim Verifier] Fatal: ${err.message}`);
    process.exit(2);
  });
