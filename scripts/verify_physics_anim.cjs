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

      // 2. Staircase 3D Pole-Vector Foot IK Check (East South staircase: x=17.85, steps run z=7.5..13.66!)
      // Stand facing +X (yaw = PI/2) across two steps so left and right boots rest on DIFFERENT stone treads!
      api.teleportPlayer(17.85, NaN, 10.6, Math.PI * 0.5);
      api.stepSimulationTicks(30);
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

      // 3. Turn-in-Place Decoupling Check:
      // Place hero on flat central courtyard facing PI; turn aim +35 deg (0.61 rad) -> lower body stays planted;
      // then turn aim +75 deg (1.32 rad) -> triggers Turn-in-Place pivot step aligning root yaw cleanly!
      const wrap = (a) => {
        let r = a;
        while (r > Math.PI) r -= Math.PI * 2;
        while (r < -Math.PI) r += Math.PI * 2;
        return r;
      };
      api.teleportPlayer(0, NaN, 12.2, Math.PI);
      api.stepSimulationTicks(12);
      const tBeforeTurn = api.getPhysicsTelemetry();
      api.setPlayerYaw(Math.PI + 0.61); // +35 deg (< 52 deg threshold)
      api.stepSimulationTicks(18);
      const tSmallTurn = api.getPhysicsTelemetry();
      const smallRootDrift = Math.abs(wrap(tSmallTurn.playerRootYaw - tBeforeTurn.playerRootYaw));

      api.setPlayerYaw(Math.PI + 1.32); // +75.6 deg (> 52 deg threshold)
      api.stepSimulationTicks(5);
      const tMidPivot = api.getPhysicsTelemetry();
      api.stepSimulationTicks(30);
      const tAfterPivot = api.getPhysicsTelemetry();
      const postPivotErr = Math.abs(wrap(tAfterPivot.playerAimYaw - tAfterPivot.playerRootYaw));
      report.turnInPlace = {
        beforeRoot: Number(tBeforeTurn.playerRootYaw.toFixed(4)),
        beforeAim: Number(tBeforeTurn.playerAimYaw.toFixed(4)),
        smallRoot: Number(tSmallTurn.playerRootYaw.toFixed(4)),
        smallAim: Number(tSmallTurn.playerAimYaw.toFixed(4)),
        afterRoot: Number(tAfterPivot.playerRootYaw.toFixed(4)),
        afterAim: Number(tAfterPivot.playerAimYaw.toFixed(4)),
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

      // 4. Verlet Cloth Backpedal Anti-Clipping + Exact Heel-Strike Event Check
      const strikesBefore = api.getPhysicsTelemetry().heelStrikesCount;
      api.setSyntheticKey('KeyS', true);
      let minClearanceSeen = 1.0;
      for (let f = 0; f < 60; f++) {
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

      // 5. True 11-Body Rapier3D Articulated Ragdoll + Physical Dropped Weapons + Zero-Leak Respawn!
      api.teleportPlayer(0, NaN, 8.0, Math.PI);
      const bodiesBeforeRagdoll = api.getPhysicsTelemetry().dynamicBodyCount;
      api.triggerTestElimination('enemy_templar', [-17.5, NaN, 8.2]);
      api.stepSimulationTicks(2);
      const tRagStart = api.getPhysicsTelemetry();
      api.stepSimulationTicks(75);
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
        bodiesBefore: bodiesBeforeRagdoll,
        bodiesAfterRespawn: tAfterRespawn.dynamicBodyCount,
        ragdollActiveAfterRespawn: tAfterRespawn.ragdoll.activeCount,
        passed:
          tRagStart.ragdoll.segmentBodyCount === 11 &&
          tRagStart.ragdoll.jointCount === 10 &&
          tRagStart.ragdoll.droppedWeaponCount === 2 &&
          pelvisDisp > 0.45 &&
          tAfterRespawn.ragdoll.activeCount === 0 &&
          tAfterRespawn.dynamicBodyCount === 0,
      };

      // 6. Shatterable Relic Amphora + Dynamic Masonry Debris + Aether Singularity 3D Vortex Lift!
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
      results.stairFootIK.passed &&
      results.turnInPlace.passed &&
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
  outDir: getArg('--out', './audit_artifacts/v4'),
})
  .then((r) => process.exit(r.passed ? 0 : 1))
  .catch((err) => {
    console.error(`[Physics/Anim Verifier] Fatal: ${err.message}`);
    process.exit(2);
  });
