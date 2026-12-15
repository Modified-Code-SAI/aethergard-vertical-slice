#!/usr/bin/env node
const fs = require('fs');
const path = require('path');

const CANONICAL_ANGLES = [
  { name: 'front', pos: [0, 1.6, 3.2], lookAt: [0, 1.0, 0] },
  { name: 'iso', pos: [5.5, 5.2, 5.5], lookAt: [0, 0.8, 0] },
  { name: 'close', pos: [0.35, 1.45, 1.15], lookAt: [0, 1.35, 0] },
];

function loadBrowserDriver() {
  for (const pkg of ['playwright', 'playwright-core', 'puppeteer']) {
    try {
      return { name: pkg, lib: require(pkg) };
    } catch (_) {
      // try next
    }
  }
  throw new Error('No headless browser driver found.');
}

async function captureSuite({ url, outDir, onlyPrefixes }) {
  const resolvedOut = path.resolve(outDir);
  fs.mkdirSync(resolvedOut, { recursive: true });

  const driver = loadBrowserDriver();
  const executablePath = fs.existsSync('/usr/bin/google-chrome')
    ? '/usr/bin/google-chrome'
    : undefined;

  const launchArgs = [
    '--no-sandbox',
    '--disable-setuid-sandbox',
    '--disable-dev-shm-usage',
    '--enable-webgl',
    '--ignore-gpu-blocklist',
    '--enable-unsafe-webgpu',
    '--use-gl=angle',
    '--use-angle=swiftshader',
    '--enable-unsafe-swiftshader',
  ];

  const browser = await driver.lib.chromium.launch({
    headless: true,
    executablePath,
    args: launchArgs,
  });

  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
    const consoleErrors = [];
    page.on('pageerror', (err) => consoleErrors.push(`PageError: ${err.message}`));
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(`ConsoleError: ${msg.text()}`);
    });

    await page.goto(url, { waitUntil: 'load', timeout: 45000 });
    await page.evaluate(async () => {
      const deadline = performance.now() + 25000;
      while (window.__AAA_READY__ !== true && performance.now() < deadline) {
        await new Promise((r) => setTimeout(r, 100));
      }
      for (let i = 0; i < 3; i++) {
        await new Promise((r) => requestAnimationFrame(r));
      }
    });

    const captures = [];
    const shouldCapture = (shotName) =>
      !onlyPrefixes || onlyPrefixes.length === 0 || onlyPrefixes.some((p) => shotName.startsWith(p));

    async function grabShot(shotName, setupFn) {
      if (!shouldCapture(shotName)) return;
      const stats = await page.evaluate(async (fnSrc) => {
        const fn = eval(`(${fnSrc})`);
        await fn();
        for (let i = 0; i < 2; i++) {
          await new Promise((r) => requestAnimationFrame(r));
        }
        const srcCanvas = document.querySelector('canvas');
        if (!srcCanvas) return { hasCanvas: false, meanLuma: 0, stdLuma: 0, sanityPass: false };
        const probe = document.createElement('canvas');
        probe.width = 64;
        probe.height = 36;
        const ctx = probe.getContext('2d');
        ctx.drawImage(srcCanvas, 0, 0, 64, 36);
        const data = ctx.getImageData(0, 0, 64, 36).data;
        let sum = 0;
        let sumSq = 0;
        const n = 64 * 36;
        for (let p = 0; p < data.length; p += 4) {
          const y = (0.2126 * data[p] + 0.7152 * data[p + 1] + 0.722 * 0 + 0.0722 * data[p + 2]) / 255;
          sum += y;
          sumSq += y * y;
        }
        const mean = sum / n;
        const std = Math.sqrt(Math.max(sumSq / n - mean * mean, 0));
        return {
          hasCanvas: true,
          meanLuma: Number(mean.toFixed(4)),
          stdLuma: Number(std.toFixed(4)),
          sanityPass: mean > 0.015 && mean < 0.98 && std > 0.01,
        };
      }, setupFn.toString());

      const outFile = path.join(resolvedOut, `${shotName}.png`);
      await page.screenshot({ path: outFile, type: 'png', animations: 'disabled', timeout: 60000 });
      captures.push({ angle: shotName, file: outFile, ...stats });
      console.log(
        `[AAA Visual Critic] Captured ${outFile} | meanLuma=${stats.meanLuma} | stdLuma=${stats.stdLuma} | sanityPass=${stats.sanityPass}`
      );
    }

    // 1. Canonical Front (Aetherweaver Hero in clean Sandbox showcase)
    await grabShot('front', () => {
      window.__AAA_DEBUG_CAMERA__.setMode('sandbox');
      window.__AAA_DEBUG_CAMERA__.swapHero('aetherweaver');
      window.__AAA_DEBUG_CAMERA__.setPose([0, 1.6, 3.2], [0, 1.0, 0], 'front');
    });

    // 2. Canonical Close-Up (Aetherweaver Crown-Hood, Floating Mantle & Staff)
    await grabShot('close', () => {
      window.__AAA_DEBUG_CAMERA__.setPose([0.35, 1.45, 1.15], [0, 1.35, 0], 'close');
    });

    // 3. Sunforged Templar Front & Close-Up (Cathedral Pauldrons, Winged Greathelm & Runeblade)
    await grabShot('templar_front', () => {
      window.__AAA_DEBUG_CAMERA__.swapHero('templar');
      window.__AAA_DEBUG_CAMERA__.setPose([0, 1.6, 3.2], [0, 1.0, 0], 'front');
    });

    await grabShot('templar_close', () => {
      window.__AAA_DEBUG_CAMERA__.setPose([0.35, 1.45, 1.15], [0, 1.35, 0], 'close');
    });

    // 4. Canonical Isometric Vista (Live Skirmish Battle in Sunlit Citadel!)
    await grabShot('iso', () => {
      window.__AAA_DEBUG_CAMERA__.setMode('skirmish');
      window.__AAA_DEBUG_CAMERA__.setPose([5.5, 5.2, 5.5], [0, 0.8, 0], 'iso');
    });

    // 5. Live Over-the-Shoulder Combat & Volumetric Spell VFX (Aetherweaver Pyroclasm + Singularity!)
    await grabShot('ots_combat', () => {
      window.__AAA_DEBUG_CAMERA__.clear();
      window.__AAA_DEBUG_CAMERA__.swapHero('aetherweaver');
      window.__AAA_DEBUG_CAMERA__.triggerShowcaseCast('rmb');
      window.__AAA_DEBUG_CAMERA__.triggerShowcaseCast('q');
    });

    // 6. Templar OTS + Fresnel Hex Aegis Barrier + Consecrated Sun-Ring!
    await grabShot('ots_templar_spell', () => {
      window.__AAA_DEBUG_CAMERA__.clear();
      window.__AAA_DEBUG_CAMERA__.swapHero('templar');
      window.__AAA_DEBUG_CAMERA__.triggerShowcaseCast('q');
      window.__AAA_DEBUG_CAMERA__.triggerShowcaseCast('rmb');
    });

    // 7. Sunlit Citadel Grand Environment Vista (North Gothic Cloister, Winged Guardians, Pillars, Spires)
    await grabShot('env_portal_statues', () => {
      window.__AAA_DEBUG_CAMERA__.setPose([0, 4.2, 5.5], [0, 3.6, -18.5], 'env_vista');
    });

    // 8. Architectural Detail Close-Up (Winged Guardian Statue, Fluted Brazier Pillar, Archway, Cypress & Balustrade)
    await grabShot('env_cloister_closeup', () => {
      window.__AAA_DEBUG_CAMERA__.setPose([1.6, 2.5, -10.8], [6.4, 2.4, -17.2], 'env_close');
    });

    // 9. v4.0 3D Pole-Vector Staircase Foot IK Showcase (Unequal boots locked onto individual stone steps!)
    await grabShot('v4_stair_foot_ik', () => {
      window.__AAA_DEBUG_CAMERA__.setMode('sandbox');
      window.__AAA_DEBUG_CAMERA__.swapHero('templar');
      window.__AAA_DEBUG_CAMERA__.setPhysicsDebug(false);
      window.__AAA_DEBUG_CAMERA__.teleportPlayer(17.85, NaN, 10.6, Math.PI * 0.5);
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(30);
      window.__AAA_DEBUG_CAMERA__.setPose([15.1, 2.35, 11.45], [17.85, 2.15, 10.6], 'stair_ik');
    });

    // 10. v4.0 Mid-Cleave Quaternion Spine Torque + Flowing Verlet Crimson Cape + Weapon Trail!
    await grabShot('v4_cleave_cape_whip', () => {
      window.__AAA_DEBUG_CAMERA__.teleportPlayer(0, NaN, 9.2, Math.PI + 0.55);
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(10);
      window.__AAA_DEBUG_CAMERA__.triggerShowcaseCast('lmb');
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(15); // exact t = 0.25s peak slash!
      window.__AAA_DEBUG_CAMERA__.setPose([-2.4, 1.55, 11.4], [0, 1.15, 9.2], 'cleave_cape');
    });

    // 11. v4.0 True 11-Body Rapier3D Ragdoll + Dropped Dawnbreaker & Shield + Shattered Urn & Rubble!
    await grabShot('v4_ragdoll_debris', () => {
      window.__AAA_DEBUG_CAMERA__.respawnAll();
      window.__AAA_DEBUG_CAMERA__.setMode('sandbox');
      window.__AAA_DEBUG_CAMERA__.teleportPlayer(0, NaN, 12.6, Math.PI);
      const bp = window.__AAA_DEBUG_CAMERA__.triggerTestUrnBlast(0);
      window.__AAA_DEBUG_CAMERA__.triggerTestElimination('enemy_templar', [bp[0] + 1.1, NaN, bp[2] + 0.6]);
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(46);
      window.__AAA_DEBUG_CAMERA__.setPose([bp[0] + 3.6, bp[1] + 2.4, bp[2] + 4.1], [bp[0] + 0.3, bp[1] + 0.35, bp[2] + 0.3], 'ragdoll_debris');
    });

    // 12. v4.0 Live Physics & IK Debug Visualizer Overlay (Hotkey P: Foot IK locks, Verlet cloth, Body Capsules!)
    await grabShot('v4_physics_debug_ik', () => {
      window.__AAA_DEBUG_CAMERA__.setPhysicsDebug(true);
      window.__AAA_DEBUG_CAMERA__.swapHero('templar');
      window.__AAA_DEBUG_CAMERA__.teleportPlayer(17.85, NaN, 10.6, Math.PI * 0.5);
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(28);
      window.__AAA_DEBUG_CAMERA__.setPose([15.0, 2.45, 11.6], [17.85, 2.25, 10.6], 'debug_ik');
    });
    if (shouldCapture('v4_physics_debug_ik')) {
      await page.evaluate(() => window.__AAA_DEBUG_CAMERA__.setPhysicsDebug(false));
    }

    // 13. v5.0 Templar Mid-Sprint Athletic Stride (3/4 profile, bent knee drive, 6-capsule billowing cape)
    await grabShot('v5_templar_sprint_stride', () => {
      window.__AAA_DEBUG_CAMERA__.setMode('sandbox');
      window.__AAA_DEBUG_CAMERA__.swapHero('templar');
      window.__AAA_DEBUG_CAMERA__.teleportPlayer(0, NaN, 13.5, Math.PI);
      window.__AAA_DEBUG_CAMERA__.setSyntheticKey('ShiftLeft', true);
      window.__AAA_DEBUG_CAMERA__.setSyntheticKey('KeyW', true);
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(24);
      window.__AAA_DEBUG_CAMERA__.setSyntheticKey('ShiftLeft', false);
      window.__AAA_DEBUG_CAMERA__.setSyntheticKey('KeyW', false);
      const p = window.__AAA_DEBUG_CAMERA__.getPhysicsTelemetry().playerPos;
      // Offset target slightly ahead (-Z) to account for 2-rAF deceleration coast, keeping Vaelor centered!
      window.__AAA_DEBUG_CAMERA__.setPose([p[0] + 2.65, p[1] + 1.25, p[2] - 2.15], [p[0], p[1] + 0.92, p[2] - 0.55], 'v5_sprint');
    });

    // 14. v5.0 Templar Overhead Cleave Apex (Solar Judgment / Consecrated lift: 0 shoulder tears, wings clear of helmet!)
    await grabShot('v5_templar_overhead_cleave', () => {
      window.__AAA_DEBUG_CAMERA__.setMode('sandbox');
      window.__AAA_DEBUG_CAMERA__.swapHero('templar');
      window.__AAA_DEBUG_CAMERA__.teleportPlayer(0, NaN, 10.5, Math.PI);
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(10);
      window.__AAA_DEBUG_CAMERA__.triggerShowcaseCast('q');
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(3); // + 2 rAFs (~0.10s) -> lands right at peak overhead lift (t ~ 0.24)!
      const p = window.__AAA_DEBUG_CAMERA__.getPhysicsTelemetry().playerPos;
      window.__AAA_DEBUG_CAMERA__.setPose([p[0] + 1.65, p[1] + 1.50, p[2] - 2.45], [p[0], p[1] + 1.18, p[2]], 'v5_overhead');
    });

    // 15. v5.0 Aetherweaver Mid-Pyroclasm Cast Apex (0 hip-to-hand bleed, clean neutral arm/elbow bend, staff grip!)
    await grabShot('v5_aetherweaver_cast_pose', () => {
      window.__AAA_DEBUG_CAMERA__.setMode('sandbox');
      window.__AAA_DEBUG_CAMERA__.swapHero('aetherweaver');
      window.__AAA_DEBUG_CAMERA__.teleportPlayer(0, NaN, 10.5, Math.PI);
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(10);
      window.__AAA_DEBUG_CAMERA__.triggerShowcaseCast('q'); // Aether Singularity overhead staff + left-hand gravity weave!
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(8); // + 2 rAFs (~0.10s) -> lands right at peak weave apex (t ~ 0.40)!
      const p = window.__AAA_DEBUG_CAMERA__.getPhysicsTelemetry().playerPos;
      window.__AAA_DEBUG_CAMERA__.setPose([p[0] - 1.45, p[1] + 1.38, p[2] - 2.45], [p[0], p[1] + 1.05, p[2]], 'v5_mage_cast');
    });

    // 16. v5.0 Aetherweaver Grounded Walk Stride (Alt+W walk gait, natural heel/toe rocker, flowing rear battle-coat!)
    await grabShot('v5_aetherweaver_walk_stride', () => {
      window.__AAA_DEBUG_CAMERA__.setMode('sandbox');
      window.__AAA_DEBUG_CAMERA__.swapHero('aetherweaver');
      window.__AAA_DEBUG_CAMERA__.teleportPlayer(0, NaN, 12.0, Math.PI);
      window.__AAA_DEBUG_CAMERA__.setSyntheticKey('AltLeft', true);
      window.__AAA_DEBUG_CAMERA__.setSyntheticKey('KeyW', true);
      window.__AAA_DEBUG_CAMERA__.stepSimulationTicks(30);
      window.__AAA_DEBUG_CAMERA__.setSyntheticKey('AltLeft', false);
      window.__AAA_DEBUG_CAMERA__.setSyntheticKey('KeyW', false);
      const p = window.__AAA_DEBUG_CAMERA__.getPhysicsTelemetry().playerPos;
      window.__AAA_DEBUG_CAMERA__.setPose([p[0] + 2.35, p[1] + 1.12, p[2] - 1.85], [p[0], p[1] + 0.90, p[2] - 0.15], 'v5_mage_walk');
    });

    const manifestPath = path.join(resolvedOut, 'visual_critic_manifest.json');
    let mergedCaptures = captures;
    if (onlyPrefixes && onlyPrefixes.length > 0 && fs.existsSync(manifestPath)) {
      try {
        const prev = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
        const byAngle = new Map((prev.captures || []).map((c) => [c.angle, c]));
        for (const c of captures) byAngle.set(c.angle, c);
        mergedCaptures = Array.from(byAngle.values());
      } catch (_) {}
    }

    const allSanityPassed = mergedCaptures.every((c) => c.sanityPass) && consoleErrors.length === 0;
    const manifest = {
      timestamp: new Date().toISOString(),
      url,
      sanityPassed: allSanityPassed,
      consoleErrors,
      captures: mergedCaptures,
    };
    fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2), 'utf-8');
    return manifest;
  } finally {
    await browser.close();
  }
}

const args = process.argv.slice(2);
const getArg = (flag, fallback) => {
  const idx = args.indexOf(flag);
  return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
};

const onlyArg = getArg('--only', '');
const onlyPrefixes = onlyArg ? onlyArg.split(',').map((s) => s.trim()).filter(Boolean) : [];

captureSuite({
  url: getArg('--url', 'http://127.0.0.1:5173'),
  outDir: getArg('--out', './audit_artifacts'),
  onlyPrefixes,
})
  .then((m) => process.exit(m.sanityPassed ? 0 : 1))
  .catch((err) => {
    console.error(`[AAA Visual Critic] Fatal: ${err.message}`);
    process.exit(2);
  });
