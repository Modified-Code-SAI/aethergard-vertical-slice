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

async function captureSuite({ url, outDir }) {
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
      for (let i = 0; i < 4; i++) {
        await new Promise((r) => requestAnimationFrame(r));
      }
    });

    const captures = [];

    async function grabShot(shotName, setupFn) {
      const stats = await page.evaluate(async (fnSrc) => {
        const fn = eval(`(${fnSrc})`);
        await fn();
        for (let i = 0; i < 3; i++) {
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
      await page.screenshot({ path: outFile, type: 'png', timeout: 60000 });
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

    const allSanityPassed = captures.every((c) => c.sanityPass) && consoleErrors.length === 0;
    const manifest = {
      timestamp: new Date().toISOString(),
      url,
      sanityPassed: allSanityPassed,
      consoleErrors,
      captures,
    };
    fs.writeFileSync(
      path.join(resolvedOut, 'visual_critic_manifest.json'),
      JSON.stringify(manifest, null, 2),
      'utf-8'
    );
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

captureSuite({
  url: getArg('--url', 'http://127.0.0.1:5173'),
  outDir: getArg('--out', './audit_artifacts'),
})
  .then((m) => process.exit(m.sanityPassed ? 0 : 1))
  .catch((err) => {
    console.error(`[AAA Visual Critic] Fatal: ${err.message}`);
    process.exit(2);
  });
