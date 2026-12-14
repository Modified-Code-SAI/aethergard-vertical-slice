#!/usr/bin/env node
const fs = require('fs');
const path = require('path');

const PROFILES = {
  web: {
    name: 'Three.js WebGPU / WebGL2 (Browser Default)',
    maxFrameBudgetMs: 16.67,
    drawCallLimit: 200,
    vramLimitMb: 512,
    triangleLimit: 350000,
  },
};

function loadBrowserDriver() {
  for (const pkg of ['playwright', 'playwright-core', 'puppeteer']) {
    try {
      return { name: pkg, lib: require(pkg) };
    } catch (_) {}
  }
  throw new Error('No headless browser driver found.');
}

async function runAudit({ url, frames, outPath }) {
  const driver = loadBrowserDriver();
  const executablePath = fs.existsSync('/usr/bin/google-chrome')
    ? '/usr/bin/google-chrome'
    : undefined;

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
    const telemetry = await page.evaluate(async (targetFrames) => {
      const deadline = performance.now() + 12000;
      while (window.__AAA_READY__ !== true && performance.now() < deadline) {
        await new Promise((r) => setTimeout(r, 100));
      }

      let glRenderer = 'unknown';
      const canvas = document.querySelector('canvas');
      if (canvas) {
        const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
        if (gl) {
          const dbg = gl.getExtension('WEBGL_debug_renderer_info');
          glRenderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
        }
      }

      for (let w = 0; w < 15; w++) {
        await new Promise((r) => requestAnimationFrame(r));
      }

      const samples = [];
      let prev = performance.now();
      for (let i = 0; i < targetFrames; i++) {
        const now = await new Promise((r) => requestAnimationFrame(r));
        const dtMs = now - prev;
        prev = now;
        const r = window.__AAA_RENDERER__;
        const calls = r && r.info && r.info.render ? r.info.render.calls : 0;
        const tris = r && r.info && r.info.render ? r.info.render.triangles : 0;
        const texCount = r && r.info && r.info.memory ? r.info.memory.textures : 0;
        const geomCount = r && r.info && r.info.memory ? r.info.memory.geometries : 0;
        const estimatedVramMb = Math.max(texCount * 1.5 + geomCount * 0.4, 24);
        samples.push({ dtMs, calls, tris, estimatedVramMb });
      }
      return { glRenderer, samples };
    }, frames);

    const preset = PROFILES.web;
    const isSw = /swiftshader|llvmpipe|software/i.test(String(telemetry.glRenderer));
    const times = telemetry.samples.map((s) => s.dtMs).sort((a, b) => a - b);
    const avgFrameTime = times.reduce((a, b) => a + b, 0) / Math.max(1, times.length);
    const p95 = times[Math.min(times.length - 1, Math.floor(times.length * 0.95))] || 0;
    const maxDrawCalls = telemetry.samples.reduce((m, s) => Math.max(m, s.calls), 0);
    const maxTris = telemetry.samples.reduce((m, s) => Math.max(m, s.tris), 0);
    const maxVram = telemetry.samples.reduce((m, s) => Math.max(m, s.estimatedVramMb), 0);

    const passed =
      telemetry.samples.length > 0 &&
      runtimeErrors.length === 0 &&
      maxDrawCalls <= preset.drawCallLimit &&
      maxVram <= preset.vramLimitMb &&
      maxTris <= preset.triangleLimit &&
      (isSw || avgFrameTime <= preset.maxFrameBudgetMs);

    const report = {
      timestamp: new Date().toISOString(),
      profile: preset.name,
      glRenderer: telemetry.glRenderer,
      isSoftwareRasterizer: isSw,
      passed,
      thresholds: preset,
      summary: {
        totalFrames: telemetry.samples.length,
        avgFPS: Number((1000 / Math.max(avgFrameTime, 0.001)).toFixed(2)),
        avgFrameTimeMs: Number(avgFrameTime.toFixed(2)),
        p95FrameTimeMs: Number(p95.toFixed(2)),
        maxDrawCalls,
        maxVramMb: Number(maxVram.toFixed(2)),
        maxTriangles: maxTris,
        consoleAndShaderErrors: runtimeErrors.length,
      },
      errors: runtimeErrors,
    };

    const resolved = path.resolve(outPath);
    fs.mkdirSync(path.dirname(resolved), { recursive: true });
    fs.writeFileSync(resolved, JSON.stringify(report, null, 2), 'utf-8');
    console.log(
      `[AAA Performance Auditor] Passed=${passed} | Draws=${maxDrawCalls}/${preset.drawCallLimit} | ` +
        `Tris=${maxTris}/${preset.triangleLimit} | VRAM~=${report.summary.maxVramMb}MB/${preset.vramLimitMb}MB | ` +
        `Errors=${runtimeErrors.length} | GL=${telemetry.glRenderer}`
    );
    return report;
  } finally {
    await browser.close();
  }
}

const args = process.argv.slice(2);
const getArg = (flag, fallback) => {
  const idx = args.indexOf(flag);
  return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
};

runAudit({
  url: getArg('--url', 'http://127.0.0.1:5173'),
  frames: parseInt(getArg('--frames', '90'), 10),
  outPath: getArg('--out', './audit_artifacts/audit_report.json'),
})
  .then((r) => process.exit(r.passed ? 0 : 1))
  .catch((err) => {
    console.error(`[AAA Performance Auditor] Fatal: ${err.message}`);
    process.exit(2);
  });
