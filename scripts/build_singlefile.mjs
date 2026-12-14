import fs from 'node:fs';
import path from 'node:path';

const distDir = path.resolve('dist');
const assetsDir = path.join(distDir, 'assets');
const outPath = process.argv[2];

if (!outPath) {
  console.error('Usage: node scripts/build_singlefile.mjs <output.html>');
  process.exit(1);
}

const files = fs.readdirSync(assetsDir);
const cssFile = files.find((f) => f.endsWith('.css'));
const jsFile = files.find((f) => f.endsWith('.js'));

if (!cssFile || !jsFile) {
  throw new Error(`Missing built CSS/JS in ${assetsDir}: ${files.join(', ')}`);
}

const css = fs.readFileSync(path.join(assetsDir, cssFile), 'utf8');
// Escape </script> sequences safely inside inline module script
const js = fs
  .readFileSync(path.join(assetsDir, jsFile), 'utf8')
  .replace(/<\/script/gi, '<\\/script');

const html = `<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>AETHERGARD — High-Fantasy Third-Person Arena Vertical Slice</title>
    <link
      rel="icon"
      type="image/svg+xml"
      href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpolygon points='16,2 28,16 16,30 4,16' fill='%23090A0A' stroke='%23E2A03F' stroke-width='2.5'/%3E%3Ccircle cx='16' cy='16' r='5' fill='%2338BDF8'/%3E%3C/svg%3E"
    />
    <style>${css}</style>
  </head>
  <body>
    <div id="app">
      <canvas id="game-canvas" aria-label="Aethergard 3D Arena Viewport"></canvas>
      <div id="hud-root"></div>
    </div>
    <script type="module">${js}</script>
  </body>
</html>
`;

fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
fs.writeFileSync(outPath, html, 'utf8');
console.log(
  `[Singlefile Bundler] Wrote ${(Buffer.byteLength(html, 'utf8') / (1024 * 1024)).toFixed(2)} MB self-contained playable HTML -> ${outPath}`
);
