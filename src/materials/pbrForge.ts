import * as THREE from 'three';

export interface PBRMaterialPack {
  citadelIvoryStone: THREE.MeshStandardMaterial;
  citadelSlateFlagstone: THREE.MeshStandardMaterial;
  sanctumRuneFloor: THREE.MeshStandardMaterial;
  citadelGoldTrim: THREE.MeshStandardMaterial;
  bannerAlly: THREE.MeshStandardMaterial;
  bannerEnemy: THREE.MeshStandardMaterial;

  // Hero 1: Sunforged Templar
  templarPlateAlly: THREE.MeshStandardMaterial;
  templarPlateEnemy: THREE.MeshStandardMaterial;
  templarSteelLeather: THREE.MeshStandardMaterial;
  templarCapeAlly: THREE.MeshStandardMaterial;
  templarCapeEnemy: THREE.MeshStandardMaterial;
  templarEmissiveAlly: THREE.MeshStandardMaterial;
  templarEmissiveEnemy: THREE.MeshStandardMaterial;

  // Hero 2: Aetherweaver
  aetherBrocadeAlly: THREE.MeshStandardMaterial;
  aetherBrocadeEnemy: THREE.MeshStandardMaterial;
  aetherGoldArmor: THREE.MeshStandardMaterial;
  aetherLeather: THREE.MeshStandardMaterial;
  aetherEmissiveAlly: THREE.MeshStandardMaterial;
  aetherEmissiveEnemy: THREE.MeshStandardMaterial;

  // Sandbox Dummy & Common Props
  dummyWoodIron: THREE.MeshStandardMaterial;
  brazierEmber: THREE.MeshStandardMaterial;
}

interface PixelSynthResult {
  albedo: Uint8Array;
  height: Float32Array;
  roughness: Float32Array;
  metallic: Float32Array;
  emissive: Uint8Array;
  hasEmissive: boolean;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function hash2D(ix: number, iy: number, period: number, seed: number): number {
  const x = ((ix % period) + period) % period;
  const y = ((iy % period) + period) % period;
  let h = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function tileableValueNoise(u: number, v: number, freq: number, seed: number): number {
  const fx = u * freq;
  const fy = v * freq;
  const ix = Math.floor(fx);
  const iy = Math.floor(fy);
  const tx = fx - ix;
  const ty = fy - iy;
  const sx = tx * tx * (3 - 2 * tx);
  const sy = ty * ty * (3 - 2 * ty);

  const n00 = hash2D(ix, iy, freq, seed);
  const n10 = hash2D(ix + 1, iy, freq, seed);
  const n01 = hash2D(ix, iy + 1, freq, seed);
  const n11 = hash2D(ix + 1, iy + 1, freq, seed);

  const nx0 = n00 + (n10 - n00) * sx;
  const nx1 = n01 + (n11 - n01) * sx;
  return nx0 + (nx1 - nx0) * sy;
}

function tileableFBM(u: number, v: number, baseFreq: number, octaves: number, seed: number): number {
  let sum = 0;
  let amp = 0.5;
  let total = 0;
  let freq = baseFreq;
  for (let o = 0; o < octaves; o++) {
    sum += tileableValueNoise(u, v, freq, seed + o * 31) * amp;
    total += amp;
    freq *= 2;
    amp *= 0.5;
  }
  return sum / total;
}

/**
 * Converts heightfield + albedo + roughness + metallic + emissive into
 * GPU DataTextures adhering strictly to AAA color-space rules:
 *   - Albedo & Emissive -> SRGBColorSpace
 *   - Normal (OpenGL +Y Scharr 3x3) & Packed ORM (R=AO, G=Roughness, B=Metalness) -> NoColorSpace
 */
function bakePBRMaterial(
  size: number,
  synth: PixelSynthResult,
  opts: {
    normalStrength: number;
    repeatX?: number;
    repeatY?: number;
    aoIntensity?: number;
    envMapIntensity?: number;
    emissiveIntensity?: number;
    side?: THREE.Side;
    maxAnisotropy: number;
  }
): THREE.MeshStandardMaterial {
  const n = size * size;
  const normalData = new Uint8Array(n * 4);
  const ormData = new Uint8Array(n * 4);
  const h = synth.height;

  // Box blur passes for cavity ambient occlusion estimation
  const blur = new Float32Array(n);
  const radius = 3;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let acc = 0;
      let count = 0;
      for (let dy = -radius; dy <= radius; dy += 2) {
        const yy = (y + dy + size) % size;
        for (let dx = -radius; dx <= radius; dx += 2) {
          const xx = (x + dx + size) % size;
          acc += h[yy * size + xx];
          count++;
        }
      }
      blur[y * size + x] = acc / count;
    }
  }

  const strength = opts.normalStrength;
  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;

      // Wrapped Scharr 3x3 tangent-space gradient (OpenGL +Y convention)
      const h00 = h[ym * size + xm];
      const h10 = h[ym * size + x];
      const h20 = h[ym * size + xp];
      const h01 = h[y * size + xm];
      const h21 = h[y * size + xp];
      const h02 = h[yp * size + xm];
      const h12 = h[yp * size + x];
      const h22 = h[yp * size + xp];

      const gx = (3 * (h20 - h00) + 10 * (h21 - h01) + 3 * (h22 - h02)) / 32;
      const gy = (3 * (h02 - h00) + 10 * (h12 - h10) + 3 * (h22 - h20)) / 32;

      const nx = -gx * strength;
      const ny = gy * strength;
      const nz = 1.0;
      const invLen = 1 / Math.sqrt(nx * nx + ny * ny + nz * nz);

      const idx = y * size + x;
      const p4 = idx * 4;
      normalData[p4] = Math.round((nx * invLen * 0.5 + 0.5) * 255);
      normalData[p4 + 1] = Math.round((ny * invLen * 0.5 + 0.5) * 255);
      normalData[p4 + 2] = Math.round((nz * invLen * 0.5 + 0.5) * 255);
      normalData[p4 + 3] = 255;

      // Packed ORM: R = Cavity AO, G = Perceptual Roughness, B = Metalness
      const cavity = (h[idx] - blur[idx]) * 1.8;
      const ao = clamp01(0.88 + cavity + (h[idx] - 0.5) * 0.24);
      ormData[p4] = Math.round(ao * 255);
      ormData[p4 + 1] = Math.round(clamp01(synth.roughness[idx]) * 255);
      ormData[p4 + 2] = Math.round(clamp01(synth.metallic[idx]) * 255);
      ormData[p4 + 3] = 255;
    }
  }

  const configureTex = (
    data: Uint8Array,
    colorSpace: THREE.ColorSpace
  ): THREE.DataTexture => {
    const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
    tex.colorSpace = colorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(opts.repeatX ?? 1, opts.repeatY ?? 1);
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.anisotropy = opts.maxAnisotropy;
    tex.needsUpdate = true;
    return tex;
  };

  const albedoTex = configureTex(synth.albedo, THREE.SRGBColorSpace);
  const normalTex = configureTex(normalData, THREE.NoColorSpace);
  const ormTex = configureTex(ormData, THREE.NoColorSpace);

  const matConfig: THREE.MeshStandardMaterialParameters = {
    map: albedoTex,
    normalMap: normalTex,
    normalScale: new THREE.Vector2(1.0, 1.0),
    aoMap: ormTex,
    aoMapIntensity: opts.aoIntensity ?? 0.9,
    roughnessMap: ormTex,
    metalnessMap: ormTex,
    roughness: 1.0,
    metalness: 1.0,
    envMapIntensity: opts.envMapIntensity ?? 1.2,
    side: opts.side ?? THREE.FrontSide,
  };

  if (synth.hasEmissive) {
    const emissiveTex = configureTex(synth.emissive, THREE.SRGBColorSpace);
    matConfig.emissive = new THREE.Color(0xffffff);
    matConfig.emissiveMap = emissiveTex;
    matConfig.emissiveIntensity = opts.emissiveIntensity ?? 2.8;
  }

  return new THREE.MeshStandardMaterial(matConfig);
}

function allocSynth(size: number): PixelSynthResult {
  const n = size * size;
  return {
    albedo: new Uint8Array(n * 4),
    height: new Float32Array(n),
    roughness: new Float32Array(n),
    metallic: new Float32Array(n),
    emissive: new Uint8Array(n * 4),
    hasEmissive: false,
  };
}

function setPx(
  s: PixelSynthResult,
  idx: number,
  r: number,
  g: number,
  b: number,
  h: number,
  rough: number,
  metal: number,
  er = 0,
  eg = 0,
  eb = 0
): void {
  const p4 = idx * 4;
  s.albedo[p4] = Math.round(clamp01(r) * 255);
  s.albedo[p4 + 1] = Math.round(clamp01(g) * 255);
  s.albedo[p4 + 2] = Math.round(clamp01(b) * 255);
  s.albedo[p4 + 3] = 255;
  s.height[idx] = clamp01(h);
  s.roughness[idx] = clamp01(rough);
  s.metallic[idx] = clamp01(metal);
  if (er > 0.001 || eg > 0.001 || eb > 0.001) {
    s.hasEmissive = true;
    s.emissive[p4] = Math.round(clamp01(er) * 255);
    s.emissive[p4 + 1] = Math.round(clamp01(eg) * 255);
    s.emissive[p4 + 2] = Math.round(clamp01(eb) * 255);
    s.emissive[p4 + 3] = 255;
  }
}

function synthCitadelStone(size: number): PixelSynthResult {
  const s = allocSynth(size);
  const rows = 4;
  const cols = 2;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    const row = Math.floor(v * rows);
    const rv = (v * rows) % 1;
    const stagger = (row % 2) * 0.5;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const shiftedU = (u * cols + stagger) % cols;
      const col = Math.floor(shiftedU);
      const ru = shiftedU % 1;

      const grain = tileableFBM(u, v, 6, 5, 19);
      const fine = tileableFBM(u, v, 24, 3, 73);
      const warp = (grain - 0.5) * 0.018;

      const mortarV = Math.min(rv + warp, 1 - rv - warp);
      const mortarU = Math.min(ru + warp, 1 - ru - warp);
      const mortarDist = Math.min(mortarU * 1.6, mortarV);
      const bevel = clamp01((mortarDist - 0.018) / 0.048);

      const blockTint = hash2D(col + row * 7, row, 64, 11) * 0.10 - 0.05;
      // Monumental weathered sunlit cathedral limestone (rich warm ochre/sandstone midtones so highlights never clip!)
      const base = 0.56 + blockTint + (grain - 0.5) * 0.16 + (fine - 0.5) * 0.07;
      const edgeWear = clamp01(1 - Math.abs(mortarDist - 0.06) * 26) * 0.07;
      const r = (base * 1.04 + edgeWear) * (0.64 + 0.36 * bevel);
      const g = (base * 0.95 + edgeWear * 0.9) * (0.64 + 0.36 * bevel);
      const b = (base * 0.82 + edgeWear * 0.75) * (0.64 + 0.36 * bevel);
      const height = 0.22 + bevel * (0.62 + (grain - 0.5) * 0.24 + (fine - 0.5) * 0.09);
      const rough = 0.86 - bevel * 0.12 + (fine - 0.5) * 0.10;
      setPx(s, y * size + x, r, g, b, height, rough, 0.0);
    }
  }
  return s;
}

function synthSlateFlagstone(size: number): PixelSynthResult {
  const s = allocSynth(size);
  const grid = 4;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const gx = u * grid;
      const gy = v * grid;
      const cellY = Math.floor(gy);
      const stag = (cellY % 2) * 0.5;
      const sx = (gx + stag) % grid;
      const cellX = Math.floor(sx);
      const fu = sx - cellX;
      const fv = gy - cellY;

      const warp = (tileableFBM(u, v, 8, 3, 101) - 0.5) * 0.032;
      const edge = Math.min(
        Math.min(fu + warp, 1 - fu - warp),
        Math.min(fv + warp, 1 - fv - warp)
      );
      const tileMask = clamp01((edge - 0.025) / 0.045);
      const n1 = tileableFBM(u, v, 6, 5, 211);
      const n2 = tileableFBM(u, v, 24, 3, 307);
      const cellVar = hash2D(cellX, cellY, 32, 55);

      // Grounded weathered blue-slate & warm travertine stones so bright golden/azure spells pop vividly!
      const isWarm = (cellX + cellY) % 2 === 0;
      const baseLuma = 0.28 + cellVar * 0.10 + (n1 - 0.5) * 0.14 + (n2 - 0.5) * 0.06;

      const rStone = isWarm ? baseLuma * 1.15 : baseLuma * 0.86;
      const gStone = isWarm ? baseLuma * 1.05 : baseLuma * 0.94;
      const bStone = isWarm ? baseLuma * 0.90 : baseLuma * 1.08;

      const r = 0.16 + (rStone - 0.16) * tileMask;
      const g = 0.15 + (gStone - 0.15) * tileMask;
      const b = 0.14 + (bStone - 0.14) * tileMask;

      const height = 0.14 + tileMask * (0.68 + (n1 - 0.5) * 0.2 + (n2 - 0.5) * 0.08);
      const rough = 0.88 - tileMask * 0.22 + (n2 - 0.5) * 0.12;
      setPx(s, y * size + x, r, g, b, height, rough, 0.0);
    }
  }
  return s;
}

function synthSanctumRuneFloor(size: number): PixelSynthResult {
  const s = allocSynth(size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    const dy = v - 0.5;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const dx = u - 0.5;
      const rad = Math.sqrt(dx * dx + dy * dy);
      const ang = Math.atan2(dy, dx);
      const n = tileableFBM(u, v, 8, 4, 419);

      const outerGold = Math.abs(rad - 0.44) < 0.022 || Math.abs(rad - 0.28) < 0.016;
      const spoke = Math.abs(Math.sin(ang * 4)) < 0.042 && rad > 0.14 && rad < 0.44;
      const runeRing =
        Math.abs(rad - 0.36) < 0.028 &&
        Math.sin(ang * 16) > 0.22 &&
        Math.cos(rad * 140 + ang * 8) > -0.15;
      const centerStar = rad < 0.12 && Math.cos(ang * 8) * 0.032 + 0.085 > rad;

      const idx = y * size + x;
      if (runeRing || centerStar) {
        setPx(s, idx, 0.16, 0.72, 0.96, 0.55, 0.22, 0.15, 0.14, 0.68, 0.96);
      } else if (outerGold || spoke) {
        const gl = 0.82 + (n - 0.5) * 0.2;
        setPx(s, idx, 0.84 * gl, 0.64 * gl, 0.28 * gl, 0.84, 0.26, 0.92);
      } else {
        const marble = 0.36 + (n - 0.5) * 0.18 + Math.sin((u * 3 + n * 2.5) * Math.PI) * 0.05;
        setPx(s, idx, marble * 0.94, marble * 0.98, marble * 1.06, 0.42 + n * 0.16, 0.44 + n * 0.18, 0.0);
      }
    }
  }
  return s;
}

function synthGildedPlate(
  size: number,
  palette: {
    enamel: [number, number, number];
    gold: [number, number, number];
    emissive: [number, number, number];
    seed: number;
  }
): PixelSynthResult {
  const s = allocSynth(size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const brushed = tileableFBM(u * 3.0, v * 0.6, 12, 4, palette.seed);
      const hammer = tileableFBM(u, v, 18, 3, palette.seed + 53);

      const borderU = Math.min(u, 1 - u);
      const borderV = Math.min(v, 1 - v);
      const minBorder = Math.min(borderU, borderV);

      const isOuterGold = minBorder < 0.075;
      const isInnerRidge = Math.abs(minBorder - 0.105) < 0.014;
      // Subtle engraved acanthus filigree veins (NOT noisy checkered blocks!)
      const scrollA = Math.sin(u * Math.PI * 6 + Math.sin(v * Math.PI * 4) * 1.2);
      const isFiligree = minBorder > 0.12 && minBorder < 0.18 && Math.abs(scrollA) < 0.16;
      const isRuneLine =
        Math.abs(u - 0.5) < 0.015 && v > 0.22 && v < 0.78 && Math.sin(v * Math.PI * 12) > 0.15;

      const idx = y * size + x;
      if (isRuneLine) {
        setPx(
          s,
          idx,
          palette.emissive[0],
          palette.emissive[1],
          palette.emissive[2],
          0.32,
          0.22,
          0.12,
          palette.emissive[0] * 0.72,
          palette.emissive[1] * 0.72,
          palette.emissive[2] * 0.72
        );
      } else if (isOuterGold || isInnerRidge || isFiligree) {
        const gVar = 0.84 + (brushed - 0.5) * 0.22;
        const h = isOuterGold ? 0.84 : 0.88;
        setPx(
          s,
          idx,
          palette.gold[0] * gVar,
          palette.gold[1] * gVar,
          palette.gold[2] * gVar,
          h + (hammer - 0.5) * 0.06,
          0.26 + (hammer - 0.5) * 0.08,
          0.92
        );
      } else {
        // Forged satin enamel / burnished plate with crisp metallic edge wear
        const wear = clamp01(1 - (minBorder - 0.075) * 14) * 0.16;
        const pVar = 0.88 + (brushed - 0.5) * 0.16 + wear;
        setPx(
          s,
          idx,
          palette.enamel[0] * pVar,
          palette.enamel[1] * pVar,
          palette.enamel[2] * pVar,
          0.54 + (hammer - 0.5) * 0.08 + wear * 0.22,
          0.34 + (hammer - 0.5) * 0.10 - wear * 0.10,
          0.55 + wear * 0.35
        );
      }
    }
  }
  return s;
}

function synthBattlemageBrocade(
  size: number,
  palette: {
    cloth: [number, number, number];
    trim: [number, number, number];
    glow: [number, number, number];
    seed: number;
  }
): PixelSynthResult {
  const s = allocSynth(size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const weave = Math.sin(u * size * 0.85) * Math.sin(v * size * 0.85) * 0.5 + 0.5;
      const n = tileableFBM(u, v, 8, 4, palette.seed);

      // Refined aristocratic royal brocade — delicate thin gold filigree embroidery along bottom hem & waist
      const du = Math.abs(((u * 3) % 1) - 0.5);
      const dv = Math.abs(((v * 3) % 1) - 0.5);
      const diamond = du + dv;
      const isBrocade = (Math.abs(diamond - 0.34) < 0.016) && v < 0.72;
      const isHem = v < 0.085 || (v > 0.11 && v < 0.13);
      const isHemRune = Math.abs(v - 0.045) < 0.014 && Math.sin(u * Math.PI * 16) > 0.25;

      const idx = y * size + x;
      if (isHemRune) {
        setPx(
          s,
          idx,
          palette.glow[0],
          palette.glow[1],
          palette.glow[2],
          0.68,
          0.26,
          0.2,
          palette.glow[0] * 0.65,
          palette.glow[1] * 0.65,
          palette.glow[2] * 0.65
        );
      } else if (isHem || isBrocade) {
        const g = 0.84 + weave * 0.16;
        setPx(
          s,
          idx,
          palette.trim[0] * g,
          palette.trim[1] * g,
          palette.trim[2] * g,
          0.72 + weave * 0.08,
          0.34,
          0.84
        );
      } else {
        const shade = 0.82 + (n - 0.5) * 0.22 + weave * 0.07;
        setPx(
          s,
          idx,
          palette.cloth[0] * shade,
          palette.cloth[1] * shade,
          palette.cloth[2] * shade,
          0.36 + weave * 0.1 + (n - 0.5) * 0.14,
          0.86 + (n - 0.5) * 0.08,
          0.04
        );
      }
    }
  }
  return s;
}

function synthRoyalVelvet(
  size: number,
  baseColor: [number, number, number],
  goldTrim: [number, number, number],
  seed: number
): PixelSynthResult {
  const s = allocSynth(size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const n = tileableFBM(u, v, 10, 4, seed);
      const twill = Math.sin((u + v) * size * 0.65) * 0.5 + 0.5;
      const isTrim = u < 0.065 || u > 0.935 || v < 0.075;
      const isGoldLine = Math.abs(u - 0.095) < 0.01 || Math.abs(u - 0.905) < 0.01 || Math.abs(v - 0.105) < 0.01;
      const idx = y * size + x;
      if (isTrim || isGoldLine) {
        const g = 0.84 + twill * 0.14;
        setPx(s, idx, goldTrim[0] * g, goldTrim[1] * g, goldTrim[2] * g, 0.72, 0.30, 0.86);
      } else {
        const f = 0.84 + (n - 0.5) * 0.24 + twill * 0.06;
        setPx(s, idx, baseColor[0] * f, baseColor[1] * f, baseColor[2] * f, 0.42 + n * 0.16, 0.88, 0.02);
      }
    }
  }
  return s;
}

function synthSteelLeather(size: number, tint: [number, number, number], seed: number): PixelSynthResult {
  const s = allocSynth(size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const grain = tileableFBM(u * 2.5, v * 0.8, 12, 4, seed);
      const strap = Math.abs((v * 5) % 1 - 0.5) < 0.08;
      const f = 0.78 + (grain - 0.5) * 0.24 + (strap ? -0.14 : 0.05);
      setPx(
        s,
        y * size + x,
        tint[0] * f,
        tint[1] * f,
        tint[2] * f,
        0.48 + (strap ? -0.16 : 0.1) + grain * 0.14,
        strap ? 0.68 : 0.38,
        strap ? 0.15 : 0.78
      );
    }
  }
  return s;
}

function synthGoldFiligree(size: number, seed: number): PixelSynthResult {
  const s = allocSynth(size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      // Sleek directional brushed hammered antique gold + crisp horizontal fluted trim borders (zero waffle dots!)
      const brush = tileableFBM(u * 4.0, v * 0.6, 12, 4, seed);
      const hammer = tileableFBM(u, v, 16, 3, seed + 19);
      const trimBorder = v < 0.10 || v > 0.90 || Math.abs(v - 0.16) < 0.022 || Math.abs(v - 0.84) < 0.022;
      const engraving = Math.sin(u * Math.PI * 8 + Math.sin(v * Math.PI * 2) * 0.8);
      const groove = !trimBorder && Math.abs(v - 0.5) < 0.16 && Math.abs(engraving) < 0.14;

      const g = (trimBorder ? 0.96 : groove ? 0.68 : 0.88) + (brush - 0.5) * 0.16;
      setPx(
        s,
        y * size + x,
        0.88 * g,
        0.67 * g,
        0.26 * g,
        (trimBorder ? 0.82 : groove ? 0.34 : 0.62) + (hammer - 0.5) * 0.08,
        (groove ? 0.42 : 0.24) + (hammer - 0.5) * 0.07,
        0.94
      );
    }
  }
  return s;
}

function synthEmissiveCrystal(
  size: number,
  color: [number, number, number],
  seed: number
): PixelSynthResult {
  const s = allocSynth(size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const n = tileableFBM(u, v, 8, 4, seed);
      const veins = clamp01(1 - Math.abs(n - 0.5) * 7);
      const core = 0.62 + veins * 0.38;
      setPx(
        s,
        y * size + x,
        color[0] * core,
        color[1] * core,
        color[2] * core,
        0.5 + veins * 0.42,
        0.18,
        0.15,
        color[0] * (0.65 + veins * 0.35),
        color[1] * (0.65 + veins * 0.35),
        color[2] * (0.65 + veins * 0.35)
      );
    }
  }
  return s;
}

function synthWoodIron(size: number): PixelSynthResult {
  const s = allocSynth(size);
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const n = tileableFBM(u, v, 8, 4, 901);
      const rings = 0.5 + 0.5 * Math.sin((n * 8 + u * 6) * Math.PI);
      const isBand = Math.abs(v - 0.2) < 0.06 || Math.abs(v - 0.8) < 0.06;
      const idx = y * size + x;
      if (isBand) {
        const g = 0.32 + n * 0.16;
        setPx(s, idx, g * 0.95, g * 0.96, g * 1.02, 0.78, 0.38, 0.86);
      } else {
        setPx(
          s,
          idx,
          0.40 + rings * 0.14,
          0.26 + rings * 0.10,
          0.16 + rings * 0.06,
          0.42 + rings * 0.24,
          0.74,
          0.0
        );
      }
    }
  }
  return s;
}

export function createPBRMaterialPack(renderer: THREE.WebGLRenderer): PBRMaterialPack {
  const maxAnisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const texSize = 256;

  const citadelIvoryStone = bakePBRMaterial(texSize, synthCitadelStone(texSize), {
    normalStrength: 2.2,
    repeatX: 1.5,
    repeatY: 1.5,
    aoIntensity: 0.92,
    envMapIntensity: 0.72,
    maxAnisotropy,
  });

  const citadelSlateFlagstone = bakePBRMaterial(texSize, synthSlateFlagstone(texSize), {
    normalStrength: 2.3,
    repeatX: 12,
    repeatY: 10,
    aoIntensity: 0.95,
    envMapIntensity: 0.85,
    maxAnisotropy,
  });

  const sanctumRuneFloor = bakePBRMaterial(texSize, synthSanctumRuneFloor(texSize), {
    normalStrength: 2.0,
    repeatX: 1,
    repeatY: 1,
    aoIntensity: 0.9,
    envMapIntensity: 1.15,
    emissiveIntensity: 1.85,
    maxAnisotropy,
  });

  const citadelGoldTrim = bakePBRMaterial(texSize, synthGoldFiligree(texSize, 501), {
    normalStrength: 1.9,
    repeatX: 1.5,
    repeatY: 1.5,
    envMapIntensity: 1.25,
    maxAnisotropy,
  });

  const bannerAlly = bakePBRMaterial(
    texSize,
    synthRoyalVelvet(texSize, [0.10, 0.24, 0.58], [0.88, 0.68, 0.26], 601),
    { normalStrength: 1.4, side: THREE.DoubleSide, envMapIntensity: 0.85, maxAnisotropy }
  );

  const bannerEnemy = bakePBRMaterial(
    texSize,
    synthRoyalVelvet(texSize, [0.54, 0.09, 0.13], [0.88, 0.64, 0.24], 607),
    { normalStrength: 1.4, side: THREE.DoubleSide, envMapIntensity: 0.85, maxAnisotropy }
  );

  // Hero 1: Sunforged Templar (Burnished Silver-Ivory Enamel & Hammered Antique Sun-Gold Plate)
  const templarPlateAlly = bakePBRMaterial(
    texSize,
    synthGildedPlate(texSize, {
      enamel: [0.68, 0.66, 0.62],
      gold: [0.90, 0.68, 0.24],
      emissive: [1.0, 0.76, 0.24],
      seed: 701,
    }),
    { normalStrength: 2.4, envMapIntensity: 1.25, emissiveIntensity: 1.65, maxAnisotropy }
  );

  const templarPlateEnemy = bakePBRMaterial(
    texSize,
    synthGildedPlate(texSize, {
      enamel: [0.20, 0.14, 0.17],
      gold: [0.86, 0.48, 0.20],
      emissive: [1.0, 0.24, 0.14],
      seed: 709,
    }),
    { normalStrength: 2.4, envMapIntensity: 1.25, emissiveIntensity: 1.85, maxAnisotropy }
  );

  const templarSteelLeather = bakePBRMaterial(
    texSize,
    synthSteelLeather(texSize, [0.24, 0.26, 0.30], 719),
    { normalStrength: 2.0, envMapIntensity: 1.1, maxAnisotropy }
  );

  const templarCapeAlly = bakePBRMaterial(
    texSize,
    synthRoyalVelvet(texSize, [0.56, 0.09, 0.11], [0.88, 0.68, 0.26], 733),
    { normalStrength: 1.5, side: THREE.DoubleSide, envMapIntensity: 0.85, maxAnisotropy }
  );

  const templarCapeEnemy = bakePBRMaterial(
    texSize,
    synthRoyalVelvet(texSize, [0.14, 0.07, 0.12], [0.86, 0.32, 0.16], 739),
    { normalStrength: 1.5, side: THREE.DoubleSide, envMapIntensity: 0.85, maxAnisotropy }
  );

  const templarEmissiveAlly = bakePBRMaterial(
    texSize,
    synthEmissiveCrystal(texSize, [1.0, 0.76, 0.24], 751),
    { normalStrength: 1.6, emissiveIntensity: 2.05, envMapIntensity: 1.2, maxAnisotropy }
  );

  const templarEmissiveEnemy = bakePBRMaterial(
    texSize,
    synthEmissiveCrystal(texSize, [1.0, 0.22, 0.12], 757),
    { normalStrength: 1.6, emissiveIntensity: 2.15, envMapIntensity: 1.2, maxAnisotropy }
  );

  // Hero 2: Aetherweaver (Deep Royal Twilight-Sapphire Brocade + Antique Arcane Gold)
  const aetherBrocadeAlly = bakePBRMaterial(
    texSize,
    synthBattlemageBrocade(texSize, {
      cloth: [0.09, 0.14, 0.34],
      trim: [0.88, 0.70, 0.30],
      glow: [0.22, 0.86, 1.0],
      seed: 809,
    }),
    { normalStrength: 1.9, side: THREE.DoubleSide, envMapIntensity: 1.0, emissiveIntensity: 1.65, maxAnisotropy }
  );

  const aetherBrocadeEnemy = bakePBRMaterial(
    texSize,
    synthBattlemageBrocade(texSize, {
      cloth: [0.24, 0.07, 0.20],
      trim: [0.88, 0.56, 0.28],
      glow: [1.0, 0.22, 0.44],
      seed: 811,
    }),
    { normalStrength: 1.9, side: THREE.DoubleSide, envMapIntensity: 1.0, emissiveIntensity: 1.75, maxAnisotropy }
  );

  const aetherGoldArmor = bakePBRMaterial(
    texSize,
    synthGildedPlate(texSize, {
      enamel: [0.14, 0.18, 0.28],
      gold: [0.90, 0.70, 0.30],
      emissive: [0.24, 0.86, 1.0],
      seed: 823,
    }),
    { normalStrength: 2.2, envMapIntensity: 1.3, emissiveIntensity: 1.75, maxAnisotropy }
  );

  const aetherLeather = bakePBRMaterial(
    texSize,
    synthSteelLeather(texSize, [0.16, 0.14, 0.22], 829),
    { normalStrength: 1.9, envMapIntensity: 0.95, maxAnisotropy }
  );

  const aetherEmissiveAlly = bakePBRMaterial(
    texSize,
    synthEmissiveCrystal(texSize, [0.24, 0.88, 1.0], 853),
    { normalStrength: 1.6, emissiveIntensity: 2.15, envMapIntensity: 1.3, maxAnisotropy }
  );

  const aetherEmissiveEnemy = bakePBRMaterial(
    texSize,
    synthEmissiveCrystal(texSize, [1.0, 0.22, 0.42], 857),
    { normalStrength: 1.6, emissiveIntensity: 2.15, envMapIntensity: 1.3, maxAnisotropy }
  );

  const dummyWoodIron = bakePBRMaterial(texSize, synthWoodIron(texSize), {
    normalStrength: 2.1,
    envMapIntensity: 0.95,
    maxAnisotropy,
  });

  const brazierEmber = bakePBRMaterial(
    texSize,
    synthEmissiveCrystal(texSize, [1.0, 0.56, 0.14], 919),
    { normalStrength: 1.5, emissiveIntensity: 2.35, envMapIntensity: 1.0, maxAnisotropy }
  );

  return {
    citadelIvoryStone,
    citadelSlateFlagstone,
    sanctumRuneFloor,
    citadelGoldTrim,
    bannerAlly,
    bannerEnemy,
    templarPlateAlly,
    templarPlateEnemy,
    templarSteelLeather,
    templarCapeAlly,
    templarCapeEnemy,
    templarEmissiveAlly,
    templarEmissiveEnemy,
    aetherBrocadeAlly,
    aetherBrocadeEnemy,
    aetherGoldArmor,
    aetherLeather,
    aetherEmissiveAlly,
    aetherEmissiveEnemy,
    dummyWoodIron,
    brazierEmber,
  };
}
