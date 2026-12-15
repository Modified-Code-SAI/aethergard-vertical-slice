import * as THREE from 'three';

export interface PBRMaterialPack {
  citadelSandstone: THREE.MeshStandardMaterial;
  citadelFlagstones: THREE.MeshStandardMaterial;
  sanctumMedallion: THREE.MeshStandardMaterial;
  citadelGoldTrim: THREE.MeshStandardMaterial;
  foliageMaterial: THREE.MeshStandardMaterial;
  bannerAlly: THREE.MeshStandardMaterial;
  bannerEnemy: THREE.MeshStandardMaterial;
  dummyWoodIron: THREE.MeshStandardMaterial;
  brazierEmber: THREE.MeshStandardMaterial;
  // Fallback / accent hero armor materials for enemies & secondary parts
  gildedArmor: THREE.MeshStandardMaterial;
  sapphireBrocade: THREE.MeshStandardMaterial;
  crimsonVelvet: THREE.MeshStandardMaterial;
  leatherMail: THREE.MeshStandardMaterial;
}

function loadTex(
  loader: THREE.TextureLoader,
  url: string,
  colorSpace: THREE.ColorSpace,
  repeatX: number,
  repeatY: number,
  maxAnisotropy: number,
  clampEdge = false
): THREE.Texture {
  const tex = loader.load(url);
  tex.colorSpace = colorSpace;
  tex.wrapS = clampEdge ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
  tex.wrapT = clampEdge ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.anisotropy = maxAnisotropy;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  return tex;
}

function makeStackMaterial(
  loader: THREE.TextureLoader,
  folder: string,
  opts: {
    repeatX?: number;
    repeatY?: number;
    normalScale?: number;
    aoIntensity?: number;
    envMapIntensity?: number;
    roughness?: number;
    metalness?: number;
    color?: number;
    hasEmissive?: boolean;
    emissiveIntensity?: number;
    side?: THREE.Side;
    clampEdge?: boolean;
    maxAnisotropy: number;
  }
): THREE.MeshStandardMaterial {
  const rx = opts.repeatX ?? 1;
  const ry = opts.repeatY ?? 1;
  const base = `./textures/${folder}`;

  const map = loadTex(loader, `${base}/albedo.webp`, THREE.SRGBColorSpace, rx, ry, opts.maxAnisotropy, opts.clampEdge);
  const normalMap = loadTex(loader, `${base}/normal.webp`, THREE.NoColorSpace, rx, ry, opts.maxAnisotropy, opts.clampEdge);
  const ormMap = loadTex(loader, `${base}/orm.webp`, THREE.NoColorSpace, rx, ry, opts.maxAnisotropy, opts.clampEdge);

  const params: THREE.MeshStandardMaterialParameters = {
    map,
    normalMap,
    normalScale: new THREE.Vector2(opts.normalScale ?? 1.25, opts.normalScale ?? 1.25),
    aoMap: ormMap,
    aoMapIntensity: opts.aoIntensity ?? 0.95,
    roughnessMap: ormMap,
    metalnessMap: ormMap,
    roughness: opts.roughness ?? 1.0,
    metalness: opts.metalness ?? 1.0,
    envMapIntensity: opts.envMapIntensity ?? 1.05,
    side: opts.side ?? THREE.FrontSide,
  };

  if (opts.color !== undefined) {
    params.color = new THREE.Color(opts.color);
  }

  if (opts.hasEmissive) {
    params.emissive = new THREE.Color(0xffffff);
    params.emissiveMap = loadTex(
      loader,
      `${base}/emissive.webp`,
      THREE.SRGBColorSpace,
      rx,
      ry,
      opts.maxAnisotropy,
      opts.clampEdge
    );
    params.emissiveIntensity = opts.emissiveIntensity ?? 2.2;
  }

  return new THREE.MeshStandardMaterial(params);
}

export function createPBRMaterialPack(renderer: THREE.WebGLRenderer): PBRMaterialPack {
  const maxAnisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const loader = new THREE.TextureLoader();

  // 1. Hand-Painted Weathered Gothic Cathedral Sandstone (1024x1024 PBR Stack)
  const citadelSandstone = makeStackMaterial(loader, 'sandstone', {
    repeatX: 1,
    repeatY: 1,
    normalScale: 1.35,
    aoIntensity: 1.0,
    envMapIntensity: 0.78,
    maxAnisotropy,
  });

  // 2. Hand-Painted Mossy Medieval Courtyard Flagstones (1024x1024 PBR Stack)
  const citadelFlagstones = makeStackMaterial(loader, 'flagstones', {
    repeatX: 1,
    repeatY: 1,
    normalScale: 1.45,
    aoIntensity: 1.0,
    envMapIntensity: 0.85,
    maxAnisotropy,
  });

  // 3. Ornate White-Marble & Bronze Glowing Sanctum Capture Medallion (1024x1024)
  const sanctumMedallion = makeStackMaterial(loader, 'medallion', {
    repeatX: 1,
    repeatY: 1,
    normalScale: 1.3,
    aoIntensity: 0.95,
    envMapIntensity: 1.15,
    hasEmissive: true,
    emissiveIntensity: 2.0,
    clampEdge: true,
    maxAnisotropy,
  });

  // 4. Forged Antique Gilded Gold Architectural & Armor Trim
  const citadelGoldTrim = makeStackMaterial(loader, 'gilded_armor', {
    repeatX: 2,
    repeatY: 2,
    normalScale: 1.2,
    envMapIntensity: 1.35,
    color: 0xf4cf84,
    maxAnisotropy,
  });

  // 5. Lush Hand-Painted Mediterranean Cypress & Climbing Ivy Foliage
  const foliageMaterial = makeStackMaterial(loader, 'foliage', {
    repeatX: 2,
    repeatY: 2,
    normalScale: 1.35,
    aoIntensity: 1.0,
    envMapIntensity: 0.72,
    side: THREE.DoubleSide,
    maxAnisotropy,
  });

  // 6. Heraldic Royal Banners (Sapphire Gold-Brocade Ally / Crimson Gold-Damask Enemy)
  const bannerAlly = makeStackMaterial(loader, 'sapphire_brocade', {
    repeatX: 1,
    repeatY: 2,
    normalScale: 1.1,
    side: THREE.DoubleSide,
    envMapIntensity: 0.95,
    maxAnisotropy,
  });

  const bannerEnemy = makeStackMaterial(loader, 'crimson_velvet', {
    repeatX: 1,
    repeatY: 2,
    normalScale: 1.1,
    side: THREE.DoubleSide,
    envMapIntensity: 0.95,
    maxAnisotropy,
  });

  // 7. Hero PBR Reference Stacks
  const gildedArmor = makeStackMaterial(loader, 'gilded_armor', {
    repeatX: 1,
    repeatY: 1,
    normalScale: 1.25,
    envMapIntensity: 1.35,
    maxAnisotropy,
  });

  const sapphireBrocade = makeStackMaterial(loader, 'sapphire_brocade', {
    repeatX: 1,
    repeatY: 1,
    normalScale: 1.15,
    side: THREE.DoubleSide,
    envMapIntensity: 1.05,
    maxAnisotropy,
  });

  const crimsonVelvet = makeStackMaterial(loader, 'crimson_velvet', {
    repeatX: 1,
    repeatY: 1,
    normalScale: 1.15,
    side: THREE.DoubleSide,
    envMapIntensity: 0.95,
    maxAnisotropy,
  });

  const leatherMail = makeStackMaterial(loader, 'leather_mail', {
    repeatX: 2,
    repeatY: 2,
    normalScale: 1.3,
    envMapIntensity: 1.1,
    maxAnisotropy,
  });

  const dummyWoodIron = makeStackMaterial(loader, 'leather_mail', {
    repeatX: 1.5,
    repeatY: 1.5,
    normalScale: 1.3,
    color: 0xc29e76,
    envMapIntensity: 1.0,
    maxAnisotropy,
  });

  const brazierEmber = new THREE.MeshStandardMaterial({
    color: new THREE.Color(0xff9a33),
    emissive: new THREE.Color(0xff7718),
    emissiveIntensity: 2.6,
    roughness: 0.35,
    metalness: 0.1,
  });

  return {
    citadelSandstone,
    citadelFlagstones,
    sanctumMedallion,
    citadelGoldTrim,
    foliageMaterial,
    bannerAlly,
    bannerEnemy,
    dummyWoodIron,
    brazierEmber,
    gildedArmor,
    sapphireBrocade,
    crimsonVelvet,
    leatherMail,
  };
}
