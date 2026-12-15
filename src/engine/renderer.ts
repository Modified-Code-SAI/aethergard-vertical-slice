import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';
import { SMAAPass } from 'three/examples/jsm/postprocessing/SMAAPass.js';

/**
 * Pre-Bloom Linear HDR NaN/Inf Sanitizer Pass:
 * Strips any hardware-GPU NaN, Inf, or negative radiance values and caps FP16 HDR radiance
 * strictly BEFORE UnrealBloomPass downsamples, making bloom black-square explosions mathematically impossible!
 */
const HDRSanitizeShader = {
  uniforms: {
    tDiffuse: { value: null },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    varying vec2 vUv;
    void main() {
      vec4 col = texture2D(tDiffuse, vUv);
      // IEEE-754 portable NaN/Inf detection across WebGL2 / HLSL / Metal
      vec3 c = col.rgb;
      float r = (c.r >= 0.0 && c.r <= 64.0) ? min(c.r, 14.0) : 0.0;
      float g = (c.g >= 0.0 && c.g <= 64.0) ? min(c.g, 14.0) : 0.0;
      float b = (c.b >= 0.0 && c.b <= 64.0) ? min(c.b, 14.0) : 0.0;
      float a = (col.a >= 0.0 && col.a <= 1.0) ? col.a : 1.0;
      gl_FragColor = vec4(r, g, b, a);
    }
  `,
};

/**
 * Custom Filmic Color Grading, Vignette & Crisp Chromatic Subtlety Pass
 * executed in linear HDR space right before OutputPass (ACES Filmic).
 */
const GradeVignetteShader = {
  uniforms: {
    tDiffuse: { value: null },
    uVignette: { value: 0.19 },
    uDamageFlash: { value: 0.0 },
    uWarmth: { value: 1.03 },
    uContrast: { value: 1.05 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uVignette;
    uniform float uDamageFlash;
    uniform float uWarmth;
    uniform float uContrast;
    varying vec2 vUv;

    void main() {
      vec4 col = texture2D(tDiffuse, vUv);
      vec3 c = vec3(
        (col.r >= 0.0 && col.r <= 64.0) ? col.r : 0.0,
        (col.g >= 0.0 && col.g <= 64.0) ? col.g : 0.0,
        (col.b >= 0.0 && col.b <= 64.0) ? col.b : 0.0
      );

      // Subtle golden-hour color balance and micro-contrast in HDR linear space
      c.r *= uWarmth;
      c.b *= (2.0 - uWarmth);
      c = max(vec3(0.0), (c - 0.015) * uContrast + 0.015);

      // Soft radial vignette
      vec2 centered = (vUv - 0.5) * vec2(1.15, 1.0);
      float distSq = dot(centered, centered);
      float vig = 1.0 - smoothstep(0.18, 0.78, distSq) * uVignette;
      c *= vig;

      // Directional combat edge damage flash
      float edge = smoothstep(0.24, 0.72, distSq);
      c += vec3(0.85, 0.07, 0.05) * edge * uDamageFlash * 0.65;

      gl_FragColor = vec4(clamp(c, vec3(0.0), vec3(16.0)), 1.0);
    }
  `,
};

/**
 * Physically-styled Golden-Hour High-Fantasy Sky Shader Dome
 * Feeds both the visual skybox AND PMREMGenerator for realistic IBL reflections on gilded armor!
 */
const GoldenCitadelSkyShader = {
  uniforms: {
    uSunDir: { value: new THREE.Vector3(0.58, 0.42, -0.69).normalize() },
    uTime: { value: 0 },
  },
  vertexShader: /* glsl */ `
    varying vec3 vWorldDir;
    void main() {
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vWorldDir = position / max(length(position), 1e-5);
      gl_Position = projectionMatrix * viewMatrix * wp;
    }
  `,
  fragmentShader: /* glsl */ `
    uniform vec3 uSunDir;
    uniform float uTime;
    varying vec3 vWorldDir;

    float hash(vec2 p) {
      return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
    }

    float noise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      return mix(
        mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), f.x),
        mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x),
        f.y
      );
    }

    float fbm(vec2 p) {
      float v = 0.0;
      float a = 0.5;
      for (int i = 0; i < 4; i++) {
        v += a * noise(p);
        p *= 2.05;
        a *= 0.5;
      }
      return v;
    }

    void main() {
      vec3 dir = vWorldDir / max(length(vWorldDir), 1e-5);
      vec3 sDir = uSunDir / max(length(uSunDir), 1e-5);
      float y = clamp(dir.y, -0.2, 1.0);

      // Rich high-fantasy golden-hour azure zenith to warm alabaster-gold horizon
      vec3 zenithCol = vec3(0.08, 0.22, 0.52);
      vec3 midSkyCol = vec3(0.28, 0.50, 0.78);
      vec3 horizonCol = vec3(0.96, 0.76, 0.50);
      vec3 groundBounce = vec3(0.30, 0.26, 0.22);

      vec3 sky = mix(horizonCol, midSkyCol, smoothstep(0.0, 0.34, max(y, 0.0)));
      sky = mix(sky, zenithCol, smoothstep(0.28, 0.92, max(y, 0.0)));
      if (y < 0.0) {
        sky = mix(horizonCol * 0.78, groundBounce, smoothstep(0.0, -0.22, y));
      }

      // Mie forward scattering golden sun halo + crisp solar disk (strictly NaN-safe!)
      float sunDot = clamp(dot(dir, sDir), 0.0, 1.0);
      float safeSun = max(sunDot, 1e-4);
      vec3 sunGlow = vec3(1.0, 0.78, 0.42) * pow(safeSun, 7.0) * 0.75;
      vec3 sunCorona = vec3(1.0, 0.92, 0.70) * pow(safeSun, 96.0) * 1.45;
      vec3 sunDisk = vec3(2.4, 2.1, 1.55) * smoothstep(0.9985, 0.9996, sunDot);
      sky += sunGlow + sunCorona + sunDisk;

      // Painted high-altitude gilded clouds
      if (y > 0.03) {
        vec2 cloudUv = dir.xz / (y + 0.18) * 1.15 + vec2(uTime * 0.008, uTime * 0.004);
        float c1 = fbm(cloudUv);
        float c2 = fbm(cloudUv * 2.1 - vec2(uTime * 0.01, 0.0));
        float cloudMask = smoothstep(0.46, 0.78, c1 * 0.72 + c2 * 0.35) * smoothstep(0.03, 0.24, y);
        vec3 cloudLit = mix(vec3(0.86, 0.88, 0.96), vec3(1.18, 0.92, 0.65), (sunDot * sunDot) * 0.85 + 0.15);
        vec3 cloudShadow = vec3(0.32, 0.40, 0.56);
        vec3 cloudCol = mix(cloudShadow, cloudLit, smoothstep(0.45, 0.72, c2 + sunDot * 0.28));
        sky = mix(sky, cloudCol, cloudMask * 0.72);
      }

      gl_FragColor = vec4(clamp(sky, vec3(0.0), vec3(10.0)), 1.0);
    }
  `,
};

export interface RendererContext {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  composer: EffectComposer;
  bloomPass: UnrealBloomPass;
  gradePass: ShaderPass;
  keyLight: THREE.DirectionalLight;
  rimLight: THREE.DirectionalLight;
  hemiLight: THREE.HemisphereLight;
  skyMesh: THREE.Mesh;
  sunDirection: THREE.Vector3;
  resize: () => void;
  updateSky: (timeSec: number, focusPos: THREE.Vector3) => void;
  setDamageFlash: (alpha: number) => void;
  render: () => void;
}

export function createAAARenderer(canvas: HTMLCanvasElement): RendererContext {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: false, // Handled cleanly post-tonemap via SMAAPass without HalfFloat MSAA blit glitches!
    powerPreference: 'high-performance',
    stencil: false,
  });

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  renderer.setPixelRatio(dpr);
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.94;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.info.autoReset = false;

  const scene = new THREE.Scene();
  // Warm golden-hour sunlit cathedral atmospheric mist matching citadel_arena_target
  scene.fog = new THREE.FogExp2(0xc4b096, 0.0062);

  const camera = new THREE.PerspectiveCamera(
    60,
    window.innerWidth / Math.max(window.innerHeight, 1),
    0.12,
    380
  );

  // Diagonal late-afternoon golden sun raking dramatically across the Gothic cloister arches!
  const sunDirection = new THREE.Vector3(0.62, 0.39, -0.68).normalize();

  // Procedural Sky Dome
  const skyGeo = new THREE.SphereGeometry(260, 32, 20);
  const skyMat = new THREE.ShaderMaterial({
    uniforms: THREE.UniformsUtils.clone(GoldenCitadelSkyShader.uniforms),
    vertexShader: GoldenCitadelSkyShader.vertexShader,
    fragmentShader: GoldenCitadelSkyShader.fragmentShader,
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
  });
  skyMat.uniforms.uSunDir.value.copy(sunDirection);
  const skyMesh = new THREE.Mesh(skyGeo, skyMat);
  skyMesh.frustumCulled = false;
  scene.add(skyMesh);

  // Generate HDRI PMREM IBL directly from the golden-hour procedural sky + calibrated specular cards
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envScene = new THREE.Scene();
  const envSky = new THREE.Mesh(
    new THREE.SphereGeometry(40, 24, 16),
    new THREE.ShaderMaterial({
      uniforms: THREE.UniformsUtils.clone(GoldenCitadelSkyShader.uniforms),
      vertexShader: GoldenCitadelSkyShader.vertexShader,
      fragmentShader: GoldenCitadelSkyShader.fragmentShader,
      side: THREE.BackSide,
      depthWrite: false,
    })
  );
  envSky.material.uniforms.uSunDir.value.copy(sunDirection);
  envScene.add(envSky);

  // Calibrated golden sun specular card + cool sky bounce card for metallic baroque gold filigree glints!
  const warmBounceCard = new THREE.Mesh(
    new THREE.PlaneGeometry(20, 9),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(1.75, 1.32, 0.84), side: THREE.DoubleSide })
  );
  warmBounceCard.position.copy(sunDirection).multiplyScalar(24);
  warmBounceCard.lookAt(0, 0, 0);
  envScene.add(warmBounceCard);

  const coolRimCard = new THREE.Mesh(
    new THREE.PlaneGeometry(18, 10),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0.42, 0.72, 1.25), side: THREE.DoubleSide })
  );
  coolRimCard.position.set(-sunDirection.x * 22, 10, -sunDirection.z * 22);
  coolRimCard.lookAt(0, 0, 0);
  envScene.add(coolRimCard);

  const envRT = pmrem.fromScene(envScene, 0.04);
  scene.environment = envRT.texture;
  pmrem.dispose();
  envSky.geometry.dispose();
  (envSky.material as THREE.Material).dispose();
  warmBounceCard.geometry.dispose();
  (warmBounceCard.material as THREE.Material).dispose();
  coolRimCard.geometry.dispose();
  (coolRimCard.material as THREE.Material).dispose();

  // Three-Point Cinematic Golden-Hour Citadel Lighting (Dramatic Sunlit Pools + Deep Cool Shadows!)
  const keyLight = new THREE.DirectionalLight(0xffe3b8, 2.75);
  keyLight.position.copy(sunDirection).multiplyScalar(54);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 6;
  keyLight.shadow.camera.far = 132;
  const shadowExtent = 34;
  keyLight.shadow.camera.left = -shadowExtent;
  keyLight.shadow.camera.right = shadowExtent;
  keyLight.shadow.camera.top = shadowExtent;
  keyLight.shadow.camera.bottom = -shadowExtent;
  keyLight.shadow.bias = -0.0002;
  keyLight.shadow.normalBias = 0.022;
  keyLight.shadow.radius = 2.4;
  scene.add(keyLight);
  scene.add(keyLight.target);

  const hemiLight = new THREE.HemisphereLight(0x78b2f2, 0x5c4632, 0.48);
  scene.add(hemiLight);

  const rimLight = new THREE.DirectionalLight(0x74bcff, 0.96);
  rimLight.position.set(-sunDirection.x * 40, 16, -sunDirection.z * 40);
  scene.add(rimLight);

  // Driver-Safe Linear HDR HalfFloat Post-Processing Composer (samples: 0 prevents ANGLE MSAA+Bloom black tiles!)
  const rtW = Math.max(1, Math.floor(window.innerWidth * dpr));
  const rtH = Math.max(1, Math.floor(window.innerHeight * dpr));
  const renderTarget = new THREE.WebGLRenderTarget(rtW, rtH, {
    type: THREE.HalfFloatType,
    samples: 0,
  });

  const composer = new EffectComposer(renderer, renderTarget);
  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);

  // Strip any possible NaN/Inf/FP16 overflow strictly before UnrealBloomPass!
  const sanitizePass = new ShaderPass(HDRSanitizeShader);
  composer.addPass(sanitizePass);

  // Selective HDR Bloom: threshold = 1.42 guarantees sunlit ivory stone & specular armor stay razor sharp
  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.36,
    0.34,
    1.42
  );
  composer.addPass(bloomPass);

  const gradePass = new ShaderPass(GradeVignetteShader);
  composer.addPass(gradePass);

  // OutputPass applies ACESFilmicToneMapping + SRGBColorSpace cleanly at the end of HDR chain
  const outputPass = new OutputPass();
  composer.addPass(outputPass);

  // Crisp Post-Tonemap SMAA Antialiasing (driver-safe across D3D11, Metal, Vulkan & WebGL2!)
  const smaaPass = new SMAAPass(rtW, rtH);
  composer.addPass(smaaPass);

  const resize = () => {
    const w = window.innerWidth;
    const h = Math.max(window.innerHeight, 1);
    const nextDpr = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(nextDpr);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    composer.setPixelRatio(nextDpr);
    composer.setSize(w, h);
    bloomPass.resolution.set(w, h);
    smaaPass.setSize(Math.floor(w * nextDpr), Math.floor(h * nextDpr));
  };

  const updateSky = (timeSec: number, focusPos: THREE.Vector3) => {
    skyMat.uniforms.uTime.value = timeSec;
    skyMesh.position.set(focusPos.x, 0, focusPos.z);

    // Subtle shadow frustum anchoring around active focal point for maximum shadow texel density
    const snap = 0.5;
    const fx = Math.round(focusPos.x / snap) * snap;
    const fz = Math.round(focusPos.z / snap) * snap;
    keyLight.target.position.set(fx, 0, fz);
    keyLight.position.set(
      fx + sunDirection.x * 54,
      sunDirection.y * 54,
      fz + sunDirection.z * 54
    );
    keyLight.target.updateMatrixWorld();
  };

  const setDamageFlash = (alpha: number) => {
    gradePass.uniforms.uDamageFlash.value = alpha;
  };

  const render = () => {
    renderer.info.reset();
    composer.render();
  };

  return {
    renderer,
    scene,
    camera,
    composer,
    bloomPass,
    gradePass,
    keyLight,
    rimLight,
    hemiLight,
    skyMesh,
    sunDirection,
    resize,
    updateSky,
    setDamageFlash,
    render,
  };
}
