import * as THREE from 'three';

export interface ParticleSpawnOpts {
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  size: number;
  life: number;
  drag?: number;
  gravity?: number;
  colorStart: [number, number, number]; // Linear HDR (can exceed 1.0 for selective bloom!)
  colorEnd: [number, number, number];
  turbulence?: number;
}

const MAX_PARTICLES = 16384;

/**
 * Single-Draw-Call GPU-Instanced Soft Particle Engine (16,384 ring-buffer slots).
 * Kinematic integration, 3D curl-like turbulence, HDR bloom ramp, and radial soft glow
 * execute 100% inside GLSL vertex/fragment shaders driven by a single uTime uniform.
 */
export class GPUParticleSystem {
  public readonly mesh: THREE.Mesh;
  private readonly material: THREE.ShaderMaterial;
  private readonly spawnPosSize = new Float32Array(MAX_PARTICLES * 4);
  private readonly velLife = new Float32Array(MAX_PARTICLES * 4);
  private readonly timeSeedDrag = new Float32Array(MAX_PARTICLES * 4);
  private readonly colorStart = new Float32Array(MAX_PARTICLES * 4);
  private readonly colorEnd = new Float32Array(MAX_PARTICLES * 4);

  private readonly attrPosSize: THREE.InstancedBufferAttribute;
  private readonly attrVelLife: THREE.InstancedBufferAttribute;
  private readonly attrTimeSeed: THREE.InstancedBufferAttribute;
  private readonly attrColStart: THREE.InstancedBufferAttribute;
  private readonly attrColEnd: THREE.InstancedBufferAttribute;

  private cursor = 0;
  private dirty = false;
  private currentTime = 0;

  constructor() {
    // Base billboard quad geometry
    const quad = new THREE.PlaneGeometry(1, 1);
    const instGeo = new THREE.InstancedBufferGeometry();
    instGeo.index = quad.index;
    instGeo.attributes.position = quad.attributes.position;
    instGeo.attributes.uv = quad.attributes.uv;
    instGeo.instanceCount = MAX_PARTICLES;

    // Initialize all slots as expired
    for (let i = 0; i < MAX_PARTICLES; i++) {
      this.timeSeedDrag[i * 4] = -9999;
      this.velLife[i * 4 + 3] = 1.0;
    }

    this.attrPosSize = new THREE.InstancedBufferAttribute(this.spawnPosSize, 4);
    this.attrVelLife = new THREE.InstancedBufferAttribute(this.velLife, 4);
    this.attrTimeSeed = new THREE.InstancedBufferAttribute(this.timeSeedDrag, 4);
    this.attrColStart = new THREE.InstancedBufferAttribute(this.colorStart, 4);
    this.attrColEnd = new THREE.InstancedBufferAttribute(this.colorEnd, 4);

    this.attrPosSize.setUsage(THREE.DynamicDrawUsage);
    this.attrVelLife.setUsage(THREE.DynamicDrawUsage);
    this.attrTimeSeed.setUsage(THREE.DynamicDrawUsage);
    this.attrColStart.setUsage(THREE.DynamicDrawUsage);
    this.attrColEnd.setUsage(THREE.DynamicDrawUsage);

    instGeo.setAttribute('aSpawnPosSize', this.attrPosSize);
    instGeo.setAttribute('aVelLife', this.attrVelLife);
    instGeo.setAttribute('aTimeSeedDrag', this.attrTimeSeed);
    instGeo.setAttribute('aColorStart', this.attrColStart);
    instGeo.setAttribute('aColorEnd', this.attrColEnd);

    this.material = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: { value: 0 },
      },
      vertexShader: /* glsl */ `
        attribute vec4 aSpawnPosSize;
        attribute vec4 aVelLife;
        attribute vec4 aTimeSeedDrag;
        attribute vec4 aColorStart;
        attribute vec4 aColorEnd;

        uniform float uTime;

        varying vec2 vUv;
        varying vec3 vColor;
        varying float vAlpha;

        void main() {
          vUv = uv;
          float age = uTime - aTimeSeedDrag.x;
          float invLife = aVelLife.w;
          float normAge = age * invLife;

          if (age < 0.0 || normAge >= 1.0) {
            gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
            vAlpha = 0.0;
            vColor = vec3(0.0);
            return;
          }

          float seed = aTimeSeedDrag.y;
          float drag = aTimeSeedDrag.z;
          float gravity = aTimeSeedDrag.w;
          float turbAmp = aColorStart.w;

          // Analytic drag integration + gravity
          float dragTerm = drag > 0.001 ? (1.0 - exp(-drag * age)) / drag : age;
          vec3 worldPos = aSpawnPosSize.xyz + aVelLife.xyz * dragTerm;
          worldPos.y += 0.5 * gravity * age * age;

          // Smooth 3D harmonic curl-like turbulence in vertex shader
          if (turbAmp > 0.001) {
            float ph = age * 3.8 + seed * 41.0;
            worldPos.x += sin(ph + worldPos.y * 1.4) * turbAmp * normAge;
            worldPos.y += cos(ph * 0.8 + worldPos.x * 1.3) * turbAmp * 0.5 * normAge;
            worldPos.z += sin(ph * 1.15 - worldPos.x * 1.2) * turbAmp * normAge;
          }

          // Smooth fade-in and fade-out size & alpha curves
          float fadeIn = smoothstep(0.0, 0.09, normAge);
          float fadeOut = 1.0 - smoothstep(0.45, 1.0, normAge);
          float softFloor = smoothstep(-0.08, 0.14, worldPos.y);
          vAlpha = clamp(fadeIn * fadeOut * softFloor, 0.0, 1.0);

          float size = aSpawnPosSize.w * (0.45 + 0.85 * sin(normAge * 2.5)) * (1.0 - normAge * 0.45);
          vColor = max(mix(aColorStart.rgb, aColorEnd.rgb, smoothstep(0.0, 0.85, normAge)), vec3(0.0));

          // Camera-facing billboard expansion in view space + AAA near-camera soft fade!
          vec4 mvCenter = modelViewMatrix * vec4(worldPos, 1.0);
          float camDist = -mvCenter.z;
          float nearCamFade = smoothstep(1.15, 2.95, camDist);
          vAlpha *= nearCamFade * 0.72;
          mvCenter.xy += position.xy * size;
          gl_Position = projectionMatrix * mvCenter;
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec2 vUv;
        varying vec3 vColor;
        varying float vAlpha;

        void main() {
          vec2 d = (vUv - 0.5) * 2.0;
          float r2 = dot(d, d);
          float rim = clamp(1.0 - r2, 0.0, 1.0);
          if (rim <= 0.002 || vAlpha <= 0.002) discard;
          // Crisp incandescent core + NaN-proof polynomial halo (zero pow(0, frac) GPU hazards!)
          float core = exp(-r2 * 5.2) * smoothstep(1.0, 0.52, r2);
          float halo = rim * rim * 0.56;
          float mask = core + halo;
          vec3 col = clamp(vColor * mask, vec3(0.0), vec3(8.5));
          gl_FragColor = vec4(col, clamp(vAlpha * mask, 0.0, 1.0));
        }
      `,
    });

    this.mesh = new THREE.Mesh(instGeo, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 10;
  }

  public spawn(opts: ParticleSpawnOpts, seed = Math.random()): void {
    const i4 = this.cursor * 4;
    this.spawnPosSize[i4] = opts.pos.x;
    this.spawnPosSize[i4 + 1] = opts.pos.y;
    this.spawnPosSize[i4 + 2] = opts.pos.z;
    this.spawnPosSize[i4 + 3] = opts.size;

    this.velLife[i4] = opts.vel.x;
    this.velLife[i4 + 1] = opts.vel.y;
    this.velLife[i4 + 2] = opts.vel.z;
    this.velLife[i4 + 3] = 1 / Math.max(opts.life, 0.05);

    this.timeSeedDrag[i4] = this.currentTime;
    this.timeSeedDrag[i4 + 1] = seed;
    this.timeSeedDrag[i4 + 2] = opts.drag ?? 1.4;
    this.timeSeedDrag[i4 + 3] = opts.gravity ?? -2.5;

    this.colorStart[i4] = opts.colorStart[0];
    this.colorStart[i4 + 1] = opts.colorStart[1];
    this.colorStart[i4 + 2] = opts.colorStart[2];
    this.colorStart[i4 + 3] = opts.turbulence ?? 0.35;

    this.colorEnd[i4] = opts.colorEnd[0];
    this.colorEnd[i4 + 1] = opts.colorEnd[1];
    this.colorEnd[i4 + 2] = opts.colorEnd[2];
    this.colorEnd[i4 + 3] = 1.0;

    this.cursor = (this.cursor + 1) % MAX_PARTICLES;
    this.dirty = true;
  }

  public spawnBurst(
    origin: THREE.Vector3,
    count: number,
    opts: {
      speedMin: number;
      speedMax: number;
      sizeMin: number;
      sizeMax: number;
      lifeMin: number;
      lifeMax: number;
      colorStart: [number, number, number];
      colorEnd: [number, number, number];
      gravity?: number;
      drag?: number;
      upBias?: number;
      spreadRadius?: number;
      turbulence?: number;
    }
  ): void {
    const tmpPos = new THREE.Vector3();
    const tmpVel = new THREE.Vector3();
    const spread = opts.spreadRadius ?? 0.12;
    const upBias = opts.upBias ?? 0.25;

    for (let i = 0; i < count; i++) {
      // Uniform sphere direction
      const u = Math.random() * 2 - 1;
      const theta = Math.random() * Math.PI * 2;
      const r = Math.sqrt(Math.max(0, 1 - u * u));
      tmpVel.set(r * Math.cos(theta), u + upBias, r * Math.sin(theta)).normalize();

      const spd = opts.speedMin + Math.random() * (opts.speedMax - opts.speedMin);
      tmpVel.multiplyScalar(spd);

      tmpPos.copy(origin);
      if (spread > 0) {
        tmpPos.x += (Math.random() - 0.5) * spread * 2;
        tmpPos.y += (Math.random() - 0.5) * spread * 2;
        tmpPos.z += (Math.random() - 0.5) * spread * 2;
      }

      this.spawn({
        pos: tmpPos,
        vel: tmpVel,
        size: opts.sizeMin + Math.random() * (opts.sizeMax - opts.sizeMin),
        life: opts.lifeMin + Math.random() * (opts.lifeMax - opts.lifeMin),
        drag: opts.drag ?? 2.2,
        gravity: opts.gravity ?? -3.2,
        colorStart: opts.colorStart,
        colorEnd: opts.colorEnd,
        turbulence: opts.turbulence ?? 0.4,
      });
    }
  }

  public update(timeSec: number): void {
    this.currentTime = timeSec;
    this.material.uniforms.uTime.value = timeSec;
    if (this.dirty) {
      this.attrPosSize.needsUpdate = true;
      this.attrVelLife.needsUpdate = true;
      this.attrTimeSeed.needsUpdate = true;
      this.attrColStart.needsUpdate = true;
      this.attrColEnd.needsUpdate = true;
      this.dirty = false;
    }
  }
}
