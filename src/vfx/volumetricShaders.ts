import * as THREE from 'three';

/**
 * 1. RAYMARCHED VOLUMETRIC FIRE / AETHER CORE SHADER
 * 22 jittered raymarch steps through advected 3D value-noise FBM with Beer-Lambert absorption
 * and HDR blackbody/arcane emission ramp. Drives Pyroclasm Orbs, Supernova Meteors & Singularity Cores!
 */
export function createVolumetricOrbMaterial(
  coreColor: THREE.Color,
  midColor: THREE.Color,
  outerColor: THREE.Color
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uCoreCol: { value: coreColor.clone() },
      uMidCol: { value: midColor.clone() },
      uOuterCol: { value: outerColor.clone() },
      uIntensity: { value: 2.8 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vLocalPos;
      varying vec3 vWorldPos;
      varying vec3 vLocalCam;
      void main() {
        vLocalPos = position;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vLocalCam = (inverse(modelMatrix) * vec4(cameraPosition, 1.0)).xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uCoreCol;
      uniform vec3 uMidCol;
      uniform vec3 uOuterCol;
      uniform float uIntensity;

      varying vec3 vLocalPos;
      varying vec3 vWorldPos;
      varying vec3 vLocalCam;

      float hash3(vec3 p) {
        p = fract(p * 0.3183099 + 0.1);
        p *= 17.0;
        return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
      }

      float noise3(vec3 x) {
        vec3 i = floor(x);
        vec3 f = fract(x);
        f = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(mix(hash3(i + vec3(0,0,0)), hash3(i + vec3(1,0,0)), f.x),
              mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
          mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x),
              mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y),
          f.z
        );
      }

      float fbm3(vec3 p) {
        float v = 0.0;
        float a = 0.5;
        for (int i = 0; i < 3; i++) {
          v += a * noise3(p);
          p = p * 2.04 + vec3(0.0, -uTime * 1.4, uTime * 0.6);
          a *= 0.5;
        }
        return v;
      }

      void main() {
        vec3 ro = vLocalCam;
        vec3 rd = normalize(vLocalPos - vLocalCam);

        // Intersect unit sphere r = 1.0 in local space
        float b = dot(ro, rd);
        float c = dot(ro, ro) - 1.0;
        float h = b * b - c;
        if (h < 0.0) discard;
        h = sqrt(h);
        float tNear = max(0.0, -b - h);
        float tFar = -b + h;

        const int STEPS = 20;
        float dt = (tFar - tNear) / float(STEPS);
        // Interleaved gradient noise jitter prevents banding at compact step counts
        float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
        float t = tNear + dt * jitter;

        vec3 accum = vec3(0.0);
        float trans = 1.0;

        for (int i = 0; i < STEPS; i++) {
          vec3 p = ro + rd * t;
          float r = length(p);
          if (r < 1.0) {
            float n = fbm3(p * 2.8 + vec3(0.0, -uTime * 2.4, 0.0));
            float radial = 1.0 - r;
            float density = clamp((radial * 1.45 + (n - 0.42) * 0.95), 0.0, 1.0);
            density = pow(density, 1.55);

            // Blackbody / Arcane thermal ramp: outer -> mid -> incandescent white-hot core
            vec3 sampleCol = mix(uOuterCol, uMidCol, smoothstep(0.12, 0.55, density));
            sampleCol = mix(sampleCol, uCoreCol, smoothstep(0.55, 0.92, density));

            float stepEmit = density * dt * 2.8 * uIntensity;
            accum += trans * sampleCol * stepEmit;
            trans *= exp(-density * dt * 1.85);
            if (trans < 0.04) break;
          }
          t += dt;
        }

        float alpha = clamp(1.0 - trans, 0.0, 1.0);
        if (alpha < 0.01) discard;
        gl_FragColor = vec4(accum, alpha);
      }
    `,
  });
}

/**
 * 2. RAYMARCHED / SPIRALING VOLUMETRIC SOLAR JUDGMENT PILLAR SHADER (Templar Ultimate)
 */
export function createSolarPillarMaterial(colorCore: THREE.Color, colorEdge: THREE.Color): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uAge: { value: 0 }, // 0..1 normalized lifetime
      uCore: { value: colorCore.clone() },
      uEdge: { value: colorEdge.clone() },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vNormal = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - wp.xyz);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uAge;
      uniform vec3 uCore;
      uniform vec3 uEdge;
      varying vec2 vUv;
      varying vec3 vNormal;
      varying vec3 vViewDir;

      void main() {
        float angle = vUv.x * 6.2831853;
        float spiralA = sin(angle * 4.0 + vUv.y * 10.0 - uTime * 9.0) * 0.5 + 0.5;
        float spiralB = sin(angle * 7.0 - vUv.y * 16.0 - uTime * 13.0) * 0.5 + 0.5;
        float flame = pow(spiralA * 0.65 + spiralB * 0.45, 1.4);

        float fresnel = pow(abs(dot(normalize(vNormal), normalize(vViewDir))), 0.85);
        float verticalFade = smoothstep(0.0, 0.12, vUv.y) * pow(1.0 - vUv.y, 1.15);
        float lifeEnv = smoothstep(0.0, 0.08, uAge) * (1.0 - smoothstep(0.55, 1.0, uAge));

        vec3 col = mix(uEdge, uCore, clamp(flame * 0.75 + fresnel * 0.5, 0.0, 1.0)) * 3.4;
        float alpha = clamp((0.35 + flame * 0.65) * fresnel * verticalFade * lifeEnv, 0.0, 1.0);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
}

/**
 * 3. FRESNEL HEX-RUNE ENERGY BARRIER SHADER (Templar RMB Aegis of Dawn!)
 * Features Fresnel edge glow, animated hexagonal arcane lattice, and 4 dynamic world-space hit ripples!
 */
export function createAegisBarrierMaterial(colorHex: number): THREE.ShaderMaterial {
  const baseCol = new THREE.Color(colorHex);
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: baseCol },
      uOpacity: { value: 0.92 },
      uHitPoints: {
        value: [
          new THREE.Vector4(0, -999, 0, -99),
          new THREE.Vector4(0, -999, 0, -99),
          new THREE.Vector4(0, -999, 0, -99),
          new THREE.Vector4(0, -999, 0, -99),
        ],
      },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      uniform float uOpacity;
      uniform vec4 uHitPoints[4];

      varying vec2 vUv;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;

      // Crisp procedural hexagon distance field
      float hexDist(vec2 p) {
        p = abs(p);
        float c = dot(p, normalize(vec2(1.0, 1.7320508)));
        return max(c, p.x);
      }

      float hexGrid(vec2 uv) {
        vec2 r = vec2(1.0, 1.7320508);
        vec2 h = r * 0.5;
        vec2 a = mod(uv, r) - h;
        vec2 b = mod(uv - h, r) - h;
        vec2 gv = dot(a, a) < dot(b, b) ? a : b;
        float d = 0.5 - hexDist(gv);
        return smoothstep(0.06, 0.012, d);
      }

      void main() {
        vec3 V = normalize(cameraPosition - vWorldPos);
        float ndv = abs(dot(normalize(vWorldNormal), V));
        float fresnel = pow(1.0 - ndv, 2.6);

        // Shield edge border glow
        vec2 centered = (vUv - 0.5) * 2.0;
        float edgeDist = max(abs(centered.x), abs(centered.y));
        float rimGlow = smoothstep(0.76, 0.99, edgeDist);

        // Animated hex arcane lattice + diagonal scan pulse
        float hex = hexGrid(vUv * vec2(14.0, 9.0));
        float scan = smoothstep(0.92, 1.0, sin(vUv.y * 12.0 - uTime * 4.5));

        // Crackling golden electric lightning veins across shield barrier!
        float boltWaveA = sin(vUv.y * 16.0 + uTime * 9.0 + sin(vUv.x * 22.0 - uTime * 6.0) * 1.4);
        float boltWaveB = sin(vUv.x * 18.0 - uTime * 7.5 + cos(vUv.y * 19.0 + uTime * 8.0) * 1.3);
        float crackle = pow(1.0 - min(abs(boltWaveA), abs(boltWaveB)), 16.0) * (0.45 + 0.55 * sin(uTime * 19.0 + vUv.x * 11.0));

        // Dynamic impact ripples at exact hit world coordinates!
        float rippleSum = 0.0;
        for (int i = 0; i < 4; i++) {
          float age = uTime - uHitPoints[i].w;
          if (age > 0.0 && age < 0.85) {
            float d = distance(vWorldPos, uHitPoints[i].xyz);
            float waveRadius = age * 3.8;
            float ring = exp(-pow((d - waveRadius) * 7.5, 2.0)) * (1.0 - age / 0.85);
            float flash = exp(-d * 3.2) * (1.0 - smoothstep(0.0, 0.25, age));
            rippleSum += (ring * 2.2 + flash * 1.8);
          }
        }

        float alpha = (0.14 + fresnel * 0.65 + rimGlow * 0.82 + hex * 0.36 + scan * 0.20 + crackle * 0.65 + rippleSum * 0.85) * uOpacity;
        vec3 col = uColor * (1.40 + fresnel * 1.7 + rimGlow * 2.5 + hex * 0.85 + crackle * 2.8 + rippleSum * 3.5);
        col += vec3(1.0, 0.97, 0.86) * (rimGlow * 0.95 + crackle * 1.45 + rippleSum * 1.6);

        gl_FragColor = vec4(col, clamp(alpha, 0.0, 0.96));
      }
    `,
  });
}

/**
 * 4. ROTATING CATHEDRAL RUNIC GROUND SIGIL SHADER
 * Drives Templar Q (Consecrated Sun-Ring) & Aetherweaver Q (Aether Singularity Vortex)!
 */
export function createRunicGroundSigilMaterial(
  colorPrimary: THREE.Color,
  colorSecondary: THREE.Color,
  isVortex: boolean
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uAge: { value: 0 }, // 0..1
      uPrimary: { value: colorPrimary.clone() },
      uSecondary: { value: colorSecondary.clone() },
      uVortex: { value: isVortex ? 1.0 : 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uAge;
      uniform vec3 uPrimary;
      uniform vec3 uSecondary;
      uniform float uVortex;
      varying vec2 vUv;

      void main() {
        vec2 p = (vUv - 0.5) * 2.0;
        float r = length(p);
        if (r > 1.0) discard;

        float ang = atan(p.y, p.x);
        float rotA = ang + uTime * (uVortex > 0.5 ? 2.4 : 0.65);
        float rotB = ang - uTime * (uVortex > 0.5 ? 3.2 : 1.1);

        // Outer concentric arcane rings + glyph ticks + inward/outward wave pulse
        float outerRing = exp(-pow((r - 0.92) * 28.0, 2.0));
        float midRing = exp(-pow((r - 0.66) * 24.0, 2.0));
        float innerRing = exp(-pow((r - 0.32) * 22.0, 2.0));

        float glyphs = smoothstep(0.15, 0.6, sin(rotA * 18.0)) * smoothstep(0.68, 0.72, r) * smoothstep(0.90, 0.86, r);
        float star = exp(-pow(abs(sin(rotB * 4.0)) * 5.0 * r, 2.0)) * smoothstep(0.92, 0.15, r) * 0.55;

        float waveDir = uVortex > 0.5 ? (r * 5.0 + uTime * 3.8) : (r * 5.0 - uTime * 3.0);
        float wave = pow(0.5 + 0.5 * sin(waveDir), 4.0) * (1.0 - r * 0.6) * 0.45;

        float swirl = uVortex > 0.5
          ? pow(0.5 + 0.5 * sin(ang * 5.0 + r * 14.0 - uTime * 7.5), 3.0) * (1.0 - r) * 0.85
          : 0.0;

        float env = smoothstep(0.0, 0.08, uAge) * (1.0 - smoothstep(0.84, 1.0, uAge));
        float pattern = outerRing * 1.4 + midRing * 0.95 + innerRing * 0.8 + glyphs * 1.1 + star + wave + swirl;

        vec3 col = mix(uSecondary, uPrimary, clamp(outerRing + glyphs + innerRing, 0.0, 1.0)) * (1.65 + outerRing * 1.2);
        float alpha = clamp(pattern * env * 0.92, 0.0, 1.0);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
}

/**
 * 5. VELOCITY-GATED WEAPON & SPELL RIBBON TRAIL
 * Smooth camera-visible triangle strip recording blade grip->tip or projectile tail segments!
 */
export class RibbonTrail {
  public readonly mesh: THREE.Mesh;
  private readonly maxSegments: number;
  private readonly positions: Float32Array;
  private readonly uvs: Float32Array;
  private readonly pointsA: THREE.Vector3[] = [];
  private readonly pointsB: THREE.Vector3[] = [];
  private readonly material: THREE.ShaderMaterial;
  private activeCount = 0;

  constructor(maxSegments: number, colorHex: number, intensity = 3.2) {
    this.maxSegments = maxSegments;
    const vertCount = maxSegments * 2;
    this.positions = new Float32Array(vertCount * 3);
    this.uvs = new Float32Array(vertCount * 2);

    const indices: number[] = [];
    for (let i = 0; i < maxSegments - 1; i++) {
      const v0 = i * 2;
      const v1 = v0 + 1;
      const v2 = v0 + 2;
      const v3 = v0 + 3;
      indices.push(v0, v1, v2, v1, v3, v2);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(this.uvs, 2));
    geo.setIndex(indices);

    this.material = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uColor: { value: new THREE.Color(colorHex) },
        uIntensity: { value: intensity },
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform vec3 uColor;
        uniform float uIntensity;
        varying vec2 vUv;
        void main() {
          // vUv.x: 0 = fresh head, 1 = fading tail; vUv.y: 0 = grip, 1 = blazing tip
          float ageFade = pow(1.0 - vUv.x, 1.8);
          float edgeHot = smoothstep(0.0, 0.85, vUv.y);
          float alpha = ageFade * (0.25 + edgeHot * 0.75);
          vec3 col = mix(uColor, vec3(1.0, 0.98, 0.92), pow(edgeHot, 2.2) * 0.65) * uIntensity;
          gl_FragColor = vec4(col, alpha * 0.88);
        }
      `,
    });

    this.mesh = new THREE.Mesh(geo, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 8;

    for (let i = 0; i < maxSegments; i++) {
      this.pointsA.push(new THREE.Vector3());
      this.pointsB.push(new THREE.Vector3());
    }
  }

  public setColor(colorHex: number): void {
    this.material.uniforms.uColor.value.setHex(colorHex);
  }

  public pushSample(a: THREE.Vector3, b: THREE.Vector3): void {
    for (let i = this.maxSegments - 1; i > 0; i--) {
      this.pointsA[i].copy(this.pointsA[i - 1]);
      this.pointsB[i].copy(this.pointsB[i - 1]);
    }
    this.pointsA[0].copy(a);
    this.pointsB[0].copy(b);
    this.activeCount = Math.min(this.maxSegments, this.activeCount + 1);
    this.rebuildBuffers();
  }

  public decay(): void {
    if (this.activeCount === 0) {
      this.mesh.visible = false;
      return;
    }
    // Collapse head forward so ribbon smoothly dissolves rather than popping
    this.activeCount = Math.max(0, this.activeCount - 1);
    if (this.activeCount < 2) {
      this.mesh.visible = false;
      return;
    }
    this.rebuildBuffers();
  }

  public clear(): void {
    this.activeCount = 0;
    this.mesh.visible = false;
  }

  private rebuildBuffers(): void {
    if (this.activeCount < 2) {
      this.mesh.visible = false;
      return;
    }
    this.mesh.visible = true;
    for (let i = 0; i < this.maxSegments; i++) {
      const idx = Math.min(i, this.activeCount - 1);
      const pA = this.pointsA[idx];
      const pB = this.pointsB[idx];
      const vIdx = i * 6;
      this.positions[vIdx] = pA.x;
      this.positions[vIdx + 1] = pA.y;
      this.positions[vIdx + 2] = pA.z;
      this.positions[vIdx + 3] = pB.x;
      this.positions[vIdx + 4] = pB.y;
      this.positions[vIdx + 5] = pB.z;

      const u = i / Math.max(1, this.activeCount - 1);
      const uvIdx = i * 4;
      this.uvs[uvIdx] = u;
      this.uvs[uvIdx + 1] = 0;
      this.uvs[uvIdx + 2] = u;
      this.uvs[uvIdx + 3] = 1;
    }
    this.mesh.geometry.attributes.position.needsUpdate = true;
    this.mesh.geometry.attributes.uv.needsUpdate = true;
  }

  public dispose(): void {
    this.mesh.geometry.dispose();
    this.material.dispose();
  }
}

/**
 * 6. POOLED GROUND SCORCH / ARCANE CRATER DECAL SHADER
 */
export function createGroundDecalMaterial(colorHex: number, isArcane: boolean): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    uniforms: {
      uColor: { value: new THREE.Color(colorHex) },
      uFade: { value: 1.0 },
      uArcane: { value: isArcane ? 1.0 : 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uFade;
      uniform float uArcane;
      varying vec2 vUv;
      void main() {
        vec2 p = (vUv - 0.5) * 2.0;
        float r = length(p);
        if (r > 1.0) discard;
        float ang = atan(p.y, p.x);
        float cracks = pow(0.5 + 0.5 * sin(ang * 9.0 + r * 6.0) * cos(ang * 5.0 - r * 9.0), 3.0);
        float charMask = smoothstep(1.0, 0.2, r) * 0.78;
        float emberGlow = cracks * smoothstep(0.95, 0.15, r) * uFade;
        vec3 scorchCol = mix(vec3(0.05, 0.04, 0.05), uColor * (uArcane > 0.5 ? 2.6 : 2.2), emberGlow);
        float alpha = (charMask * 0.72 + emberGlow * 0.55) * uFade;
        gl_FragColor = vec4(scorchCol, clamp(alpha, 0.0, 0.92));
      }
    `,
  });
}
