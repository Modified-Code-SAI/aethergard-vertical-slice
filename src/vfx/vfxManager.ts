import * as THREE from 'three';
import { GPUParticleSystem } from './gpuParticles';
import {
  createGroundDecalMaterial,
  createRunicGroundSigilMaterial,
  createSolarPillarMaterial,
  createVolumetricOrbMaterial,
} from './volumetricShaders';

interface ShockwaveEffect {
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  age: number;
  maxAge: number;
  startScale: number;
  endScale: number;
}

interface PillarEffect {
  mesh: THREE.Mesh;
  mat: THREE.ShaderMaterial;
  age: number;
  maxAge: number;
}

interface GroundSigilEffect {
  mesh: THREE.Mesh;
  mat: THREE.ShaderMaterial;
  age: number;
  maxAge: number;
}

interface DecalEffect {
  mesh: THREE.Mesh;
  mat: THREE.ShaderMaterial;
  age: number;
  maxAge: number;
}

interface FlashLightSlot {
  light: THREE.PointLight;
  age: number;
  maxAge: number;
  baseIntensity: number;
}

interface BlinkGhostEffect {
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  age: number;
  maxAge: number;
}

export class VFXManager {
  public readonly particles: GPUParticleSystem;
  private readonly scene: THREE.Scene;
  private readonly shockwaves: ShockwaveEffect[] = [];
  private readonly pillars: PillarEffect[] = [];
  private readonly sigils: GroundSigilEffect[] = [];
  private readonly decals: DecalEffect[] = [];
  private readonly ghosts: BlinkGhostEffect[] = [];
  private readonly flashLights: FlashLightSlot[] = [];
  private nextLightIdx = 0;

  private readonly sharedRingGeo = new THREE.RingGeometry(0.76, 1.0, 36);
  private readonly sharedPillarGeo = new THREE.CylinderGeometry(1.0, 1.25, 11.0, 24, 1, true);
  private readonly sharedSigilGeo = new THREE.PlaneGeometry(2, 2);
  private readonly sharedDecalGeo = new THREE.PlaneGeometry(2, 2);
  private readonly sharedGhostGeo = new THREE.CapsuleGeometry(0.32, 1.15, 6, 12);

  private ambientTimer = 0;
  private readonly brazierPositions: THREE.Vector3[];

  constructor(scene: THREE.Scene, brazierPositions: THREE.Vector3[]) {
    this.scene = scene;
    this.brazierPositions = brazierPositions;
    this.particles = new GPUParticleSystem();
    scene.add(this.particles.mesh);

    this.sharedRingGeo.rotateX(-Math.PI / 2);
    this.sharedSigilGeo.rotateX(-Math.PI / 2);
    this.sharedDecalGeo.rotateX(-Math.PI / 2);
    this.sharedPillarGeo.translate(0, 5.5, 0);

    // 4 pooled dynamic spell lights so fireballs & ultimates cast live colored illumination on armor & stone!
    for (let i = 0; i < 4; i++) {
      const light = new THREE.PointLight(0xffffff, 0, 14, 1.8);
      light.castShadow = false;
      scene.add(light);
      this.flashLights.push({ light, age: 99, maxAge: 1, baseIntensity: 0 });
    }
  }

  public spawnLightFlash(pos: THREE.Vector3, colorHex: number, intensity: number, duration = 0.45): void {
    const slot = this.flashLights[this.nextLightIdx];
    this.nextLightIdx = (this.nextLightIdx + 1) % this.flashLights.length;
    slot.light.position.copy(pos);
    slot.light.color.setHex(colorHex);
    slot.light.intensity = intensity;
    slot.baseIntensity = intensity;
    slot.age = 0;
    slot.maxAge = duration;
  }

  public spawnShockwave(
    pos: THREE.Vector3,
    colorHex: number,
    startScale: number,
    endScale: number,
    duration = 0.42
  ): void {
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(colorHex).multiplyScalar(2.6),
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(this.sharedRingGeo, mat);
    mesh.position.set(pos.x, pos.y + 0.08, pos.z);
    mesh.scale.setScalar(startScale);
    this.scene.add(mesh);
    this.shockwaves.push({ mesh, mat, age: 0, maxAge: duration, startScale, endScale });
  }

  public spawnSolarPillar(
    pos: THREE.Vector3,
    radius: number,
    duration = 1.35,
    isEnemy = false
  ): void {
    const core = isEnemy ? new THREE.Color(1.0, 0.52, 0.25) : new THREE.Color(1.0, 0.96, 0.72);
    const edge = isEnemy ? new THREE.Color(1.0, 0.14, 0.08) : new THREE.Color(1.0, 0.62, 0.12);
    const mat = createSolarPillarMaterial(core, edge);
    const mesh = new THREE.Mesh(this.sharedPillarGeo, mat);
    mesh.position.set(pos.x, pos.y, pos.z);
    mesh.scale.set(radius, 1, radius);
    mesh.renderOrder = 7;
    this.scene.add(mesh);
    this.pillars.push({ mesh, mat, age: 0, maxAge: duration });
  }

  public spawnRunicSigil(
    pos: THREE.Vector3,
    radius: number,
    duration: number,
    primaryHex: number,
    secondaryHex: number,
    isVortex: boolean
  ): THREE.Mesh {
    const mat = createRunicGroundSigilMaterial(
      new THREE.Color(primaryHex),
      new THREE.Color(secondaryHex),
      isVortex
    );
    const mesh = new THREE.Mesh(this.sharedSigilGeo, mat);
    mesh.position.set(pos.x, pos.y + 0.06, pos.z);
    mesh.scale.setScalar(radius);
    mesh.renderOrder = 5;
    this.scene.add(mesh);
    this.sigils.push({ mesh, mat, age: 0, maxAge: duration });
    return mesh;
  }

  public spawnGroundDecal(pos: THREE.Vector3, radius: number, colorHex: number, isArcane: boolean): void {
    // Cap active decals to 32 (ring-buffer eviction) to keep draw calls ultra-low
    if (this.decals.length >= 28) {
      const oldest = this.decals.shift()!;
      this.scene.remove(oldest.mesh);
      oldest.mat.dispose();
    }
    const mat = createGroundDecalMaterial(colorHex, isArcane);
    const mesh = new THREE.Mesh(this.sharedDecalGeo, mat);
    mesh.position.set(pos.x, pos.y + 0.035, pos.z);
    mesh.rotation.y = Math.random() * Math.PI * 2;
    mesh.scale.setScalar(radius);
    this.scene.add(mesh);
    this.decals.push({ mesh, mat, age: 0, maxAge: 8.5 });
  }

  public spawnPhaseAfterimage(pos: THREE.Vector3, colorHex: number): void {
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(colorHex).multiplyScalar(2.4),
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      wireframe: false,
    });
    const mesh = new THREE.Mesh(this.sharedGhostGeo, mat);
    mesh.position.set(pos.x, pos.y + 0.92, pos.z);
    this.scene.add(mesh);
    this.ghosts.push({ mesh, mat, age: 0, maxAge: 0.45 });
  }

  /**
   * Builds a raymarched volumetric projectile mesh (Pyroclasm Orb, Astral Bolt, Supernova Meteor).
   */
  public createVolumetricProjectileMesh(
    radius: number,
    style: 'astral' | 'pyroclasm' | 'supernova' | 'solar_wave' | 'enemy_astral'
  ): { mesh: THREE.Mesh; mat: THREE.ShaderMaterial } {
    let core: THREE.Color;
    let mid: THREE.Color;
    let outer: THREE.Color;

    if (style === 'astral') {
      core = new THREE.Color(0.92, 0.98, 1.0);
      mid = new THREE.Color(0.22, 0.86, 1.0);
      outer = new THREE.Color(0.32, 0.25, 0.98);
    } else if (style === 'enemy_astral') {
      core = new THREE.Color(1.0, 0.90, 0.95);
      mid = new THREE.Color(1.0, 0.20, 0.45);
      outer = new THREE.Color(0.58, 0.06, 0.42);
    } else if (style === 'pyroclasm') {
      core = new THREE.Color(1.0, 0.98, 0.85);
      mid = new THREE.Color(1.0, 0.45, 0.08);
      outer = new THREE.Color(0.85, 0.08, 0.04);
    } else if (style === 'supernova') {
      core = new THREE.Color(1.0, 1.0, 0.92);
      mid = new THREE.Color(0.38, 0.82, 1.0);
      outer = new THREE.Color(0.95, 0.28, 0.98);
    } else {
      core = new THREE.Color(1.0, 0.98, 0.82);
      mid = new THREE.Color(1.0, 0.78, 0.22);
      outer = new THREE.Color(0.95, 0.42, 0.06);
    }

    const mat = createVolumetricOrbMaterial(core, mid, outer);
    const geo =
      style === 'solar_wave'
        ? new THREE.SphereGeometry(radius, 14, 10)
        : new THREE.SphereGeometry(radius, 16, 12);
    if (style === 'solar_wave') {
      geo.scale(2.4, 0.42, 0.85);
    }
    const mesh = new THREE.Mesh(geo, mat);
    mesh.renderOrder = 9;
    this.scene.add(mesh);
    return { mesh, mat };
  }

  public spawnSpellImpactExplosion(
    pos: THREE.Vector3,
    kind: 'astral' | 'pyroclasm' | 'supernova' | 'solar' | 'shield' | 'enemy'
  ): void {
    if (kind === 'astral') {
      this.particles.spawnBurst(pos, 26, {
        speedMin: 2.2,
        speedMax: 7.5,
        sizeMin: 0.14,
        sizeMax: 0.34,
        lifeMin: 0.24,
        lifeMax: 0.52,
        colorStart: [1.6, 3.6, 4.8],
        colorEnd: [0.35, 0.25, 2.2],
        gravity: -1.5,
        drag: 3.2,
      });
      this.spawnShockwave(pos, 0x38bdf8, 0.2, 1.4, 0.24);
      this.spawnLightFlash(pos, 0x38bdf8, 12, 0.22);
    } else if (kind === 'enemy') {
      this.particles.spawnBurst(pos, 24, {
        speedMin: 2.0,
        speedMax: 6.8,
        sizeMin: 0.14,
        sizeMax: 0.32,
        lifeMin: 0.24,
        lifeMax: 0.5,
        colorStart: [4.5, 0.9, 1.8],
        colorEnd: [1.8, 0.1, 0.45],
        gravity: -1.8,
        drag: 3.0,
      });
      this.spawnShockwave(pos, 0xf43f5e, 0.2, 1.35, 0.24);
      this.spawnLightFlash(pos, 0xf43f5e, 11, 0.22);
    } else if (kind === 'pyroclasm') {
      this.particles.spawnBurst(pos, 72, {
        speedMin: 3.2,
        speedMax: 11.5,
        sizeMin: 0.18,
        sizeMax: 0.48,
        lifeMin: 0.34,
        lifeMax: 0.85,
        colorStart: [3.4, 1.85, 0.42],
        colorEnd: [1.8, 0.16, 0.03],
        gravity: -4.2,
        drag: 2.3,
        upBias: 0.45,
        turbulence: 0.75,
      });
      this.spawnShockwave(pos, 0xff7b29, 0.4, 4.8, 0.42);
      this.spawnLightFlash(pos, 0xff8c2b, 20, 0.45);
      this.spawnGroundDecal(pos, 3.0, 0xff5a1f, false);
    } else if (kind === 'supernova') {
      // Cataclysmic Supernova Ultimate: Massive Arcane-Solar Nova + Double Shockwave + Scorch Crater!
      this.particles.spawnBurst(pos, 150, {
        speedMin: 4.5,
        speedMax: 17.5,
        sizeMin: 0.24,
        sizeMax: 0.68,
        lifeMin: 0.5,
        lifeMax: 1.3,
        colorStart: [2.6, 3.2, 4.5],
        colorEnd: [2.2, 0.35, 2.8],
        gravity: -2.2,
        drag: 1.85,
        upBias: 0.6,
        spreadRadius: 0.65,
        turbulence: 1.2,
      });
      this.spawnShockwave(pos, 0x38bdf8, 0.5, 9.2, 0.58);
      this.spawnShockwave(pos, 0xd946ef, 0.3, 7.0, 0.45);
      this.spawnSolarPillar(pos, 2.4, 1.15, false);
      this.spawnLightFlash(pos, 0x67e8f9, 34, 0.75);
      this.spawnGroundDecal(pos, 5.4, 0x38bdf8, true);
    } else if (kind === 'solar') {
      // Templar Solar Judgment Impact!
      this.particles.spawnBurst(pos, 130, {
        speedMin: 4.0,
        speedMax: 15.5,
        sizeMin: 0.22,
        sizeMax: 0.62,
        lifeMin: 0.48,
        lifeMax: 1.2,
        colorStart: [3.6, 2.6, 0.65],
        colorEnd: [2.0, 0.55, 0.06],
        gravity: -4.8,
        drag: 1.9,
        upBias: 0.72,
        spreadRadius: 0.55,
        turbulence: 1.0,
      });
      this.spawnShockwave(pos, 0xfbbf24, 0.6, 8.5, 0.55);
      this.spawnSolarPillar(pos, 3.2, 1.45, false);
      this.spawnLightFlash(pos, 0xfcd34d, 32, 0.75);
      this.spawnGroundDecal(pos, 5.2, 0xf59e0b, false);
    } else if (kind === 'shield') {
      this.particles.spawnBurst(pos, 24, {
        speedMin: 1.8,
        speedMax: 5.5,
        sizeMin: 0.12,
        sizeMax: 0.28,
        lifeMin: 0.2,
        lifeMax: 0.4,
        colorStart: [4.8, 3.6, 1.2],
        colorEnd: [2.2, 1.2, 0.2],
        gravity: -2.0,
        drag: 3.5,
      });
      this.spawnLightFlash(pos, 0xfbbf24, 16, 0.2);
    }
  }

  public update(dt: number, timeSec: number): void {
    this.particles.update(timeSec);

    // Ambient sunlit golden motes + flickering courtyard brazier embers!
    this.ambientTimer += dt;
    if (this.ambientTimer >= 0.06) {
      this.ambientTimer = 0;
      for (const bPos of this.brazierPositions) {
        this.particles.spawn({
          pos: new THREE.Vector3(
            bPos.x + (Math.random() - 0.5) * 0.42,
            bPos.y,
            bPos.z + (Math.random() - 0.5) * 0.42
          ),
          vel: new THREE.Vector3(
            (Math.random() - 0.5) * 0.65,
            1.4 + Math.random() * 1.5,
            (Math.random() - 0.5) * 0.65
          ),
          size: 0.14 + Math.random() * 0.2,
          life: 0.9 + Math.random() * 0.7,
          drag: 0.7,
          gravity: 0.4,
          colorStart: [4.6, 2.6, 0.45],
          colorEnd: [2.2, 0.25, 0.04],
          turbulence: 0.45,
        });
      }
      // Sunlit floating citadel golden dust motes across courtyard
      this.particles.spawn({
        pos: new THREE.Vector3(
          (Math.random() - 0.5) * 34,
          0.8 + Math.random() * 6.5,
          (Math.random() - 0.5) * 28
        ),
        vel: new THREE.Vector3(0.35, 0.15, -0.2),
        size: 0.08 + Math.random() * 0.08,
        life: 3.2,
        drag: 0.2,
        gravity: 0.0,
        colorStart: [1.6, 1.4, 0.95],
        colorEnd: [0.8, 1.1, 1.4],
        turbulence: 0.65,
      });
    }

    // Update shockwaves
    for (let i = this.shockwaves.length - 1; i >= 0; i--) {
      const sw = this.shockwaves[i];
      sw.age += dt;
      const t = Math.min(1, sw.age / sw.maxAge);
      const easeOut = 1 - Math.pow(1 - t, 3);
      sw.mesh.scale.setScalar(THREE.MathUtils.lerp(sw.startScale, sw.endScale, easeOut));
      sw.mat.opacity = (1 - t) * 0.92;
      if (sw.age >= sw.maxAge) {
        this.scene.remove(sw.mesh);
        sw.mat.dispose();
        this.shockwaves.splice(i, 1);
      }
    }

    // Update volumetric solar pillars
    for (let i = this.pillars.length - 1; i >= 0; i--) {
      const p = this.pillars[i];
      p.age += dt;
      p.mat.uniforms.uTime.value = timeSec;
      p.mat.uniforms.uAge.value = Math.min(1, p.age / p.maxAge);
      if (p.age >= p.maxAge) {
        this.scene.remove(p.mesh);
        p.mat.dispose();
        this.pillars.splice(i, 1);
      }
    }

    // Update rotating runic ground sigils
    for (let i = this.sigils.length - 1; i >= 0; i--) {
      const s = this.sigils[i];
      s.age += dt;
      s.mat.uniforms.uTime.value = timeSec;
      s.mat.uniforms.uAge.value = Math.min(1, s.age / s.maxAge);
      if (s.age >= s.maxAge) {
        this.scene.remove(s.mesh);
        s.mat.dispose();
        this.sigils.splice(i, 1);
      }
    }

    // Update ground decals
    for (let i = this.decals.length - 1; i >= 0; i--) {
      const d = this.decals[i];
      d.age += dt;
      const fade = d.age > d.maxAge * 0.65 ? 1 - (d.age - d.maxAge * 0.65) / (d.maxAge * 0.35) : 1;
      d.mat.uniforms.uFade.value = Math.max(0, fade);
      if (d.age >= d.maxAge) {
        this.scene.remove(d.mesh);
        d.mat.dispose();
        this.decals.splice(i, 1);
      }
    }

    // Update Phase Blink hologram afterimages
    for (let i = this.ghosts.length - 1; i >= 0; i--) {
      const g = this.ghosts[i];
      g.age += dt;
      const t = Math.min(1, g.age / g.maxAge);
      g.mat.opacity = (1 - t) * 0.7;
      g.mesh.scale.set(1 + t * 0.25, 1 + t * 0.12, 1 + t * 0.25);
      if (g.age >= g.maxAge) {
        this.scene.remove(g.mesh);
        g.mat.dispose();
        this.ghosts.splice(i, 1);
      }
    }

    // Update pooled dynamic spell lights
    for (const slot of this.flashLights) {
      if (slot.age < slot.maxAge) {
        slot.age += dt;
        const t = Math.min(1, slot.age / slot.maxAge);
        slot.light.intensity = slot.baseIntensity * Math.pow(1 - t, 2);
      } else if (slot.light.intensity > 0) {
        slot.light.intensity = 0;
      }
    }
  }
}
