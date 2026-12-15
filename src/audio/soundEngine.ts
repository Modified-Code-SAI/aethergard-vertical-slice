import * as THREE from 'three';

export type SoundId =
  | 'astral_bolt'
  | 'pyroclasm_cast'
  | 'pyroclasm_boom'
  | 'singularity_open'
  | 'phase_blink'
  | 'supernova_cast'
  | 'supernova_impact'
  | 'sword_cleave'
  | 'sword_hit'
  | 'shield_raise'
  | 'shield_block'
  | 'shield_break'
  | 'consecrate_slam'
  | 'valiant_charge'
  | 'solar_judgment'
  | 'step_plate'
  | 'step_boot'
  | 'footstep_stone'
  | 'jump_effort'
  | 'land_plate'
  | 'land_boot'
  | 'hit_confirm'
  | 'crit_confirm'
  | 'elim_chime';

const SOUND_MANIFEST: Record<Exclude<SoundId, 'footstep_stone'>, readonly string[]> = {
  astral_bolt: ['astral_bolt_1.wav', 'astral_bolt_2.wav', 'astral_bolt_3.wav'],
  pyroclasm_cast: ['pyroclasm_cast.wav'],
  pyroclasm_boom: ['pyroclasm_boom_1.wav', 'pyroclasm_boom_2.wav'],
  singularity_open: ['singularity_open.wav'],
  phase_blink: ['phase_blink.wav'],
  supernova_cast: ['supernova_cast.wav'],
  supernova_impact: ['supernova_impact.wav'],
  sword_cleave: ['sword_cleave_1.wav', 'sword_cleave_2.wav', 'sword_cleave_3.wav'],
  sword_hit: ['sword_hit_1.wav', 'sword_hit_2.wav', 'sword_hit_3.wav'],
  shield_raise: ['shield_raise.wav'],
  shield_block: ['shield_block_1.wav', 'shield_block_2.wav', 'shield_block_3.wav'],
  shield_break: ['shield_break.wav'],
  consecrate_slam: ['consecrate_slam.wav'],
  valiant_charge: ['valiant_charge.wav'],
  solar_judgment: ['solar_judgment.wav'],
  step_plate: ['step_plate_1.wav', 'step_plate_2.wav', 'step_plate_3.wav', 'step_plate_4.wav'],
  step_boot: ['step_boot_1.wav', 'step_boot_2.wav', 'step_boot_3.wav', 'step_boot_4.wav'],
  jump_effort: ['jump_effort.wav'],
  land_plate: ['land_plate.wav'],
  land_boot: ['land_boot.wav'],
  hit_confirm: ['hit_confirm.wav'],
  crit_confirm: ['crit_confirm.wav'],
  elim_chime: ['elim_chime.wav'],
};

const SPECIAL_ASSETS = {
  ir: 'citadel_ir.wav',
  ambient: 'ambient_citadel.wav',
} as const;

const HEAVY_DUCK_SOUNDS = new Set<SoundId>([
  'solar_judgment',
  'supernova_impact',
  'pyroclasm_boom',
  'consecrate_slam',
  'shield_break',
]);

const BASE_AMBIENT_GAIN = 0.24;

/**
 * Studio-Grade 3D HRTF Spatial Audio Engine:
 * - Parallel preloading & decoding of 40 offline-mastered Foley, modal steel & elemental WAV assets
 * - Non-repeating round-robin variant playback (zero machine-gun repetition on steps/strikes)
 * - Real stereo Sunlit Citadel courtyard convolution reverb (citadel_ir.wav)
 * - Distance-based air-absorption LPF (20 kHz near -> 2.6 kHz far, 820 Hz stone-occluded)
 * - Dynamic wet/dry courtyard reverb scaling based on distance and occlusion
 * - Seamless stereo ambient soundscape loop with dynamic ducking on ultimate detonations
 * - -3 dB master DynamicsCompressor limiter and graceful mute / headless fallback
 */
export class SpatialSoundEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private sfxBus: GainNode | null = null;
  private convolver: ConvolverNode | null = null;
  private reverbBus: GainNode | null = null;
  private ambientGain: GainNode | null = null;
  private ambientSource: AudioBufferSourceNode | null = null;

  private rawAudioBytes = new Map<string, ArrayBuffer>();
  private soundBanks = new Map<SoundId, AudioBuffer[]>();
  private lastVariantIdx = new Map<SoundId, number>();
  private irBuffer: AudioBuffer | null = null;
  private ambientBuffer: AudioBuffer | null = null;

  private preloadPromise: Promise<void> | null = null;
  private decodeStarted = false;
  private activeVoices = 0;
  private unlocked = false;
  private muted = false;
  private duckRecoverTimer: number | null = null;

  private readonly listenerPos = new THREE.Vector3(0, 2, 18);
  private readonly tmpForward = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();

  /**
   * Fetch all 40 studio WAV binaries in parallel during initial boot so audio decoding
   * happens instantaneously the moment the user clicks to enter the arena.
   */
  public preloadAudio(): Promise<void> {
    if (this.preloadPromise) return this.preloadPromise;

    const allFiles = new Set<string>([SPECIAL_ASSETS.ir, SPECIAL_ASSETS.ambient]);
    for (const files of Object.values(SOUND_MANIFEST)) {
      for (const f of files) allFiles.add(f);
    }

    this.preloadPromise = Promise.allSettled(
      Array.from(allFiles).map(async (file) => {
        const res = await fetch(`./audio/${file}`);
        if (!res.ok) return;
        const buf = await res.arrayBuffer();
        this.rawAudioBytes.set(file, buf);
      })
    ).then(() => {
      if (this.ctx && this.unlocked) {
        void this.decodeLoadedAssets(this.ctx);
      }
    });

    return this.preloadPromise;
  }

  public unlock(): void {
    if (this.unlocked) {
      if (this.ctx && this.ctx.state === 'suspended') {
        void this.ctx.resume();
      }
      if (this.ctx && !this.decodeStarted && this.rawAudioBytes.size > 0) {
        void this.decodeLoadedAssets(this.ctx);
      }
      return;
    }

    try {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      this.ctx = ctx;

      // Master safety limiter preventing clipping during chaotic ultimate clashes
      const limiter = ctx.createDynamicsCompressor();
      limiter.threshold.value = -3.0;
      limiter.knee.value = 6.0;
      limiter.ratio.value = 12.0;
      limiter.attack.value = 0.003;
      limiter.release.value = 0.14;
      limiter.connect(ctx.destination);

      const masterGain = ctx.createGain();
      masterGain.gain.value = this.muted ? 0.0 : 1.0;
      masterGain.connect(limiter);
      this.masterGain = masterGain;

      // Dry spatial SFX bus
      const sfxBus = ctx.createGain();
      sfxBus.gain.value = 0.88;
      sfxBus.connect(masterGain);
      this.sfxBus = sfxBus;

      // Stereo Sunlit Citadel convolution reverb bus (initial fallback IR swapped once citadel_ir.wav decodes)
      const convolver = ctx.createConvolver();
      convolver.buffer = this.buildFallbackImpulseResponse(ctx, 1.35);
      this.convolver = convolver;

      const reverbBus = ctx.createGain();
      reverbBus.gain.value = 0.85;
      reverbBus.connect(convolver);
      convolver.connect(masterGain);
      this.reverbBus = reverbBus;

      // Dedicated ambient courtyard soundscape bus
      const ambientGain = ctx.createGain();
      ambientGain.gain.value = 0.0;
      ambientGain.connect(masterGain);
      this.ambientGain = ambientGain;

      this.unlocked = true;
      if (ctx.state === 'suspended') {
        void ctx.resume();
      }

      // Kick off preload if caller didn't call preloadAudio() yet, then decode everything
      if (!this.preloadPromise) {
        void this.preloadAudio();
      } else {
        void this.decodeLoadedAssets(ctx);
      }
    } catch {
      // Headless environments without audio hardware safely no-op
    }
  }

  public isMuted(): boolean {
    return this.muted;
  }

  public setMuted(muted: boolean): void {
    this.muted = muted;
    if (this.ctx && this.masterGain) {
      this.masterGain.gain.setTargetAtTime(muted ? 0.0 : 1.0, this.ctx.currentTime, 0.025);
    }
  }

  public toggleMute(): boolean {
    this.setMuted(!this.muted);
    return this.muted;
  }

  public syncListener(camera: THREE.PerspectiveCamera): void {
    camera.getWorldPosition(this.listenerPos);
    if (!this.ctx || !this.unlocked) return;

    const listener = this.ctx.listener;
    const now = this.ctx.currentTime;
    camera.getWorldDirection(this.tmpForward);
    this.tmpUp.set(0, 1, 0).applyQuaternion(camera.quaternion);

    if (listener.positionX) {
      listener.positionX.setTargetAtTime(this.listenerPos.x, now, 0.014);
      listener.positionY.setTargetAtTime(this.listenerPos.y, now, 0.014);
      listener.positionZ.setTargetAtTime(this.listenerPos.z, now, 0.014);
      listener.forwardX.setTargetAtTime(this.tmpForward.x, now, 0.014);
      listener.forwardY.setTargetAtTime(this.tmpForward.y, now, 0.014);
      listener.forwardZ.setTargetAtTime(this.tmpForward.z, now, 0.014);
      listener.upX.setTargetAtTime(this.tmpUp.x, now, 0.014);
      listener.upY.setTargetAtTime(this.tmpUp.y, now, 0.014);
      listener.upZ.setTargetAtTime(this.tmpUp.z, now, 0.014);
    }
  }

  public play3D(
    id: SoundId,
    worldPos: THREE.Vector3,
    opts?: { gain?: number; pitchBias?: number; occluded?: boolean; reverbScale?: number }
  ): void {
    if (!this.ctx || !this.sfxBus || !this.reverbBus || !this.unlocked) return;
    if (this.activeVoices >= 32) return;

    const buf = this.pickVariantBuffer(id);
    if (!buf) return;

    const ctx = this.ctx;
    const src = ctx.createBufferSource();
    src.buffer = buf;

    // Subtle organic micro-variation (the multi-variant studio assets carry the primary timbre diversity)
    const pitchJitter = 0.965 + Math.random() * 0.07;
    src.playbackRate.value = pitchJitter * (opts?.pitchBias ?? 1.0);

    const dist = this.listenerPos.distanceTo(worldPos);
    const occluded = Boolean(opts?.occluded);

    const voiceGain = ctx.createGain();
    const baseGain = (opts?.gain ?? 0.88) * (0.93 + Math.random() * 0.14);
    voiceGain.gain.value = occluded ? baseGain * 0.56 : baseGain;

    // Physical air-absorption + stone-wall occlusion low-pass filter
    const lpf = ctx.createBiquadFilter();
    lpf.type = 'lowpass';
    if (occluded) {
      lpf.frequency.value = 820;
      lpf.Q.value = 0.65;
    } else {
      const distNorm = Math.min(1, Math.max(0, (dist - 3.0) / 37.0));
      // Smooth exponential high-frequency air rolloff: 20 kHz close -> 2.6 kHz far across courtyard
      lpf.frequency.value = 20000 * Math.pow(2600 / 20000, distNorm);
      lpf.Q.value = 0.55;
    }

    // True 3D HRTF spatializer
    const panner = ctx.createPanner();
    panner.panningModel = 'HRTF';
    panner.distanceModel = 'inverse';
    panner.refDistance = 2.4;
    panner.maxDistance = 85;
    panner.rolloffFactor = 1.12;
    panner.positionX.value = worldPos.x;
    panner.positionY.value = worldPos.y;
    panner.positionZ.value = worldPos.z;

    // Distance-scaled courtyard cathedral reverb send (close = crisp dry punch, far = lush stone echo)
    const distWet = 0.15 + Math.min(0.38, Math.max(0, (dist - 3.5) * 0.016)) + (occluded ? 0.12 : 0.0);
    const sendGain = ctx.createGain();
    sendGain.gain.value = distWet * (opts?.reverbScale ?? 1.0);

    src.connect(voiceGain);
    voiceGain.connect(lpf);
    lpf.connect(panner);
    panner.connect(this.sfxBus);
    panner.connect(sendGain);
    sendGain.connect(this.reverbBus);

    // Cinema dynamic ducking of ambient wind/hearth bed on heavy detonations & ultimates
    if (HEAVY_DUCK_SOUNDS.has(id) && dist < 28) {
      this.duckAmbient(id === 'solar_judgment' || id === 'supernova_impact' ? 1.55 : 0.9);
    }

    this.activeVoices++;
    src.onended = () => {
      this.activeVoices = Math.max(0, this.activeVoices - 1);
      src.disconnect();
      voiceGain.disconnect();
      lpf.disconnect();
      panner.disconnect();
      sendGain.disconnect();
    };
    src.start();
  }

  public playUI(id: SoundId, gain = 0.48, pitch = 1.0): void {
    if (!this.ctx || !this.sfxBus || !this.unlocked) return;
    const buf = this.pickVariantBuffer(id);
    if (!buf) return;

    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = pitch * (0.98 + Math.random() * 0.04);

    const g = this.ctx.createGain();
    g.gain.value = gain;

    src.connect(g);
    g.connect(this.sfxBus);
    src.onended = () => {
      src.disconnect();
      g.disconnect();
    };
    src.start();
  }

  private pickVariantBuffer(id: SoundId): AudioBuffer | null {
    const resolvedId: SoundId = id === 'footstep_stone' ? 'step_boot' : id;
    const variants = this.soundBanks.get(resolvedId);
    if (!variants || variants.length === 0) return null;
    if (variants.length === 1) return variants[0];

    const prev = this.lastVariantIdx.get(resolvedId) ?? -1;
    // Non-repeating round-robin shuffle
    const step = 1 + Math.floor(Math.random() * (variants.length - 1));
    const idx = prev < 0 ? Math.floor(Math.random() * variants.length) : (prev + step) % variants.length;
    this.lastVariantIdx.set(resolvedId, idx);
    return variants[idx];
  }

  private duckAmbient(holdSec: number): void {
    if (!this.ctx || !this.ambientGain || !this.ambientSource) return;
    const now = this.ctx.currentTime;
    this.ambientGain.gain.cancelScheduledValues(now);
    this.ambientGain.gain.setTargetAtTime(0.06, now, 0.05);
    if (this.duckRecoverTimer !== null) {
      window.clearTimeout(this.duckRecoverTimer);
    }
    this.duckRecoverTimer = window.setTimeout(() => {
      if (this.ctx && this.ambientGain) {
        this.ambientGain.gain.setTargetAtTime(BASE_AMBIENT_GAIN, this.ctx.currentTime, 0.35);
      }
      this.duckRecoverTimer = null;
    }, Math.round(holdSec * 1000));
  }

  private async decodeLoadedAssets(ctx: AudioContext): Promise<void> {
    if (this.decodeStarted) return;
    this.decodeStarted = true;

    const decodeFile = async (file: string): Promise<AudioBuffer | null> => {
      const bytes = this.rawAudioBytes.get(file);
      if (!bytes) return null;
      try {
        // Clone ArrayBuffer because Web Audio detaches transferred buffers on decode
        return await ctx.decodeAudioData(bytes.slice(0));
      } catch {
        return null;
      }
    };

    // 1. Decode stereo courtyard impulse response & seamless ambient soundscape first
    const [irBuf, ambBuf] = await Promise.all([
      decodeFile(SPECIAL_ASSETS.ir),
      decodeFile(SPECIAL_ASSETS.ambient),
    ]);

    if (irBuf && this.convolver) {
      this.irBuffer = irBuf;
      this.convolver.buffer = irBuf;
    }

    if (ambBuf) {
      this.ambientBuffer = ambBuf;
      this.startAmbientLoop();
    }

    // 2. Decode all 23 multi-variant combat, spell, Foley, and UI sound banks in parallel
    const entries = Object.entries(SOUND_MANIFEST) as [Exclude<SoundId, 'footstep_stone'>, readonly string[]][];
    await Promise.all(
      entries.map(async ([soundId, files]) => {
        const decoded = await Promise.all(files.map((f) => decodeFile(f)));
        const valid = decoded.filter((b): b is AudioBuffer => b !== null);
        if (valid.length > 0) {
          this.soundBanks.set(soundId, valid);
        }
      })
    );

    // Release raw compressed copies once decoded into Web Audio memory
    if (this.irBuffer || this.soundBanks.size > 0) {
      this.rawAudioBytes.clear();
    }
  }

  private startAmbientLoop(): void {
    if (!this.ctx || !this.ambientGain || !this.ambientBuffer || this.ambientSource) return;
    try {
      const src = this.ctx.createBufferSource();
      src.buffer = this.ambientBuffer;
      src.loop = true;
      src.connect(this.ambientGain);
      src.start();
      this.ambientSource = src;
      // Gentle 1.1s fade-in upon entering the Sunlit Citadel
      this.ambientGain.gain.setTargetAtTime(BASE_AMBIENT_GAIN, this.ctx.currentTime, 0.42);
    } catch {
      // Safe no-op
    }
  }

  private buildFallbackImpulseResponse(ctx: AudioContext, durationSec: number): AudioBuffer {
    const sr = ctx.sampleRate;
    const len = Math.floor(sr * durationSec);
    const buf = ctx.createBuffer(2, len, sr);
    for (let ch = 0; ch < 2; ch++) {
      const data = buf.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < len; i++) {
        const t = i / len;
        const env = Math.pow(1 - t, 2.8);
        const white = Math.random() * 2 - 1;
        lp = lp * 0.72 + white * 0.28;
        data[i] = lp * env * 0.35;
      }
    }
    return buf;
  }
}
