#!/usr/bin/env python3
"""
Aethergard Studio-Grade Foley, Modal Physical-Modeling & Elemental Audio Masterer.

Replaces basic Web Audio sine/noise beeps with 34 offline-mastered, physically modeled
sound assets baked into public/audio/ using scipy.signal DSP filter banks, inharmonic
metal/stone modal resonators, granular fire/debris synthesis, and cathedral acoustics.
"""
import math
import wave
from pathlib import Path
import numpy as np
from scipy import signal

OUT_DIR = Path("/home/antigravity/aethergard/public/audio")
SR = 24000  # 12 kHz crisp Nyquist bandwidth, ultra-lean web streaming (~2.6 MB total!)


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def butter_band(x: np.ndarray, low: float | None, high: float | None, order: int = 3) -> np.ndarray:
    nyq = SR * 0.5
    if low and high:
        sos = signal.butter(order, [max(10.0, low) / nyq, min(nyq - 80.0, high) / nyq], btype="bandpass", output="sos")
    elif low:
        sos = signal.butter(order, max(10.0, low) / nyq, btype="highpass", output="sos")
    elif high:
        sos = signal.butter(order, min(nyq - 80.0, high) / nyq, btype="lowpass", output="sos")
    else:
        return x.copy()
    return signal.sosfilt(sos, x)


def pink_noise(n: int, g: np.random.Generator) -> np.ndarray:
    """True 1/f spectral pink noise via FFT shaping."""
    white = g.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    scale = 1.0 / np.maximum(np.sqrt(freqs), 1.0)
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=n)
    return out / (np.std(out) + 1e-8)


def brown_noise(n: int, g: np.random.Generator) -> np.ndarray:
    """Rich low-end 1/f^2 brown rumble noise."""
    white = g.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    scale = 1.0 / np.maximum(freqs, 12.0)
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=n)
    return out / (np.std(out) + 1e-8)


def swept_svf_bandpass(x: np.ndarray, freq_curve: np.ndarray, q: float = 3.2) -> np.ndarray:
    """Time-varying Chamberlin state-variable resonant bandpass filter for authentic air-whooshes & Doppler blade cuts!"""
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    low = 0.0
    band = 0.0
    inv_q = 1.0 / max(q, 0.5)
    f_arr = np.clip(2.0 * np.sin(np.pi * np.clip(freq_curve, 30.0, SR * 0.42) / SR), 0.002, 1.4)
    for i in range(n):
        f = f_arr[i]
        low += f * band
        high = x[i] - low - inv_q * band
        band += f * high
        out[i] = band
    return out


def modal_resonator_bank(
    n: int,
    base_freq: float,
    ratios: list[float],
    amps: list[float],
    decays: list[float],
    g: np.random.Generator,
    strike_jitter: float = 0.015,
    start_offset: int = 0,
) -> np.ndarray:
    """Physical modal synthesis using true inharmonic steel/stone/bell eigenvalue ratios (zero fake sine beeps!)."""
    out = np.zeros(n, dtype=np.float64)
    m = max(0, n - start_offset)
    if m <= 0:
        return out
    t = np.arange(m, dtype=np.float64) / SR
    acc = np.zeros(m, dtype=np.float64)
    for ratio, amp, dec in zip(ratios, amps, decays):
        freq = base_freq * ratio * (1.0 + g.uniform(-strike_jitter, strike_jitter))
        if freq >= SR * 0.46:
            continue
        phase = g.uniform(0.0, 2.0 * np.pi)
        # Subtle nonlinear pitch droop on hard metallic strikes
        pitch_env = freq * (1.0 + 0.012 * np.exp(-t * 45.0))
        inst_phase = phase + 2.0 * np.pi * np.cumsum(pitch_env) / SR
        # Slight stereo/modal beat pair for natural forged metal liveliness
        beat = 1.0 + 0.14 * np.cos(2.0 * np.pi * g.uniform(1.8, 7.5) * t + g.uniform(0, 6.28))
        env = np.exp(-t / max(dec, 0.004)) * (1.0 - np.exp(-t / 0.0018))
        acc += amp * np.sin(inst_phase) * env * beat
    out[start_offset:] += acc
    return out


def granular_crackle(n: int, rate_hz: float, decay_ms: float, hi_hz: float, g: np.random.Generator) -> np.ndarray:
    """Poisson-distributed micro-impulse fire crackle / stone debris scatter."""
    out = np.zeros(n, dtype=np.float64)
    num_grains = max(2, int(rate_hz * (n / SR)))
    positions = g.integers(0, max(1, n - 120), size=num_grains)
    grain_len = min(220, int(SR * (decay_ms * 4.5 / 1000.0)) + 24)
    gt = np.arange(grain_len, dtype=np.float64) / SR
    for p in positions:
        amp = g.uniform(0.25, 1.0) ** 1.6
        dec = (decay_ms / 1000.0) * g.uniform(0.55, 1.45)
        burst = g.standard_normal(grain_len) * np.exp(-gt / dec) * (1.0 - np.exp(-gt / 0.0006))
        end = min(n, p + grain_len)
        out[p:end] += burst[: end - p] * amp
    return butter_band(out, hi_hz, SR * 0.45, order=2)


def add_room_sheen(x: np.ndarray, wet: float = 0.18, seed: int = 99) -> np.ndarray:
    """Subtle studio early reflections & warm micro-space so isolated mono SFX sound acoustic, not clinical."""
    g = rng(seed)
    ir_len = int(SR * 0.28)
    ir = np.zeros(ir_len, dtype=np.float64)
    ir[0] = 1.0
    taps = [(0.009, 0.28), (0.017, -0.22), (0.029, 0.17), (0.043, -0.13), (0.068, 0.09)]
    for dt, gain in taps:
        idx = int(dt * SR)
        if idx < ir_len:
            ir[idx] += gain * wet
    tail_t = np.arange(ir_len, dtype=np.float64) / SR
    tail = butter_band(g.standard_normal(ir_len), 180, 4800, 2) * np.exp(-tail_t * 14.0) * wet * 0.14
    ir += tail
    y = signal.fftconvolve(x, ir, mode="full")[: len(x)]
    return y


def master_and_save(name: str, data: np.ndarray, peak_target: float = 0.90, drive: float = 1.15) -> tuple[str, float, float]:
    """Analog soft-clip mastering, DC-removal, crisp fade-out tail, and 16-bit PCM WAV export."""
    arr = np.asarray(data, dtype=np.float64)
    is_stereo = arr.ndim == 2
    if not is_stereo:
        arr = arr[:, None]

    # Remove any sub-18Hz DC rumble
    nyq = SR * 0.5
    hp = signal.butter(2, 22.0 / nyq, btype="highpass", output="sos")
    for ch in range(arr.shape[1]):
        arr[:, ch] = signal.sosfilt(hp, arr[:, ch])

    # Gentle micro fade-in/out to guarantee zero clicks
    fade_in = min(int(SR * 0.003), len(arr) // 8)
    fade_out = min(int(SR * 0.025), len(arr) // 4)
    if fade_in > 1:
        arr[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    if fade_out > 1:
        arr[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None]

    # Normalize before warm tape soft-clipper
    raw_peak = float(np.max(np.abs(arr))) + 1e-9
    arr = arr / raw_peak
    arr = np.tanh(arr * drive) / math.tanh(drive)
    arr *= peak_target

    rms = float(np.sqrt(np.mean(arr ** 2)))
    peak = float(np.max(np.abs(arr)))

    pcm = np.clip(arr * 32767.0, -32767, 32767).astype(np.int16)
    out_path = OUT_DIR / f"{name}.wav"
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(arr.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    kb = out_path.stat().st_size / 1024.0
    return (out_path.name, kb, rms)


# =============================================================================
# 1. FORGED STEEL & TEMPLAR VANGUARD FOLEY
# =============================================================================
STEEL_MODES = [1.0, 1.59, 2.13, 2.65, 2.91, 3.60, 4.19, 5.12, 6.28, 7.45]
STEEL_AMPS = [1.0, 0.72, 0.64, 0.50, 0.42, 0.35, 0.28, 0.20, 0.14, 0.09]
STEEL_DECS = [0.28, 0.22, 0.17, 0.13, 0.10, 0.08, 0.06, 0.045, 0.032, 0.022]


def gen_sword_cleave(variant: int) -> np.ndarray:
    g = rng(100 + variant * 31)
    dur = 0.44 + variant * 0.03
    n = int(SR * dur)
    t = np.arange(n) / SR
    # Dynamic Doppler air-vortex slice (low rush -> piercing mid-air rip -> deep follow-through)
    env = np.sin(np.clip(t / (dur * 0.88), 0, 1) * np.pi) ** 1.35
    pn = pink_noise(n, g)
    f_peak = 1350.0 + variant * 180.0
    f_curve = 170.0 + f_peak * (np.sin(np.clip(t / (dur * 0.78), 0, 1) * np.pi) ** 1.6)
    whoosh_hi = swept_svf_bandpass(pn, f_curve, q=2.4) * env * 1.15
    whoosh_lo = butter_band(brown_noise(n, g), 65, 280, 2) * env * 0.85
    # Subtle forged blade singing tension + heavy armored shoulder leather creak
    sing = modal_resonator_bank(n, 520.0 + variant * 45.0, [1.0, 2.13, 3.61, 5.1], [0.22, 0.15, 0.1, 0.06], [0.16, 0.11, 0.08, 0.05], g, start_offset=int(SR * 0.05))
    armor_shift = butter_band(g.standard_normal(n), 2200, 6200, 2) * np.exp(-t * 16.0) * 0.14
    return add_room_sheen(whoosh_hi + whoosh_lo + sing * 0.55 + armor_shift, wet=0.14, seed=110 + variant)


def gen_sword_hit(variant: int) -> np.ndarray:
    g = rng(200 + variant * 37)
    n = int(SR * 0.46)
    t = np.arange(n) / SR
    # Layer 1: Visceral 5ms armor/flesh impact crack
    crack = butter_band(g.standard_normal(n), 700, 6800, 2) * np.exp(-t * 145.0) * 1.35
    # Layer 2: Heavy 55-125Hz chest-thump body impact
    sub_f = 135.0 * np.exp(-t * 28.0) + 48.0
    thump = np.sin(2.0 * np.pi * np.cumsum(sub_f) / SR) * np.exp(-t * 18.0) * 1.15
    # Layer 3: Genuine inharmonic struck steel plate modal bank
    steel = modal_resonator_bank(n, 410.0 + variant * 55.0, STEEL_MODES, STEEL_AMPS, STEEL_DECS, g) * 0.62
    # Layer 4: Delayed metallic chainmail & armor plate rattle
    rattle = granular_crackle(n, 160.0, 5.5, 2400.0, g) * np.exp(-t * 11.0) * (1.0 - np.exp(-t * 90.0)) * 0.35
    return add_room_sheen(crack + thump + steel + rattle, wet=0.20, seed=210 + variant)


def gen_shield_raise() -> np.ndarray:
    g = rng(301)
    n = int(SR * 0.54)
    t = np.arange(n) / SR
    # Mechanical leather-and-steel gauntlet brace + surging warm radiant barrier hum
    clack = modal_resonator_bank(n, 310.0, [1.0, 1.72, 2.68, 4.15], [0.5, 0.4, 0.28, 0.16], [0.06, 0.05, 0.035, 0.02], g)
    swell_env = (1.0 - np.exp(-t * 26.0)) * np.exp(-t * 4.8)
    air_bloom = swept_svf_bandpass(pink_noise(n, g), 320.0 + 1800.0 * (1.0 - np.exp(-t * 9.0)), q=3.5) * swell_env * 0.85
    # Warm acoustic cathedral harmonic fifth (detuned pairs, low-passed softly — no raw computer beep!)
    warm_chord = np.zeros(n)
    for freq, amp in [(196.0, 0.35), (293.66, 0.28), (392.0, 0.20), (587.33, 0.12)]:
        for det in (-0.004, 0.004):
            warm_chord += amp * 0.5 * np.sin(2 * np.pi * freq * (1 + det) * t + g.uniform(0, 6.28))
    warm_chord = butter_band(warm_chord, 120, 2400, 2) * swell_env * 0.7
    return add_room_sheen(clack * 0.7 + air_bloom + warm_chord, wet=0.22, seed=302)


def gen_shield_block(variant: int) -> np.ndarray:
    g = rng(320 + variant * 29)
    n = int(SR * 0.58)
    t = np.arange(n) / SR
    # Heavy bronze/steel tower-shield modal ring + crisp electric deflection crackle + sub absorption thud!
    thud_f = 165.0 * np.exp(-t * 32.0) + 52.0
    thud = np.sin(2.0 * np.pi * np.cumsum(thud_f) / SR) * np.exp(-t * 22.0) * 1.05
    bell = modal_resonator_bank(
        n,
        540.0 + variant * 65.0,
        [1.0, 1.51, 2.09, 2.74, 3.48, 4.35, 5.6],
        [0.9, 0.68, 0.55, 0.42, 0.30, 0.22, 0.14],
        [0.34, 0.26, 0.19, 0.14, 0.10, 0.07, 0.04],
        g,
    ) * 0.78
    sparks = granular_crackle(n, 240.0, 4.0, 2800.0, g) * np.exp(-t * 9.5) * 0.52
    return add_room_sheen(thud + bell + sparks, wet=0.24, seed=330 + variant)


def gen_shield_break() -> np.ndarray:
    g = rng(355)
    n = int(SR * 1.05)
    t = np.arange(n) / SR
    # Dramatic crystalline barrier shatter + heavy low-end collapse!
    sub = np.sin(2.0 * np.pi * np.cumsum(140.0 * np.exp(-t * 6.5) + 34.0) / SR) * np.exp(-t * 3.8) * 1.25
    shatter_shards = granular_crackle(n, 380.0, 12.0, 1800.0, g) * np.exp(-t * 4.2) * 0.95
    glass_modes = modal_resonator_bank(
        n,
        1180.0,
        [1.0, 1.43, 1.87, 2.31, 2.89, 3.52, 4.28],
        [0.6, 0.5, 0.45, 0.35, 0.3, 0.22, 0.16],
        [0.42, 0.35, 0.28, 0.22, 0.16, 0.12, 0.09],
        g,
    ) * 0.6
    blast = butter_band(pink_noise(n, g), 180, 4200, 2) * np.exp(-t * 14.0) * 0.85
    return add_room_sheen(sub + shatter_shards + glass_modes + blast, wet=0.28, seed=356)


def gen_consecrate_slam() -> np.ndarray:
    g = rng(401)
    n = int(SR * 1.25)
    t = np.arange(n) / SR
    # Heavy stone flagstone impact + cracked gravel + warm resonant cathedral bell bloom!
    sub = np.sin(2.0 * np.pi * np.cumsum(125.0 * np.exp(-t * 14.0) + 38.0) / SR) * np.exp(-t * 5.2) * 1.3
    stone_crack = butter_band(pink_noise(n, g), 320, 4500, 2) * np.exp(-t * 38.0) * 1.0
    gravel = granular_crackle(n, 140.0, 7.0, 1600.0, g) * np.exp(-t * 4.5) * (1.0 - np.exp(-t * 35.0)) * 0.42
    # Warm bronze cathedral chime overtones (never harsh sine!)
    chime = modal_resonator_bank(
        n,
        261.63,
        [1.0, 1.5, 2.0, 2.49, 3.01, 4.02],
        [0.55, 0.42, 0.36, 0.24, 0.18, 0.11],
        [0.95, 0.78, 0.62, 0.45, 0.35, 0.24],
        g,
        strike_jitter=0.004,
        start_offset=int(SR * 0.012),
    ) * 0.52
    return add_room_sheen(sub + stone_crack + gravel + chime, wet=0.28, seed=402)


def gen_valiant_charge() -> np.ndarray:
    g = rng(420)
    n = int(SR * 0.72)
    t = np.arange(n) / SR
    # Heavy armored bull-rush: wind rush + plate clanking + low heroic brass-like resonant surge
    env = (1.0 - np.exp(-t * 30.0)) * np.exp(-t * 3.4)
    wind = swept_svf_bandpass(pink_noise(n, g), 220.0 + 950.0 * np.exp(-t * 3.5), q=1.8) * env * 0.95
    armor = granular_crackle(n, 95.0, 6.0, 2200.0, g) * env * 0.38
    # Warm low brassy horn swell (rich odd/even harmonics heavily lowpass-shaped)
    f0 = 130.81
    brass = np.zeros(n)
    for k in range(1, 8):
        brass += (1.0 / (k ** 1.15)) * np.sin(2 * np.pi * f0 * k * t + g.uniform(0, 6.28))
    brass = butter_band(brass, 90, 950, 3) * (1.0 - np.exp(-t * 12.0)) * np.exp(-t * 3.8) * 0.65
    thump = np.sin(2 * np.pi * np.cumsum(110.0 * np.exp(-t * 18.0) + 45.0) / SR) * np.exp(-t * 12.0) * 0.9
    return add_room_sheen(wind + armor + brass + thump, wet=0.22, seed=421)


def gen_solar_judgment() -> np.ndarray:
    g = rng(450)
    n = int(SR * 1.85)
    t = np.arange(n) / SR
    # Cataclysmic cinematic ultimate: anvil shockwave + earth-shaking sub-drop + roaring solar flame + cathedral bell!
    shock = butter_band(g.standard_normal(n), 400, 7500, 2) * np.exp(-t * 58.0) * 1.35
    sub_drop = np.sin(2.0 * np.pi * np.cumsum(155.0 * np.exp(-t * 4.8) + 30.0) / SR) * np.exp(-t * 1.8) * 1.45
    fire_mod = 0.65 + 0.35 * np.sin(2 * np.pi * 14.0 * t + butter_band(g.standard_normal(n), 1, 22, 2) * 3.0)
    fire_roar = butter_band(brown_noise(n, g), 60, 720, 2) * fire_mod * np.exp(-t * 1.9) * 0.95
    debris = granular_crackle(n, 220.0, 9.0, 1400.0, g) * np.exp(-t * 2.4) * 0.55
    bell = modal_resonator_bank(
        n,
        220.0,
        [1.0, 1.5, 2.0, 2.52, 3.0, 4.01],
        [0.65, 0.48, 0.42, 0.28, 0.22, 0.14],
        [1.35, 1.1, 0.9, 0.65, 0.48, 0.32],
        g,
        strike_jitter=0.005,
    ) * 0.58
    return add_room_sheen(shock + sub_drop + fire_roar + debris + bell, wet=0.34, seed=451)


# =============================================================================
# 2. ELEMENTAL FIRE & ARCANE BATTLEMAGE SPELLS (ZERO SINE-BEEP LASERS!)
# =============================================================================
def gen_astral_bolt(variant: int) -> np.ndarray:
    g = rng(500 + variant * 41)
    n = int(SR * 0.38)
    t = np.arange(n) / SR
    # Crisp airy crystal-whip snap + delicate crystalline chime shatter + breathy dispersion
    whip_f = 2800.0 * np.exp(-t * 18.0) + 420.0
    whip = swept_svf_bandpass(pink_noise(n, g), whip_f, q=3.2) * np.exp(-t * 14.0) * 1.05
    # Delicate high glass-crystal chimes (inharmonic crystal ratios!)
    crystal = modal_resonator_bank(
        n,
        920.0 + variant * 115.0,
        [1.0, 1.49, 2.18, 2.94, 4.12],
        [0.45, 0.38, 0.30, 0.22, 0.14],
        [0.14, 0.11, 0.09, 0.07, 0.05],
        g,
        strike_jitter=0.02,
    ) * 0.62
    punch = np.sin(2 * np.pi * np.cumsum(180.0 * np.exp(-t * 36.0) + 75.0) / SR) * np.exp(-t * 28.0) * 0.65
    return add_room_sheen(whip + crystal + punch, wet=0.22, seed=510 + variant)


def gen_pyroclasm_cast() -> np.ndarray:
    g = rng(550)
    n = int(SR * 0.62)
    t = np.arange(n) / SR
    # Real gas-torch ignition & roaring flame ball launch!
    env = (1.0 - np.exp(-t * 22.0)) * np.exp(-t * 4.0)
    roar_f = 180.0 + 780.0 * np.sin(np.clip(t / 0.55, 0, 1) * np.pi)
    flame = swept_svf_bandpass(pink_noise(n, g), roar_f, q=1.7) * env * 1.1
    sub_whoosh = butter_band(brown_noise(n, g), 45, 220, 2) * env * 0.95
    crackle = granular_crackle(n, 210.0, 4.5, 2400.0, g) * env * 0.55
    ignite = butter_band(g.standard_normal(n), 300, 2200, 2) * np.exp(-t * 45.0) * 0.65
    return add_room_sheen(flame + sub_whoosh + crackle + ignite, wet=0.20, seed=551)


def gen_pyroclasm_boom(variant: int) -> np.ndarray:
    g = rng(570 + variant * 33)
    n = int(SR * 1.35)
    t = np.arange(n) / SR
    # 4-Layer Studio Fireball Explosion: shock crack + sub chest punch + billowing flame roar + stone debris!
    crack = butter_band(g.standard_normal(n), 500, 7200, 2) * np.exp(-t * 62.0) * 1.35
    sub_f = (132.0 + variant * 14.0) * np.exp(-t * 8.5) + 32.0
    sub_punch = np.sin(2.0 * np.pi * np.cumsum(sub_f) / SR) * np.exp(-t * 3.4) * 1.4
    # Billowing turbulent flame body
    turb = 0.6 + 0.4 * butter_band(g.standard_normal(n), 4, 24, 2)
    fire_low = butter_band(brown_noise(n, g), 50, 420, 2) * (0.75 + 0.35 * turb) * np.exp(-t * 2.6) * 1.15
    fire_mid = swept_svf_bandpass(pink_noise(n, g), 950.0 * np.exp(-t * 2.2) + 180.0, q=1.6) * np.exp(-t * 3.1) * 0.85
    # Crackle + tumbling sandstone pebbles
    crackle = granular_crackle(n, 260.0, 6.5, 2200.0, g) * np.exp(-t * 3.0) * 0.55
    return add_room_sheen(crack + sub_punch + fire_low + fire_mid + crackle, wet=0.30, seed=580 + variant)


def gen_singularity_open() -> np.ndarray:
    g = rng(600)
    n = int(SR * 1.15)
    t = np.arange(n) / SR
    # Reverse-envelope vacuum suction (0..0.24s) snapping into deep dark gravity resonance!
    s_n = int(SR * 0.24)
    suction = np.zeros(n)
    st = np.arange(s_n) / SR
    s_env = (st / 0.24) ** 2.4
    suction[:s_n] = swept_svf_bandpass(pink_noise(s_n, g), 220.0 + 1600.0 * (st / 0.24), q=2.8) * s_env * 1.1
    # Implosion sub drop at 0.23s
    t_post = np.maximum(0.0, t - 0.22)
    post_mask = (t >= 0.22).astype(np.float64)
    implode = np.sin(2 * np.pi * np.cumsum((120.0 * np.exp(-t_post * 9.0) + 40.0) * post_mask) / SR) * np.exp(-t_post * 3.2) * post_mask * 1.35
    # Dark turbulent gravity hum + shimmer grit
    hum = butter_band(brown_noise(n, g), 45, 320, 2) * np.exp(-t_post * 2.2) * post_mask * 0.95
    grit = granular_crackle(n, 180.0, 7.0, 2000.0, g) * np.exp(-t_post * 3.5) * post_mask * 0.45
    return add_room_sheen(suction + implode + hum + grit, wet=0.28, seed=601)


def gen_phase_blink() -> np.ndarray:
    g = rng(620)
    n = int(SR * 0.36)
    t = np.arange(n) / SR
    # Crisp airy spatial tear + inverted vacuum snap (zero sci-fi laser zap!)
    air_tear = swept_svf_bandpass(pink_noise(n, g), 380.0 + 3600.0 * np.exp(-t * 14.0), q=2.6) * np.exp(-t * 12.0) * 1.1
    sub_pop = np.sin(2 * np.pi * np.cumsum(140.0 * np.exp(-t * 28.0) + 55.0) / SR) * np.exp(-t * 22.0) * 0.85
    glass = modal_resonator_bank(n, 1480.0, [1.0, 1.62, 2.41], [0.28, 0.20, 0.14], [0.11, 0.08, 0.06], g) * 0.45
    return add_room_sheen(air_tear + sub_pop + glass, wet=0.20, seed=621)


def gen_supernova_cast() -> np.ndarray:
    g = rng(640)
    n = int(SR * 1.10)
    t = np.arange(n) / SR
    # Ascending storm swell + deep celestial bass swell + crackling arcane tension
    swell = np.sin(np.clip(t / 1.05, 0, 1) * np.pi * 0.85) ** 1.4
    storm = swept_svf_bandpass(pink_noise(n, g), 240.0 + 2200.0 * (t / 1.1) ** 1.6, q=2.4) * swell * 1.0
    sub = butter_band(brown_noise(n, g), 40, 200, 2) * swell * 0.95
    sparks = granular_crackle(n, 220.0, 5.0, 2600.0, g) * swell * 0.48
    chime = modal_resonator_bank(n, 440.0, [1.0, 1.5, 2.01, 3.0], [0.35, 0.28, 0.22, 0.14], [0.8, 0.65, 0.5, 0.35], g, strike_jitter=0.005) * (1.0 - np.exp(-t * 6.0)) * 0.45
    return add_room_sheen(storm + sub + sparks + chime, wet=0.30, seed=641)


def gen_supernova_impact() -> np.ndarray:
    g = rng(660)
    n = int(SR * 1.95)
    t = np.arange(n) / SR
    # Monumental arcane-meteor detonation: sub-bass abyss drop + shockwave blast + glass crystal cascade + debris!
    crack = butter_band(g.standard_normal(n), 350, 8000, 2) * np.exp(-t * 48.0) * 1.4
    sub = np.sin(2.0 * np.pi * np.cumsum(165.0 * np.exp(-t * 4.2) + 28.0) / SR) * np.exp(-t * 1.65) * 1.5
    roar = butter_band(brown_noise(n, g), 45, 650, 2) * np.exp(-t * 1.85) * 1.15
    shatter = granular_crackle(n, 340.0, 11.0, 1800.0, g) * np.exp(-t * 2.2) * 0.68
    celestial = modal_resonator_bank(
        n,
        329.63,
        [1.0, 1.5, 2.0, 2.67, 3.01, 4.02],
        [0.45, 0.36, 0.30, 0.22, 0.16, 0.10],
        [1.4, 1.15, 0.9, 0.7, 0.5, 0.35],
        g,
        strike_jitter=0.006,
    ) * 0.48
    return add_room_sheen(crack + sub + roar + shatter + celestial, wet=0.36, seed=661)


# =============================================================================
# 3. REALISTIC ARMOR & LEATHER FOOTSTEPS + JUMP/LAND FOLEY (ROUND-ROBIN)
# =============================================================================
def gen_step_plate(variant: int) -> np.ndarray:
    g = rng(700 + variant * 19)
    n = int(SR * 0.22)
    t = np.arange(n) / SR
    # Heavy forged sabaton on stone flagstone: low stone thud + gritty sand scrape + metallic greave/chainmail clink!
    stone_thud = modal_resonator_bank(
        n,
        115.0 + variant * 14.0,
        [1.0, 1.68, 2.45, 3.3],
        [1.0, 0.55, 0.35, 0.2],
        [0.032, 0.022, 0.015, 0.01],
        g,
    ) * 1.05
    grit = butter_band(pink_noise(n, g), 1400, 5800, 2) * np.exp(-t * 68.0) * 0.65
    # Delayed subtle plate/chainmail clink (15-28ms after heel strike!)
    clink_off = int(SR * (0.016 + variant * 0.004))
    clink = modal_resonator_bank(
        n,
        2450.0 + variant * 180.0,
        [1.0, 1.48, 2.11, 2.86],
        [0.24, 0.18, 0.14, 0.09],
        [0.045, 0.032, 0.024, 0.018],
        g,
        start_offset=clink_off,
    ) * 0.42
    return add_room_sheen(stone_thud + grit + clink, wet=0.14, seed=710 + variant)


def gen_step_boot(variant: int) -> np.ndarray:
    g = rng(740 + variant * 23)
    n = int(SR * 0.19)
    t = np.arange(n) / SR
    # Agile leather boot heel-toe double tap on mossy stone + subtle velvet robe brush!
    heel = modal_resonator_bank(n, 165.0 + variant * 18.0, [1.0, 1.82, 2.9], [0.85, 0.45, 0.24], [0.024, 0.016, 0.01], g)
    toe_off = int(SR * 0.042)
    toe = modal_resonator_bank(n, 210.0 + variant * 15.0, [1.0, 1.74, 2.65], [0.55, 0.35, 0.18], [0.020, 0.014, 0.009], g, start_offset=toe_off)
    scuff = butter_band(pink_noise(n, g), 1800, 6500, 2) * np.exp(-t * 55.0) * 0.48
    cloth = butter_band(pink_noise(n, g), 450, 1600, 2) * np.sin(np.clip(t / 0.16, 0, 1) * np.pi) * 0.16
    return add_room_sheen(heel + toe + scuff + cloth, wet=0.12, seed=750 + variant)


def gen_jump_effort() -> np.ndarray:
    g = rng(780)
    n = int(SR * 0.24)
    t = np.arange(n) / SR
    # Crisp boot push-off + upward cloth/air whoosh
    push = butter_band(pink_noise(n, g), 220, 2200, 2) * np.exp(-t * 36.0) * 0.75
    whoosh = swept_svf_bandpass(pink_noise(n, g), 280.0 + 950.0 * (t / 0.24), q=2.0) * np.sin(np.clip(t / 0.22, 0, 1) * np.pi) * 0.65
    return add_room_sheen(push + whoosh, wet=0.12, seed=781)


def gen_land_impact(heavy: bool) -> np.ndarray:
    g = rng(790 if heavy else 795)
    n = int(SR * (0.42 if heavy else 0.28))
    t = np.arange(n) / SR
    base_f = 92.0 if heavy else 135.0
    thud = np.sin(2 * np.pi * np.cumsum(base_f * np.exp(-t * 24.0) + 42.0) / SR) * np.exp(-t * (16.0 if heavy else 26.0)) * (1.25 if heavy else 0.9)
    crunch = butter_band(pink_noise(n, g), 800, 5200, 2) * np.exp(-t * 32.0) * 0.85
    gravel = granular_crackle(n, 160.0 if heavy else 110.0, 5.5, 1800.0, g) * np.exp(-t * 14.0) * 0.42
    armor = modal_resonator_bank(n, 1950.0, [1.0, 1.55, 2.24, 3.1], [0.32, 0.24, 0.18, 0.12], [0.08, 0.06, 0.04, 0.03], g, start_offset=int(SR * 0.015)) * (0.55 if heavy else 0.12)
    return add_room_sheen(thud + crunch + gravel + armor, wet=0.20, seed=799 if heavy else 798)


# =============================================================================
# 4. TACTILE COMBAT UI, STEREO CITADEL IR & AMBIENT COURTYARD SOUNDSCAPE
# =============================================================================
def gen_hit_confirm(crit: bool) -> np.ndarray:
    g = rng(820 if crit else 810)
    n = int(SR * (0.26 if crit else 0.11))
    t = np.arange(n) / SR
    # Crisp tactile wooden/stone percussive thwack (zero harsh Atari computer beep!)
    thwack = butter_band(g.standard_normal(n), 900, 4200, 2) * np.exp(-t * 160.0) * 0.95
    body = np.sin(2 * np.pi * np.cumsum(320.0 * np.exp(-t * 55.0) + 120.0) / SR) * np.exp(-t * 65.0) * 0.75
    if crit:
        ping = modal_resonator_bank(n, 1860.0, [1.0, 1.58, 2.34], [0.55, 0.35, 0.22], [0.14, 0.10, 0.06], g) * 0.75
        return thwack + body + ping
    return thwack + body


def gen_elim_chime() -> np.ndarray:
    g = rng(840)
    n = int(SR * 0.95)
    t = np.arange(n) / SR
    # Rich cinematic bronze cathedral bell + warm low horn cadence (triumphant, organic!)
    b1 = modal_resonator_bank(n, 293.66, [1.0, 1.5, 2.0, 2.98], [0.55, 0.4, 0.3, 0.16], [0.65, 0.52, 0.42, 0.28], g, strike_jitter=0.003)
    b2 = modal_resonator_bank(n, 440.0, [1.0, 1.5, 2.0, 2.99], [0.65, 0.45, 0.34, 0.18], [0.75, 0.58, 0.46, 0.30], g, strike_jitter=0.003, start_offset=int(SR * 0.11))
    sub = np.sin(2 * np.pi * 146.83 * t) * (1.0 - np.exp(-t * 14.0)) * np.exp(-t * 3.0) * 0.42
    return add_room_sheen(b1 * 0.65 + b2 * 0.8 + sub, wet=0.30, seed=841)


def gen_citadel_reverb_ir() -> np.ndarray:
    """True stereo Gothic Stone Courtyard acoustic impulse response with distinct early wall reflections."""
    g = rng(900)
    dur = 1.45
    n = int(SR * dur)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2), dtype=np.float64)

    # Authentic early stone-cloister wall reflections (asymmetric L/R courtyard timing!)
    early = [
        (0.011, 0.52, 0.38),
        (0.019, 0.32, 0.48),
        (0.031, -0.36, 0.25),
        (0.044, 0.22, -0.33),
        (0.062, -0.24, -0.19),
        (0.085, 0.16, 0.21),
    ]
    for dt, gl, gr in early:
        idx = int(dt * SR)
        if idx < n:
            ir[idx, 0] += gl
            ir[idx, 1] += gr

    # Frequency-damped diffused cathedral stone tail
    for ch in range(2):
        late = g.standard_normal(n) * (np.exp(-t * 3.1) * 0.65 + np.exp(-t * 7.5) * 0.35)
        late *= (1.0 - np.exp(-t * 45.0))
        # Natural stone air absorption (warm lows linger longer than highs)
        low_tail = butter_band(late, 110, 1400, 2) * 0.72
        hi_tail = butter_band(late, 1400, 5600, 2) * np.exp(-t * 2.2) * 0.32
        ir[:, ch] += (low_tail + hi_tail) * 0.28

    return ir


def gen_ambient_citadel() -> np.ndarray:
    """Seamless 12-second stereo Sunlit Citadel golden-hour courtyard breeze + subtle warm brazier hearth crackles!"""
    g = rng(950)
    dur = 12.0
    n = int(SR * dur)
    t = np.arange(n) / SR
    out = np.zeros((n, 2), dtype=np.float64)

    # Periodic slow breeze modulation so loop boundary at t=0 and t=12s is 100% seamless!
    w = 2.0 * np.pi / dur
    gust_l = 0.65 + 0.22 * np.sin(w * t * 1.0) + 0.13 * np.cos(w * t * 2.0 + 0.7)
    gust_r = 0.65 + 0.22 * np.sin(w * t * 1.0 + 1.1) + 0.13 * np.cos(w * t * 3.0 - 0.4)

    # Generate extra 2s for seamless crossfade wrap
    pad = int(SR * 2.0)
    n_tot = n + pad
    for ch, gust in enumerate([gust_l, gust_r]):
        pn = pink_noise(n_tot, g)
        # Soft sunlit stone courtyard wind whistling gently through Gothic arches
        wind_low = butter_band(pn, 85, 340, 2) * 0.65
        wind_arch = butter_band(pn, 380, 920, 3) * 0.24
        # Gentle distant courtyard air shimmer
        air = butter_band(pn, 1400, 3600, 2) * 0.08
        # Subtle warm hearth brazier micro-crackles
        brazier = granular_crackle(n_tot, 14.0, 4.5, 2200.0, g) * 0.12

        raw = wind_low + wind_arch + air + brazier
        # Equal-power overlap crossfade of final 2s into opening 2s -> 100% click-free infinite loop!
        fade = np.linspace(0.0, 1.0, pad)
        looped = raw[:n].copy()
        looped[:pad] = looped[:pad] * fade + raw[n:n_tot] * (1.0 - fade)
        out[:, ch] = looped * gust

    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("sword_cleave_1", gen_sword_cleave(0), 0.90, 1.15),
        ("sword_cleave_2", gen_sword_cleave(1), 0.90, 1.15),
        ("sword_cleave_3", gen_sword_cleave(2), 0.92, 1.20),
        ("sword_hit_1", gen_sword_hit(0), 0.94, 1.35),
        ("sword_hit_2", gen_sword_hit(1), 0.94, 1.35),
        ("sword_hit_3", gen_sword_hit(2), 0.94, 1.35),
        ("shield_raise", gen_shield_raise(), 0.88, 1.10),
        ("shield_block_1", gen_shield_block(0), 0.94, 1.30),
        ("shield_block_2", gen_shield_block(1), 0.94, 1.30),
        ("shield_block_3", gen_shield_block(2), 0.94, 1.30),
        ("shield_break", gen_shield_break(), 0.95, 1.35),
        ("consecrate_slam", gen_consecrate_slam(), 0.94, 1.30),
        ("valiant_charge", gen_valiant_charge(), 0.92, 1.25),
        ("solar_judgment", gen_solar_judgment(), 0.96, 1.40),
        ("astral_bolt_1", gen_astral_bolt(0), 0.88, 1.12),
        ("astral_bolt_2", gen_astral_bolt(1), 0.88, 1.12),
        ("astral_bolt_3", gen_astral_bolt(2), 0.88, 1.12),
        ("pyroclasm_cast", gen_pyroclasm_cast(), 0.90, 1.20),
        ("pyroclasm_boom_1", gen_pyroclasm_boom(0), 0.95, 1.40),
        ("pyroclasm_boom_2", gen_pyroclasm_boom(1), 0.95, 1.40),
        ("singularity_open", gen_singularity_open(), 0.92, 1.25),
        ("phase_blink", gen_phase_blink(), 0.88, 1.15),
        ("supernova_cast", gen_supernova_cast(), 0.90, 1.18),
        ("supernova_impact", gen_supernova_impact(), 0.96, 1.42),
        ("step_plate_1", gen_step_plate(0), 0.88, 1.20),
        ("step_plate_2", gen_step_plate(1), 0.88, 1.20),
        ("step_plate_3", gen_step_plate(2), 0.88, 1.20),
        ("step_plate_4", gen_step_plate(3), 0.88, 1.20),
        ("step_boot_1", gen_step_boot(0), 0.86, 1.15),
        ("step_boot_2", gen_step_boot(1), 0.86, 1.15),
        ("step_boot_3", gen_step_boot(2), 0.86, 1.15),
        ("step_boot_4", gen_step_boot(3), 0.86, 1.15),
        ("jump_effort", gen_jump_effort(), 0.84, 1.10),
        ("land_plate", gen_land_impact(True), 0.92, 1.28),
        ("land_boot", gen_land_impact(False), 0.88, 1.20),
        ("hit_confirm", gen_hit_confirm(False), 0.86, 1.15),
        ("crit_confirm", gen_hit_confirm(True), 0.90, 1.20),
        ("elim_chime", gen_elim_chime(), 0.90, 1.12),
        ("citadel_ir", gen_citadel_reverb_ir(), 0.82, 1.05),
        ("ambient_citadel", gen_ambient_citadel(), 0.78, 1.05),
    ]

    total_kb = 0.0
    for name, wav_data, peak_t, drv in jobs:
        fname, kb, rms = master_and_save(name, wav_data, peak_t, drv)
        total_kb += kb
        print(f"[Studio Audio] {fname:24s} | {kb:6.1f} KB | RMS={rms:.3f}")
    print(f"[Studio Audio] Mastered {len(jobs)} studio audio assets ({total_kb / 1024.0:.2f} MB total) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
