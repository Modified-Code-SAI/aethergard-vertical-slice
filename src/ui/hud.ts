import * as THREE from 'three';
import { HERO_CONFIGS } from '../gameplay/heroConfigs';
import {
  AbilitySlot,
  FloatingDamageNumber,
  HudSnapshot,
  UnitPlateData,
} from '../types/game';
import { MinimapRect } from '../world/citadelArena';

export interface HudActions {
  onSelectHero: (heroIndex: 0 | 1) => void;
  onToggleMode: () => void;
  onToggleInspect: () => void;
  onToggleZeroCooldown: () => void;
  onPreviewSpell: (slot: AbilitySlot) => void;
  onRequestPlay: () => void;
  onRematch: () => void;
}

interface PlateDomNode {
  el: HTMLDivElement;
  nameEl: HTMLDivElement;
  fillEl: HTMLDivElement;
  shieldEl: HTMLDivElement;
  dpsEl: HTMLDivElement;
}

/**
 * Event-Isolated NeoDark Tactical HUD (Zero-Layout-Thrash DOM Pool)
 * - Offscreen-baked 200x200 topographic arena minimap updated at 18 Hz
 * - Delayed white HP damage-trail bar + Paladins 5-ability conic cooldown hotbar
 * - Pooled translate3d floating health plates and damage numbers
 */
export class NeoDarkHUD {
  private readonly root: HTMLElement;
  private readonly actions: HudActions;

  // Offscreen static map cache + live minimap canvas
  private readonly minimapCanvas: HTMLCanvasElement;
  private readonly minimapCtx: CanvasRenderingContext2D;
  private readonly minimapBaseCanvas: HTMLCanvasElement;
  private minimapAccum = 0;

  // Cached DOM refs
  private readonly allyScoreEl: HTMLElement;
  private readonly enemyScoreEl: HTMLElement;
  private readonly captureTitleEl: HTMLElement;
  private readonly captureFillEl: HTMLElement;
  private readonly btnMage: HTMLButtonElement;
  private readonly btnTemplar: HTMLButtonElement;
  private readonly btnMode: HTMLButtonElement;
  private readonly btnInspect: HTMLButtonElement;
  private readonly btnZeroCd: HTMLButtonElement;

  private readonly fpsEl: HTMLElement;
  private readonly drawsEl: HTMLElement;
  private readonly trisEl: HTMLElement;
  private readonly killFeedEl: HTMLElement;
  private readonly crosshairEl: HTMLElement;
  private readonly hitMarkerEl: HTMLElement;
  private readonly lockHintEl: HTMLElement;

  private readonly heroNameEl: HTMLElement;
  private readonly heroTitleEl: HTMLElement;
  private readonly regenTagEl: HTMLElement;
  private readonly hpReadoutEl: HTMLElement;
  private readonly hpTrailEl: HTMLElement;
  private readonly hpFillEl: HTMLElement;
  private readonly shieldTrackEl: HTMLElement;
  private readonly shieldFillEl: HTMLElement;

  private readonly abilityEls: Record<
    AbilitySlot,
    {
      slotEl: HTMLElement;
      nameEl: HTMLElement;
      sweepEl: HTMLElement;
      timerEl: HTMLElement;
    }
  >;

  private readonly inspectDrawerEl: HTMLElement;
  private readonly statsKillsEl: HTMLElement;
  private readonly statsDeathsEl: HTMLElement;
  private readonly statsDmgEl: HTMLElement;
  private readonly centerBannerEl: HTMLElement;
  private readonly bannerTitleEl: HTMLElement;
  private readonly bannerSubEl: HTMLElement;
  private readonly bannerBtnEl: HTMLButtonElement;

  private readonly worldLayerEl: HTMLElement;
  private readonly platePool: PlateDomNode[] = [];
  private readonly dmgPool: HTMLDivElement[] = [];

  private hpTrailRatio = 1.0;
  private lastHeroId = '';
  private lastKillFeedHash = '';
  private debugHidden = false;
  private readonly projVec = new THREE.Vector3();

  constructor(
    root: HTMLElement,
    minimapRects: MinimapRect[],
    arenaHalfW: number,
    arenaHalfD: number,
    actions: HudActions
  ) {
    this.root = root;
    this.actions = actions;

    // Build static HUD layout once (zero innerHTML rebuilds per frame!)
    this.root.innerHTML = `
      <div class="hud-world-layer" id="hud-world-layer"></div>

      <div class="hud-top-left">
        <div class="minimap-frame">
          <canvas id="hud-minimap" width="200" height="200"></canvas>
          <span class="minimap-label">SUNLIT CITADEL</span>
        </div>
      </div>

      <div class="hud-top-center">
        <div class="objective-bar">
          <div class="score-pill ally">
            <span class="score-tag ally">VANGUARD</span>
            <span class="score-val" id="hud-ally-score">0</span>
          </div>
          <div class="capture-meter-wrap">
            <span class="capture-title" id="hud-capture-title">SANCTUM POINT</span>
            <div class="capture-track"><div class="capture-fill" id="hud-capture-fill"></div></div>
          </div>
          <div class="score-pill enemy">
            <span class="score-val" id="hud-enemy-score">0</span>
            <span class="score-tag enemy">DOMINION</span>
          </div>
        </div>

        <div class="quick-bar">
          <button type="button" class="hud-btn active" id="btn-hero-mage"><span class="kbd">1</span>Aetherweaver</button>
          <button type="button" class="hud-btn" id="btn-hero-templar"><span class="kbd">2</span>Templar</button>
          <button type="button" class="hud-btn" id="btn-mode"><span class="kbd">M</span>Skirmish</button>
          <button type="button" class="hud-btn" id="btn-inspect"><span class="kbd">V</span>360° Inspect</button>
          <button type="button" class="hud-btn" id="btn-zerocd"><span class="kbd">C</span>Zero CD</button>
        </div>
      </div>

      <div class="hud-top-right">
        <div class="telemetry-badge">
          <span>FPS <strong id="hud-fps">60</strong></span>
          <span>DRAWS <strong id="hud-draws">0</strong></span>
          <span>TRIS <strong id="hud-tris">0k</strong></span>
        </div>
        <div class="kill-feed" id="hud-kill-feed"></div>
      </div>

      <div class="crosshair" id="hud-crosshair">
        <div class="ch-tick top"></div>
        <div class="ch-tick bot"></div>
        <div class="ch-tick left"></div>
        <div class="ch-tick right"></div>
        <div class="ch-dot"></div>
        <div class="hit-marker" id="hud-hit-marker"></div>
      </div>

      <div class="center-banner" id="hud-center-banner">
        <h2 id="hud-banner-title">VICTORY</h2>
        <p id="hud-banner-sub">The Sunlit Citadel has been secured.</p>
        <button type="button" class="hud-btn active" id="hud-banner-btn">PLAY AGAIN</button>
      </div>

      <div class="hud-bottom-center">
        <button type="button" class="lock-hint" id="hud-lock-hint">
          CLICK VIEWPORT TO ENGAGE · WASD MOVE · MOUSE AIM · LMB / RMB / Q / F / E SPELLS · ESC UNLOCK
        </button>

        <div class="vitals-panel">
          <div class="vitals-header">
            <div class="hero-identity">
              <span class="hero-name" id="hud-hero-name">LYRA</span>
              <span class="hero-title" id="hud-hero-title">Sovereign Aetherweaver</span>
            </div>
            <div>
              <span class="regen-tag" id="hud-regen-tag">+REGEN</span>
              <span class="hp-readout" id="hud-hp-readout">2200 / 2200</span>
            </div>
          </div>
          <div class="hp-track">
            <div class="hp-trail" id="hud-hp-trail"></div>
            <div class="hp-fill" id="hud-hp-fill"></div>
          </div>
          <div class="shield-track" id="hud-shield-track">
            <div class="shield-fill" id="hud-shield-fill"></div>
          </div>
        </div>

        <div class="ability-bar">
          ${(['lmb', 'rmb', 'q', 'f', 'e'] as AbilitySlot[])
            .map(
              (slot) => `
            <div class="ability-slot ${slot === 'e' ? 'ultimate' : ''}" id="ab-slot-${slot}">
              <div class="ability-cd-sweep" id="ab-sweep-${slot}"></div>
              <span class="ability-key">${slot.toUpperCase()}</span>
              <span class="ability-name" id="ab-name-${slot}">Ability</span>
              <span class="ability-timer" id="ab-timer-${slot}"></span>
            </div>`
            )
            .join('')}
        </div>
      </div>

      <div class="hud-bottom-right">
        <div class="inspect-drawer" id="hud-inspect-drawer">
          <div class="inspect-title">360° Armor & Spell Showcase</div>
          <div class="inspect-hint">Drag viewport to orbit · Scroll wheel to zoom close onto armor filigree & animations.</div>
          <div class="inspect-actions">
            <button type="button" class="hud-btn" data-preview="lmb">Preview LMB</button>
            <button type="button" class="hud-btn" data-preview="rmb">Preview RMB</button>
            <button type="button" class="hud-btn" data-preview="q">Preview Q</button>
            <button type="button" class="hud-btn active" data-preview="e">Preview Ultimate</button>
          </div>
        </div>
        <div class="stats-chip">
          <span>ELIMS <strong id="hud-kills">0</strong></span>
          <span>DEATHS <strong id="hud-deaths">0</strong></span>
          <span>DMG <strong id="hud-dmg">0</strong></span>
        </div>
      </div>
    `;

    // Query cached DOM nodes
    this.worldLayerEl = this.q('#hud-world-layer');
    this.minimapCanvas = this.q('#hud-minimap') as HTMLCanvasElement;
    this.minimapCtx = this.minimapCanvas.getContext('2d')!;
    this.minimapBaseCanvas = document.createElement('canvas');
    this.minimapBaseCanvas.width = 200;
    this.minimapBaseCanvas.height = 200;
    this.bakeStaticMinimap(minimapRects, arenaHalfW, arenaHalfD);

    this.allyScoreEl = this.q('#hud-ally-score');
    this.enemyScoreEl = this.q('#hud-enemy-score');
    this.captureTitleEl = this.q('#hud-capture-title');
    this.captureFillEl = this.q('#hud-capture-fill');
    this.btnMage = this.q('#btn-hero-mage') as HTMLButtonElement;
    this.btnTemplar = this.q('#btn-hero-templar') as HTMLButtonElement;
    this.btnMode = this.q('#btn-mode') as HTMLButtonElement;
    this.btnInspect = this.q('#btn-inspect') as HTMLButtonElement;
    this.btnZeroCd = this.q('#btn-zerocd') as HTMLButtonElement;

    this.fpsEl = this.q('#hud-fps');
    this.drawsEl = this.q('#hud-draws');
    this.trisEl = this.q('#hud-tris');
    this.killFeedEl = this.q('#hud-kill-feed');
    this.crosshairEl = this.q('#hud-crosshair');
    this.hitMarkerEl = this.q('#hud-hit-marker');
    this.lockHintEl = this.q('#hud-lock-hint');

    this.heroNameEl = this.q('#hud-hero-name');
    this.heroTitleEl = this.q('#hud-hero-title');
    this.regenTagEl = this.q('#hud-regen-tag');
    this.hpReadoutEl = this.q('#hud-hp-readout');
    this.hpTrailEl = this.q('#hud-hp-trail');
    this.hpFillEl = this.q('#hud-hp-fill');
    this.shieldTrackEl = this.q('#hud-shield-track');
    this.shieldFillEl = this.q('#hud-shield-fill');

    this.abilityEls = {} as NeoDarkHUD['abilityEls'];
    for (const slot of ['lmb', 'rmb', 'q', 'f', 'e'] as AbilitySlot[]) {
      this.abilityEls[slot] = {
        slotEl: this.q(`#ab-slot-${slot}`),
        nameEl: this.q(`#ab-name-${slot}`),
        sweepEl: this.q(`#ab-sweep-${slot}`),
        timerEl: this.q(`#ab-timer-${slot}`),
      };
    }

    this.inspectDrawerEl = this.q('#hud-inspect-drawer');
    this.statsKillsEl = this.q('#hud-kills');
    this.statsDeathsEl = this.q('#hud-deaths');
    this.statsDmgEl = this.q('#hud-dmg');
    this.centerBannerEl = this.q('#hud-center-banner');
    this.bannerTitleEl = this.q('#hud-banner-title');
    this.bannerSubEl = this.q('#hud-banner-sub');
    this.bannerBtnEl = this.q('#hud-banner-btn') as HTMLButtonElement;

    // Pre-allocate pooled floating unit plates (12 slots) & damage numbers (28 slots)
    for (let i = 0; i < 12; i++) {
      const el = document.createElement('div');
      el.className = 'unit-plate';
      el.innerHTML = `
        <div class="unit-plate-name"></div>
        <div class="unit-plate-bar">
          <div class="unit-plate-fill"></div>
          <div class="unit-plate-shield"></div>
        </div>
        <div class="unit-plate-dps"></div>
      `;
      this.worldLayerEl.appendChild(el);
      this.platePool.push({
        el,
        nameEl: el.children[0] as HTMLDivElement,
        fillEl: el.children[1].children[0] as HTMLDivElement,
        shieldEl: el.children[1].children[1] as HTMLDivElement,
        dpsEl: el.children[2] as HTMLDivElement,
      });
    }

    for (let i = 0; i < 28; i++) {
      const el = document.createElement('div');
      el.className = 'dmg-num';
      this.worldLayerEl.appendChild(el);
      this.dmgPool.push(el);
    }

    // Bind UI button clicks
    this.btnMage.addEventListener('click', () => this.actions.onSelectHero(0));
    this.btnTemplar.addEventListener('click', () => this.actions.onSelectHero(1));
    this.btnMode.addEventListener('click', () => this.actions.onToggleMode());
    this.btnInspect.addEventListener('click', () => this.actions.onToggleInspect());
    this.btnZeroCd.addEventListener('click', () => this.actions.onToggleZeroCooldown());
    this.lockHintEl.addEventListener('click', () => this.actions.onRequestPlay());
    this.bannerBtnEl.addEventListener('click', () => this.actions.onRematch());

    this.inspectDrawerEl.querySelectorAll<HTMLButtonElement>('[data-preview]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const slot = btn.dataset.preview as AbilitySlot;
        this.actions.onPreviewSpell(slot);
      });
    });
  }

  public setDebugAuditMode(enabled: boolean): void {
    this.debugHidden = enabled;
    this.lockHintEl.classList.toggle('hidden', enabled);
  }

  private q(sel: string): HTMLElement {
    return this.root.querySelector(sel) as HTMLElement;
  }

  private bakeStaticMinimap(rects: MinimapRect[], halfW: number, halfD: number): void {
    const ctx = this.minimapBaseCanvas.getContext('2d')!;
    ctx.fillStyle = '#0d1014';
    ctx.fillRect(0, 0, 200, 200);

    const scale = 180 / Math.max(halfW * 2, halfD * 2);
    const toX = (wx: number) => 100 + wx * scale;
    const toY = (wz: number) => 100 + wz * scale;

    // Courtyard interior ground footprint
    ctx.fillStyle = '#1b222c';
    ctx.fillRect(toX(-halfW), toY(-halfD), halfW * 2 * scale, halfD * 2 * scale);

    // Subtle tactical grid lines
    ctx.strokeStyle = 'rgba(200, 208, 196, 0.06)';
    ctx.lineWidth = 1;
    for (let g = -24; g <= 24; g += 8) {
      ctx.beginPath();
      ctx.moveTo(toX(g), toY(-halfD));
      ctx.lineTo(toX(g), toY(halfD));
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(toX(-halfW), toY(g));
      ctx.lineTo(toX(halfW), toY(g));
      ctx.stroke();
    }

    for (const r of rects) {
      const rx = toX(r.x - r.w * 0.5);
      const ry = toY(r.z - r.d * 0.5);
      const rw = r.w * scale;
      const rd = r.d * scale;
      if (r.kind === 'dais') {
        ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
        ctx.strokeStyle = 'rgba(226, 160, 63, 0.65)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(toX(0), toY(0), rw * 0.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else if (r.kind === 'highground') {
        ctx.fillStyle = '#2d3748';
        ctx.strokeStyle = 'rgba(226, 160, 63, 0.35)';
        ctx.lineWidth = 1;
        ctx.fillRect(rx, ry, rw, rd);
        ctx.strokeRect(rx, ry, rw, rd);
      } else if (r.kind === 'stair') {
        ctx.fillStyle = '#3b4758';
        ctx.fillRect(rx, ry, rw, rd);
      } else if (r.kind === 'pillar') {
        ctx.fillStyle = '#5c6672';
        ctx.fillRect(rx, ry, rw, rd);
      } else {
        ctx.fillStyle = '#475569';
        ctx.fillRect(rx, ry, rw, rd);
      }
    }
  }

  public update(
    snap: HudSnapshot,
    camera: THREE.PerspectiveCamera,
    unitPlates: UnitPlateData[],
    floatingNums: FloatingDamageNumber[],
    arenaHalfW: number,
    arenaHalfD: number,
    dt: number
  ): void {
    // 1. Update hero labels when swapped
    if (this.lastHeroId !== snap.heroId) {
      this.lastHeroId = snap.heroId;
      const cfg = HERO_CONFIGS[snap.heroId];
      this.heroNameEl.textContent = cfg.name;
      this.heroTitleEl.textContent = cfg.title;
      for (const slot of ['lmb', 'rmb', 'q', 'f', 'e'] as AbilitySlot[]) {
        this.abilityEls[slot].nameEl.textContent = cfg.abilities[slot].name;
      }
      this.btnMage.classList.toggle('active', snap.heroId === 'aetherweaver');
      this.btnTemplar.classList.toggle('active', snap.heroId === 'templar');
    }

    // 2. Quick-toggle button states
    this.btnMode.innerHTML = `<span class="kbd">M</span>${snap.mode === 'sandbox' ? 'Sandbox' : 'Skirmish'}`;
    this.btnMode.classList.toggle('active', snap.mode === 'sandbox');
    this.btnInspect.classList.toggle('active', snap.inspectMode);
    this.btnZeroCd.classList.toggle('active', snap.zeroCooldown);
    this.inspectDrawerEl.classList.toggle('visible', snap.inspectMode);
    this.crosshairEl.style.opacity = snap.inspectMode ? '0' : '1';
    this.lockHintEl.classList.toggle(
      'hidden',
      this.debugHidden || snap.pointerLocked || snap.inspectMode
    );

    // 3. Objective & Scores
    this.allyScoreEl.textContent = String(Math.floor(snap.allyScore));
    this.enemyScoreEl.textContent = String(Math.floor(snap.enemyScore));
    this.captureTitleEl.textContent =
      snap.mode === 'sandbox'
        ? 'SANDBOX GROUNDS'
        : snap.captureOwner === 'ally'
          ? 'SANCTUM HELD'
          : snap.captureOwner === 'enemy'
            ? 'DOMINION CONTROL'
            : 'CONTESTED SANCTUM';

    const capPct = Math.abs(snap.captureProgress) * 0.5;
    this.captureFillEl.style.width = `${capPct.toFixed(1)}%`;
    this.captureFillEl.style.left = snap.captureProgress >= 0 ? '50%' : `${(50 - capPct).toFixed(1)}%`;
    this.captureFillEl.style.backgroundColor =
      snap.captureProgress > 5 ? '#38BDF8' : snap.captureProgress < -5 ? '#EF4444' : '#E2A03F';

    // 4. Vitals & Delayed White Damage-Trail HP Bar
    const hpRatio = Math.max(0, Math.min(1, snap.hp / Math.max(1, snap.maxHp)));
    if (hpRatio > this.hpTrailRatio) {
      this.hpTrailRatio = hpRatio;
    } else {
      this.hpTrailRatio += (hpRatio - this.hpTrailRatio) * Math.min(1, dt * 4.2);
    }
    this.hpFillEl.style.transform = `scaleX(${hpRatio.toFixed(4)})`;
    this.hpTrailEl.style.transform = `scaleX(${this.hpTrailRatio.toFixed(4)})`;
    this.hpFillEl.classList.toggle('low', hpRatio < 0.3);
    this.hpReadoutEl.textContent = `${Math.ceil(snap.hp)} / ${snap.maxHp}`;
    this.regenTagEl.classList.toggle('active', snap.outOfCombatRegen);

    if (snap.maxShield > 0 || snap.shield > 0) {
      this.shieldTrackEl.style.display = 'block';
      const shRatio = Math.max(0, Math.min(1, snap.shield / Math.max(1, snap.maxShield)));
      this.shieldFillEl.style.transform = `scaleX(${shRatio.toFixed(4)})`;
    } else {
      this.shieldTrackEl.style.display = 'none';
    }

    // 5. Paladins 5-Ability Conic Cooldown Hotbar
    for (const slot of ['lmb', 'rmb', 'q', 'f', 'e'] as AbilitySlot[]) {
      const st = snap.abilities[slot];
      const ui = this.abilityEls[slot];
      ui.slotEl.classList.toggle('active', st.active);
      if (slot === 'e') {
        const ultReady = snap.ultCharge >= 100 || snap.zeroCooldown;
        ui.slotEl.classList.toggle('ult-ready', ultReady);
        const deg = ultReady ? 0 : Math.round((1 - snap.ultCharge / 100) * 360);
        ui.sweepEl.style.setProperty('--cd-deg', `${deg}deg`);
        ui.timerEl.textContent = ultReady ? 'RDY' : `${Math.floor(snap.ultCharge)}%`;
      } else {
        const pct = st.maxCooldown > 0 ? st.cooldownRemaining / st.maxCooldown : 0;
        ui.sweepEl.style.setProperty('--cd-deg', `${Math.round(pct * 360)}deg`);
        ui.timerEl.textContent = st.cooldownRemaining > 0.08 ? st.cooldownRemaining.toFixed(1) : '';
      }
    }

    // 6. Hit-Confirm Reticle Tick
    const showHit = snap.hitConfirmType !== 'none' && snap.hitConfirmAge < 0.16;
    this.hitMarkerEl.className = `hit-marker${showHit ? ` show ${snap.hitConfirmType}` : ''}`;

    // 7. Telemetry & Stats
    this.fpsEl.textContent = String(Math.round(snap.fps));
    this.drawsEl.textContent = String(snap.drawCalls);
    this.trisEl.textContent = `${(snap.triangles / 1000).toFixed(1)}k`;
    this.statsKillsEl.textContent = String(snap.kills);
    this.statsDeathsEl.textContent = String(snap.deaths);
    this.statsDmgEl.textContent = String(Math.round(snap.damageDealt));

    // 8. Kill Feed (Dirty-checked)
    const kfHash = snap.killFeed.map((k) => k.id).join(',');
    if (kfHash !== this.lastKillFeedHash) {
      this.lastKillFeedHash = kfHash;
      this.killFeedEl.innerHTML = snap.killFeed
        .map(
          (k) => `
          <div class="kill-row">
            <span class="${k.killerTeam}">${k.killerName}</span>
            <span class="ability">[${k.abilityName}]</span>
            <span class="${k.victimTeam}">${k.victimName}</span>
          </div>`
        )
        .join('');
    }

    // 9. Match Winner or Respawn Banner
    if (snap.matchWinner) {
      this.centerBannerEl.classList.add('visible');
      this.bannerTitleEl.textContent = snap.matchWinner === 'ally' ? 'CITADEL VICTORY' : 'CITADEL FALLEN';
      this.bannerSubEl.textContent =
        snap.matchWinner === 'ally'
          ? 'Your Vanguard secured the Sunlit Sanctum!'
          : 'The Dominion claimed the Sanctum. Rally and strike back!';
      this.bannerBtnEl.style.display = 'inline-flex';
    } else if (!snap.alive) {
      this.centerBannerEl.classList.add('visible');
      this.bannerTitleEl.textContent = 'FALLEN IN BATTLE';
      this.bannerSubEl.textContent = `Reforming at the Sanctum Shrine in ${snap.respawnTimer.toFixed(1)}s...`;
      this.bannerBtnEl.style.display = 'none';
    } else {
      this.centerBannerEl.classList.remove('visible');
    }

    // 10. Pooled World-Space Floating Unit Health Plates (GPU translate3d only!)
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    for (let i = 0; i < this.platePool.length; i++) {
      const node = this.platePool[i];
      const plate = unitPlates[i];
      if (!plate || !plate.alive) {
        node.el.style.opacity = '0';
        continue;
      }
      this.projVec.copy(plate.worldPos).project(camera);
      if (this.projVec.z > 1 || this.projVec.z < -1) {
        node.el.style.opacity = '0';
        continue;
      }
      const sx = (this.projVec.x * 0.5 + 0.5) * vw;
      const sy = (-this.projVec.y * 0.5 + 0.5) * vh;
      const dist = camera.position.distanceTo(plate.worldPos);
      if (dist > 44 || sx < -80 || sx > vw + 80 || sy < -40 || sy > vh + 40) {
        node.el.style.opacity = '0';
        continue;
      }
      const sc = THREE.MathUtils.clamp(1.15 - dist * 0.015, 0.72, 1.05);
      node.el.style.opacity = '1';
      node.el.style.transform = `translate3d(${sx.toFixed(1)}px, ${sy.toFixed(1)}px, 0) scale(${sc.toFixed(2)})`;
      node.nameEl.textContent = plate.name;
      node.fillEl.className = `unit-plate-fill ${plate.team}`;
      node.fillEl.style.transform = `scaleX(${Math.max(0, plate.hp / Math.max(1, plate.maxHp)).toFixed(3)})`;
      if (plate.maxShield > 0 && plate.shield > 0) {
        node.shieldEl.style.opacity = '1';
        node.shieldEl.style.transform = `scaleX(${Math.min(1, plate.shield / plate.maxShield).toFixed(3)})`;
      } else {
        node.shieldEl.style.opacity = '0';
      }
      node.dpsEl.textContent = plate.isDummy && (plate.dps ?? 0) > 0 ? `${plate.dps} DPS` : '';
    }

    // 11. Pooled World-Space Floating Damage Numbers (GPU translate3d only!)
    for (let i = 0; i < this.dmgPool.length; i++) {
      const el = this.dmgPool[i];
      const fn = floatingNums[i];
      if (!fn) {
        el.style.opacity = '0';
        continue;
      }
      this.projVec.copy(fn.worldPos).project(camera);
      if (this.projVec.z > 1 || this.projVec.z < -1) {
        el.style.opacity = '0';
        continue;
      }
      const sx = (this.projVec.x * 0.5 + 0.5) * vw;
      const sy = (-this.projVec.y * 0.5 + 0.5) * vh;
      const lifeRatio = fn.age / fn.maxAge;
      const alpha = lifeRatio < 0.15 ? lifeRatio / 0.15 : 1 - (lifeRatio - 0.15) / 0.85;
      const scale = fn.isCrit ? 1.15 - lifeRatio * 0.15 : 1.0;

      el.className = `dmg-num${fn.isCrit ? ' crit' : fn.isHeal ? ' heal' : fn.isShield ? ' shield' : ''}`;
      el.textContent = fn.isHeal ? `+${fn.value}` : fn.isShield ? `BLOCKED ${fn.value}` : `${fn.value}`;
      el.style.opacity = Math.max(0, alpha).toFixed(2);
      el.style.transform = `translate3d(${sx.toFixed(1)}px, ${sy.toFixed(1)}px, 0) scale(${scale.toFixed(2)})`;
    }

    // 12. 200x200 Dynamic Minimap (throttled ~18 Hz for zero overhead!)
    this.minimapAccum += dt;
    if (this.minimapAccum >= 0.055) {
      this.minimapAccum = 0;
      this.drawMinimap(snap, arenaHalfW, arenaHalfD);
    }
  }

  private drawMinimap(snap: HudSnapshot, halfW: number, halfD: number): void {
    const ctx = this.minimapCtx;
    ctx.drawImage(this.minimapBaseCanvas, 0, 0);

    const scale = 180 / Math.max(halfW * 2, halfD * 2);
    const toX = (wx: number) => 100 + wx * scale;
    const toY = (wz: number) => 100 + wz * scale;

    // Camera vision frustum cone
    const px = toX(snap.playerX);
    const py = toY(snap.playerZ);
    const lookX = Math.sin(snap.cameraYaw);
    const lookZ = Math.cos(snap.cameraYaw);
    const ang = Math.atan2(lookZ, lookX);

    ctx.save();
    ctx.fillStyle = 'rgba(226, 160, 63, 0.16)';
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.arc(px, py, 34, ang - 0.52, ang + 0.52);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Directional entity chevrons
    for (const ent of snap.minimapEntities) {
      if (!ent.alive) continue;
      const ex = toX(ent.x);
      const ey = toY(ent.z);
      ctx.save();
      ctx.translate(ex, ey);

      if (ent.isDummy) {
        ctx.fillStyle = '#fbbf24';
        ctx.fillRect(-3, -3, 6, 6);
      } else {
        const entAng = Math.atan2(Math.cos(ent.yaw), Math.sin(ent.yaw));
        ctx.rotate(entAng);
        ctx.fillStyle = ent.isPlayer ? '#fef08a' : ent.team === 'ally' ? '#38bdf8' : '#f43f5e';
        ctx.beginPath();
        ctx.moveTo(6, 0);
        ctx.lineTo(-4, -4);
        ctx.lineTo(-2, 0);
        ctx.lineTo(-4, 4);
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();
    }
  }
}
