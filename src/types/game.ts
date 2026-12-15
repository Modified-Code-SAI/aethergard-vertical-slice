import * as THREE from 'three';

export type HeroId = 'aetherweaver' | 'templar';
export type TeamId = 'ally' | 'enemy' | 'neutral';
export type AbilitySlot = 'lmb' | 'rmb' | 'q' | 'f' | 'e';
export type MatchMode = 'skirmish' | 'sandbox';

export interface AbilityDef {
  slot: AbilitySlot;
  keyLabel: string;
  name: string;
  shortDesc: string;
  cooldown: number;
  castDuration: number;
  releaseTime: number;
  accentColor: string;
  isUltimate?: boolean;
  isChanneled?: boolean;
}

export interface HeroConfig {
  id: HeroId;
  name: string;
  title: string;
  role: 'Damage' | 'Vanguard';
  maxHp: number;
  maxShield: number;
  moveSpeed: number;
  sprintMultiplier: number;
  jumpSpeed: number;
  height: number;
  hipHeight: number;
  capsuleRadius: number;
  massKg: number;
  groundAccel: number;
  groundDecel: number;
  airAccel: number;
  backpedalScale: number;
  strafeScale: number;
  knockbackResist: number;
  accentHex: string;
  abilities: Record<AbilitySlot, AbilityDef>;
}

export interface InputState {
  forward: number; // -1..1
  right: number; // -1..1
  jumpQueued: boolean;
  sprint: boolean;
  walk: boolean;
  lmb: boolean;
  rmb: boolean;
  q: boolean;
  f: boolean;
  e: boolean;
  yaw: number;
  pitch: number;
  pointerLocked: boolean;
  inspectOrbitYaw: number;
  inspectOrbitPitch: number;
  inspectZoom: number;
}

export interface AbilityRuntimeState {
  cooldownRemaining: number;
  maxCooldown: number;
  active: boolean;
  ready: boolean;
}

export interface FloatingDamageNumber {
  id: number;
  worldPos: THREE.Vector3;
  value: number;
  isCrit: boolean;
  isHeal: boolean;
  isShield: boolean;
  age: number;
  maxAge: number;
}

export interface KillFeedEntry {
  id: number;
  killerName: string;
  killerTeam: TeamId;
  victimName: string;
  victimTeam: TeamId;
  abilityName: string;
  timestamp: number;
}

export interface MinimapEntity {
  id: string;
  x: number;
  z: number;
  yaw: number;
  team: TeamId;
  isPlayer: boolean;
  isDummy?: boolean;
  alive: boolean;
}

export interface UnitPlateData {
  id: string;
  name: string;
  team: TeamId;
  worldPos: THREE.Vector3;
  hp: number;
  maxHp: number;
  shield: number;
  maxShield: number;
  alive: boolean;
  isDummy: boolean;
  dps?: number;
}

export interface HudSnapshot {
  mode: MatchMode;
  heroId: HeroId;
  heroName: string;
  heroTitle: string;
  hp: number;
  maxHp: number;
  shield: number;
  maxShield: number;
  ultCharge: number; // 0..100
  alive: boolean;
  respawnTimer: number;
  zeroCooldown: boolean;
  inspectMode: boolean;
  pointerLocked: boolean;
  outOfCombatRegen: boolean;
  abilities: Record<AbilitySlot, AbilityRuntimeState>;
  captureProgress: number; // -100 (enemy) .. +100 (ally)
  captureOwner: TeamId;
  allyScore: number;
  enemyScore: number;
  matchWinner: TeamId | null;
  hitConfirmType: 'none' | 'normal' | 'crit' | 'shield' | 'kill';
  hitConfirmAge: number;
  damageFlashAlpha: number;
  fps: number;
  drawCalls: number;
  triangles: number;
  playerX: number;
  playerZ: number;
  cameraYaw: number;
  minimapEntities: MinimapEntity[];
  killFeed: KillFeedEntry[];
  kills: number;
  deaths: number;
  damageDealt: number;
}

export interface ArenaBounds {
  halfWidth: number;
  halfDepth: number;
  captureCenter: THREE.Vector3;
  captureRadius: number;
}
