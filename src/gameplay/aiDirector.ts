import * as THREE from 'three';
import { SeededPRNG } from '../engine/prng';
import { PhysicsWorld } from '../physics/physicsWorld';
import { ChampionEntity, CombatSystem } from './combatSystem';

interface BotBrain {
  strafeSign: number;
  strafeTimer: number;
  decisionTimer: number;
  shieldHoldTimer: number;
  preferredRange: number;
}

/**
 * Deterministic Local AI Bot Director (Skirmish Champion AI)
 * Drives Ally & Enemy bots with role-appropriate spacing (Templar contests point & raises Aegis;
 * Aetherweaver kites at 12-18m, casts Pyroclasm & Singularity, and Phase Blinks out of danger!).
 */
export class AIDirector {
  private readonly brains = new Map<string, BotBrain>();
  private readonly rng = new SeededPRNG(133742);

  public stepBots(
    combat: CombatSystem,
    physics: PhysicsWorld,
    dt: number,
    timeSec: number,
    isSandbox: boolean,
    aimPointsOut: Map<string, THREE.Vector3>
  ): void {
    for (const bot of combat.champions) {
      if (bot.isPlayer || !bot.alive) continue;

      let brain = this.brains.get(bot.id);
      if (!brain) {
        brain = {
          strafeSign: this.rng.next() > 0.5 ? 1 : -1,
          strafeTimer: this.rng.range(1.2, 2.8),
          decisionTimer: this.rng.range(0.2, 0.7),
          shieldHoldTimer: 0,
          preferredRange: bot.heroId === 'templar' ? 3.2 : 14.0,
        };
        this.brains.set(bot.id, brain);
      }

      // In Sandbox Mode, bots stand respectfully near their spawn porticos so the player can test freely!
      if (isSandbox) {
        bot.shieldActive = false;
        physics.stepAgent(bot.body, 0, 0, bot.config.moveSpeed, false, bot.config.jumpSpeed, dt);
        continue;
      }

      brain.strafeTimer -= dt;
      if (brain.strafeTimer <= 0) {
        brain.strafeSign *= -1;
        brain.strafeTimer = this.rng.range(1.4, 3.0);
      }

      // Find nearest living hostile champion
      let target: ChampionEntity | null = null;
      let bestDist = Infinity;
      for (const other of combat.champions) {
        if (!other.alive || other.team === bot.team) continue;
        const d = other.body.position.distanceTo(bot.body.position);
        if (d < bestDist) {
          bestDist = d;
          target = other;
        }
      }

      const pos = bot.body.position;
      let moveX = 0;
      let moveZ = 0;
      let wantJump = false;

      if (target) {
        const toEnemy = target.body.position.clone().sub(pos);
        const horizDist = Math.hypot(toEnemy.x, toEnemy.z);
        const desiredYaw = Math.atan2(toEnemy.x, toEnemy.z);

        // Smooth organic turning toward target
        const diff = wrapAngle(desiredYaw - bot.yaw);
        bot.yaw += THREE.MathUtils.clamp(diff, -5.5 * dt, 5.5 * dt);

        const targetAim = target.body.position
          .clone()
          .add(new THREE.Vector3(0, target.config.height * 0.62, 0));
        // Slight realistic lead & imperfection so bots feel thrilling but fair!
        targetAim.x += Math.sin(timeSec * 2.1 + bot.yaw) * 0.45;
        targetAim.z += Math.cos(timeSec * 1.9) * 0.45;
        aimPointsOut.set(bot.id, targetAim);

        const forwardX = Math.sin(bot.yaw);
        const forwardZ = Math.cos(bot.yaw);
        const rightX = -forwardZ;
        const rightZ = forwardX;

        const hasLOS = physics.hasLineOfSight(
          pos.clone().add(new THREE.Vector3(0, 1.4, 0)),
          targetAim
        );

        // Role-based tactical steering + objective awareness
        const distToPoint = Math.hypot(pos.x, pos.z);
        if (!hasLOS || (bot.heroId === 'templar' && distToPoint > 8.5 && horizDist > 9.5)) {
          // Move toward central capture dais or flank around pillars
          const toObjX = -pos.x;
          const toObjZ = -pos.z;
          const objLen = Math.hypot(toObjX, toObjZ) || 1;
          moveX = (toObjX / objLen) * 0.8 + rightX * brain.strafeSign * 0.45;
          moveZ = (toObjZ / objLen) * 0.8 + rightZ * brain.strafeSign * 0.45;
        } else if (horizDist > brain.preferredRange + 2.2) {
          // Advance while strafing
          moveX = forwardX * 0.85 + rightX * brain.strafeSign * 0.4;
          moveZ = forwardZ * 0.85 + rightZ * brain.strafeSign * 0.4;
        } else if (horizDist < brain.preferredRange - 3.0) {
          // Kite back (Aetherweaver!)
          moveX = -forwardX * 0.72 + rightX * brain.strafeSign * 0.65;
          moveZ = -forwardZ * 0.72 + rightZ * brain.strafeSign * 0.65;
        } else {
          // Optimal combat strafe duel
          moveX = rightX * brain.strafeSign * 0.85;
          moveZ = rightZ * brain.strafeSign * 0.85;
        }

        // Normalize steering vector
        const mLen = Math.hypot(moveX, moveZ);
        if (mLen > 1) {
          moveX /= mLen;
          moveZ /= mLen;
        }

        const moveDirWorld = new THREE.Vector3(moveX, 0, moveZ);

        // Tactical Ability Execution
        if (bot.heroId === 'templar') {
          if (brain.shieldHoldTimer > 0) {
            brain.shieldHoldTimer -= dt;
            bot.shieldActive = bot.shield > 180;
          } else {
            bot.shieldActive = false;
            if (bot.hp < bot.maxHp * 0.58 && bot.shield > 650 && horizDist > 4.5 && hasLOS) {
              brain.shieldHoldTimer = 2.0;
            }
          }

          if (!bot.shieldActive && hasLOS) {
            if (bot.ultCharge >= 100 && horizDist < 12.5) {
              combat.tryTriggerAbility(bot, 'e', targetAim, moveDirWorld, timeSec);
            } else if (bot.cooldowns.q <= 0 && (bot.hp < bot.maxHp * 0.75 || horizDist < 5.5)) {
              combat.tryTriggerAbility(bot, 'q', targetAim, moveDirWorld, timeSec);
            } else if (bot.cooldowns.f <= 0 && horizDist > 6.5 && horizDist < 14) {
              combat.tryTriggerAbility(bot, 'f', targetAim, moveDirWorld, timeSec);
            } else if (horizDist < 4.4 || (bot.comboIndex === 2 && horizDist < 15)) {
              combat.tryTriggerAbility(bot, 'lmb', targetAim, moveDirWorld, timeSec);
            }
          }
        } else {
          // Aetherweaver AI: Ranged spell weaving + Phase Blink peel + Pyroclasm/Singularity combos!
          if (hasLOS && horizDist < 32) {
            if (bot.ultCharge >= 100 && horizDist < 24) {
              combat.tryTriggerAbility(bot, 'e', targetAim, moveDirWorld, timeSec);
            } else if (bot.cooldowns.f <= 0 && horizDist < 5.0) {
              combat.tryTriggerAbility(bot, 'f', targetAim, new THREE.Vector3(-forwardX, 0, -forwardZ), timeSec);
            } else if (bot.cooldowns.q <= 0 && horizDist < 20) {
              combat.tryTriggerAbility(bot, 'q', targetAim, moveDirWorld, timeSec);
            } else if (bot.cooldowns.rmb <= 0 && horizDist < 24) {
              combat.tryTriggerAbility(bot, 'rmb', targetAim, moveDirWorld, timeSec);
            } else if (bot.cooldowns.lmb <= 0) {
              combat.tryTriggerAbility(bot, 'lmb', targetAim, moveDirWorld, timeSec);
            }
          }
        }
      }

      const speedCap = bot.shieldActive ? bot.config.moveSpeed * 0.62 : bot.config.moveSpeed * 0.92;
      physics.stepAgent(bot.body, moveX, moveZ, speedCap, wantJump, bot.config.jumpSpeed, dt);
    }
  }
}

function wrapAngle(a: number): number {
  let r = a;
  while (r > Math.PI) r -= Math.PI * 2;
  while (r < -Math.PI) r += Math.PI * 2;
  return r;
}
