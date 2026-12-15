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
 * Features:
 * - 3-whisker obstacle avoidance raycasts (front, +/-35 deg) to glide cleanly around Gothic columns
 * - Predictive target velocity leading (0.72x intercept lead) so duels feel intelligent & authentic
 * - Role-appropriate spacing, directional speed curves, and hero mass/traction parity with the player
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
          preferredRange: bot.heroId === 'templar' ? 3.1 : 14.2,
        };
        this.brains.set(bot.id, brain);
      }

      const stepOpts = {
        groundAccel: bot.config.groundAccel,
        groundDecel: bot.config.groundDecel,
        airAccel: bot.config.airAccel,
        ignoreLandingDrag: bot.dashTimer > 0,
      };

      // In Sandbox Mode, bots stand respectfully near their spawn porticos so the player can test freely!
      if (isSandbox) {
        bot.shieldActive = false;
        physics.stepAgent(bot.body, 0, 0, bot.config.moveSpeed, false, bot.config.jumpSpeed, dt, stepOpts);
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
      const wantJump = false;

      if (target) {
        const toEnemy = target.body.position.clone().sub(pos);
        const horizDist = Math.hypot(toEnemy.x, toEnemy.z);

        // Predictive target velocity leading based on projectile flight time!
        const projSpeed =
          bot.heroId === 'aetherweaver'
            ? bot.cooldowns.rmb <= 0
              ? 25
              : 48
            : 32;
        const leadTime = Math.min(0.65, (horizDist / Math.max(10, projSpeed)) * 0.72);
        const targetAim = target.body.position
          .clone()
          .add(new THREE.Vector3(0, target.config.height * 0.62, 0));
        targetAim.x += target.body.velocity.x * leadTime + Math.sin(timeSec * 2.1 + bot.yaw) * 0.28;
        targetAim.z += target.body.velocity.z * leadTime + Math.cos(timeSec * 1.9) * 0.28;
        // Compensate gently for Pyroclasm parabolic arc at longer distances
        if (bot.heroId === 'aetherweaver' && bot.cooldowns.rmb <= 0 && horizDist > 8) {
          targetAim.y += Math.min(1.6, 0.5 * 5.2 * leadTime * leadTime * 0.55);
        }
        aimPointsOut.set(bot.id, targetAim);

        const desiredYaw = Math.atan2(targetAim.x - pos.x, targetAim.z - pos.z);
        const diff = wrapAngle(desiredYaw - bot.yaw);
        bot.yaw += THREE.MathUtils.clamp(diff, -5.8 * dt, 5.8 * dt);

        const forwardX = Math.sin(bot.yaw);
        const forwardZ = Math.cos(bot.yaw);
        const rightX = -forwardZ;
        const rightZ = forwardX;

        const hasLOS = physics.hasLineOfSight(
          pos.clone().add(new THREE.Vector3(0, 1.38, 0)),
          target.body.position.clone().add(new THREE.Vector3(0, target.config.height * 0.62, 0))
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

        // Normalize steering vector before 3-whisker obstacle avoidance
        let mLen = Math.hypot(moveX, moveZ);
        if (mLen > 0.05) {
          moveX /= mLen;
          moveZ /= mLen;

          // 3-Whisker Obstacle Avoidance Raycasts (0 deg, +35 deg, -35 deg at 2.4m chest height)
          const probeOrigin = new THREE.Vector3(pos.x, pos.y + 1.05, pos.z);
          const probeDist = 2.4;
          const angCenter = Math.atan2(moveX, moveZ);
          const angL = angCenter + 0.61;
          const angR = angCenter - 0.61;

          const clearC = physics.hasLineOfSight(
            probeOrigin,
            new THREE.Vector3(pos.x + Math.sin(angCenter) * probeDist, pos.y + 1.05, pos.z + Math.cos(angCenter) * probeDist)
          );
          const clearL = physics.hasLineOfSight(
            probeOrigin,
            new THREE.Vector3(pos.x + Math.sin(angL) * probeDist, pos.y + 1.05, pos.z + Math.cos(angL) * probeDist)
          );
          const clearR = physics.hasLineOfSight(
            probeOrigin,
            new THREE.Vector3(pos.x + Math.sin(angR) * probeDist, pos.y + 1.05, pos.z + Math.cos(angR) * probeDist)
          );

          if (!clearC) {
            if (clearL && !clearR) {
              moveX = Math.sin(angL + 0.35);
              moveZ = Math.cos(angL + 0.35);
            } else if (clearR && !clearL) {
              moveX = Math.sin(angR - 0.35);
              moveZ = Math.cos(angR - 0.35);
            } else {
              // Both whiskers blocked — pivot perpendicular and flip strafe bias
              const escapeAng = angCenter + brain.strafeSign * 1.45;
              moveX = Math.sin(escapeAng);
              moveZ = Math.cos(escapeAng);
              brain.strafeSign *= -1;
            }
          } else if (!clearL && clearR) {
            // Grazing left pillar -> nudge smoothly right
            moveX = moveX * 0.65 + Math.sin(angR) * 0.55;
            moveZ = moveZ * 0.65 + Math.cos(angR) * 0.55;
          } else if (!clearR && clearL) {
            // Grazing right pillar -> nudge smoothly left
            moveX = moveX * 0.65 + Math.sin(angL) * 0.55;
            moveZ = moveZ * 0.65 + Math.cos(angL) * 0.55;
          }

          mLen = Math.hypot(moveX, moveZ);
          if (mLen > 1) {
            moveX /= mLen;
            moveZ /= mLen;
          }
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
            } else if (horizDist < 4.1 || (bot.comboIndex === 2 && horizDist < 15)) {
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

      // Apply directional movement scaling (forward / strafe / backpedal) matching player physics!
      const fwdDot = moveX * Math.sin(bot.yaw) + moveZ * Math.cos(bot.yaw);
      let dirScale = 1.0;
      if (fwdDot < -0.25) dirScale = bot.config.backpedalScale;
      else if (Math.abs(fwdDot) < 0.55) dirScale = bot.config.strafeScale;

      const speedCap =
        bot.dashTimer > 0
          ? 23.5
          : bot.config.moveSpeed * dirScale * (bot.shieldActive ? 0.62 : 0.94);

      bot.wishDirX = bot.dashTimer > 0 ? bot.dashDir.x : moveX;
      bot.wishDirZ = bot.dashTimer > 0 ? bot.dashDir.z : moveZ;
      bot.isWalking = false;

      physics.stepAgent(
        bot.body,
        bot.wishDirX,
        bot.wishDirZ,
        speedCap,
        wantJump,
        bot.config.jumpSpeed,
        dt,
        stepOpts
      );
    }
  }
}

function wrapAngle(a: number): number {
  let r = a;
  while (r > Math.PI) r -= Math.PI * 2;
  while (r < -Math.PI) r += Math.PI * 2;
  return r;
}
