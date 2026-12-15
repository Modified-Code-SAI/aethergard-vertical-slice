import * as THREE from 'three';
import { ChampionEntity } from '../gameplay/combatSystem';
import { PhysicsWorld } from './physicsWorld';

/**
 * Opt-in Live Physics & IK Debug Visualizer (Hotkey `P`, off by default = 0 draw calls when off).
 * Visualizes:
 * - 3D Foot IK Lock Targets (Emerald = World-Locked, Cyan = Swing) + Knee-to-Ankle IK sticks
 * - Decoupled Lower-Body Facing Yaw (Blue ray) vs Camera Aim Yaw (Gold ray) for Turn-in-Place
 * - 5-Node World-Space Verlet Cloth Chain (Magenta polyline) & 4 Body Collision Capsules
 * - Live Rapier3D Dynamic Rigid Bodies (Ragdoll segments, Dropped Weapons, Masonry Debris, Urn Shards)
 */
export class PhysicsDebugOverlay {
  public enabled = false;
  private readonly group = new THREE.Group();
  private readonly lineGeo: THREE.BufferGeometry;
  private readonly lineMesh: THREE.LineSegments;
  private readonly markerMesh: THREE.InstancedMesh;

  private readonly maxLineVerts = 2048;
  private readonly linePositions: Float32Array;
  private readonly lineColors: Float32Array;
  private lineCursor = 0;

  private readonly maxMarkers = 192;
  private markerCursor = 0;
  private readonly tmpMat = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();
  private readonly zeroMat = new THREE.Matrix4().makeScale(0, 0, 0);

  constructor(scene: THREE.Scene) {
    this.group.name = 'PhysicsDebugOverlay';
    this.group.visible = false;

    this.linePositions = new Float32Array(this.maxLineVerts * 3);
    this.lineColors = new Float32Array(this.maxLineVerts * 3);
    this.lineGeo = new THREE.BufferGeometry();
    this.lineGeo.setAttribute('position', new THREE.BufferAttribute(this.linePositions, 3));
    this.lineGeo.setAttribute('color', new THREE.BufferAttribute(this.lineColors, 3));

    const lineMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      depthTest: false,
      transparent: true,
      opacity: 0.92,
    });
    this.lineMesh = new THREE.LineSegments(this.lineGeo, lineMat);
    this.lineMesh.frustumCulled = false;
    this.lineMesh.renderOrder = 999;
    this.group.add(this.lineMesh);

    const sphereGeo = new THREE.OctahedronGeometry(1.0, 1);
    const markerMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      wireframe: true,
      depthTest: false,
      transparent: true,
      opacity: 0.78,
    });
    this.markerMesh = new THREE.InstancedMesh(sphereGeo, markerMat, this.maxMarkers);
    this.markerMesh.frustumCulled = false;
    this.markerMesh.renderOrder = 998;
    for (let i = 0; i < this.maxMarkers; i++) {
      this.markerMesh.setMatrixAt(i, this.zeroMat);
      this.markerMesh.setColorAt(i, new THREE.Color(0x38bdf8));
    }
    this.group.add(this.markerMesh);

    scene.add(this.group);
  }

  public setEnabled(flag: boolean): void {
    this.enabled = flag;
    this.group.visible = flag;
  }

  public toggle(): boolean {
    this.setEnabled(!this.enabled);
    return this.enabled;
  }

  private pushLine(
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    r: number,
    g: number,
    b: number
  ): void {
    if (this.lineCursor + 2 > this.maxLineVerts) return;
    const i0 = this.lineCursor * 3;
    this.linePositions[i0] = ax;
    this.linePositions[i0 + 1] = ay;
    this.linePositions[i0 + 2] = az;
    this.linePositions[i0 + 3] = bx;
    this.linePositions[i0 + 4] = by;
    this.linePositions[i0 + 5] = bz;

    this.lineColors[i0] = r;
    this.lineColors[i0 + 1] = g;
    this.lineColors[i0 + 2] = b;
    this.lineColors[i0 + 3] = r;
    this.lineColors[i0 + 4] = g;
    this.lineColors[i0 + 5] = b;
    this.lineCursor += 2;
  }

  private pushSphere(x: number, y: number, z: number, radius: number, hex: number): void {
    if (this.markerCursor >= this.maxMarkers) return;
    this.tmpScale.setScalar(radius);
    this.tmpMat.compose(new THREE.Vector3(x, y, z), this.tmpQuat, this.tmpScale);
    this.markerMesh.setMatrixAt(this.markerCursor, this.tmpMat);
    this.tmpColor.setHex(hex);
    this.markerMesh.setColorAt(this.markerCursor, this.tmpColor);
    this.markerCursor++;
  }

  public update(champions: ChampionEntity[], physics: PhysicsWorld): void {
    if (!this.enabled) return;

    this.lineCursor = 0;
    this.markerCursor = 0;

    for (const c of champions) {
      // 1. Decoupled Lower-Body Yaw (Cyan) vs Camera Aim Yaw (Gold) at Hero Feet
      if (c.alive) {
        const p = c.body.position;
        const baseY = p.y + 0.12;
        const aimX = p.x + Math.sin(c.yaw) * 1.35;
        const aimZ = p.z + Math.cos(c.yaw) * 1.35;
        this.pushLine(p.x, baseY, p.z, aimX, baseY, aimZ, 1.0, 0.82, 0.2);

        const rootYaw = c.resolvedRootYaw;
        const rootX = p.x + Math.sin(rootYaw) * 1.15;
        const rootZ = p.z + Math.cos(rootYaw) * 1.15;
        this.pushLine(p.x, baseY + 0.04, p.z, rootX, baseY + 0.04, rootZ, 0.2, 0.85, 1.0);

        // 2. 3D Foot IK Targets & Knee Sticks (Emerald = World-Locked, Cyan = Swinging)
        const ik = c.footIK.lastResult;
        this.pushSphere(
          ik.leftTargetWorld.x,
          ik.leftTargetWorld.y,
          ik.leftTargetWorld.z,
          0.075,
          ik.leftLocked ? 0x22c55e : 0x38bdf8
        );
        this.pushSphere(
          ik.rightTargetWorld.x,
          ik.rightTargetWorld.y,
          ik.rightTargetWorld.z,
          0.075,
          ik.rightLocked ? 0x22c55e : 0x38bdf8
        );
        this.pushLine(
          ik.leftKneeWorld.x,
          ik.leftKneeWorld.y,
          ik.leftKneeWorld.z,
          ik.leftFootWorld.x,
          ik.leftFootWorld.y,
          ik.leftFootWorld.z,
          0.25,
          1.0,
          0.55
        );
        this.pushLine(
          ik.rightKneeWorld.x,
          ik.rightKneeWorld.y,
          ik.rightKneeWorld.z,
          ik.rightFootWorld.x,
          ik.rightFootWorld.y,
          ik.rightFootWorld.z,
          0.25,
          1.0,
          0.55
        );
      }

      // 3. 5-Node World-Space Verlet Cloth Chain (Magenta) & 4 Body Collision Capsules (Violet)
      const nodes = c.springs.clothNodes;
      for (let i = 0; i < nodes.length - 1; i++) {
        this.pushLine(
          nodes[i].x,
          nodes[i].y,
          nodes[i].z,
          nodes[i + 1].x,
          nodes[i + 1].y,
          nodes[i + 1].z,
          0.95,
          0.28,
          0.85
        );
        this.pushSphere(nodes[i + 1].x, nodes[i + 1].y, nodes[i + 1].z, 0.042, 0xe879f9);
      }
      if (c.isPlayer) {
        for (const cap of c.springs.bodyCapsules) {
          this.pushLine(cap.a.x, cap.a.y, cap.a.z, cap.b.x, cap.b.y, cap.b.z, 0x81 / 255, 0x8c / 255, 0xf8 / 255);
          this.pushSphere(
            (cap.a.x + cap.b.x) * 0.5,
            (cap.a.y + cap.b.y) * 0.5,
            (cap.a.z + cap.b.z) * 0.5,
            cap.radius,
            0x818cf8
          );
        }
      }
    }

    // 4. Live Rapier3D Dynamic Rigid Bodies (Ragdolls = Red-Orange, Weapons = Gold, Debris = Amber)
    for (const entry of physics.getDynamicBodies()) {
      if (!entry.body.isValid()) continue;
      const t = entry.body.translation();
      const hex =
        entry.kind === 'ragdoll'
          ? 0xf43f5e
          : entry.kind === 'weapon'
            ? 0xfde047
            : entry.kind === 'urnShard'
              ? 0xfb923c
              : 0xf59e0b;
      this.pushSphere(t.x, t.y, t.z, Math.max(0.08, entry.radius), hex);
    }

    // Zero unused markers
    for (let i = this.markerCursor; i < this.maxMarkers; i++) {
      this.markerMesh.setMatrixAt(i, this.zeroMat);
    }
    this.markerMesh.instanceMatrix.needsUpdate = true;
    if (this.markerMesh.instanceColor) {
      this.markerMesh.instanceColor.needsUpdate = true;
    }

    this.lineGeo.setDrawRange(0, this.lineCursor);
    this.lineGeo.attributes.position.needsUpdate = true;
    this.lineGeo.attributes.color.needsUpdate = true;
  }
}
