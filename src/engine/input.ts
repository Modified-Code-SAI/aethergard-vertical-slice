import { InputState } from '../types/game';

export interface InputCallbacks {
  onSwapHero?: (heroIndex: 0 | 1) => void;
  onToggleMode?: () => void;
  onToggleInspect?: () => void;
  onToggleZeroCooldown?: () => void;
  onTogglePhysicsDebug?: () => void;
  onResetDummies?: () => void;
  onAudioUnlock?: () => void;
  onPointerLockChange?: (locked: boolean) => void;
}

export class InputManager {
  public readonly state: InputState = {
    forward: 0,
    right: 0,
    jumpQueued: false,
    sprint: false,
    walk: false,
    lmb: false,
    rmb: false,
    q: false,
    f: false,
    e: false,
    yaw: Math.PI, // Facing North (-Z) initially toward arena center
    pitch: -0.1,
    pointerLocked: false,
    inspectOrbitYaw: 0.45,
    inspectOrbitPitch: 0.16,
    inspectZoom: 3.3,
  };

  private keys = new Set<string>();
  private jumpBufferTimer = 0;
  private isDraggingOrbit = false;
  private softAimActive = false;
  private hasLastCursor = false;
  private lastCursorX = 0;
  private lastCursorY = 0;
  private lastDragX = 0;
  private lastDragY = 0;
  private inspectMode = false;
  private readonly canvas: HTMLCanvasElement;
  private readonly callbacks: InputCallbacks;

  constructor(canvas: HTMLCanvasElement, callbacks: InputCallbacks) {
    this.canvas = canvas;
    this.callbacks = callbacks;
    this.bindEvents();
  }

  public setInspectMode(enabled: boolean): void {
    this.inspectMode = enabled;
    if (enabled) {
      this.softAimActive = false;
      this.hasLastCursor = false;
      if (document.pointerLockElement === this.canvas) {
        document.exitPointerLock();
      }
      this.syncAimActiveState();
    }
  }

  private syncAimActiveState(): void {
    const active = document.pointerLockElement === this.canvas || this.softAimActive;
    this.state.pointerLocked = active;
    this.callbacks.onPointerLockChange?.(active);
  }

  public requestPointerLock(): void {
    this.callbacks.onAudioUnlock?.();
    if (this.inspectMode) return;

    // Immediately engage Soft-Aim fallback so aiming works instantly even inside sandboxed iframes
    // where native Pointer Lock is restricted! If Pointer Lock succeeds, movementX/Y takes over seamlessly.
    this.softAimActive = true;
    this.hasLastCursor = false;
    this.syncAimActiveState();

    if (document.pointerLockElement !== this.canvas && this.canvas.requestPointerLock) {
      try {
        const res = this.canvas.requestPointerLock() as unknown as Promise<void> | undefined;
        if (res && typeof res.catch === 'function') {
          res.catch(() => {
            // Keep Soft-Aim active seamlessly when iframe disallows Pointer Lock
          });
        }
      } catch {
        // Keep Soft-Aim active seamlessly
      }
    }
  }

  public update(dt: number): void {
    const f = (this.keys.has('KeyW') ? 1 : 0) - (this.keys.has('KeyS') ? 1 : 0);
    const r = (this.keys.has('KeyD') ? 1 : 0) - (this.keys.has('KeyA') ? 1 : 0);

    // Optional Arrow-key camera look fallback for trackpad/keyboard testing
    const turnArrow = (this.keys.has('ArrowLeft') ? 1 : 0) - (this.keys.has('ArrowRight') ? 1 : 0);
    const pitchArrow = (this.keys.has('ArrowUp') ? 1 : 0) - (this.keys.has('ArrowDown') ? 1 : 0);
    if (turnArrow !== 0 && !this.inspectMode) {
      this.state.yaw += turnArrow * 2.2 * dt;
    }
    if (pitchArrow !== 0 && !this.inspectMode) {
      this.state.pitch = Math.max(-1.02, Math.min(0.95, this.state.pitch + pitchArrow * 1.5 * dt));
    }

    this.state.forward = f;
    this.state.right = r;
    this.state.walk = this.keys.has('AltLeft') || this.keys.has('AltRight');
    this.state.sprint = !this.state.walk && (this.keys.has('ShiftLeft') || this.keys.has('ShiftRight'));

    if (this.jumpBufferTimer > 0) {
      this.jumpBufferTimer = Math.max(0, this.jumpBufferTimer - dt);
      this.state.jumpQueued = true;
    } else {
      this.state.jumpQueued = false;
    }
  }

  public consumeJump(): void {
    this.jumpBufferTimer = 0;
    this.state.jumpQueued = false;
  }

  public clearEdgeTriggers(): void {
    this.state.q = false;
    this.state.f = false;
    this.state.e = false;
  }

  public setSyntheticKey(code: string, down: boolean): void {
    if (down) this.keys.add(code);
    else this.keys.delete(code);
  }

  private bindEvents(): void {
    window.addEventListener('keydown', (ev) => {
      this.callbacks.onAudioUnlock?.();
      if (ev.code === 'AltLeft' || ev.code === 'AltRight') {
        ev.preventDefault();
      }
      if (ev.code === 'Escape') {
        this.softAimActive = false;
        this.hasLastCursor = false;
        this.state.lmb = false;
        this.state.rmb = false;
        this.syncAimActiveState();
        return;
      }
      if (ev.repeat && (ev.code === 'Space' || ev.code === 'KeyQ' || ev.code === 'KeyF' || ev.code === 'KeyE' || ev.code === 'KeyP')) {
        return;
      }
      this.keys.add(ev.code);

      switch (ev.code) {
        case 'Space':
          this.jumpBufferTimer = 0.12; // 120 ms jump buffer
          break;
        case 'KeyQ':
          this.state.q = true;
          break;
        case 'KeyF':
          this.state.f = true;
          break;
        case 'KeyE':
          this.state.e = true;
          break;
        case 'Digit1':
          this.callbacks.onSwapHero?.(0);
          break;
        case 'Digit2':
          this.callbacks.onSwapHero?.(1);
          break;
        case 'KeyM':
          this.callbacks.onToggleMode?.();
          break;
        case 'KeyV':
          this.callbacks.onToggleInspect?.();
          break;
        case 'KeyC':
          this.callbacks.onToggleZeroCooldown?.();
          break;
        case 'KeyP':
          this.callbacks.onTogglePhysicsDebug?.();
          break;
        case 'KeyT':
          this.callbacks.onResetDummies?.();
          break;
      }
    });

    window.addEventListener('keyup', (ev) => {
      this.keys.delete(ev.code);
    });

    window.addEventListener('blur', () => {
      this.keys.clear();
      this.state.lmb = false;
      this.state.rmb = false;
      this.isDraggingOrbit = false;
      this.softAimActive = false;
      this.hasLastCursor = false;
      this.syncAimActiveState();
    });

    document.addEventListener('pointerlockchange', () => {
      const nativeLocked = document.pointerLockElement === this.canvas;
      if (nativeLocked) {
        this.softAimActive = false;
      } else {
        // Native pointer lock was exited via ESC
        this.softAimActive = false;
        this.state.lmb = false;
        this.state.rmb = false;
      }
      this.syncAimActiveState();
    });

    this.canvas.addEventListener('contextmenu', (ev) => ev.preventDefault());

    this.canvas.addEventListener('mousedown', (ev) => {
      this.callbacks.onAudioUnlock?.();
      if (this.inspectMode) {
        if (ev.button === 0 || ev.button === 2) {
          this.isDraggingOrbit = true;
          this.lastDragX = ev.clientX;
          this.lastDragY = ev.clientY;
        }
        return;
      }

      if (!this.state.pointerLocked) {
        this.requestPointerLock();
        this.lastCursorX = ev.clientX;
        this.lastCursorY = ev.clientY;
        this.hasLastCursor = true;
      }
      if (ev.button === 0) this.state.lmb = true;
      if (ev.button === 2) this.state.rmb = true;
    });

    window.addEventListener('mouseup', (ev) => {
      if (ev.button === 0) this.state.lmb = false;
      if (ev.button === 2) this.state.rmb = false;
      this.isDraggingOrbit = false;
    });

    window.addEventListener('mousemove', (ev) => {
      if (this.inspectMode) {
        if (this.isDraggingOrbit) {
          const dx = ev.clientX - this.lastDragX;
          const dy = ev.clientY - this.lastDragY;
          this.lastDragX = ev.clientX;
          this.lastDragY = ev.clientY;
          this.state.inspectOrbitYaw -= dx * 0.007;
          this.state.inspectOrbitPitch = Math.max(-0.35, Math.min(0.85, this.state.inspectOrbitPitch + dy * 0.006));
        }
        return;
      }

      const nativeLocked = document.pointerLockElement === this.canvas;
      if (nativeLocked) {
        const sens = 0.0022;
        this.state.yaw -= ev.movementX * sens;
        this.state.pitch = Math.max(-1.02, Math.min(0.95, this.state.pitch - ev.movementY * sens));
      } else if (this.softAimActive) {
        // Seamless iframe fallback when Pointer Lock isn't available!
        if (!this.hasLastCursor) {
          this.lastCursorX = ev.clientX;
          this.lastCursorY = ev.clientY;
          this.hasLastCursor = true;
          return;
        }
        const dx = ev.clientX - this.lastCursorX;
        const dy = ev.clientY - this.lastCursorY;
        this.lastCursorX = ev.clientX;
        this.lastCursorY = ev.clientY;
        const sens = 0.0042;
        this.state.yaw -= dx * sens;
        this.state.pitch = Math.max(-1.02, Math.min(0.95, this.state.pitch - dy * sens));
      }
    });

    this.canvas.addEventListener(
      'wheel',
      (ev) => {
        if (!this.inspectMode) return;
        ev.preventDefault();
        this.state.inspectZoom = Math.max(1.5, Math.min(6.2, this.state.inspectZoom + ev.deltaY * 0.0025));
      },
      { passive: false }
    );
  }
}
