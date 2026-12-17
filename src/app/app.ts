import {
  AfterViewInit,
  ChangeDetectionStrategy,
  Component,
  ElementRef,
  HostListener,
  OnDestroy,
  ViewChild,
  computed,
  signal,
} from '@angular/core';
import { NebulaRenderer } from './webgpu-renderer';
import { MAX_PARTICLES } from './webgpu/webgpu.constants';
import { GpuDeviceInfo, RenderStats, SimulationSettings } from './webgpu/webgpu.types';
import { COMPUTE_SHADER, CORE_SHADER, PARTICLE_SHADER, POST_SHADER } from './shaders';

/** Available particle-field behaviors. */
type Preset = 'nebula' | 'vortex' | 'orbit';

/** Informational dialogs available from the application toolbar. */
type Modal = 'capabilities' | 'shaders';

/** Shader modules exposed by the source-code viewer. */
type ShaderKey = 'compute' | 'particles' | 'core' | 'post';

/** Display metadata and WGSL source for one shader-viewer tab. */
interface ShaderSource {
  /** Human-readable tab label. */
  label: string;
  /** Virtual filename displayed in the code window. */
  file: string;
  /** Complete WGSL module executed by the renderer. */
  source: string;
}

@Component({
  selector: 'app-root',
  templateUrl: './app.html',
  styleUrls: [
    './app.css',
    './styles/stage.css',
    './styles/controls.css',
    './styles/modals.css',
    './styles/responsive.css',
  ],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
/** Root component that exposes the WebGPU simulation through reactive Angular controls. */
export class App implements AfterViewInit, OnDestroy {
  /** Canvas into which the WebGPU renderer draws the scene. */
  @ViewChild('sceneCanvas') private canvas?: ElementRef<HTMLCanvasElement>;

  /** Scene container used for native fullscreen presentation. */
  @ViewChild('stage') private stage?: ElementRef<HTMLElement>;

  /** Current GPU initialization state used by status indicators and overlays. */
  readonly status = signal<'loading' | 'ready' | 'error'>('loading');

  /** Human-readable initialization or device-loss error. */
  readonly errorMessage = signal('');

  /** Number of active particles selected by the user. */
  readonly count = signal(32768);

  /** Gravitational attraction multiplier. */
  readonly gravity = signal(0.85);

  /** Simulation-time multiplier. */
  readonly speed = signal(1);

  /** Particle billboard-size multiplier. */
  readonly size = signal(1);

  /** Active zero-based color-palette index. */
  readonly palette = signal(0);

  /** Active simulation preset. */
  readonly preset = signal<Preset>('nebula');

  /** Whether HDR bloom is enabled. */
  readonly bloom = signal(true);

  /** Whether the camera rotates automatically. */
  readonly autoRotate = signal(true);

  /** Whether compute simulation is paused. */
  readonly paused = signal(false);

  /** Currently open informational dialog, or null when none is open. */
  readonly modal = signal<Modal | null>(null);

  /** Selected shader in the source-code viewer. */
  readonly shaderTab = signal<ShaderKey>('compute');

  /** Latest frame, GPU timing, buffer, and memory measurements. */
  readonly stats = signal<RenderStats>({
    fps: 0,
    computeMs: null,
    renderMs: null,
    bufferMb: MAX_PARTICLES * 32 / 1048576,
    estimatedMemoryMb: MAX_PARTICLES * 32 / 1048576,
    timestampSupported: false,
  });
  /** Metadata reported by the active WebGPU adapter and logical device. */
  readonly deviceInfo = signal<GpuDeviceInfo | null>(null);

  /** Device limits converted to key-value rows for the capability inspector. */
  readonly deviceLimits = computed(() => Object.entries(this.deviceInfo()?.limits ?? {}));

  /** Shader modules and display metadata indexed by viewer-tab identifier. */
  readonly shaderSources: Record<ShaderKey, ShaderSource> = {
    compute: { label: 'Compute', file: 'simulation.wgsl', source: COMPUTE_SHADER },
    particles: { label: 'Particles', file: 'particles.wgsl', source: PARTICLE_SHADER },
    core: { label: 'Core', file: 'core.wgsl', source: CORE_SHADER },
    post: { label: 'Post FX', file: 'post-processing.wgsl', source: POST_SHADER },
  };
  /** Stable list of shader-tab identifiers used by the template. */
  readonly shaderTabs = Object.keys(this.shaderSources) as ShaderKey[];

  /** Renderer instance created after Angular initializes the canvas view. */
  private renderer?: NebulaRenderer;

  /** Whether a camera-drag gesture is currently active. */
  protected dragging = false;

  /** Total pointer travel used to distinguish a drag from a click. */
  private dragDistance = 0;

  /** Last horizontal pointer coordinate in a drag gesture. */
  private lastPointerX = 0;

  /** Last vertical pointer coordinate in a drag gesture. */
  private lastPointerY = 0;

  /** Initializes WebGPU after the canvas becomes available in the DOM. */
  async ngAfterViewInit(): Promise<void> {
    if (!this.canvas) return;
    this.renderer = new NebulaRenderer(
      this.canvas.nativeElement,
      (stats) => this.stats.set(stats),
      (message) => {
        this.errorMessage.set(message);
        this.status.set('error');
      },
    );
    try {
      const info = await this.renderer.initialize(this.currentSettings());
      this.deviceInfo.set(info);
      this.status.set('ready');
    } catch (error) {
      this.errorMessage.set(error instanceof Error ? error.message : 'Не удалось запустить WebGPU.');
      this.status.set('error');
      console.error(error);
    }
  }

  /** Releases renderer resources when Angular destroys the component. */
  ngOnDestroy(): void {
    this.renderer?.destroy();
  }

  /** Closes the active dialog; the decorator also binds this method to Escape. */
  @HostListener('document:keydown.escape')
  closeModal(): void {
    this.modal.set(null);
  }

  /**
   * Opens an informational dialog.
   *
   * @param modal Dialog to display.
   */
  openModal(modal: Modal): void {
    this.modal.set(modal);
  }

  /**
   * Selects a WGSL module in the source-code viewer.
   *
   * @param tab Shader-tab identifier.
   */
  selectShader(tab: ShaderKey): void {
    this.shaderTab.set(tab);
  }

  /** Updates the active particle count from a native range-input event. */
  setCount(event: Event): void {
    this.count.set(this.inputNumber(event));
    this.pushSettings();
  }

  /** Updates gravitational attraction from a native range-input event. */
  setGravity(event: Event): void {
    this.gravity.set(this.inputNumber(event));
    this.pushSettings();
  }

  /** Updates the simulation-time multiplier from a native range-input event. */
  setSpeed(event: Event): void {
    this.speed.set(this.inputNumber(event));
    this.pushSettings();
  }

  /** Updates the particle-size multiplier from a native range-input event. */
  setSize(event: Event): void {
    this.size.set(this.inputNumber(event));
    this.pushSettings();
  }

  /**
   * Applies a coherent set of physics parameters and regenerates the particle field.
   *
   * @param preset Selected simulation behavior.
   */
  applyPreset(preset: Preset): void {
    this.preset.set(preset);
    if (preset === 'nebula') {
      this.gravity.set(0.85);
      this.speed.set(1);
      this.size.set(1);
    } else if (preset === 'vortex') {
      this.gravity.set(0.7);
      this.speed.set(1.4);
      this.size.set(0.9);
    } else {
      this.gravity.set(1.2);
      this.speed.set(0.75);
      this.size.set(1.1);
    }
    this.paused.set(false);
    this.pushSettings();
    this.renderer?.resetParticles();
  }

  /**
   * Selects a color palette without resetting particle positions.
   *
   * @param palette Zero-based palette index used by the shaders.
   */
  setPalette(palette: number): void {
    this.palette.set(palette);
    this.pushSettings();
  }

  /** Enables or disables HDR bloom during post-processing. */
  toggleBloom(): void {
    this.bloom.update((value) => !value);
    this.pushSettings();
  }

  /** Enables or disables automatic camera orbiting. */
  toggleRotation(): void {
    this.autoRotate.update((value) => !value);
    this.pushSettings();
  }

  /** Toggles simulation pause while preserving interactive rendering. */
  togglePause(): void {
    this.paused.update((value) => !value);
    this.pushSettings();
  }

  /** Restores every control, resets the camera, and regenerates the initial particle field. */
  reset(): void {
    this.count.set(32768);
    this.gravity.set(0.85);
    this.speed.set(1);
    this.size.set(1);
    this.palette.set(0);
    this.preset.set('nebula');
    this.bloom.set(true);
    this.autoRotate.set(true);
    this.paused.set(false);
    this.pushSettings();
    this.renderer?.resetParticles();
    this.renderer?.resetCamera();
  }

  /** Restores the default camera without changing simulation parameters. */
  resetCamera(): void {
    this.renderer?.resetCamera();
  }

  /**
   * Starts a camera drag and captures the pointer for reliable tracking.
   *
   * @param event Pointer-down event on the scene canvas.
   */
  onPointerDown(event: PointerEvent): void {
    if (this.status() !== 'ready') return;
    this.dragging = true;
    this.dragDistance = 0;
    this.lastPointerX = event.clientX;
    this.lastPointerY = event.clientY;
    (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
  }

  /**
   * Converts pointer movement into camera rotation during an active drag.
   *
   * @param event Pointer-move event on the scene canvas.
   */
  onPointerMove(event: PointerEvent): void {
    if (!this.dragging) return;
    const deltaX = event.clientX - this.lastPointerX;
    const deltaY = event.clientY - this.lastPointerY;
    this.dragDistance += Math.abs(deltaX) + Math.abs(deltaY);
    this.renderer?.orbit(deltaX, deltaY);
    this.lastPointerX = event.clientX;
    this.lastPointerY = event.clientY;
  }

  /**
   * Ends a drag or converts a short click into a particle attraction impulse.
   *
   * @param event Pointer-up or pointer-cancel event on the scene canvas.
   */
  onPointerUp(event: PointerEvent): void {
    if (!this.dragging) return;
    this.dragging = false;
    const element = event.currentTarget as HTMLElement;
    if (element.hasPointerCapture(event.pointerId)) element.releasePointerCapture(event.pointerId);
    if (this.dragDistance < 5 && this.canvas) {
      const bounds = this.canvas.nativeElement.getBoundingClientRect();
      this.renderer?.pulseAt(
        ((event.clientX - bounds.left) / bounds.width) * 2 - 1,
        1 - ((event.clientY - bounds.top) / bounds.height) * 2,
      );
    }
  }

  /**
   * Prevents page scrolling over the canvas and adjusts camera distance.
   *
   * @param event Mouse-wheel event on the scene canvas.
   */
  onWheel(event: WheelEvent): void {
    event.preventDefault();
    this.renderer?.zoom(event.deltaY);
  }

  /**
   * Enters fullscreen for the scene or exits the current fullscreen element.
   * Browser rejection is logged without disrupting the simulation.
   */
  async toggleFullscreen(): Promise<void> {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await this.stage?.nativeElement.requestFullscreen();
      }
    } catch (error) {
      console.warn('Fullscreen:', error);
    }
  }

  /**
   * Formats a particle count with Russian locale separators.
   *
   * @param value Numeric value to format.
   * @returns Localized integer text.
   */
  formatCount(value: number): string {
    return new Intl.NumberFormat('ru-RU').format(value);
  }

  /**
   * Formats an optional GPU-pass duration for metric cards.
   *
   * @param value Duration in milliseconds, or null when unsupported.
   * @returns Milliseconds with two decimals or N/A.
   */
  formatMs(value: number | null): string {
    return value === null ? 'N/A' : `${value.toFixed(2)} ms`;
  }

  /**
   * Builds the filled and unfilled portions of a range slider's background.
   *
   * @param value Current slider value.
   * @param min Minimum slider value.
   * @param max Maximum slider value.
   * @returns CSS linear-gradient declaration.
   */
  rangeTrack(value: number, min: number, max: number): string {
    const progress = (value - min) / (max - min) * 100;
    return `linear-gradient(to right, #9b87ff 0%, #9b87ff ${progress}%, #2b2c38 ${progress}%, #2b2c38 100%)`;
  }

  /**
   * Formats a device limit, converting large byte sizes to mebibytes.
   *
   * @param name WebGPU limit identifier.
   * @param value Numeric limit reported by the device.
   * @returns Human-readable limit value.
   */
  formatLimit(name: string, value: number): string {
    if (name.toLowerCase().includes('size') && value > 1024 * 1024) {
      return `${(value / 1024 / 1024).toLocaleString('ru-RU', { maximumFractionDigits: 0 })} MB`;
    }
    return value.toLocaleString('ru-RU');
  }

  /**
   * Extracts a numeric value from an input event.
   *
   * @param event Native event originating from an HTMLInputElement.
   * @returns Parsed input value.
   */
  private inputNumber(event: Event): number {
    return Number((event.target as HTMLInputElement).value);
  }

  /**
   * Converts independent Angular signals into the renderer's settings contract.
   *
   * @returns Immutable-style settings snapshot for the next frame.
   */
  private currentSettings(): SimulationSettings {
    return {
      count: this.count(),
      gravity: this.gravity(),
      speed: this.speed(),
      size: this.size(),
      palette: this.palette(),
      mode: this.preset() === 'nebula' ? 0 : this.preset() === 'vortex' ? 1 : 2,
      bloom: this.bloom(),
      autoRotate: this.autoRotate(),
      paused: this.paused(),
    };
  }

  /** Sends the latest settings snapshot to the initialized renderer. */
  private pushSettings(): void {
    this.renderer?.updateSettings(this.currentSettings());
  }
}
