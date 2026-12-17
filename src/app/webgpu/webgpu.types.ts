/** User-controlled parameters sent to the simulation and rendering pipelines. */
export interface SimulationSettings {
  /** Number of active particles processed and drawn per frame. */
  count: number;
  /** Strength of the attraction toward the scene center. */
  gravity: number;
  /** Multiplier applied to simulation time. */
  speed: number;
  /** Multiplier applied to the billboard size of each particle. */
  size: number;
  /** Zero-based index of the active color palette. */
  palette: number;
  /** Simulation mode: 0 — nebula, 1 — vortex, 2 — orbit. */
  mode: number;
  /** Whether HDR bloom is applied during post-processing. */
  bloom: boolean;
  /** Whether the camera slowly orbits without user input. */
  autoRotate: boolean;
  /** Whether simulation time and compute dispatch are paused. */
  paused: boolean;
}

/** Runtime measurements published by the renderer for the Angular UI. */
export interface RenderStats {
  /** Number of rendered frames per second. */
  fps: number;
  /** Duration of the compute pass in milliseconds, or null when unsupported. */
  computeMs: number | null;
  /** Duration of the scene render pass in milliseconds, or null when unsupported. */
  renderMs: number | null;
  /** Size of the allocated particle storage buffer in mebibytes. */
  bufferMb: number;
  /** Estimated size of application-owned GPU resources in mebibytes. */
  estimatedMemoryMb: number;
  /** Whether timestamp queries are available on the active device. */
  timestampSupported: boolean;
}

/** Public information and limits reported by the selected WebGPU adapter. */
export interface GpuDeviceInfo {
  /** Human-readable adapter description assembled from GPUAdapter.info. */
  adapter: string;
  /** Optional WebGPU features enabled for the logical device. */
  features: string[];
  /** Selected device limits displayed in the capability inspector. */
  limits: Record<string, number>;
  /** Whether timestamp-query was requested successfully. */
  timestampSupported: boolean;
}
