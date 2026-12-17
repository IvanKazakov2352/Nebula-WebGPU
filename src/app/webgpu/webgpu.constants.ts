/** Maximum number of particle records allocated in the GPU storage buffer. */
export const MAX_PARTICLES = 131072;

/** Number of samples used by the HDR color and depth render targets. */
export const SAMPLE_COUNT = 4;

/** Floating-point texture format used to preserve HDR lighting before tone mapping. */
export const HDR_FORMAT: GPUTextureFormat = 'rgba16float';
