import { SAMPLE_COUNT } from './webgpu.constants';

const RGBA16FLOAT_BYTES_PER_PIXEL = 8;
const DEPTH24PLUS_ESTIMATED_BYTES_PER_PIXEL = 4;
const BYTES_PER_MEBIBYTE = 1048576;

/**
 * Estimates application-owned GPU memory from allocated buffers and render-target dimensions.
 * Driver padding, pipeline internals, and swapchain-owned textures are not included.
 *
 * @param staticMemoryBytes Total size of persistent buffers and the procedural texture.
 * @param width Current canvas width in physical pixels.
 * @param height Current canvas height in physical pixels.
 * @returns Estimated scene memory in mebibytes.
 */
export function estimateSceneMemoryMb(
  staticMemoryBytes: number,
  width: number,
  height: number,
): number {
  const pixels = width * height;
  const hdrTargets = pixels * RGBA16FLOAT_BYTES_PER_PIXEL * (SAMPLE_COUNT + 1);
  const depthTarget = pixels * DEPTH24PLUS_ESTIMATED_BYTES_PER_PIXEL * SAMPLE_COUNT;
  return (staticMemoryBytes + hdrTargets + depthTarget) / BYTES_PER_MEBIBYTE;
}
