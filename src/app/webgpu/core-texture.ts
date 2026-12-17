/** GPU texture and allocation size produced for the central sphere. */
export interface CoreTextureResource {
  /** Uploaded two-dimensional rgba8unorm texture. */
  texture: GPUTexture;
  /** Number of source bytes occupied by the texture's single mip level. */
  byteLength: number;
}

/**
 * Generates and uploads the procedural wave texture sampled by the core shader.
 *
 * @param device Logical WebGPU device that owns the texture.
 * @returns The texture and its byte size for scene-memory accounting.
 */
export function createCoreTexture(device: GPUDevice): CoreTextureResource {
  const size = 256;
  const pixels = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const offset = (y * size + x) * 4;
      const u = x / size;
      const v = y / size;
      const waves = Math.sin(u * 38 + Math.sin(v * 17) * 3) * 0.5 + 0.5;
      const fine = Math.sin(u * 121 + v * 87) * Math.cos(v * 73 - u * 41) * 0.5 + 0.5;
      const value = waves * 0.65 + fine * 0.35;
      pixels[offset] = 100 + value * 155;
      pixels[offset + 1] = 90 + value * 140;
      pixels[offset + 2] = 150 + value * 105;
      pixels[offset + 3] = 255;
    }
  }
  const texture = device.createTexture({
    label: 'Procedural core texture',
    size: [size, size],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture(
    { texture },
    pixels,
    { bytesPerRow: size * 4, rowsPerImage: size },
    [size, size],
  );
  return { texture, byteLength: pixels.byteLength };
}
