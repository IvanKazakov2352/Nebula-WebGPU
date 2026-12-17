/**
 * Allocates a GPU buffer and uploads typed-array data into it.
 *
 * @param device Logical WebGPU device that owns the buffer.
 * @param data Initial buffer contents.
 * @param usage Usage flags required by the intended GPU operation.
 * @returns The created buffer with COPY_DST usage added.
 */
export function createBuffer(
  device: GPUDevice,
  data: Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer>,
  usage: GPUBufferUsageFlags,
): GPUBuffer {
  const buffer = device.createBuffer({
    size: Math.ceil(data.byteLength / 4) * 4,
    usage: usage | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}
