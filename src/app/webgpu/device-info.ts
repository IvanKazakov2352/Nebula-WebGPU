import { GpuDeviceInfo } from './webgpu.types';

/**
 * Collects user-facing adapter details and the limits used by the capability inspector.
 * Browser privacy settings determine how specific the adapter description can be.
 *
 * @param adapter Physical adapter selected during renderer initialization.
 * @param device Logical device created from the adapter.
 * @param timestampSupported Whether timestamp queries were enabled.
 * @returns A serializable description suitable for Angular signals.
 */
export function readGpuDeviceInfo(
  adapter: GPUAdapter,
  device: GPUDevice,
  timestampSupported: boolean,
): GpuDeviceInfo {
  const info = adapter.info;
  const adapterName = [info.vendor, info.architecture, info.device, info.description]
    .filter((part) => part.length > 0)
    .join(' · ') || 'GPU адаптер';

  return {
    adapter: adapterName,
    features: Array.from(device.features),
    limits: {
      maxComputeWorkgroupSizeX: device.limits.maxComputeWorkgroupSizeX,
      maxComputeInvocationsPerWorkgroup: device.limits.maxComputeInvocationsPerWorkgroup,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxBufferSize: device.limits.maxBufferSize,
      maxTextureDimension2D: device.limits.maxTextureDimension2D,
      maxVertexAttributes: device.limits.maxVertexAttributes,
      maxColorAttachments: device.limits.maxColorAttachments,
    },
    timestampSupported,
  };
}
