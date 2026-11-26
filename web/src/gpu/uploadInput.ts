import { FEATURE_NAMES } from '../utils/encoder';

/** Allocate GPU memory and copy the flat token feature IDs into it. */
export function uploadInput(device: GPUDevice, features: Uint32Array): GPUBuffer {
  if (features.length === 0 || features.length % FEATURE_NAMES.length !== 0) {
    throw new Error('Expected four feature IDs per token and at least one token.');
  }

  const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);

  if (features.byteLength > limit) {
    throw new Error('Input is too large for a GPU storage buffer.');
  }

  const buffer = device.createBuffer({
    label: 'Input feature IDs',
    size: features.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  try {
    // COPY_DST permits this upload; STORAGE lets a future shader read the IDs.
    device.queue.writeBuffer(buffer, 0, features);

    return buffer;
  } catch (error) {
    buffer.destroy();
    throw error;
  }
}
