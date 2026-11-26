/** Reserve one float32 context vector per token; no calculations run here. */
export function createContextOutput(
  device: GPUDevice,
  tokenCount: number,
  contextDim: number,
): GPUBuffer {
  if (!Number.isSafeInteger(tokenCount) || tokenCount <= 0
      || !Number.isSafeInteger(contextDim) || contextDim <= 0) {
    throw new Error('Token count and context dimension must be positive integers.');
  }

  const byteLength = tokenCount * contextDim * Float32Array.BYTES_PER_ELEMENT;
  const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);

  if (!Number.isSafeInteger(byteLength) || byteLength > limit) {
    throw new Error('Context output is too large for a GPU storage buffer.');
  }

  return device.createBuffer({
    label: 'Context output',
    size: byteLength,
    // STORAGE lets the context shader write vectors and the next layer read
    // them. COPY_SRC allows copying them to a separate readback buffer later.
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
}
