/** Reserve one float32 row of label scores per token; no calculations run here. */
export function createClassifierOutput(
  device: GPUDevice,
  tokenCount: number,
  numLabels: number,
): GPUBuffer {
  if (!Number.isSafeInteger(tokenCount) || tokenCount <= 0
      || !Number.isSafeInteger(numLabels) || numLabels <= 0) {
    throw new Error('Token count and label count must be positive integers.');
  }

  const byteLength = tokenCount * numLabels * Float32Array.BYTES_PER_ELEMENT;
  const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);

  if (!Number.isSafeInteger(byteLength) || byteLength > limit) {
    throw new Error('Classifier output is too large for a GPU storage buffer.');
  }

  return device.createBuffer({
    label: 'Classifier output',
    size: byteLength,
    // STORAGE lets the classifier write scores. COPY_SRC allows final readback.
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
}
