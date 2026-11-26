/** Reserve one float32 embedding vector per token; no calculations run here. */
export function createEmbeddingOutput(
  device: GPUDevice,
  tokenCount: number,
  embeddingDim: number,
): GPUBuffer {
  if (!Number.isSafeInteger(tokenCount) || tokenCount <= 0
      || !Number.isSafeInteger(embeddingDim) || embeddingDim <= 0) {
    throw new Error('Token count and embedding dimension must be positive integers.');
  }

  const byteLength = tokenCount * embeddingDim * Float32Array.BYTES_PER_ELEMENT;
  const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);

  if (!Number.isSafeInteger(byteLength) || byteLength > limit) {
    throw new Error('Embedding output is too large for a GPU storage buffer.');
  }

  return device.createBuffer({
    label: 'Embedding output',
    size: byteLength,
    // STORAGE lets the embedding shader write vectors and the next layer read
    // them. COPY_SRC allows copying them to a separate readback buffer later.
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
}
