import type { GpuModel } from './initializeGpu';

// Must match @workgroup_size(64) in embedding.wgsl.
const WORKGROUP_SIZE = 64;

/** Record and submit the embedding calculation for one encoded sentence. */
export function dispatchEmbedding(
  model: GpuModel,
  bindGroup: GPUBindGroup,
  tokenCount: number,
): void {
  const { device, embeddingPipeline, weights } = model;
  const coordinateCount = tokenCount * weights.config.embeddingDim;
  const workgroupCount = Math.ceil(coordinateCount / WORKGROUP_SIZE);

  if (!Number.isSafeInteger(tokenCount) || tokenCount <= 0
      || workgroupCount > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new Error('Input is too large or empty for the embedding dispatch.');
  }

  // Record which shader to run and which buffers it should use.
  const encoder = device.createCommandEncoder({ label: 'Embedding commands' });
  const pass = encoder.beginComputePass({ label: 'Embedding pass' });

  pass.setPipeline(embeddingPipeline);
  pass.setBindGroup(0, bindGroup);

  // One invocation per coordinate, rounded up to groups of 64.
  // The shader skips any extra invocations beyond the output length.
  pass.dispatchWorkgroups(workgroupCount);
  pass.end();

  // Submit starts GPU work asynchronously; it does not read results back.
  device.queue.submit([encoder.finish()]);

  console.log('Embedding dispatch submitted:', { tokenCount, coordinateCount, workgroupCount });
}
