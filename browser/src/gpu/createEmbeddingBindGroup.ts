import type { GpuModel } from './initializeGpu';

/** Connect this input and output to the embedding shader's six buffer slots. */
export function createEmbeddingBindGroup(
  model: GpuModel,
  input: GPUBuffer,
  output: GPUBuffer,
): GPUBindGroup {
  const { device, embeddingPipeline, buffers } = model;

  // Group 0 and each binding number match the declarations in embedding.wgsl.
  // The weight buffers are reused; input and output belong to this sentence.
  return device.createBindGroup({
    label: 'Embedding bind group',
    layout: embeddingPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: buffers['encoder.embeddings.tables.spelling.weight'] } },
      { binding: 2, resource: { buffer: buffers['encoder.embeddings.tables.length.weight'] } },
      { binding: 3, resource: { buffer: buffers['encoder.embeddings.tables.kind.weight'] } },
      { binding: 4, resource: { buffer: buffers['encoder.embeddings.tables.case.weight'] } },
      { binding: 5, resource: { buffer: output } },
    ],
  });
}
