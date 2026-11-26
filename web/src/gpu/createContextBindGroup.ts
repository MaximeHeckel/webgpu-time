import type { GpuModel } from './initializeGpu';

/** Reuse the embedding output directly as the context shader's input. */
export function createContextBindGroup(
  model: GpuModel,
  embeddings: GPUBuffer,
  output: GPUBuffer,
): GPUBindGroup {
  const { device, contextPipeline, buffers } = model;

  // Binding numbers match context.wgsl. Weights and bias were uploaded at startup.
  return device.createBindGroup({
    label: 'Context bind group',
    layout: contextPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: embeddings } },
      { binding: 1, resource: { buffer: buffers['encoder.context.convolution.weight'] } },
      { binding: 2, resource: { buffer: buffers['encoder.context.convolution.bias'] } },
      { binding: 3, resource: { buffer: output } },
    ],
  });
}
