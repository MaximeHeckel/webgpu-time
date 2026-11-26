import type { GpuModel } from './initializeGpu';

/** Reuse the context output directly as the classifier shader's input. */
export function createClassifierBindGroup(
  model: GpuModel,
  context: GPUBuffer,
  output: GPUBuffer,
): GPUBindGroup {
  const { device, classifierPipeline, buffers } = model;

  // Binding numbers match classifier.wgsl. Weights and bias were uploaded at startup.
  return device.createBindGroup({
    label: 'Classifier bind group',
    layout: classifierPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: context } },
      { binding: 1, resource: { buffer: buffers['classifier.weight'] } },
      { binding: 2, resource: { buffer: buffers['classifier.bias'] } },
      { binding: 3, resource: { buffer: output } },
    ],
  });
}
