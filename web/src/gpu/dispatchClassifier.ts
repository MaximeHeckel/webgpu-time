import type { GpuModel } from './initializeGpu';

// Must match @workgroup_size(64) in classifier.wgsl.
const WORKGROUP_SIZE = 64;

/** Record and submit the classifier calculation for one encoded sentence. */
export function dispatchClassifier(
  model: GpuModel,
  bindGroup: GPUBindGroup,
  tokenCount: number,
): void {
  const { device, classifierPipeline, weights } = model;
  const scoreCount = tokenCount * weights.config.numLabels;
  const workgroupCount = Math.ceil(scoreCount / WORKGROUP_SIZE);

  if (!Number.isSafeInteger(tokenCount) || tokenCount <= 0
      || workgroupCount > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new Error('Input is too large or empty for the classifier dispatch.');
  }

  // Record which shader to run and which buffers it should use.
  const encoder = device.createCommandEncoder({ label: 'Classifier commands' });
  const pass = encoder.beginComputePass({ label: 'Classifier pass' });

  pass.setPipeline(classifierPipeline);
  pass.setBindGroup(0, bindGroup);

  // One invocation per label score, rounded up to groups of 64.
  // The shader skips any extra invocations beyond the output length.
  pass.dispatchWorkgroups(workgroupCount);
  pass.end();

  // The same queue executes this after the earlier context dispatch.
  // The context output stays on the GPU and becomes our input.
  device.queue.submit([encoder.finish()]);

  console.log('Classifier dispatch submitted:', { tokenCount, scoreCount, workgroupCount });
}
