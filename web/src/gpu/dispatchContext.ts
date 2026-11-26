import type { GpuModel } from './initializeGpu';

// Must match @workgroup_size(64) in context.wgsl.
const WORKGROUP_SIZE = 64;

/** Record and submit the context calculation for one encoded sentence. */
export function dispatchContext(
  model: GpuModel,
  bindGroup: GPUBindGroup,
  tokenCount: number,
): void {
  const { device, contextPipeline, weights } = model;
  const coordinateCount = tokenCount * weights.config.contextDim;
  const workgroupCount = Math.ceil(coordinateCount / WORKGROUP_SIZE);

  if (!Number.isSafeInteger(tokenCount) || tokenCount <= 0
      || workgroupCount > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new Error('Input is too large or empty for the context dispatch.');
  }

  // Record which shader to run and which buffers it should use.
  const encoder = device.createCommandEncoder({ label: 'Context commands' });
  const pass = encoder.beginComputePass({ label: 'Context pass' });

  pass.setPipeline(contextPipeline);
  pass.setBindGroup(0, bindGroup);

  // One invocation per coordinate, rounded up to groups of 64.
  // The shader skips any extra invocations beyond the output length.
  pass.dispatchWorkgroups(workgroupCount);
  pass.end();

  // The same queue executes this after the earlier embedding dispatch.
  // The embedding output stays on the GPU and becomes our input.
  device.queue.submit([encoder.finish()]);

  console.log('Context dispatch submitted:', { tokenCount, coordinateCount, workgroupCount });
}
