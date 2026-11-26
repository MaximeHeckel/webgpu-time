import type { ModelConfig } from '../model/loadWeights';
import contextShader from './shaders/context.wgsl?raw';

/** Compile the context shader and prepare its compute pipeline once at startup. */
export async function createContextPipeline(
  device: GPUDevice,
  config: ModelConfig,
): Promise<GPUComputePipeline> {
  // Vite's ?raw import loads the WGSL file as a string.
  const module = device.createShaderModule({
    label: 'Context shader',
    code: contextShader,
  });

  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter(message => message.type === 'error');

  if (errors.length > 0) {
    throw new Error(`Context shader compilation failed:\n${errors.map(error =>
      `Line ${error.lineNum}: ${error.message}`).join('\n')}`);
  }

  // Infer the binding layout from the WGSL declarations. Actual buffers are
  // connected later with a bind group; creating this pipeline runs no work.
  return device.createComputePipelineAsync({
    label: 'Context pipeline',
    layout: 'auto',
    compute: {
      module,
      entryPoint: 'main',
      constants: {
        embedding_dim: config.embeddingDim,
        context_dim: config.contextDim,
        window_size: config.windowSize,
      },
    },
  });
}
