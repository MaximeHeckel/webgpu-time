import type { ModelConfig } from '../model/loadWeights';
import classifierShader from './shaders/classifier.wgsl?raw';

/** Compile the classifier shader and prepare its compute pipeline once at startup. */
export async function createClassifierPipeline(
  device: GPUDevice,
  config: ModelConfig,
): Promise<GPUComputePipeline> {
  // Vite's ?raw import loads the WGSL file as a string.
  const module = device.createShaderModule({
    label: 'Classifier shader',
    code: classifierShader,
  });

  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter(message => message.type === 'error');

  if (errors.length > 0) {
    throw new Error(`Classifier shader compilation failed:\n${errors.map(error =>
      `Line ${error.lineNum}: ${error.message}`).join('\n')}`);
  }

  // Infer the binding layout from the WGSL declarations. Actual buffers are
  // connected later with a bind group; creating this pipeline runs no work.
  return device.createComputePipelineAsync({
    label: 'Classifier pipeline',
    layout: 'auto',
    compute: {
      module,
      entryPoint: 'main',
      constants: {
        context_dim: config.contextDim,
        num_labels: config.numLabels,
      },
    },
  });
}
