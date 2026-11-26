import embeddingShader from './shaders/embedding.wgsl?raw';

/** Compile the embedding shader and prepare its compute pipeline once at startup. */
export async function createEmbeddingPipeline(
  device: GPUDevice,
  embeddingDim: number,
): Promise<GPUComputePipeline> {
  // Vite's ?raw import loads the WGSL file as a string.
  const module = device.createShaderModule({
    label: 'Embedding shader',
    code: embeddingShader,
  });

  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter(message => message.type === 'error');

  if (errors.length > 0) {
    throw new Error(`Embedding shader compilation failed:\n${errors.map(error =>
      `Line ${error.lineNum}: ${error.message}`).join('\n')}`);
  }

  // Infer the binding layout from the WGSL declarations. Actual buffers are
  // connected later with a bind group; creating this pipeline runs no work.
  return device.createComputePipelineAsync({
    label: 'Embedding pipeline',
    layout: 'auto',
    compute: {
      module,
      entryPoint: 'main',
      constants: { embedding_dim: embeddingDim },
    },
  });
}
