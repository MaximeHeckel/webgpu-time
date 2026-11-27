import type { FeatureIds } from '../utils/encoder';
import type { ModelWeights } from '../model/loadWeights';

export type InferenceTrace = {
  text: string;
  tokens: string[];
  features: FeatureIds[];
  weights: ModelWeights;
  embeddings: Float32Array;
  context: Float32Array;
  scores: Float32Array;
};

/** Capture actual GPU intermediates for the teaching diagram, without changing inference. */
export async function readInferenceTrace(device: GPUDevice, buffers: GPUBuffer[]) {
  const size = buffers.reduce((sum, buffer) => sum + buffer.size, 0);
  const readback = device.createBuffer({
    label: 'Inference diagram snapshot', size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  try {
    const encoder = device.createCommandEncoder();
    let offset = 0;

    for (const buffer of buffers) {
      encoder.copyBufferToBuffer(buffer, 0, readback, offset, buffer.size);
      offset += buffer.size;
    }

    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);

    const mapped = new Float32Array(readback.getMappedRange());
    let start = 0;

    return buffers.map(buffer => {
      const count = buffer.size / 4;
      const values = mapped.slice(start, start + count);
      start += count;

      return values;
    });
  } finally {
    readback.destroy();
  }
}
