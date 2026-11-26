import { createClassifierPipeline } from './createClassifierPipeline';
import { createContextPipeline } from './createContextPipeline';
import type { ModelWeights } from '../model/loadWeights';
import { createEmbeddingPipeline } from './createEmbeddingPipeline';

export type GpuModel = {
  device: GPUDevice;
  weights: ModelWeights;
  buffers: Record<string, GPUBuffer>;
  embeddingPipeline: GPUComputePipeline;
  contextPipeline: GPUComputePipeline;
  classifierPipeline: GPUComputePipeline;
  dispose: () => void;
};

/** An adapter identifies a GPU; a device is our connection for allocating work. */
async function requestDevice(): Promise<GPUDevice> {
  if (!navigator.gpu) {
    throw new Error('WebGPU is unavailable. Open this page in a WebGPU-capable browser.');
  }

  const adapter = await navigator.gpu.requestAdapter();

  if (!adapter) {
    throw new Error('No WebGPU adapter is available.');
  }

  return adapter.requestDevice({ label: 'GPU Time Repro' });
}

/** Copy one tensor into a GPU storage buffer for future shader access. */
function uploadTensor(device: GPUDevice, name: string, values: Float32Array): GPUBuffer {
  if (values.byteLength > Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)) {
    throw new Error(`The GPU cannot hold the ${name} tensor.`);
  }

  const buffer = device.createBuffer({
    label: name,
    size: values.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    mappedAtCreation: true,
  });

  // Mapping gives CPU access temporarily. Unmap hands ownership to the GPU.
  new Float32Array(buffer.getMappedRange()).set(values);
  buffer.unmap();
  
  return buffer;
}

export async function initializeGpu(
  weights: ModelWeights,
  onError: (message: string) => void,
): Promise<GpuModel> {
  const device = await requestDevice();
  const buffers: Record<string, GPUBuffer> = {};
  let disposed = false;
  let lost = false;

  function dispose() {
    if (disposed) return;

    disposed = true;

    for (const buffer of Object.values(buffers)) buffer.destroy();
    device.destroy();
  }

  void device.lost.then(info => {
    lost = true;

    if (!disposed) {
      onError(`GPU connection lost: ${info.message || info.reason}. Reload to retry.`);
      dispose();
    }
  });

  device.addEventListener('uncapturederror', event => {
    if (!disposed) {
      onError(`WebGPU error: ${event.error.message}`);
      dispose();
    }
  });

  // GPU allocation errors can be asynchronous; check them before declaring ready.
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');

  try {
    for (const [name, tensor] of Object.entries(weights.tensors)) {
      buffers[name] = uploadTensor(device, name, tensor.values);
    }
    
    console.log("Model weights uploaded to GPU buffers");

    const validation = await device.popErrorScope();
    const allocation = await device.popErrorScope();

    if (validation || allocation) {
      throw new Error((validation || allocation)!.message);
    }

    const embeddingPipeline = await createEmbeddingPipeline(device, weights.config.embeddingDim);

    const contextPipeline = await createContextPipeline(device, weights.config);

    const classifierPipeline = await createClassifierPipeline(device, weights.config);

    if (lost || disposed) throw new Error('GPU connection lost during initialization.');

    console.log('Embedding, context, and classifier compute pipelines created');

    return { device, weights, buffers, embeddingPipeline, contextPipeline, classifierPipeline, dispose };
  } catch (error) {
    dispose();
    throw error;
  }
}
