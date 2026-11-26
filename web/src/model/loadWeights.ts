import { ENCODER_VERSION, FEATURE_NAMES, FEATURE_SIZES } from '../utils/encoder.ts';

export type ModelConfig = {
  numLabels: number;
  embeddingDim: number;
  contextDim: number;
  windowSize: number;
};

export type ModelWeights = {
  config: ModelConfig;
  labels: string[];
  tensors: Record<string, { shape: number[]; values: Float32Array }>;
  parameterCount: number;
};

function object(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error('Invalid model: expected an object.');
  }

  return value as Record<string, unknown>;
}

function positiveInteger(value: unknown): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) {
    throw new Error('Invalid model dimensions.');
  }

  return value;
}

/** Check the file contract before putting any numbers on the GPU. */
export function parseWeights(raw: unknown): ModelWeights {
  const data = object(raw);
  const encoder = object(data.encoder);

  if (data.formatVersion !== 1 || data.architecture !== 'token-tagger-conv1d-v1'
      || data.dtype !== 'float32' || encoder.version !== ENCODER_VERSION
      || JSON.stringify(encoder.featureNames) !== JSON.stringify(FEATURE_NAMES)
      || JSON.stringify(encoder.featureSizes) !== JSON.stringify(FEATURE_SIZES)) {
    throw new Error('Model export does not match this encoder or network.');
  }

  const dimensions = object(data.modelConfig);
  const config: ModelConfig = {
    numLabels: positiveInteger(dimensions.numLabels),
    embeddingDim: positiveInteger(dimensions.embeddingDim),
    contextDim: positiveInteger(dimensions.contextDim),
    windowSize: positiveInteger(dimensions.windowSize),
  };

  if (config.windowSize % 2 === 0) {
    throw new Error('The context window must have an odd size.');
  }

  const labels = data.labels;

  if (!Array.isArray(labels) || labels.length !== config.numLabels
      || labels.some(label => typeof label !== 'string' || !label)
      || new Set(labels).size !== labels.length) {
    throw new Error('Invalid model label mapping.');
  }

  const shapes: Record<string, number[]> = {};

  FEATURE_NAMES.forEach((name, index) => {
    shapes[`encoder.embeddings.tables.${name}.weight`] = [FEATURE_SIZES[index], config.embeddingDim];
  });

  shapes['encoder.context.convolution.weight'] = [config.contextDim, config.embeddingDim, config.windowSize];
  shapes['encoder.context.convolution.bias'] = [config.contextDim];
  shapes['classifier.weight'] = [config.numLabels, config.contextDim];
  shapes['classifier.bias'] = [config.numLabels];

  const exported = object(data.tensors);
  const tensors: ModelWeights['tensors'] = {};
  let parameterCount = 0;

  if (Object.keys(exported).length !== Object.keys(shapes).length) {
    throw new Error('Unexpected number of model tensors.');
  }

  for (const [name, shape] of Object.entries(shapes)) {
    const tensor = object(exported[name]);
    const count = shape.reduce((total, size) => total * size, 1);

    if (JSON.stringify(tensor.shape) !== JSON.stringify(shape)
        || !Array.isArray(tensor.values) || tensor.values.length !== count
        || tensor.values.some(value => typeof value !== 'number' || !Number.isFinite(value))) {
      throw new Error(`Invalid shape or values for ${name}.`);
    }

    const values = new Float32Array(tensor.values);

    if (values.some(value => !Number.isFinite(value))) {
      throw new Error(`Values exceed float32 range in ${name}.`);
    }

    tensors[name] = { shape, values };
    parameterCount += count;
  }
  
  console.log("Config", config);
  console.log("Labels", labels);

  return { config, labels, tensors, parameterCount };
}

/** Fetch a separate asset, so model weights are not embedded in the app bundle. */
export async function loadWeights(signal?: AbortSignal): Promise<ModelWeights> {
  const url = new URL('./weights.json', import.meta.url);
  const response = await fetch(url, { signal });

  if (!response.ok) {
    throw new Error(`Could not load model weights (${response.status}).`);
  }

  return parseWeights(await response.json());
}
