import type { InferenceTrace } from '../../gpu/readInferenceTrace';
import { FEATURE_NAMES } from '../../utils/encoder.ts';

// Display-only cutoff relative to the strongest local contribution in a layer.
// This never changes inference or the complete contribution breakdown.
export const CONNECTION_THRESHOLD = 0.25;

export type Target = { stage: 'embedding' | 'context' | 'output'; index: number };
export type Term = { source: string; coordinate: number; slot: number; input: number; weight: number; contribution: number };

/** Use the same tensor indices as the shaders. JS sums may differ slightly from GPU float32. */
export function contributions(trace: InferenceTrace, token: number, target: Target) {
  const { embeddingDim: dim, contextDim, windowSize, numLabels } = trace.weights.config;
  const tensors = trace.weights.tensors;
  const terms: Term[] = [];
  let bias = 0;
  let actual = 0;

  if (target.stage === 'embedding') {
    FEATURE_NAMES.forEach((name, feature) => {
      const row = trace.features[token][feature];
      const input = tensors[`encoder.embeddings.tables.${name}.weight`].values[row * dim + target.index];
      const weight = 1 / Math.sqrt(FEATURE_NAMES.length);

      terms.push({ source: `${name} row ${row}`, coordinate: feature, slot: 0, input, weight, contribution: input * weight });
    });
    actual = trace.embeddings[token * dim + target.index];
  } else if (target.stage === 'context') {
    bias = tensors['encoder.context.convolution.bias'].values[target.index];

    for (let coordinate = 0; coordinate < dim; coordinate++) {
      for (let slot = 0; slot < windowSize; slot++) {
        const neighbor = token + slot - Math.floor(windowSize / 2);
        const input = trace.embeddings[neighbor * dim + coordinate] ?? 0;
        const weight = tensors['encoder.context.convolution.weight'].values[(target.index * dim + coordinate) * windowSize + slot];

        terms.push({ source: trace.tokens[neighbor] ?? 'Padding', coordinate, slot, input, weight, contribution: input * weight });
      }
    }
    actual = trace.context[token * contextDim + target.index];
  } else {
    bias = tensors['classifier.bias'].values[target.index];

    for (let coordinate = 0; coordinate < contextDim; coordinate++) {
      const input = trace.context[token * contextDim + coordinate];
      const weight = tensors['classifier.weight'].values[target.index * contextDim + coordinate];

      terms.push({ source: 'Context', coordinate, slot: 0, input, weight, contribution: input * weight });
    }
    actual = trace.scores[token * numLabels + target.index];
  }

  const sum = bias + terms.reduce((total, term) => total + term.contribution, 0);
  const result = target.stage === 'context' ? Math.max(0, sum) : sum;

  return { terms, bias, sum, result, actual };
}
