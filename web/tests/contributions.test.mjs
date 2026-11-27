import assert from 'node:assert/strict';
import test from 'node:test';
import { contributions } from '../src/components/inferenceDiagram/contributions.ts';

const tensor = values => ({ values: new Float32Array(values), shape: [] });
const trace = {
  tokens: ['a', 'b'], features: [[1, 1, 1, 1], [1, 1, 1, 1]],
  embeddings: new Float32Array([2, 3, 5, 7]),
  context: new Float32Array([66, 0, 0, 0]), scores: new Float32Array([133, 0]),
  weights: {
    config: { embeddingDim: 2, contextDim: 2, windowSize: 3, numLabels: 1 },
    tensors: {
      ...Object.fromEntries(['spelling', 'length', 'kind', 'case'].map(name =>
        [`encoder.embeddings.tables.${name}.weight`, tensor([0, 0, 1, 1.5])])),
      'encoder.context.convolution.weight': tensor([1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6]),
      'encoder.context.convolution.bias': tensor([-10, 0]),
      'classifier.weight': tensor([2, -3]),
      'classifier.bias': tensor([1]),
    },
  },
};

test('embedding uses the selected lookup row and scales by sqrt(4)', () => {
  const value = contributions(trace, 0, { stage: 'embedding', index: 1 });
  assert.equal(value.result, 3);
  assert.equal(value.actual, 3);
});

test('context includes both coordinates, neighbors, zero padding, bias and ReLU', () => {
  const value = contributions(trace, 0, { stage: 'context', index: 0 });
  // -10 + (2*2 + 5*3) + (3*5 + 7*6) = 66.
  assert.equal(value.result, 66);
  assert.equal(value.terms.length, 6);
  assert.deepEqual(value.terms.filter(term => term.slot === 0).map(term => term.contribution), [0, 0]);
  assert.equal(contributions(trace, 0, { stage: 'context', index: 1 }).result, 0);
  assert.equal(contributions(trace, 1, { stage: 'context', index: 0 }).result, 49);
});

test('classifier adds its bias to every weighted context coordinate', () => {
  const value = contributions(trace, 0, { stage: 'output', index: 0 });
  assert.equal(value.result, 133);
  assert.equal(value.actual, 133);
});
