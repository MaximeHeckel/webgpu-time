import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { parseWeights } from '../src/model/loadWeights.ts';

const exported = JSON.parse(readFileSync(new URL('../src/model/weights.json', import.meta.url), 'utf8'));

test('exported tensors retain all float32 values and label order', () => {
  const loaded = parseWeights(exported);
  let count = 0;

  assert.deepEqual(loaded.labels, exported.labels);

  for (const [name, tensor] of Object.entries(loaded.tensors)) {
    assert.deepEqual(tensor.shape, exported.tensors[name].shape);
    assert.deepEqual(tensor.values, new Float32Array(exported.tensors[name].values));
    count += tensor.values.length;
  }

  assert.equal(loaded.parameterCount, count);
  assert.equal(Object.keys(loaded.tensors).length, 8);
});

test('incompatible encoder and malformed weights fail before GPU allocation', () => {
  const mutations = [
    data => { data.encoder.version = 999; },
    data => { data.labels[1] = data.labels[0]; },
    data => { data.modelConfig.windowSize = 4; },
    data => { data.tensors['classifier.weight'].shape.reverse(); },
    data => { data.tensors['classifier.bias'].values.pop(); },
    data => { data.tensors['classifier.bias'].values[0] = NaN; },
    data => { data.tensors['classifier.bias'].values[0] = 1e100; },
    data => { delete data.tensors['classifier.bias']; },
  ];

  for (const mutate of mutations) {
    const copy = structuredClone(exported);
    mutate(copy);
    assert.throws(() => parseWeights(copy));
  }
});
