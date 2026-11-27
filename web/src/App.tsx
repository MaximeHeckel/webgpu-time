import { InferenceDiagram } from './components/inferenceDiagram/InferenceDiagram';
import { readInferenceTrace, type InferenceTrace } from './gpu/readInferenceTrace';
import { TokenInput } from './components/token_input/TokenInput';
import type { TokenLabel } from './utils/tokenHighlights';
import { ScrambledText } from './components/scramble_text/ScrambledText';
import { resolveDate } from './utils/resolve_date';
import { createClassifierOutput } from './gpu/createClassifierOutput';
import { createClassifierBindGroup } from './gpu/createClassifierBindGroup';
import { dispatchClassifier } from './gpu/dispatchClassifier';
import { createContextOutput } from './gpu/createContextOutput';
import { createContextBindGroup } from './gpu/createContextBindGroup';
import { dispatchContext } from './gpu/dispatchContext';
import { useEffect, useRef, useState } from 'react';
import styles from './styles/App.module.css';
import { encodeText, KIND_NAMES } from './utils/encoder';
import { useGpuModel } from './gpu/useGpuModel';
import useDebounce from './hooks/useDebounce';
import { uploadInput } from './gpu/uploadInput';
import { createEmbeddingOutput } from './gpu/createEmbeddingOutput';
import { createEmbeddingBindGroup } from './gpu/createEmbeddingBindGroup';
import { dispatchEmbedding } from './gpu/dispatchEmbedding';

/** Read final GPU scores and select the highest-scoring label for each token. */
async function readTokenLabels(
  device: GPUDevice,
  output: GPUBuffer,
  tokens: string[],
  labels: string[],
) {
  if (labels.length === 0 || output.size !== tokens.length * labels.length * Float32Array.BYTES_PER_ELEMENT) {
    throw new Error('Classifier output size does not match the tokens and labels.');
  }

  const readback = device.createBuffer({
    label: 'Classifier readback',
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  try {
    const encoder = device.createCommandEncoder({ label: 'Classifier readback commands' });

    // This copy follows all three shaders on the same queue.
    encoder.copyBufferToBuffer(output, 0, readback, 0, output.size);
    device.queue.submit([encoder.finish()]);

    // Wait until the GPU results are available to JavaScript.
    await readback.mapAsync(GPUMapMode.READ);

    const scores = new Float32Array(readback.getMappedRange()).slice();

    readback.unmap();

    if (scores.some(score => !Number.isFinite(score))) {
      throw new Error('Classifier returned a non-finite score.');
    }

    return tokens.map((token, tokenIndex) => {
      const offset = tokenIndex * labels.length;
      let bestLabel = 0;

      // Argmax: find the largest raw score in this token's row.
      for (let label = 1; label < labels.length; label++) {
        if (scores[offset + label] > scores[offset + bestLabel]) bestLabel = label;
      }

      return { token, label: labels[bestLabel], score: scores[offset + bestLabel] };
    });
  } finally {
    readback.destroy();
  }
}

export default function App() {
  const [trace, setTrace] = useState<InferenceTrace | null>(null);
  const [input, setInput] = useState('20 hours ago');
  const [selectedToken, setSelectedToken] = useState(0);
  const [result, setResult] = useState({ text: '', value: '', isError: false });
  const [recognized, setRecognized] = useState<{ text: string; tokens: TokenLabel[] }>({ text: '', tokens: [] });
  const { model, status, error } = useGpuModel();
  const inputBuffer = useRef<GPUBuffer | null>(null);
  const embeddingOutput = useRef<GPUBuffer | null>(null);
  const contextOutput = useRef<GPUBuffer | null>(null);
  const classifierOutput = useRef<GPUBuffer | null>(null);
  const debouncedInput = useDebounce(input, 600);

  useEffect(() => {
    if (!debouncedInput.trim()) return;

    const text = debouncedInput;
    const reference = new Date();
    let buffer: GPUBuffer | null = null;
    let output: GPUBuffer | null = null;
    let context: GPUBuffer | null = null;
    let scores: GPUBuffer | null = null;
    let cancelled = false;

    try {
      const encoded = encodeText(text);

      // Keep token order: four consecutive IDs per token, ready for a GPU buffer.
      const features = new Uint32Array(encoded.feature_ids.flat());

      console.log('Encoded input:', { text, ...encoded });
      console.log('Flattened feature IDs:', features);
      console.table(encoded.tokens.map((token, index) => {
        const [spelling, length, kind, casing] = encoded.feature_ids[index];

        return { token, spelling, length, kind: `${kind} (${KIND_NAMES[kind]})`, case: casing };
      }));

      // If startup is still pending, the ready status will rerun this effect.
      if (status === 'ready' && model.current) {
        buffer = uploadInput(model.current.device, features);
        const embeddingDim = model.current.weights.config.embeddingDim;
        output = createEmbeddingOutput(model.current.device, encoded.tokens.length, embeddingDim);

        const embeddingBindGroup = createEmbeddingBindGroup(model.current, buffer, output);

        const contextDim = model.current.weights.config.contextDim;
        context = createContextOutput(model.current.device, encoded.tokens.length, contextDim);
        const contextBindGroup = createContextBindGroup(model.current, output, context);

        const numLabels = model.current.weights.config.numLabels;
        scores = createClassifierOutput(model.current.device, encoded.tokens.length, numLabels);
        const classifierBindGroup = createClassifierBindGroup(model.current, context, scores);

        inputBuffer.current = buffer;
        embeddingOutput.current = output;
        contextOutput.current = context;
        classifierOutput.current = scores;

        dispatchEmbedding(model.current, embeddingBindGroup, encoded.tokens.length);
        dispatchContext(model.current, contextBindGroup, encoded.tokens.length);
        dispatchClassifier(model.current, classifierBindGroup, encoded.tokens.length);
        
        console.log('Classifier output buffer:', {
          tokenCount: encoded.tokens.length,
          numLabels,
          byteLength: scores.size,
          buffer: scores,
        });

        const weights = model.current.weights;
        const snapshot = readInferenceTrace(model.current.device, [output, context, scores])
          .catch(() => null);

        void Promise.all([
          readTokenLabels(model.current.device, scores, encoded.tokens, weights.labels),
          snapshot,
        ]).then(([predictions, values]) => {
            if (cancelled) return;

            if (values) {
              setTrace({ text, tokens: encoded.tokens, features: encoded.feature_ids, weights,
                embeddings: values[0], context: values[1], scores: values[2] });
            }

            console.log('Predicted token labels:', JSON.stringify({ text, predictions }));
            console.table(predictions); // Scores are raw logits, not confidence percentages.

            const value = resolveDate(predictions, reference);

            setRecognized({ text, tokens: predictions });

            setResult({ text, value, isError: false });
            console.log('Resolved date:', value);
          })
          .catch(cause => {
            if (!cancelled) {
              setRecognized({ text: '', tokens: [] });
              setResult({ text, value: cause instanceof Error ? cause.message : 'Could not resolve this date.', isError: true });
            }
          });
      }
    } catch (cause) {
      buffer?.destroy();
      output?.destroy();
      context?.destroy();
      scores?.destroy();
      inputBuffer.current = null;
      embeddingOutput.current = null;
      contextOutput.current = null;
      classifierOutput.current = null;

      // Unsupported characters or allocation failures should not interrupt typing.
      setResult({ text, value: cause instanceof Error ? cause.message : 'Could not prepare this input.', isError: true });
    }

    // Release all per-input buffers on changes, device loss, or unmount.
    return () => {
      cancelled = true;

      buffer?.destroy();
      output?.destroy();
      context?.destroy();
      scores?.destroy();

      if (classifierOutput.current === scores) classifierOutput.current = null;
      if (contextOutput.current === context) contextOutput.current = null;
      if (embeddingOutput.current === output) embeddingOutput.current = null;
      if (inputBuffer.current === buffer) inputBuffer.current = null;
    };
  }, [debouncedInput, status, model]);

  return (
    <main className={styles.page} data-gpu-status={status}>
      <div className={styles.content}>
        <header className={styles.intro}>
          <h1>WebGPU Time</h1>
          <p>A from-scratch re-implementation of gpu-time for learning model training and browser-based inference with WebGPU.</p>
          <p className={styles.credit}>Original work by <a href="https://github.com/arikchakma/gpu-time">Arik Chakma</a>.</p>
        </header>
        <TokenInput
          value={input}
          selected={selectedToken}
          onSelect={setSelectedToken}
          predictions={!error && !result.isError && result.text === input && recognized.text === input ? recognized.tokens : []}
          onChange={value => {
            setInput(value);
            setSelectedToken(0);
            setRecognized({ text: '', tokens: [] });
          }}
        />
        <output className={styles.result} aria-live="polite">
          {error || (result.text === input && result.value
            ? result.isError ? result.value : <ScrambledText key={result.text} speed={1.5}>{result.value}</ScrambledText>
            : '')}
        </output>
      </div>
      <div className={styles.diagramSection}>
        <InferenceDiagram selectedToken={selectedToken}
          trace={!error && !result.isError && result.text === input && result.value && trace?.text === input ? trace : null} />
      </div>
    </main>
  );
}
