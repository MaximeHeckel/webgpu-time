import styles from '../../styles/InferenceDiagram.module.css';
import type { InferenceTrace } from '../../gpu/readInferenceTrace';
import { contributions, CONNECTION_THRESHOLD } from './contributions';

/** A full chain for one window position. Edge values are local contributions, not attribution scores. */
export function ChainConnections({ trace, token, label, slot }: {
  trace: InferenceTrace; token: number; label: number; slot: number;
}) {
  const { embeddingDim, contextDim, windowSize } = trace.weights.config;
  const source = token + slot - Math.floor(windowSize / 2);
  const classifier = contributions(trace, token, { stage: 'output', index: label });
  const edges: { x1: number; y1: number; x2: number; y2: number; value: number; caption: string; stage: number; active: boolean }[] = [];

  for (let index = 0; index < embeddingDim; index++) {
      const lookup = trace.tokens[source] !== undefined
        ? contributions(trace, source, { stage: 'embedding', index }).terms
        : Array.from({ length: 4 }, (_, coordinate) => ({ coordinate, contribution: 0, input: 0, source: 'Padding' }));

      for (const term of lookup) {
        edges.push({ x1: 138, y1: 324 + term.coordinate * 72, x2: 282, y2: 112 + index * 28,
          value: term.contribution, stage: 0, active: trace.tokens[source] !== undefined,
          caption: `${trace.tokens[source]}: ${term.source} → embedding ${index}: ${term.input.toFixed(5)} ÷ 2 = ${term.contribution.toFixed(5)}` });
      }
  }

  for (let index = 0; index < contextDim; index++) {
    const context = contributions(trace, token, { stage: 'context', index });
    const active = context.actual > 0 && classifier.terms[index].weight !== 0;

    for (const term of context.terms.filter(term => term.slot === slot)) {
      edges.push({ x1: 318, y1: 112 + term.coordinate * 28, x2: 532, y2: 112 + index * 28,
        value: term.contribution, stage: 1, active,
        caption: `${term.source} embedding ${term.coordinate} → context ${index}: ${term.input.toFixed(5)} × ${term.weight.toFixed(5)} = ${term.contribution.toFixed(5)}${active ? '' : ' (blocked by ReLU or zero output weight)'}` });
    }
  }

  for (const term of classifier.terms) {
    edges.push({ x1: 568, y1: 112 + term.coordinate * 28, x2: 668, y2: 170 + label * 44,
      value: term.contribution, stage: 2, active: term.contribution !== 0,
      caption: `Context ${term.coordinate} → ${trace.weights.labels[label]}: ${term.input.toFixed(5)} × ${term.weight.toFixed(5)} = ${term.contribution.toFixed(5)}` });
  }

  const peaks = [0, 1, 2].map(stage => Math.max(0.000001, ...edges.filter(edge => edge.stage === stage).map(edge => Math.abs(edge.value))));

  return <g aria-label="Full upstream chain for selected window source">
    {edges.map((edge, index) => {
      const strength = Math.abs(edge.value) / peaks[edge.stage];

      if (!edge.active || strength < CONNECTION_THRESHOLD) return null;

      return <path key={index} className={styles.connection}
        d={`M ${edge.x1} ${edge.y1} L ${edge.x2} ${edge.y2}`}
        stroke={edge.value > 0 ? 'var(--blue)' : 'var(--negative)'}
        strokeWidth={0.25 + strength * 1.4} opacity={0.08 + strength * 0.55}>
        <title>{edge.caption}</title>
      </path>;
    })}
  </g>;
}
