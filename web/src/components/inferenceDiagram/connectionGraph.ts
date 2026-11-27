import {
  COLUMNS,
  NODE_RADIUS,
  CONNECTION_GAP,
  featureY,
  vectorY,
  outputY,
} from './layout.ts';
import type { InferenceTrace } from '../../gpu/readInferenceTrace';
import { contributions } from './contributions.ts';

export type Connection = {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  value: number;
  secondary?: boolean;
  output?: boolean;
};

/** Contributions before ReLU remain visible, including those that cancel. */
export function connectionGraph(trace: InferenceTrace, token: number) {
  const { embeddingDim, contextDim, windowSize, numLabels } =
    trace.weights.config;
  const center = Math.floor(windowSize / 2);
  const scores = Array.from(
    trace.scores.slice(token * numLabels, (token + 1) * numLabels),
  );
  const ranked = scores
    .map((score, index) => ({ score, index }))
    .sort((a, b) => b.score - a.score);
  const edges: Connection[] = [];

  for (let index = 0; index < embeddingDim; index++) {
    for (const term of contributions(trace, token, {
      stage: 'embedding',
      index,
    }).terms) {
      edges.push({
        x1: 138,
        y1: featureY(term.coordinate),
        x2: COLUMNS.embedding - NODE_RADIUS - CONNECTION_GAP,
        y2: vectorY(index),
        value: term.contribution,
      });
    }
  }

  for (let index = 0; index < contextDim; index++) {
    const context = contributions(trace, token, { stage: 'context', index });

    for (const term of context.terms.filter((term) => term.slot === center)) {
      edges.push({
        x1: COLUMNS.embedding + NODE_RADIUS + CONNECTION_GAP,
        y1: vectorY(term.coordinate),
        x2: COLUMNS.context - NODE_RADIUS - CONNECTION_GAP,
        y2: vectorY(index),
        value: term.contribution,
      });
    }
  }

  for (const [rank, target] of ranked.slice(0, 2).entries()) {
    for (const term of contributions(trace, token, {
      stage: 'output',
      index: target.index,
    }).terms) {
      edges.push({
        x1: COLUMNS.context + NODE_RADIUS + CONNECTION_GAP,
        y1: vectorY(term.coordinate),
        x2: COLUMNS.output - 12,
        y2: outputY(target.index),
        value: term.contribution,
        secondary: rank === 1,
        output: true,
      });
    }
  }

  return { edges, winner: ranked[0]?.index, runnerUp: ranked[1]?.index };
}

/** One scale across stages and chip selections for the current sentence. */
export function contributionPeak(trace: InferenceTrace) {
  return Math.max(
    0.001,
    ...trace.tokens.map((_, token) =>
      Math.max(
        0.001,
        ...connectionGraph(trace, token).edges.map((edge) =>
          Math.abs(edge.value),
        ),
      ),
    ),
  );
}
