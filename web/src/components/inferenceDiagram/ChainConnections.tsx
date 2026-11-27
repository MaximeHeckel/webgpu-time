import type { CSSProperties } from 'react';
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
  const edges: { x1: number; y1: number; x2: number; y2: number; value: number; stage: number; active: boolean }[] = [];

  for (let index = 0; index < embeddingDim; index++) {
      const lookup = trace.tokens[source] !== undefined
        ? contributions(trace, source, { stage: 'embedding', index }).terms
        : Array.from({ length: 4 }, (_, coordinate) => ({ coordinate, contribution: 0, input: 0, source: 'Padding' }));

      for (const term of lookup) {
        edges.push({ x1: 138, y1: 324 + term.coordinate * 72, x2: 288, y2: 112 + index * 28,
          value: term.contribution, stage: 0, active: trace.tokens[source] !== undefined });
      }
  }

  for (let index = 0; index < contextDim; index++) {
    const context = contributions(trace, token, { stage: 'context', index });
    const active = context.actual > 0 && classifier.terms[index].weight !== 0;

    for (const term of context.terms.filter(term => term.slot === slot)) {
      edges.push({ x1: 312, y1: 112 + term.coordinate * 28, x2: 538, y2: 112 + index * 28,
        value: term.contribution, stage: 1, active });
    }
  }

  for (const term of classifier.terms) {
    edges.push({ x1: 562, y1: 112 + term.coordinate * 28, x2: 668, y2: 170 + label * 44,
      value: term.contribution, stage: 2, active: term.contribution !== 0 });
  }

  const peaks = [0, 1, 2].map(stage => Math.max(0.000001, ...edges.filter(edge => edge.stage === stage).map(edge => Math.abs(edge.value))));

  return <g aria-label="Full upstream chain for selected window source">
    {edges.map((edge, index) => {
      const strength = Math.abs(edge.value) / peaks[edge.stage];

      if (!edge.active || strength < CONNECTION_THRESHOLD) return null;

      const dx = edge.x2 - edge.x1;
      const dy = edge.y2 - edge.y1;
      const length = Math.hypot(dx, dy);
      // Cubic emphasis gives strong paths a dense stream and weak ones only a few specks.
      const emphasis = Math.pow((strength - CONNECTION_THRESHOLD) / (1 - CONNECTION_THRESHOLD), 3);
      const count = Math.min(64, Math.max(1, Math.ceil(length / 7 * (0.025 + emphasis))));
      const clusters = Math.max(1, Math.ceil(length / 140));
      const duration = length / 75;
      const color = edge.value > 0 ? 'var(--blue)' : 'var(--negative)';

      return <g key={index}>
        <path className={styles.connectionUnderlay}
          d={`M ${edge.x1} ${edge.y1} L ${edge.x2} ${edge.y2}`}
          stroke={color} strokeWidth={0.4 + strength * 0.4}
          style={{ '--line-opacity': 0.035 + strength * 0.065 } as CSSProperties} />
        {Array.from({ length: count }, (_, particle) => {
          // Stable variation avoids reshuffling the stream on React renders.
          const noise = Math.sin((index + 1) * 127.1 + particle * 311.7) * 43758.5453;
          const seed = noise - Math.floor(noise);
          const width = 4 + emphasis * 3;
          const drift: Record<string, string> = {};

          // A narrow spread keeps the connection readable without lining every
          // particle up exactly. Offsets taper to zero at both endpoints.
          for (let step = 1; step < 20; step++) {
            const progress = step / 20;
            const envelope = Math.sin(Math.PI * progress);
            const wave = Math.sin(progress * Math.PI * 2 + seed * Math.PI * 2) * 0.8;
            const deviation = envelope * ((seed - 0.5) * width * 2 + wave);

            drift[`--flow-x-${step}`] = `${dx * progress - dy / length * deviation}px`;
            drift[`--flow-y-${step}`] = `${dy * progress + dx / length * deviation}px`;
          }
          const cluster = particle % clusters;
          const phaseNoise = Math.sin((index + 1) * 269.5 + particle * 183.3) * 43758.5453;
          const phaseSeed = phaseNoise - Math.floor(phaseNoise);
          const phase = ((cluster + 0.55 * phaseSeed) / clusters + index * 0.618) % 1;

          return <circle key={particle} className={styles.connectionParticle}
            cx={edge.x1} cy={edge.y1} r={0.5 + emphasis * 0.9 + seed * 0.3}
            fill={color} style={{
              '--travel-x': `${dx}px`, '--travel-y': `${dy}px`,
              ...drift,
              '--particle-opacity': 0.18 + Math.sqrt(emphasis) * 0.78,
              animationDuration: `${duration}s`,
              animationDelay: `${-duration * phase}s`,
            } as CSSProperties} />;
        })}
      </g>;
    })}
  </g>;
}
