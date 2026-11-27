import { useMemo, type CSSProperties } from 'react';
import { connectionGraph, contributionPeak } from './connectionGraph';
import styles from '../../styles/InferenceDiagram.module.css';
import type { InferenceTrace } from '../../gpu/readInferenceTrace';
import { CONNECTION_THRESHOLD } from './contributions';

/** A full chain for one window position. Edge values are local contributions, not attribution scores. */
export function ChainConnections({ trace, token }: {
  trace: InferenceTrace; token: number;
}) {
  const graph = useMemo(() => connectionGraph(trace, token), [trace, token]);
  const peak = useMemo(() => contributionPeak(trace), [trace]);
  const edges = graph.edges;

  return <g aria-label="Selected-word contributions and output particles">
    {edges.map((edge, index) => {
      const strength = Math.abs(edge.value) / peak;

      if (edge.value === 0) return null;

      const dx = edge.x2 - edge.x1;
      const dy = edge.y2 - edge.y1;
      const length = Math.hypot(dx, dy);
      // Strong contributions carry denser streams; output paths use the original organic spread.
      const emphasis = Math.pow(Math.max(0, (strength - CONNECTION_THRESHOLD) / (1 - CONNECTION_THRESHOLD)), 2);
      const count = edge.secondary || strength < CONNECTION_THRESHOLD ? 0
        : edge.output ? Math.min(160, Math.ceil(length / 10 * (0.25 + Math.pow(strength, 1.5) * 4)))
        : Math.min(8, Math.ceil(length / 110 * (0.5 + emphasis)));
      const clusters = Math.max(1, Math.ceil(length / 140));
      const duration = length / 75;
      const color = edge.value > 0 ? 'var(--blue)' : 'var(--connection-negative)';

      return <g key={index}>
        {!edge.output && strength >= 0.1 && <path className={styles.connectionUnderlay}
          d={`M ${edge.x1} ${edge.y1} L ${edge.x2} ${edge.y2}`}
          stroke={color} strokeWidth={0.35 + Math.sqrt(strength) * 1.6}
          strokeDasharray={edge.secondary ? '2 4' : undefined}
          style={{ '--line-opacity': (0.025 + Math.pow(strength, 1.5) * 0.6) * (edge.secondary ? 0.6 : 1) } as CSSProperties} />}
        {Array.from({ length: count }, (_, particle) => {
          // Stable variation avoids reshuffling the stream on React renders.
          const noise = Math.sin((index + 1) * 127.1 + particle * 311.7) * 43758.5453;
          const seed = noise - Math.floor(noise);
          const width = edge.output ? 4 + emphasis * 3 : 2 + emphasis * 2;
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
              '--particle-opacity': edge.output ? 0.45 + Math.sqrt(strength) * 0.5 : 0.18 + Math.sqrt(emphasis) * 0.78,
              animationDuration: `${duration}s`,
              animationDelay: `${-duration * phase}s`,
            } as CSSProperties} />;
        })}
      </g>;
    })}
  </g>;
}
