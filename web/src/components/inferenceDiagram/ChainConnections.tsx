import { particleAppearance, particleCount } from './particleAppearance';
import { useMemo, type CSSProperties } from 'react';
import { connectionGraph, contributionPeak } from './connectionGraph';
import styles from '../../styles/InferenceDiagram.module.css';
import type { InferenceTrace } from '../../gpu/readInferenceTrace';
import { CONNECTION_THRESHOLD } from './contributions';

const STATIC_CONNECTION_THRESHOLD = 0.1;

/** A full chain for one window position. Edge values are local contributions, not attribution scores. */
export function ChainConnections({
  trace,
  token,
}: {
  trace: InferenceTrace;
  token: number;
}) {
  const graph = useMemo(() => connectionGraph(trace, token), [trace, token]);
  const peak = useMemo(() => contributionPeak(trace), [trace]);
  const edges = graph.edges;

  return (
    <g aria-label="Selected-word contributions and output particles">
      {edges.map((edge, index) => {
        const strength = Math.abs(edge.value) / peak;

        if (edge.value === 0) {
          return null;
        }

        const dx = edge.x2 - edge.x1;
        const dy = edge.y2 - edge.y1;
        const length = Math.hypot(dx, dy);

        // Strong contributions carry denser streams; output paths use the original organic spread.
        const emphasis = Math.pow(
          Math.max(
            0,
            (strength - CONNECTION_THRESHOLD) / (1 - CONNECTION_THRESHOLD),
          ),
          2,
        );
        const count = particleCount({
          secondary: Boolean(edge.secondary),
          output: Boolean(edge.output),
          strength,
          length,
          emphasis,
        });

        const clusters = Math.max(1, Math.ceil(length / 140));
        const duration = length / 75;
        const color =
          edge.value > 0 ? 'var(--blue)' : 'var(--connection-negative)';

        return (
          <g key={index}>
            {!edge.output && strength >= STATIC_CONNECTION_THRESHOLD && (
              <path
                className={styles.connectionUnderlay}
                d={`M ${edge.x1} ${edge.y1} L ${edge.x2} ${edge.y2}`}
                stroke={color}
                strokeWidth={0.35 + Math.sqrt(strength) * 1.6}
                strokeDasharray={edge.secondary ? '2 4' : undefined}
                style={
                  {
                    '--line-opacity':
                      (0.025 + Math.pow(strength, 1.5) * 0.6) *
                      (edge.secondary ? 0.6 : 1),
                  } as CSSProperties
                }
              />
            )}
            {Array.from({ length: count }, (_, particle) => {
              const appearance = particleAppearance({
                edgeIndex: index,
                particle,
                output: Boolean(edge.output),
                emphasis,
                strength,
                dx,
                dy,
                length,
                duration,
                clusters,
              });

              return (
                <circle
                  key={particle}
                  className={styles.connectionParticle}
                  cx={edge.x1}
                  cy={edge.y1}
                  r={appearance.radius}
                  fill={color}
                  style={appearance.style}
                />
              );
            })}
          </g>
        );
      })}
    </g>
  );
}
