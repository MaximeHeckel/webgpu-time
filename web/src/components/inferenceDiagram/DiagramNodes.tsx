import { COLUMNS, NODE_RADIUS, featureY, vectorY } from './layout';
import type { DiagramSnapshot } from './useTokenTransition';
import { LabelScores } from './LabelScores';
import { FEATURE_NAMES } from '../../utils/encoder';
import styles from '../../styles/InferenceDiagram.module.css';

export function DiagramNodes({ trace, selectedToken }: DiagramSnapshot) {
  const tokenIndex = Math.min(
    selectedToken,
    Math.max(0, (trace?.tokens.length ?? 1) - 1),
  );

  const dim = trace?.weights.config.embeddingDim ?? 24;
  const contextDim = trace?.weights.config.contextDim ?? 24;
  const activationPeak = trace
    ? Math.max(
        0.001,
        ...Array.from(trace.embeddings, Math.abs),
        ...Array.from(trace.context, Math.abs),
      )
    : 1;
  const features = trace?.features[tokenIndex] ?? [];
  const embedding = trace
    ? Array.from(
        trace.embeddings.slice(tokenIndex * dim, (tokenIndex + 1) * dim),
      )
    : [];
  const context = trace
    ? Array.from(
        trace.context.slice(
          tokenIndex * contextDim,
          (tokenIndex + 1) * contextDim,
        ),
      )
    : [];
  const scores = trace
    ? Array.from(
        trace.scores.slice(
          tokenIndex * trace.weights.config.numLabels,
          (tokenIndex + 1) * trace.weights.config.numLabels,
        ),
      )
    : [];

  return (
    <g>
      {FEATURE_NAMES.map((name, index) => (
        <g key={name}>
          <rect
            x="100"
            y={featureY(index) - 15}
            width="30"
            height="30"
            rx="4"
            fill={
              trace
                ? 'var(--blue-wash)'
                : 'color-mix(in srgb, var(--edge) 20%, var(--paper))'
            }
            stroke={trace ? 'var(--blue)' : 'var(--edge)'}
          />
          <text
            x="115"
            y={featureY(index)}
            dy="0.35em"
            textAnchor="middle"
            className={styles.featureId}
            style={{ fill: trace ? 'var(--blue)' : 'var(--edge)' }}
          >
            {trace ? features[index] : '—'}
          </text>
          <text
            x="100"
            y={featureY(index) + 35}
            textAnchor="start"
            className={styles.scoreLabel}
          >
            {name[0].toUpperCase() + name.slice(1)}
          </text>
        </g>
      ))}
      {[
        {
          title: 'Embedding',
          x: COLUMNS.embedding,
          values: embedding,
          count: dim,
        },
        {
          title: 'Context',
          x: COLUMNS.context,
          values: context,
          count: contextDim,
        },
      ].map(({ title, x, values, count }) => {
        const lit = Boolean(trace);

        return (
          <g key={title}>
            {Array.from({ length: count }, (_, index) => {
              const value = values[index] ?? 0;
              const y = vectorY(index);
              const tint = lit
                ? 12 + Math.sqrt(Math.abs(value) / activationPeak) * 65
                : 0;

              return (
                <g key={index}>
                  <circle
                    cx={x}
                    cy={y}
                    r={NODE_RADIUS}
                    className={styles.cell}
                    fill={`color-mix(in srgb, ${value < 0 ? 'var(--negative)' : 'var(--blue)'} ${tint}%, var(--paper))`}
                    stroke={
                      lit
                        ? `color-mix(in srgb, ${value < 0 ? 'var(--negative)' : 'var(--blue)'} ${Math.min(90, tint + 22)}%, var(--paper))`
                        : 'var(--edge)'
                    }
                  />
                  <text
                    x={x + 56}
                    y={y}
                    textAnchor="end"
                    dominantBaseline="middle"
                    className={styles.cellValue}
                  >
                    {lit ? value.toFixed(2) : '—'}
                  </text>
                </g>
              );
            })}
          </g>
        );
      })}
      <LabelScores
        labels={
          trace?.weights.labels ?? [
            'OTHER',
            'RELATIVE_DAY',
            'OFFSET_DIRECTION',
            'QUANTITY',
            'UNIT',
            'MONTH',
            'DAY_OF_MONTH',
            'YEAR',
            'HOUR',
            'MINUTE',
            'MERIDIEM',
            'TIME_ALIAS',
            'CONNECTOR',
          ]
        }
        scores={scores}
        visible={Boolean(trace)}
      />
    </g>
  );
}
