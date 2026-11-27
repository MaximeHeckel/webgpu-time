import { COLUMNS, outputY } from './layout';
import styles from '../../styles/InferenceDiagram.module.css';

/** Signed logits, not probabilities. Highlight the highest score. */
export function LabelScores({
  labels,
  scores,
  visible,
}: {
  labels: string[];
  scores: number[];
  visible: boolean;
}) {
  const winner = scores.indexOf(Math.max(...scores));

  return (
    <g className={styles.station}>
      {labels.map((label, index) => {
        const value = scores[index] ?? 0;
        const y = outputY(index);
        const wins = visible && index === winner;

        return (
          <g key={label}>
            <text
              x={COLUMNS.output}
              y={y}
              dy="0.36em"
              className={styles.scoreLabel}
              style={{
                fill: wins ? 'var(--blue)' : 'var(--text-secondary)',
                fontWeight: wins ? 600 : 400,
              }}
            >
              {label
                .toLowerCase()
                .replaceAll('_', ' ')
                .replace(/^./, (character) => character.toUpperCase())}
            </text>
            <text
              x="945"
              y={y}
              dy="0.36em"
              textAnchor="end"
              className={styles.scoreValue}
              style={{
                fill: wins ? 'var(--blue)' : 'var(--text-secondary)',
                fontWeight: wins ? 600 : 400,
                letterSpacing: '0.3px',
              }}
            >
              {visible ? `${value >= 0 ? '+' : ''}${value.toFixed(2)}` : '—'}
            </text>
          </g>
        );
      })}
    </g>
  );
}
