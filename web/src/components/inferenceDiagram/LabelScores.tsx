import styles from '../../styles/InferenceDiagram.module.css';

/** Signed logits, not probabilities. Highlight the highest score. */
export function LabelScores({ labels, scores, visible }: {
  labels: string[]; scores: number[]; visible: boolean;
}) {
  const winner = scores.indexOf(Math.max(...scores));

  return <g className={styles.station}>
    {labels.map((label, index) => {
      const value = scores[index] ?? 0;
      const y = 170 + index * 44;
      const wins = visible && index === winner;

      return <g key={label}>
        <text x="680" y={y} dy="0.36em" className={styles.scoreLabel}
          style={{ fill: 'var(--text-secondary)', fontWeight: wins ? 600 : 400 }}>
          {label.toLowerCase().replaceAll('_', ' ').replace(/^./, character => character.toUpperCase())}
        </text>
        <text x="865" y={y} dominantBaseline="middle" textAnchor="end" className={styles.scoreValue}
          fill={wins ? 'var(--score-blue)' : 'var(--text-tertiary)'}>
          {visible ? `${value >= 0 ? '+' : ''}${value.toFixed(2)}` : '—'}
        </text>
      </g>;
    })}
  </g>;
}
