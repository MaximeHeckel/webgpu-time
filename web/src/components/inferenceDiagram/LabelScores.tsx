import styles from '../../styles/InferenceDiagram.module.css';

/** Signed logits, not probabilities. Highlight the highest score. */
export function LabelScores({ labels, scores, visible, selected, onSelect }: {
  labels: string[]; scores: number[]; visible: boolean; selected: number; onSelect: (index: number) => void;
}) {
  const winner = scores.indexOf(Math.max(...scores));

  return <g className={styles.station}>
    {labels.map((label, index) => {
      const value = scores[index] ?? 0;
      const y = 170 + index * 44;
      const wins = visible && index === winner;

      return <g key={label} role="button" tabIndex={0} className={styles.selectable}
        aria-label={`Inspect ${label.toLowerCase().replaceAll('_', ' ').replace(/^./, character => character.toUpperCase())}`} aria-pressed={selected === index}
        onClick={() => onSelect(index)} onKeyDown={event => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            onSelect(index);
          }
        }}>
        <rect x="674" y={y - 18} width="200" height="36" fill="transparent" />
        <text x="680" y={y} dy="0.36em" className={styles.scoreLabel}
          style={{ fill: wins ? 'var(--blue)' : 'var(--text-secondary)', fontWeight: wins ? 600 : 400 }}>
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
