import type { InferenceTrace } from '../../gpu/readInferenceTrace';
import { FEATURE_NAMES } from '../../utils/encoder';
import { contributions, CONNECTION_THRESHOLD, type Target } from './contributions';
import styles from '../../styles/InferenceDiagram.module.css';

const point = (stage: number, index: number) => ({
  x: 104 + index * 24,
  y: stage === 1 ? 280 : 510,
});

export function VerticalDiagram({ trace, token, focus, onSelect }: {
  trace: InferenceTrace | null; token: number; focus: Target; onSelect: (target: Target) => void;
}) {
  const dim = trace?.weights.config.embeddingDim ?? 24;
  const contextDim = trace?.weights.config.contextDim ?? 24;
  const labels = trace?.weights.labels ?? ['OTHER', 'RELATIVE_DAY', 'OFFSET_DIRECTION', 'QUANTITY', 'UNIT', 'MONTH', 'DAY_OF_MONTH', 'YEAR', 'HOUR', 'MINUTE', 'MERIDIEM', 'TIME_ALIAS', 'CONNECTOR'];
  const scores = trace ? Array.from(trace.scores.slice(token * labels.length, (token + 1) * labels.length)) : [];
  const winner = scores.indexOf(Math.max(...scores));
  const edges: { stage: number; index: number; input: number; value: number; title: string }[] = [];

  if (trace) {
    for (const stage of [1, 2, 3]) {
      const count = stage === 1 ? dim : stage === 2 ? contextDim : labels.length;
      for (let index = 0; index < count; index++) {
        if (focus.stage !== 'output' && (stage !== (focus.stage === 'embedding' ? 1 : 2) || index !== focus.index)) continue;
        if (stage === 3 && index !== focus.index) continue;
        const target = { stage: stage === 1 ? 'embedding' : stage === 2 ? 'context' : 'output', index } as Target;
        const data = contributions(trace, token, target);
        if (stage === 2 && focus.stage === 'output' && (data.actual === 0 || trace.weights.tensors['classifier.weight'].values[focus.index * contextDim + index] === 0)) continue;

        for (const term of data.terms) {
          if (stage === 2 && term.slot !== Math.floor(trace.weights.config.windowSize / 2)) continue;
          edges.push({ stage, index, input: term.coordinate, value: term.contribution,
            title: `${term.source} [${term.coordinate}] → ${target.stage} ${index}: ${term.contribution.toFixed(5)}` });
        }
      }
    }
  }

  const peaks = [0, 1, 2, 3].map(stage => Math.max(0.000001, ...edges.filter(edge => edge.stage === stage).map(edge => Math.abs(edge.value))));
  const select = (target: Target) => ({
    role: 'button', tabIndex: 0, className: styles.selectable,
    'aria-label': `Inspect ${target.stage} ${target.index}`,
    'aria-pressed': focus.stage === target.stage && focus.index === target.index,
    onClick: () => onSelect(target),
    onKeyDown: (event: React.KeyboardEvent) => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(target); }
    },
  });

  return <svg className={styles.verticalScene} viewBox="0 40 760 1040" role="group" aria-label="Vertical model inference">
    {edges.map((edge, key) => {
      const strength = Math.abs(edge.value) / peaks[edge.stage];
      if (strength < CONNECTION_THRESHOLD) return null;
      const from = edge.stage === 1 ? { x: 245 + edge.input * 90, y: 145 } : point(edge.stage - 1, edge.input);
      const to = edge.stage === 3 ? { x: 68 + edge.index * 52, y: 868 } : point(edge.stage, edge.index);
      // Output connections approach the selected bar from above.
      const d = edge.stage === 3
        ? `M ${from.x} ${from.y + 64} L ${to.x} ${to.y}`
        : `M ${from.x} ${from.y + (edge.stage === 1 ? 8 : 64)} L ${to.x} ${to.y - 20}`;

      return <path key={key} d={d} className={styles.connection} stroke={edge.value > 0 ? 'var(--blue)' : 'var(--negative)'}
        opacity={0.08 + strength * 0.55} strokeWidth={0.25 + strength * 1.4}><title>{edge.title}</title></path>;
    })}
    {FEATURE_NAMES.map((name, index) => <g key={name}>
      <rect x={230 + index * 90} y="115" width="30" height="30" rx="4" fill="var(--blue-wash)" stroke="var(--blue)" />
      <text x={245 + index * 90} y="130" dy="0.35em" textAnchor="middle" className={styles.featureId}>{trace?.features[token][index] ?? '—'}</text>
      <text x={245 + index * 90} y="102" textAnchor="middle" className={styles.scoreLabel}>{name[0].toUpperCase() + name.slice(1)}</text>
    </g>)}
    {[1, 2].map(stage => {
      const count = stage === 1 ? dim : contextDim;
      const values = trace ? Array.from((stage === 1 ? trace.embeddings : trace.context).slice(token * count, (token + 1) * count)) : [];
      const maximum = Math.max(0.001, ...values.map(Math.abs));
      return <g key={stage}>
        {Array.from({ length: count }, (_, index) => {
          const { x, y } = point(stage, index);
          const value = values[index] ?? 0;
          return <g key={index} {...select({ stage: stage === 1 ? 'embedding' : 'context', index })}>
            <circle cx={x} cy={y} r="10" className={styles.cell}
              fill={`color-mix(in srgb, ${value < 0 ? 'var(--negative)' : 'var(--blue)'} ${trace ? 12 + Math.abs(value) / maximum * 65 : 0}%, var(--paper))`} stroke={trace ? `color-mix(in srgb, ${value < 0 ? 'var(--negative)' : 'var(--blue)'} ${Math.min(90, 34 + Math.abs(value) / maximum * 65)}%, var(--paper))` : 'var(--edge)'} />
            <text transform={`translate(${x}, ${y + 24}) rotate(60)`} textAnchor="start" dominantBaseline="middle" className={styles.cellValue}>{trace ? value.toFixed(2) : '·'}</text>
          </g>;
        })}
      </g>;
    })}
    {labels.map((label, index) => {
      const value = scores[index] ?? 0;
      const x = 68 + index * 52;
      const wins = trace && winner === index;
      const color = wins ? 'var(--blue)' : 'var(--text-secondary)';

      return <g key={label} {...select({ stage: 'output', index })}>
        <rect x={x - 20} y="730" width="40" height="280" fill="transparent" />
        <text x={x} y="900" textAnchor="middle" className={styles.scoreValue} fill={wins ? 'var(--score-blue)' : color}>
          {trace ? `${value >= 0 ? '+' : ''}${value.toFixed(2)}` : '—'}
        </text>
        <text transform={`translate(${x}, 920) rotate(60)`} className={styles.scoreLabel}
          style={{ fill: color, fontWeight: wins ? 600 : 400 }}>{label.toLowerCase().replaceAll('_', ' ').replace(/^./, character => character.toUpperCase())}</text>
      </g>;
    })}
  </svg>;
}
