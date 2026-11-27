import { ChainConnections } from './ChainConnections';
import { LabelScores } from './LabelScores';
import type { InferenceTrace } from '../../gpu/readInferenceTrace';
import { FEATURE_NAMES } from '../../utils/encoder';
import styles from '../../styles/InferenceDiagram.module.css';
import tokenStyles from '../../styles/TokenInput.module.css';
import { tokenHighlights } from '../../utils/tokenHighlights';

export function InferenceDiagram({ trace, selectedToken = 0 }: { trace: InferenceTrace | null; selectedToken?: number }) {
  const tokenIndex = Math.min(selectedToken, Math.max(0, (trace?.tokens.length ?? 1) - 1));

  const dim = trace?.weights.config.embeddingDim ?? 24;
  const contextDim = trace?.weights.config.contextDim ?? 24;
  const activationPeak = trace ? Math.max(0.001, ...Array.from(trace.embeddings, Math.abs),
    ...Array.from(trace.context, Math.abs)) : 1;
  const features = trace?.features[tokenIndex] ?? [];
  const embedding = trace ? Array.from(trace.embeddings.slice(tokenIndex * dim, (tokenIndex + 1) * dim)) : [];
  const context = trace ? Array.from(trace.context.slice(tokenIndex * contextDim, (tokenIndex + 1) * contextDim)) : [];
  const scores = trace ? Array.from(trace.scores.slice(tokenIndex * trace.weights.config.numLabels,
    (tokenIndex + 1) * trace.weights.config.numLabels)) : [];
  const winner = Math.max(0, scores.indexOf(Math.max(...scores)));

  const token = trace?.tokens[tokenIndex] ?? '';
  const label = trace?.weights.labels[winner] ?? 'OTHER';
  const kind = tokenHighlights(token, [{ token, label }])[0]?.kind;

  return <section className={`${styles.root} ${kind ? tokenStyles[kind] : ''}`} style={{ background: 'transparent' }} aria-label="Model inference visualization">
    <div className={styles.horizontalLayout} tabIndex={0} aria-label="Scroll the model diagram horizontally">
    <div className={styles.sceneLayers}>
    <svg className={`${styles.scene} ${styles.flowLayer}`} viewBox="100 42 880 1030" aria-hidden="true">
      {trace && <ChainConnections trace={trace} token={tokenIndex} />}
    </svg>
    <svg className={styles.scene} viewBox="100 42 880 1030" role="group"
      aria-label={trace ? `Neural network inference for ${trace.tokens[tokenIndex]}. Feature lookups, embedding coordinates, context coordinates, and 13 output scores.` : 'Neural network, waiting for input.'}>
      <text x="100" y="78" textAnchor="start" className={styles.heading}>Feature IDs</text>
      <text x="290" y="78" textAnchor="start" className={styles.heading}>Embedding</text>
      <text x="540" y="78" textAnchor="start" className={styles.heading}>Context</text>
      <text x="760" y="78" textAnchor="start" className={styles.heading}>Output Labels</text>

      {FEATURE_NAMES.map((name, index) => <g key={name}>
        <rect x="100" y={447 + index * 72} width="30" height="30" rx="4" fill={trace ? 'var(--blue-wash)' : 'color-mix(in srgb, var(--edge) 20%, var(--paper))'} stroke={trace ? 'var(--blue)' : 'var(--edge)'} />
        <text x="115" y={462 + index * 72} dy="0.35em" textAnchor="middle" className={styles.featureId} style={{ fill: trace ? 'var(--blue)' : 'var(--edge)' }}>{trace ? features[index] : '—'}</text>
        <text x="100" y={497 + index * 72} textAnchor="start" className={styles.scoreLabel}>{name[0].toUpperCase() + name.slice(1)}</text>
      </g>)}
      {[{ title: 'Embedding', x: 300, values: embedding, count: dim },
        { title: 'Context', x: 550, values: context, count: contextDim }].map(({ title, x, values, count }) => {
        const lit = Boolean(trace);

        return <g key={title}>
          {Array.from({ length: count }, (_, index) => {
            const value = values[index] ?? 0;
            const y = 112 + index * 40;
            const tint = lit ? 12 + Math.sqrt(Math.abs(value) / activationPeak) * 65 : 0;

            return <g key={index}>
              <circle cx={x} cy={y} r="8" className={styles.cell}
                fill={`color-mix(in srgb, ${value < 0 ? 'var(--negative)' : 'var(--blue)'} ${tint}%, var(--paper))`}
                stroke={lit ? `color-mix(in srgb, ${value < 0 ? 'var(--negative)' : 'var(--blue)'} ${Math.min(90, tint + 22)}%, var(--paper))` : 'var(--edge)'} />
              <text x={x + 56} y={y} textAnchor="end" dominantBaseline="middle" className={styles.cellValue}>{lit ? value.toFixed(2) : '—'}</text>

            </g>;
          })}
        </g>;
      })}
      <LabelScores labels={trace?.weights.labels ?? ['OTHER', 'RELATIVE_DAY', 'OFFSET_DIRECTION', 'QUANTITY', 'UNIT', 'MONTH', 'DAY_OF_MONTH', 'YEAR', 'HOUR', 'MINUTE', 'MERIDIEM', 'TIME_ALIAS', 'CONNECTOR']} scores={scores} visible={Boolean(trace)} />
    </svg>
    </div>
    </div>
  </section>;
}
