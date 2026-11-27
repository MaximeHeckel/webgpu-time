// import { ContextWindow } from './ContextWindow';
import { ChainConnections } from './ChainConnections';
import { contributions, CONNECTION_THRESHOLD, type Target } from './contributions';
import { LabelScores } from './LabelScores';
import { useEffect, useState } from 'react';
import type { InferenceTrace } from '../../gpu/readInferenceTrace';
import { FEATURE_NAMES } from '../../utils/encoder';
import styles from '../../styles/InferenceDiagram.module.css';

function Vector({ values, name }: { values: number[]; name: string }) {
  const peak = Math.max(0.001, ...values.map(Math.abs));

  return <div className={styles.vector} aria-label={name}>
    {values.map((value, index) => <span key={index}
      title={`${name} [${index}]: ${value.toFixed(5)}`}
      style={{ background: `color-mix(in srgb, ${value < 0 ? 'var(--negative)' : 'var(--blue)'} ${12 + Math.abs(value) / peak * 78}%, var(--paper))` }} />)}
  </div>;
}

export function InferenceDiagram({ trace }: { trace: InferenceTrace | null }) {
  const [target, setTarget] = useState<Target | null>(null);
  const [slot, setSlot] = useState(2);
  const [selected, setSelected] = useState(0);
  const step = 3;
  const tokenIndex = Math.min(selected, Math.max(0, (trace?.tokens.length ?? 1) - 1));

  useEffect(() => {
    setSelected(0);
    setTarget(null);
    setSlot(Math.floor((trace?.weights.config.windowSize ?? 5) / 2));

  }, [trace]);

  const dim = trace?.weights.config.embeddingDim ?? 24;
  const contextDim = trace?.weights.config.contextDim ?? 24;
  const features = trace?.features[tokenIndex] ?? [];
  const embedding = trace ? Array.from(trace.embeddings.slice(tokenIndex * dim, (tokenIndex + 1) * dim)) : [];
  const context = trace ? Array.from(trace.context.slice(tokenIndex * contextDim, (tokenIndex + 1) * contextDim)) : [];
  const scores = trace ? Array.from(trace.scores.slice(tokenIndex * trace.weights.config.numLabels,
    (tokenIndex + 1) * trace.weights.config.numLabels)) : [];
  const rows = trace ? FEATURE_NAMES.map((name, index) => {
    const table = trace.weights.tensors[`encoder.embeddings.tables.${name}.weight`];

    return Array.from(table.values.slice(features[index] * dim, (features[index] + 1) * dim));
  }) : [];

  const focus = target ?? { stage: 'output' as const, index: Math.max(0, scores.indexOf(Math.max(...scores))) };
  const detail = trace ? contributions(trace, tokenIndex, focus) : null;
  const shownTerms = detail?.terms.filter(term => focus.stage !== 'context' || term.slot === slot) ?? [];
  const peakContribution = Math.max(0.000001, ...detail?.terms.map(term => Math.abs(term.contribution)) ?? []);
  const sourceToken = tokenIndex + slot - Math.floor((trace?.weights.config.windowSize ?? 5) / 2);
  const shownEmbedding = focus.stage !== 'embedding' && trace
    ? Array.from({ length: dim }, (_, i) => trace.embeddings[sourceToken * dim + i] ?? 0)
    : embedding;

  const shownFeatures = focus.stage !== 'embedding' ? trace?.features[sourceToken] ?? [0, 0, 0, 0] : features;

  return <section className={styles.root} aria-label="Model inference visualization">
    <div className={styles.horizontalLayout} tabIndex={0} aria-label="Scroll the model diagram horizontally">
    <svg className={styles.scene} viewBox="100 42 800 738" role="group"
      aria-label={trace ? `Neural network inference for ${trace.tokens[tokenIndex]}. Feature lookups, embedding coordinates, context coordinates, and 13 output scores.` : 'Neural network, waiting for input.'}>
      <text x="100" y="78" textAnchor="start" className={styles.heading}>Feature IDs</text>
      <text x="290" y="78" textAnchor="start" className={styles.heading}>Embedding</text>
      <text x="540" y="78" textAnchor="start" className={styles.heading}>Context</text>
      <text x="680" y="78" textAnchor="start" className={styles.heading}>Output Labels</text>

      {trace && focus.stage === 'output' ? <ChainConnections trace={trace} token={tokenIndex} label={focus.index} slot={slot} /> : <g>
        {shownTerms.map((term, index) => {
          const x1 = focus.stage === 'embedding' ? 138 : focus.stage === 'context' ? 318 : 568;
          const y1 = focus.stage === 'embedding' ? 324 + term.coordinate * 72 : 112 + term.coordinate * 28;
          const x2 = focus.stage === 'embedding' ? 282 : focus.stage === 'context' ? 532 : 668;
          const y2 = focus.stage === 'output' ? 170 + focus.index * 44 : 112 + focus.index * 28;
          const strength = Math.abs(term.contribution) / peakContribution;

          if (strength < CONNECTION_THRESHOLD) return null;

          return <path key={index} className={styles.connection}
            d={`M ${x1} ${y1} L ${x2} ${y2}`}
            stroke={term.contribution > 0 ? 'var(--blue)' : 'var(--negative)'}
            strokeWidth={0.35 + strength * 2.1} opacity={0.2 + strength * 0.65}>
            <title>{`${term.source} [${term.coordinate}]: ${term.input.toFixed(5)} × ${term.weight.toFixed(5)} = ${term.contribution.toFixed(5)}`}</title>
          </path>;
        })}
      </g>}

      {FEATURE_NAMES.map((name, index) => <g key={name}>
        <rect x="100" y={309 + index * 72} width="30" height="30" rx="4" fill="var(--blue-wash)" stroke="var(--blue)" />
        <text x="115" y={324 + index * 72} dy="0.35em" textAnchor="middle" className={styles.featureId}>{trace ? shownFeatures[index] : '—'}</text>
        <text x="100" y={359 + index * 72} textAnchor="start" className={styles.scoreLabel}>{name[0].toUpperCase() + name.slice(1)}</text>
      </g>)}
      {[{ title: 'Embedding', x: 300, values: shownEmbedding, stage: 1, count: dim },
        { title: 'Context', x: 550, values: context, stage: 2, count: contextDim }].map(({ title, x, values, stage, count }) => {
        const peak = Math.max(0.001, ...values.map(Math.abs));
        const lit = Boolean(trace) && step >= stage;

        return <g key={title}>
          {Array.from({ length: count }, (_, index) => {
            const value = values[index] ?? 0;
            const y = 112 + index * 28;
            const tint = lit ? 12 + Math.abs(value) / peak * 65 : 0;

            return <g key={index} role="button" tabIndex={0} className={styles.selectable}
              aria-label={`Inspect ${title} coordinate ${index}`}
              aria-pressed={focus.stage === (stage === 1 ? 'embedding' : 'context') && focus.index === index}
              onClick={() => {
                if (stage === 1 && focus.stage !== 'embedding') {
                  if (!trace?.tokens[sourceToken]) return;
                  setSelected(sourceToken);
                }
                setTarget({ stage: stage === 1 ? 'embedding' : 'context', index });
              }}
              onKeyDown={event => {
                if (event.key === 'Enter' || event.key === ' ') {
                  event.preventDefault();
                  if (stage === 1 && focus.stage !== 'embedding') {
                    if (!trace?.tokens[sourceToken]) return;
                    setSelected(sourceToken);
                  }
                  setTarget({ stage: stage === 1 ? 'embedding' : 'context', index });
                }
              }}>
              <title>{title} coordinate {index}: {value.toFixed(5)}</title>
              <rect x={x - 12} y={y - 12} width="86" height="24" fill="transparent" />
              <circle cx={x} cy={y} r="10" className={styles.cell}
                fill={`color-mix(in srgb, ${value < 0 ? 'var(--negative)' : 'var(--blue)'} ${tint}%, var(--paper))`}
                stroke={lit ? `color-mix(in srgb, ${value < 0 ? 'var(--negative)' : 'var(--blue)'} ${Math.min(90, tint + 22)}%, var(--paper))` : 'var(--edge)'} />
              <text x={x + 70} y={y} textAnchor="end" dominantBaseline="middle" className={styles.cellValue}>{lit ? value.toFixed(2) : '·'}</text>
            </g>;
          })}
        </g>;
      })}
      <LabelScores labels={trace?.weights.labels ?? ['OTHER', 'RELATIVE_DAY', 'OFFSET_DIRECTION', 'QUANTITY', 'UNIT', 'MONTH', 'DAY_OF_MONTH', 'YEAR', 'HOUR', 'MINUTE', 'MERIDIEM', 'TIME_ALIAS', 'CONNECTOR']} scores={scores} visible={Boolean(trace) && step >= 3} selected={focus.stage === 'output' ? focus.index : -1} onSelect={index => setTarget({ stage: 'output', index })} />
    </svg>
    </div>
    {trace && <>
      {/* Vector grid hidden for now; retained for re-enabling.
      <div className={styles.rows}>
        {rows.map((row, index) => <div key={index}>
          <span>{FEATURE_NAMES[index]} [{features[index]}]</span><Vector values={row} name={FEATURE_NAMES[index]} />
        </div>)}
        <div><span>Sum ÷ 2</span><Vector values={embedding} name="Embedding" /></div>
      </div>
      */}
    </>}
  </section>;
}
