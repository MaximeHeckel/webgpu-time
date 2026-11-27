import { useEffect, useId, useState } from 'react';
import type { InferenceTrace } from '../../gpu/readInferenceTrace';
import { FEATURE_NAMES } from '../../utils/encoder';
import { createProjection, visibleBoxFaces, type Box3 } from './geometry';
import styles from '../../styles/InferenceDiagram.module.css';

const projection = createProjection({ width: 900, height: 350 }, {
  azimuth: 65, elevation: 25, zoom: 1, target: [0, 0.25, 0], span: [9.5, 3.8],
});

/** The same orthographic solids and hatched side faces as the blog's GI figures. */
function Solid({ box, hatch, fill = 'var(--paper)', active = false }: {
  box: Box3; hatch: string; fill?: string; active?: boolean;
}) {
  const faces = visibleBoxFaces(box, projection.eye);

  return <g>
    {faces.map((face, index) => <g key={index}>
      <path d={projection.path(face, true)} fill={fill} />
      {face.every(point => point[2] === box.max[2]) &&
        <path d={projection.path(face, true)} fill={`url(#${hatch})`} />}
    </g>)}
    <path d={projection.outline(faces)} fill="none" stroke={active ? 'var(--blue)' : 'var(--edge)'} strokeWidth={0.8} strokeLinejoin="round" />
  </g>;
}

function Vector({ values, name }: { values: number[]; name: string }) {
  const peak = Math.max(0.001, ...values.map(Math.abs));

  return <div className={styles.vector} aria-label={name}>
    {values.map((value, index) => <span key={index}
      title={`${name} [${index}]: ${value.toFixed(5)}`}
      style={{ background: `color-mix(in srgb, ${value < 0 ? 'var(--yellow)' : 'var(--blue)'} ${12 + Math.abs(value) / peak * 78}%, var(--paper))` }} />)}
  </div>;
}

export function InferenceDiagram({ trace }: { trace: InferenceTrace | null }) {
  const hatch = useId();
  const [selected, setSelected] = useState(0);
  const [step, setStep] = useState(3);
  const tokenIndex = Math.min(selected, Math.max(0, (trace?.tokens.length ?? 1) - 1));

  useEffect(() => {
    setSelected(0);
    setStep(trace && !window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 3);
  }, [trace]);

  useEffect(() => {
    if (!trace || step >= 3) return;

    const timer = window.setTimeout(() => setStep(step + 1), 350);

    return () => window.clearTimeout(timer);
  }, [trace, step]);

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

  return <section className={styles.root} aria-label="Model inference visualization">
    <svg className={styles.scene} viewBox="0 0 900 350" role="img"
      aria-label={trace ? `GPU inference for ${trace.tokens[tokenIndex]}. Blue positive, yellow negative. Weights stay fixed.` : 'Model inference, waiting for input.'}>
      <defs><pattern id={hatch} width="3" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(-30)">
        <path d="M 0 0 V 6" fill="none" stroke="var(--edge)" strokeWidth="0.6" opacity="0.45" />
      </pattern></defs>
      <Solid box={{ min: [-4.05, -0.16, -0.85], max: [4.05, 0, 0.85] }} hatch={hatch} />
      {[0, 1, 2, 3].map(index => {
        const x = -3.12 + index * 2.08;
        const lit = Boolean(trace) && index <= step;
        const values = index === 1 ? embedding : index === 2 ? context : scores;
        const peak = Math.max(0.001, ...values.map(Math.abs));

        return <g key={index} className={styles.station} opacity={!trace || lit ? 1 : 0.4}>
          {index < 3 && <path d={projection.path([[x + 0.8, 0.02, 0], [x + 1.28, 0.02, 0]])}
            stroke={lit ? 'var(--blue)' : 'var(--edge)'} strokeDasharray="2 4" fill="none" />}
          {index === 0 && FEATURE_NAMES.map((name, row) => <Solid key={name}
            box={{ min: [x - 0.72, 0.1 + row * 0.23, -0.55], max: [x + 0.72, 0.21 + row * 0.23, 0.55] }}
            hatch={hatch} active={lit} fill={lit ? 'var(--blue-wash)' : undefined} />)}
          {index > 0 && index < 4 && Array.from({ length: index === 3 ? 13 : 24 }, (_, cell) => {
            const column = cell % 6;
            const row = Math.floor(cell / 6);
            const value = values[cell] ?? 0;
            const height = 0.12 + (lit ? Math.abs(value) / peak * 0.95 : 0.08);

            return <g key={cell}><title>{trace?.tokens[tokenIndex] ?? ''} {index === 1 ? 'embedding' : index === 2 ? 'context' : trace?.weights.labels[cell] ?? 'score'} [{cell}]: {value.toFixed(5)}</title>
              <Solid box={{ min: [x - 0.78 + column * 0.26, 0, -0.6 + row * 0.32],
                max: [x - 0.58 + column * 0.26, height, -0.36 + row * 0.32] }} hatch={hatch}
                fill={lit ? value < 0 ? 'var(--yellow-wash)' : 'var(--blue-wash)' : undefined} active={lit} />
            </g>;
          })}

        </g>;
      })}
    </svg>
    {trace && <>
      <div className={styles.tokens} aria-label="Choose a token to inspect">
        {trace.tokens.map((token, index) => <button key={index} aria-pressed={tokenIndex === index}
          onClick={() => setSelected(index)}>{token}</button>)}
      </div>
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
