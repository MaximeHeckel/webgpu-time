import { DIAGRAM_VIEW_BOX } from './layout';
import { ChainConnections } from './ChainConnections';
import { DiagramNodes } from './DiagramNodes';
import { useTokenTransition, type DiagramSnapshot } from './useTokenTransition';
import type { InferenceTrace } from '../../gpu/readInferenceTrace';
import styles from '../../styles/InferenceDiagram.module.css';
import tokenStyles from '../../styles/TokenInput.module.css';
import { tokenHighlights } from '../../utils/tokenHighlights';

function snapshotKind({ trace, selectedToken }: DiagramSnapshot) {
  if (!trace) {
    return '';
  }

  const index = Math.min(selectedToken, trace.tokens.length - 1);
  const scores = Array.from(
    trace.scores.slice(
      index * trace.weights.config.numLabels,
      (index + 1) * trace.weights.config.numLabels,
    ),
  );
  const label = trace.weights.labels[scores.indexOf(Math.max(...scores))];

  return (
    tokenHighlights(trace.tokens[index], [
      { token: trace.tokens[index], label },
    ])[0]?.kind ?? ''
  );
}

export function InferenceDiagram({
  trace,
  selectedToken = 0,
}: {
  trace: InferenceTrace | null;
  selectedToken?: number;
}) {
  const state = useTokenTransition(trace, selectedToken);

  const snapshots = [
    ...(state.previous
      ? [{ snapshot: state.previous, key: state.revision - 1, outgoing: true }]
      : []),
    { snapshot: state.current, key: state.revision, outgoing: false },
  ];
  const snapshotClass = (snapshot: DiagramSnapshot, outgoing: boolean) => {
    const kind = snapshotKind(snapshot);

    return [
      styles.tokenSnapshot,
      kind ? tokenStyles[kind] : '',
      outgoing
        ? styles.outgoingSnapshot
        : state.previous
          ? styles.incomingSnapshot
          : '',
    ].join(' ');
  };

  return (
    <section
      className={styles.root}
      style={{ background: 'transparent' }}
      aria-label="Model inference visualization"
    >
      <div
        className={styles.horizontalLayout}
        tabIndex={0}
        aria-label="Scroll the model diagram horizontally"
      >
        <div className={styles.sceneLayers}>
          <svg
            className={`${styles.scene} ${styles.flowLayer}`}
            viewBox={DIAGRAM_VIEW_BOX}
            aria-hidden="true"
          >
            {snapshots.map(({ snapshot, key, outgoing }) => (
              <g key={key} className={snapshotClass(snapshot, outgoing)}>
                {snapshot.trace && (
                  <ChainConnections
                    trace={snapshot.trace}
                    token={Math.min(
                      snapshot.selectedToken,
                      snapshot.trace.tokens.length - 1,
                    )}
                  />
                )}
              </g>
            ))}
          </svg>
          <svg
            className={styles.scene}
            viewBox={DIAGRAM_VIEW_BOX}
            role="group"
            aria-label={
              trace
                ? `Neural network inference for ${trace.tokens[selectedToken] ?? trace.tokens[0]}.`
                : 'Neural network, waiting for input.'
            }
          >
            <text x="100" y="78" className={styles.heading}>
              Feature IDs
            </text>
            <text x="290" y="78" className={styles.heading}>
              Embedding
            </text>
            <text x="540" y="78" className={styles.heading}>
              Context
            </text>
            <text x="760" y="78" className={styles.heading}>
              Output Labels
            </text>
            {snapshots.map(({ snapshot, key, outgoing }) => (
              <g
                key={key}
                className={snapshotClass(snapshot, outgoing)}
                aria-hidden={outgoing || undefined}
              >
                <DiagramNodes {...snapshot} />
              </g>
            ))}
          </svg>
        </div>
      </div>
    </section>
  );
}
