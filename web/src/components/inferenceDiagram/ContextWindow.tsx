import type { CSSProperties } from 'react';
import styles from '../../styles/InferenceDiagram.module.css';

export function ContextWindow({ tokens, tokenIndex, size, slot, onSelect }: {
  tokens: string[]; tokenIndex: number; size: number; slot: number; onSelect: (slot: number) => void;
}) {
  const radius = Math.floor(size / 2);
  const positions = Array.from({ length: tokens.length + radius * 2 }, (_, index) => tokens[index - radius]);

  return <div className={styles.window} aria-label="Context window source"
    style={{ '--window-size': size, '--window-position': tokenIndex } as CSSProperties}>
    <div className={styles.windowCenter} style={{ left: `calc(${radius} * var(--window-cell))` }} aria-hidden="true" />
    <div className={styles.windowTrack}>
      {positions.map((token, index) => {
        const local = index - tokenIndex;
        const inWindow = local >= 0 && local < size;

        return <button key={index} tabIndex={inWindow ? 0 : -1} aria-hidden={!inWindow}
          aria-pressed={inWindow && slot === local}
          aria-label={`${local - radius}: ${token ?? 'Padding'}`}
          onClick={() => { if (inWindow) onSelect(local); }}>
          <span>{token ?? '∅'}</span>
        </button>;
      })}
    </div>
  </div>;
}
