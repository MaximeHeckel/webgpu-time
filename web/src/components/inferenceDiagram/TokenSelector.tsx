import { useLayoutEffect, useRef, useState } from 'react';
import styles from '../../styles/InferenceDiagram.module.css';

export function TokenSelector({ tokens, selected, onSelect }: {
  tokens: string[]; selected: number; onSelect: (index: number) => void;
}) {
  const row = useRef<HTMLDivElement>(null);
  const [indicator, setIndicator] = useState({ left: 0, width: 0 });

  useLayoutEffect(() => {
    const element = row.current;
    if (!element) return;

    const measure = () => {
      const button = element.querySelectorAll('button')[selected];
      setIndicator(button ? { left: button.offsetLeft + 8, width: button.offsetWidth - 16 } : { left: 0, width: 0 });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);

    return () => observer.disconnect();
  }, [tokens, selected]);

  return <div className={styles.tokenSelector} aria-label="Choose a token to inspect">
    <div ref={row} className={styles.tokenRow}>
      {tokens.map((token, index) => <button key={index} aria-pressed={index === selected}
        onClick={() => onSelect(index)}>{token}</button>)}
      <span className={styles.tokenUnderline} aria-hidden="true" style={{
        opacity: indicator.width ? 1 : 0,
        transform: `translate3d(${indicator.left}px, 0, 0) scaleX(${indicator.width})`,
      }} />
    </div>
  </div>;
}
