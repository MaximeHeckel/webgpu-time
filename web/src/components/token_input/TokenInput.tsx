import { useLayoutEffect, useRef, useState } from 'react';
import { tokenHighlights, type TokenLabel } from '../../utils/tokenHighlights';
import styles from '../../styles/TokenInput.module.css';

/** One native input; recognized token bounds also act as inspection targets. */
export function TokenInput({ value, predictions, onChange, selected, onSelect }: {
  selected: number;
  onSelect: (index: number) => void;
  value: string;
  predictions: TokenLabel[];
  onChange: (value: string) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const field = useRef<HTMLDivElement>(null);
  const measure = useRef<HTMLSpanElement>(null);
  const highlights = useRef<HTMLDivElement>(null);
  const [editing, setEditing] = useState(true);
  const [pointerFocus, setPointerFocus] = useState(false);

  const segments = tokenHighlights(value, predictions);
  let predictionIndex = -1;
  const indexedSegments = segments.map(segment => ({
    ...segment, index: segment.label ? ++predictionIndex : -1,
  }));

  function edit(atEnd = false) {
    setEditing(true);
    input.current?.focus();

    if (atEnd) input.current?.setSelectionRange(value.length, value.length);
    syncCaret();
  }

  const groups: { kind: (typeof segments)[number]['kind']; tokens: typeof indexedSegments; text: string }[] = [];

  // Touching tokens of the same color (2 + am) share one outer border.
  // Whitespace still separates words such as "next Saturday" into two pills.
  for (const segment of indexedSegments) {
    const previous = groups.at(-1);

    if (segment.kind && previous?.kind === segment.kind) {
      previous.tokens.push(segment);
      previous.text += segment.text;
    } else {
      groups.push({ kind: segment.kind, tokens: [segment], text: segment.text });
    }
  }

  function chipAt(clientX: number, clientY: number) {
    return Array.from(highlights.current?.querySelectorAll<HTMLElement>('[data-token-index]') ?? []).find(element => {
      const rect = element.getBoundingClientRect();

      return clientX >= rect.left && clientX <= rect.right
        && clientY >= rect.top && clientY <= rect.bottom;
    });
  }

  function syncCaret() {
    const element = input.current;

    if (!element || !field.current || !measure.current) return;

    measure.current.textContent = value.slice(0, element.selectionStart ?? 0);

    const padding = Number.parseFloat(getComputedStyle(element).paddingLeft);
    let left = 1 + padding + measure.current.getBoundingClientRect().width - element.scrollLeft;
    let end = 0;

    // At a pill's outer edge, place the caret beyond its padding.
    // Inside a word, keep the real insertion position and leave the pill intact.
    for (const group of groups) {
      const start = end;
      end += group.text.length;

      if (!group.kind) continue;

      if (element.selectionStart === end && (end === value.length || /\s/.test(value[end]))) {
        left += 5;
        break;
      }

      if (element.selectionStart === start && (start === 0 || /\s/.test(value[start - 1]))) {
        left -= 5;
        break;
      }
    }
    const visible = document.activeElement === element
      && element.selectionStart === element.selectionEnd
      && left >= padding - 5 && left <= element.clientWidth - padding + 6;

    field.current.style.setProperty('--caret-x', `${left}px`);
    field.current.toggleAttribute('data-caret', visible);
  }

  function syncScroll() {
    if (input.current && highlights.current) {
      highlights.current.style.transform = `translateX(${-input.current.scrollLeft}px)`;
    }

    syncCaret();
  }

  useLayoutEffect(syncScroll, [value, predictions]);

  useLayoutEffect(() => {
    const observer = new ResizeObserver(syncScroll);

    if (input.current) observer.observe(input.current);

    return () => observer.disconnect();
  }, [value]);

  return (
    <>
      <ul className={styles.legend} aria-label="Token colors">
        {(['date', 'time', 'meridiem', 'direction', 'quantity', 'unit', 'connector'] as const).map(kind => (
          <li key={kind}>
            <span className={`${styles.swatch} ${styles[kind]}`} aria-hidden="true" />
            {kind === 'meridiem' ? 'AM/PM' : kind}
          </li>
        ))}
      </ul>
      <div ref={field} className={styles.field} data-pointer-focus={pointerFocus || undefined} data-inspecting={!editing || undefined}>
        <div className={styles.overlay} aria-hidden="true">
          <div className={styles.clip}>
            <div ref={highlights} className={styles.highlights}>
              {groups.map((group, index) => group.kind ? (
                <mark
                  key={index}
                  className={styles[group.kind]}
                  data-tight-left={index > 0 && !/\s$/.test(groups[index - 1].text) || undefined}
                  data-tight-right={index + 1 < groups.length && !/^\s/.test(groups[index + 1].text) || undefined}
                >
                  {group.tokens.map((token, tokenIndex) => (
                    <span key={tokenIndex} data-token-index={token.index} data-selected={!editing && selected === token.index || undefined} data-token-label={token.label}>{token.text}</span>
                  ))}
                </mark>
              ) : <span key={index}>{group.text}</span>)}
            </div>
          </div>
        </div>
        <div className={`${styles.overlay} ${styles.measure}`} aria-hidden="true">
          <span ref={measure} />
        </div>
        <span className={styles.caret} aria-hidden="true" />
        <input
          ref={input}
          className={styles.input}
          aria-label="Date or time expression"
          placeholder="e.g. Tomorrow at 3pm"
          value={value}
          onChange={event => onChange(event.target.value)}
          onScroll={syncScroll}
          onPointerDown={event => {
            setPointerFocus(true);

            if (chipAt(event.clientX, event.clientY)) {
              event.preventDefault();
              field.current?.removeAttribute('data-caret');
            }
          }}
          onPointerMove={event => {
            event.currentTarget.style.cursor = chipAt(event.clientX, event.clientY) ? 'pointer' : 'text';
          }}
          onClick={event => {
            if (event.detail > 1) { edit(); return; }

            const chip = chipAt(event.clientX, event.clientY);

            if (chip) {
              onSelect(Number(chip.dataset.tokenIndex));
              setEditing(false);
              input.current?.blur();
            } else {
              edit(true);
            }
          }}
          onDoubleClick={() => edit()}
          onFocus={() => { setEditing(true); syncCaret(); }}
          onSelect={syncCaret}
          onKeyUp={syncCaret}
          onKeyDown={event => {
            if (event.key === 'Enter' && !event.nativeEvent.isComposing) {
              event.preventDefault();
              setEditing(false);
              input.current?.blur();
            }
          }}
          onBlur={() => {
            setPointerFocus(false);
            field.current?.removeAttribute('data-caret');
          }}
          autoComplete="off"
          spellCheck={false}
        />
      </div>
    </>
  );
}
