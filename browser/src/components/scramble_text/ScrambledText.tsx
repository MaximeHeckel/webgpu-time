import { useEffect, useState } from 'react';
import styles from '../../styles/ScrambledText.module.css';

// Adapted from the blog's core/components/ScrambledText.tsx: the same character
// set and moving scramble window, without its Next.js/design-system dependencies.
const characters = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ@#$%&*+-./:;<=>?[]{}()';

function reveal(text: string, start: number, windowSize: number) {
  const done = text.slice(0, start);
  const scrambled = Array.from(text.slice(start, start + windowSize), character =>
    /\s/.test(character) ? character : characters[Math.floor(Math.random() * characters.length)]);

  return done + scrambled.join('');
}

export function ScrambledText({ children, windowSize = 10, speed = 1 }: {
  children: string;
  windowSize?: number;
  speed?: number;
}) {
  const [frame, setFrame] = useState({ text: '', value: '' });

  useEffect(() => {
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let timer: ReturnType<typeof setInterval> | undefined;

    function start() {
      clearInterval(timer);

      if (motion.matches || !children) {
        setFrame({ text: children, value: children });
        return;
      }

      let position = 0;

      setFrame({ text: children, value: reveal(children, position, windowSize) });
      timer = setInterval(() => {
        position++;
        setFrame({ text: children, value: reveal(children, position, windowSize) });

        if (position >= children.length) clearInterval(timer);
      }, 30 / Math.max(speed, 0.1));
    }

    start();
    motion.addEventListener('change', start);

    return () => {
      clearInterval(timer);
      motion.removeEventListener('change', start);
    };
  }, [children, windowSize, speed]);

  return (
    <span className={styles.root}>
      {/* Announce the final result once, not every scrambled frame. */}
      <span className={styles.accessible}>{children}</span>
      <span className={styles.reserve} aria-hidden="true">{children}</span>
      <span className={styles.animated} aria-hidden="true">
        {frame.text === children ? frame.value : ''}
      </span>
    </span>
  );
}
