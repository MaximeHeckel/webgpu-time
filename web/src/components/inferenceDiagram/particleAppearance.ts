import { CONNECTION_THRESHOLD } from './contributions';
import type { CSSProperties } from 'react';

type ParticleOptions = {
  edgeIndex: number;
  particle: number;
  output: boolean;
  emphasis: number;
  strength: number;
  dx: number;
  dy: number;
  length: number;
  duration: number;
  clusters: number;
};

/** Deterministic jitter preserves the stream across React renders. */
export function particleAppearance({
  edgeIndex: index,
  particle,
  output,
  emphasis,
  strength,
  dx,
  dy,
  length,
  duration,
  clusters,
}: ParticleOptions) {
  // Stable variation avoids reshuffling the stream on React renders.
  const noise = Math.sin((index + 1) * 127.1 + particle * 311.7) * 43758.5453;
  const seed = noise - Math.floor(noise);
  const width = output ? 4 + emphasis * 3 : 2 + emphasis * 2;
  const drift: Record<string, string> = {};

  // A narrow spread keeps the connection readable without lining every
  // particle up exactly. Offsets taper to zero at both endpoints.
  for (let step = 1; step < 20; step++) {
    const progress = step / 20;
    const envelope = Math.sin(Math.PI * progress);
    const wave = Math.sin(progress * Math.PI * 2 + seed * Math.PI * 2) * 0.8;
    const deviation = envelope * ((seed - 0.5) * width * 2 + wave);

    drift[`--flow-x-${step}`] =
      `${dx * progress - (dy / length) * deviation}px`;
    drift[`--flow-y-${step}`] =
      `${dy * progress + (dx / length) * deviation}px`;
  }

  const cluster = particle % clusters;
  const phaseNoise =
    Math.sin((index + 1) * 269.5 + particle * 183.3) * 43758.5453;
  const phaseSeed = phaseNoise - Math.floor(phaseNoise);
  const phase = ((cluster + 0.55 * phaseSeed) / clusters + index * 0.618) % 1;

  return {
    radius: 0.5 + emphasis * 0.9 + seed * 0.3,
    style: {
      '--travel-x': `${dx}px`,
      '--travel-y': `${dy}px`,
      ...drift,
      '--particle-opacity': output
        ? 0.45 + Math.sqrt(strength) * 0.5
        : 0.18 + Math.sqrt(emphasis) * 0.78,
      animationDuration: `${duration}s`,
      animationDelay: `${-duration * phase}s`,
    } as CSSProperties,
  };
}

export function particleCount({
  secondary,
  output,
  strength,
  length,
  emphasis,
}: {
  secondary: boolean;
  output: boolean;
  strength: number;
  length: number;
  emphasis: number;
}) {
  if (secondary || strength < CONNECTION_THRESHOLD) {
    return 0;
  }

  if (output) {
    const density = 0.25 + Math.pow(strength, 1.5) * 4;

    return Math.min(160, Math.ceil((length / 10) * density));
  }

  return Math.min(8, Math.ceil((length / 110) * (0.5 + emphasis)));
}
