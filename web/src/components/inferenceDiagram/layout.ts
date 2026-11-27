export const DIAGRAM_VIEW_BOX = '100 42 880 958';

export const COLUMNS = {
  feature: 115,
  embedding: 300,
  context: 550,
  output: 760,
} as const;

export const NODE_RADIUS = 8;
export const CONNECTION_GAP = 4;

export function featureY(index: number) {
  return 462 + index * 72;
}

export function vectorY(index: number) {
  return 112 + index * 36;
}

export function outputY(index: number) {
  return 230 + index * 60;
}
