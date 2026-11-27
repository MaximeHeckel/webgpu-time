import { useEffect, useState } from 'react';
import type { InferenceTrace } from '../../gpu/readInferenceTrace';

export type DiagramSnapshot = {
  trace: InferenceTrace | null;
  selectedToken: number;
};

export function useTokenTransition(
  trace: InferenceTrace | null,
  selectedToken: number,
) {
  const [state, setState] = useState<{
    current: DiagramSnapshot;
    previous: DiagramSnapshot | null;
    revision: number;
  }>(() => ({
    current: { trace, selectedToken },
    previous: null,
    revision: 0,
  }));

  // Capture the outgoing state before rendering the new token. Its particles
  // retain their own coordinates, colors and animation timeline during handover.
  if (
    state.current.trace !== trace ||
    state.current.selectedToken !== selectedToken
  ) {
    setState({
      current: { trace, selectedToken },
      previous: trace && state.current.trace === trace ? state.current : null,
      revision: state.revision + 1,
    });
  }

  useEffect(() => {
    if (!state.previous) {
      return;
    }

    const timer = window.setTimeout(() => {
      setState((current) =>
        current.revision === state.revision
          ? { ...current, previous: null }
          : current,
      );
    }, 280);

    return () => window.clearTimeout(timer);
  }, [state.revision, state.previous]);

  return state;
}
