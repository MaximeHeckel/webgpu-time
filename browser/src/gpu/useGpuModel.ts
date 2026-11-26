import { useEffect, useRef, useState } from 'react';
import { loadWeights } from '../model/loadWeights';
import { initializeGpu } from './initializeGpu';
import type { GpuModel } from './initializeGpu';

/** Own GPU resources for the component lifetime, including React Fast Refresh. */
export function useGpuModel() {
  const model = useRef<GpuModel | null>(null);
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    let resources: GpuModel | null = null;

    setStatus('loading');
    setError(null);

    function fail(message: string) {
      if (!active) return;

      model.current = null;
      setError(message);
      setStatus('error');
    }

    async function start() {
      try {
        const weights = await loadWeights(controller.signal);

        if (!active) return;

        resources = await initializeGpu(weights, fail);

        // Cleanup may happen while the asynchronous device request is pending.
        if (!active) {
          resources.dispose();
          return;
        }

        model.current = resources;
        setStatus('ready');
      } catch (cause) {
        fail(cause instanceof Error ? cause.message : 'Could not initialize WebGPU.');
      }
    }

    void start();

    return () => {
      active = false;
      controller.abort();
      resources?.dispose();
      model.current = null;
    };
  }, []);

  return { model, status, error };
}
