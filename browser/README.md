# GPU Time Repro browser

```sh
pnpm install --frozen-lockfile
pnpm dev
```

Vite serves the React app with Fast Refresh and CSS hot updates. Edit `src/App.tsx` and `src/App.module.css`; local React state is preserved for compatible component edits.

```sh
pnpm build
pnpm preview
```

The build runs TypeScript checking first. This is the input shell only: the blank output area is reserved for inference results. The app loads exported weights and initializes WebGPU at startup. Shaders, inference, and date resolution are not implemented yet.

`src/tokens.css` copies only used tokens from the blog's light/dark themes and radius/font scales. Colors follow the system theme. No extra UI library or remote font is required.


## WebGPU, step 1

Read these files in order:

1. `src/model/loadWeights.ts`: fetch `weights.json`, validate the encoder/model contract, and convert tensor arrays to Float32Array. The build emits JSON as a separate asset.
2. `src/gpu/initializeGpu.ts`: request an adapter/device, allocate one storage buffer per tensor, copy weights through mapped memory, and unmap the buffers. Handles initialization errors, device loss, and explicit disposal.
3. `src/gpu/useGpuModel.ts`: start loading once per component lifetime and clean up on unmount/Fast Refresh. Aborts unfinished fetches and disposes devices that finish initializing after cleanup.

`App.tsx` calls the hook. Successful startup leaves the minimal UI unchanged; errors appear beneath the input. The main element's `data-gpu-status` exposes `loading`, `ready`, or `error` for development inspection. A ready state means weights are uploaded, not that inference has run. No CPU fallback is implemented. A lost device requires reloading the page.

```sh
node --test tests/loadWeights.test.mjs
pnpm build
```

Verified in a live browser: startup reached `ready` without console warnings/errors. The format checks verify float32 conversion and rejection of incompatible metadata, shapes, label mappings, and invalid values. GPU numerical parity awaits the inference implementation.
