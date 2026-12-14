# Viewer v0

The viewer for the V2 lane simulator (roadmap stage S1). It runs the C++ engine in the browser as WebAssembly. No
server simulates anything: the page, the engine module and the ruleset are static files.

## Commands

Run these in `v2/viewer`. The engine module must be built first (`wasm-release` preset, see `docs/v2/walkthroughs`).

```bash
npm install
npm run sync         # copy lanesim.wasm and v2/data/ruleset.toml into public/ (dev, build and test do this first)
npm run dev          # the page on http://localhost:5183
npm run build        # typecheck, then build into dist/
npm test             # vitest: the real engine module under Node, the loop, the camera
npm run preview      # serve dist/ on http://localhost:5184
npm run check:page   # headless Edge walks the served page and writes screenshots to runs/v2/s1/viewer/
```

`sync` reads the build root from `LANESIM_BUILD_ROOT` and falls back to `~/.cache/lanesim-build/engine`.

## Links

`?tick=N` runs N ticks before the first frame. `&paused=1` starts paused. `&view=lane` or `&view=mid` picks the
camera. `&theme=light` or `&theme=dark` overrides the system's colour scheme.

## Layout

| File | Role |
|---|---|
| `src/engine.ts` | Typed wrapper over the C interface in `v2/bindings/wasm/exports.cpp` |
| `src/sim.ts` | The loop: fixed timestep, accumulator, speeds, stepping, replays, the place tool's rules |
| `src/interpolate.ts` | Positions between two ticks, keyed by team and serial |
| `src/camera.ts` | Camera arithmetic: fit, zoom around a point, clamp, distance marks |
| `src/scene.ts` | The canvas renderer and pointer input, for the main view and the overview strip |
| `src/App.tsx`, `src/ui/` | Controls and readouts |
| `scripts/sync.mjs` | Copies the engine module and the ruleset into `public/` |
| `scripts/check-page.mjs` | Drives the real page over the DevTools protocol |
