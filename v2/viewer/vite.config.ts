/// <reference types="vitest/config" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// base './' keeps the build relocatable: the page, the engine module and the ruleset are static files.
export default defineConfig({
  base: './',
  plugins: [react()],
  server: { port: 5183, strictPort: true },
  preview: { port: 5184, strictPort: true },
  // Two pages: index.html for the lane, rift.html for the full map.
  build: { outDir: 'dist', sourcemap: false, rollupOptions: { input: ['index.html', 'rift.html'] } },
  test: { environment: 'node', include: ['src/**/*.test.ts'] },
});
