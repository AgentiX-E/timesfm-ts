import { defineConfig } from 'vitest/config';

/**
 * End-to-end browser configuration — runs Playwright/Chromium tests that
 * exercise the built `@agentix-e/timesfm-web` bundle with onnxruntime-web
 * WASM in a real browser. Kept separate from the unit/integration configs
 * because it requires Chromium and a prior `pnpm build`.
 */
export default defineConfig({
  test: {
    globals: true,
    environment: 'node',
    include: ['packages/*/test-e2e/**/*.test.ts'],
    pool: 'forks',
    maxWorkers: 1,
    fileParallelism: false,
    testTimeout: 120000,
    hookTimeout: 120000,
  },
});
