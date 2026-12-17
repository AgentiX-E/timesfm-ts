import { defineConfig } from 'vitest/config';
import { resolve } from 'path';

export default defineConfig({
  resolve: {
    alias: {
      '@agentix-e/timesfm-core/benchmarks': resolve(
        __dirname,
        '../timesfm-core/src/benchmarks/index.ts',
      ),
      '@agentix-e/timesfm-core/xreg': resolve(__dirname, '../timesfm-core/src/xreg/index.ts'),
      '@agentix-e/timesfm-core/hierarchical': resolve(
        __dirname,
        '../timesfm-core/src/hierarchical/index.ts',
      ),
      '@agentix-e/timesfm-core/multivariate': resolve(
        __dirname,
        '../timesfm-core/src/multivariate/index.ts',
      ),
      '@agentix-e/timesfm-core': resolve(__dirname, '../timesfm-core/src/index.ts'),
    },
  },
  test: {
    globals: true,
    environment: 'node',
    testTimeout: 120000,
    hookTimeout: 120000,
  },
});
