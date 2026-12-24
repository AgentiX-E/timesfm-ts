import { defineConfig, type Plugin } from 'vitest/config';
import { resolve } from 'path';

/**
 * Vite plugin that rewrites `.js` import specifiers to `.ts` so that Vite
 * can resolve ESM-style source imports to the actual TypeScript files.
 */
function tsRewritePlugin(): Plugin {
  return {
    name: 'ts-rewrite',
    enforce: 'pre',
    async resolveId(source, importer, options) {
      if (!importer) return null;
      if (source.endsWith('.js')) {
        const tsPath = source.slice(0, -3) + '.ts';
        const resolved = await this.resolve(tsPath, importer, { ...options, skipSelf: true });
        if (resolved) return resolved;
      }
      if (!source.includes('.') && !source.startsWith('@') && !source.includes('/')) {
        const tsPath = source + '.ts';
        const resolved = await this.resolve(tsPath, importer, { ...options, skipSelf: true });
        if (resolved) return resolved;
      }
      return null;
    },
  };
}

export default defineConfig({
  plugins: [tsRewritePlugin()],
  resolve: {
    alias: {
      '@agentix-e/timesfm-core/benchmarks': resolve(
        __dirname,
        'packages/timesfm-core/src/benchmarks/index.ts',
      ),
      '@agentix-e/timesfm-core/browser': resolve(__dirname, 'packages/timesfm-core/src/browser.ts'),
      '@agentix-e/timesfm-core/xreg': resolve(__dirname, 'packages/timesfm-core/src/xreg/index.ts'),
      '@agentix-e/timesfm-core/hierarchical': resolve(
        __dirname,
        'packages/timesfm-core/src/hierarchical/index.ts',
      ),
      '@agentix-e/timesfm-core/multivariate': resolve(
        __dirname,
        'packages/timesfm-core/src/multivariate/index.ts',
      ),
      '@agentix-e/timesfm-core': resolve(__dirname, 'packages/timesfm-core/src/index.ts'),
      '@agentix-e/timesfm-node': resolve(__dirname, 'packages/timesfm-node/src/index.ts'),
      '@agentix-e/timesfm-web': resolve(__dirname, 'packages/timesfm-web/src/index.ts'),
    },
  },
  test: {
    globals: true,
    environment: 'node',
    globalSetup: ['./vitest.globalSetup.ts'],
    include: ['packages/*/test/**/*.test.ts'],
    // Single worker for real 928.5 MB model — avoids OOM from parallel loading
    pool: 'forks',
    maxWorkers: 1,
    fileParallelism: false,
    // Longer timeout: real model takes ~2s to load + inference time
    testTimeout: 120000,
    hookTimeout: 120000,
    // ─── Coverage ───────────────────────────────────────────────────────────
    //
    // Target: ≥95% across all metrics (lines, branches, functions, statements).
    // Every runtime source file is measured; the exclusion list is minimal and
    // limited to files with no testable logic of their own:
    //
    //   • packages/*/src/index.ts            — barrel re-exports only
    //   • packages/timesfm-cli/src/cli.ts    — Commander/stdio entry point
    //   • packages/timesfm-core/src/types/   — .d.ts declarations (no runtime)
    //   • packages/timesfm-core/src/types.ts — type aliases/interfaces only
    //   • nested type-only modules (hierarchical/multivariate/benchmarks types.ts)
    //   • nested barrel re-exports (core subpaths, node/web benchmarks.ts)
    //
    // Modules that used to be excluded (node-engine, model-downloader,
    // xreg-engine, hierarchical, web-engine, model-loader) are now measured
    // directly and verified by their real-model / real-WASM test suites.
    //
    // Local ↔ CI parity: both environments use the identical vitest.config.ts
    // and VITEST_SKIP_ONNX_TESTS env var to gate model-dependent test suites.
    coverage: {
      provider: 'v8',
      include: [
        'packages/timesfm-core/src/**/*.ts',
        'packages/timesfm-node/src/**/*.ts',
        'packages/timesfm-web/src/**/*.ts',
        'packages/timesfm-cli/src/**/*.ts',
      ],
      exclude: [
        'packages/*/src/index.ts', // barrel re-exports only — no runtime logic
        'packages/timesfm-core/src/browser.ts', // browser-safe barrel re-exports only
        'packages/timesfm-cli/src/cli.ts', // Commander/stdio entry point
        'packages/timesfm-core/src/types/', // .d.ts type declarations only
        'packages/timesfm-core/src/types.ts', // type aliases/interfaces only
        'packages/timesfm-core/src/*/index.ts', // nested barrel re-exports only
        'packages/timesfm-core/src/hierarchical/types.ts', // type aliases only
        'packages/timesfm-core/src/multivariate/types.ts', // type aliases only
        'packages/timesfm-core/src/benchmarks/types.ts', // type aliases only
        'packages/timesfm-node/src/benchmarks.ts', // subpath barrel re-export
        'packages/timesfm-web/src/benchmarks.ts', // subpath barrel re-export
      ],
      reporter: ['text', 'json', 'json-summary', 'html', 'lcov'],
      thresholds: {
        lines: 95,
        functions: 95,
        branches: 95,
        statements: 95,
      },
      reportsDirectory: './coverage',
    },
  },
});
