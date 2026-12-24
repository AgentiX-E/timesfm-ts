/**
 * Real-browser E2E tests for the Web axis.
 *
 * The built `@agentix-e/timesfm-web` package (browser-safe core entry +
 * web engine + model loader) is bundled with esbuild for `platform: browser`
 * and executed inside headless Chromium via Playwright. onnxruntime-web runs
 * its WASM backend in the browser against a tiny deterministic ONNX fixture
 * whose outputs equal the last normalized input value (a naive forecaster),
 * so the tests verify the complete pipeline — preprocessing, tokenization,
 * ONNX session creation, output extraction, RevIN reversal and quantile
 * postprocessing — with exact numeric assertions.
 *
 * Set `TIMESFM_WEB_E2E_MODEL` to also load the full TimesFM 2.5 ONNX model
 * in Chromium (slow; used locally / on demand).
 */

import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import * as http from 'node:http';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { chromium, type Browser, type Page } from 'playwright';
import { build as esbuild } from 'esbuild';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');
const WEB_DIST = path.join(ROOT, 'packages/timesfm-web/dist');
const CORE_DIST = path.join(ROOT, 'packages/timesfm-core/dist');
const FIXTURE_MODEL = path.join(ROOT, 'packages/timesfm-web/test/fixtures/tiny-timesfm.onnx');
const CHRONOS3_FIXTURE = path.join(ROOT, 'packages/timesfm-web/test/fixtures/tiny-chronos3.onnx');
const CHRONOS2_FIXTURE = path.join(ROOT, 'packages/timesfm-web/test/fixtures/tiny-chronos2.onnx');
const FULL_MODEL = process.env.TIMESFM_WEB_E2E_MODEL ?? '';

const requireFromWeb = createRequire(path.join(ROOT, 'packages/timesfm-web/package.json'));
const ORT_DIST = path.dirname(requireFromWeb.resolve('onnxruntime-web'));
const ML_MATRIX_DIST = path.dirname(
  createRequire(path.join(ROOT, 'packages/timesfm-core/package.json')).resolve('ml-matrix'),
);

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.json': 'application/json',
};

const FULL_MODEL_BYTES = fs.statSync(FIXTURE_MODEL).size;

interface E2EBundle {
  page: Page;
  server: http.Server;
  browser: Browser;
  url: string;
  close(): Promise<void>;
}

async function bundleHarness(): Promise<string> {
  if (
    !fs.existsSync(path.join(WEB_DIST, 'index.js')) ||
    !fs.existsSync(path.join(CORE_DIST, 'browser.js'))
  ) {
    throw new Error('Build artifacts missing; run `pnpm build` before the browser E2E suite.');
  }
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-web-e2e-'));
  const outfile = path.join(outDir, 'harness.js');
  await esbuild({
    entryPoints: [path.join(HERE, 'harness.js')],
    bundle: true,
    format: 'esm',
    platform: 'browser',
    target: ['chrome110'],
    outfile,
    external: ['onnxruntime-web'],
    alias: {
      '@agentix-e/timesfm-core/browser': path.join(CORE_DIST, 'browser.js'),
      '@agentix-e/timesfm-web': path.join(WEB_DIST, 'index.js'),
    },
    define: { 'process.env.NODE_ENV': '"production"' },
    logLevel: 'silent',
  });
  return outfile;
}

function sendWithIsolationHeaders(
  res: http.ServerResponse,
  status: number,
  headers: Record<string, string | number>,
): void {
  res.writeHead(status, {
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
    ...headers,
  });
}

function startServer(bundlePath: string): Promise<{ server: http.Server; url: string }> {
  const html = `<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <title>TimesFM Web E2E</title>
    <script type="importmap">
      { "imports": { "onnxruntime-web": "/vendor/ort/ort.min.mjs" } }
    </script>
  </head>
  <body>
    <script type="module" src="/harness.js"></script>
  </body>
</html>`;
  const server = http.createServer((req, res) => {
    const url = new URL(req.url ?? '/', 'http://127.0.0.1');
    const sendFile = (filePath: string): void => {
      if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
        sendWithIsolationHeaders(res, 404, { 'Content-Type': 'text/plain' });
        res.end('not found');
        return;
      }
      const headers: Record<string, string | number> = {
        'Content-Type': MIME[path.extname(filePath)] ?? 'application/octet-stream',
        'Content-Length': fs.statSync(filePath).size,
      };
      sendWithIsolationHeaders(res, 200, headers);
      if (req.method === 'HEAD') {
        res.end();
        return;
      }
      fs.createReadStream(filePath).pipe(res);
    };
    if (url.pathname === '/' || url.pathname === '/index.html') {
      sendWithIsolationHeaders(res, 200, { 'Content-Type': MIME['.html']! });
      res.end(html);
      return;
    }
    if (url.pathname === '/harness.js') {
      sendFile(bundlePath);
      return;
    }
    if (url.pathname === '/models/tiny-timesfm.onnx') {
      sendFile(FIXTURE_MODEL);
      return;
    }
    if (url.pathname === '/models/tiny-chronos3.onnx') {
      sendFile(CHRONOS3_FIXTURE);
      return;
    }
    if (url.pathname === '/models/tiny-chronos2.onnx') {
      sendFile(CHRONOS2_FIXTURE);
      return;
    }
    if (url.pathname === '/models/full-timesfm.onnx' && FULL_MODEL) {
      sendFile(FULL_MODEL);
      return;
    }
    if (url.pathname === '/vendor/ml-matrix/matrix.mjs') {
      sendFile(path.join(ML_MATRIX_DIST, 'matrix.mjs'));
      return;
    }
    if (url.pathname.startsWith('/vendor/ort/')) {
      const name = path.basename(url.pathname);
      sendFile(path.join(ORT_DIST, name));
      return;
    }
    sendWithIsolationHeaders(res, 404, { 'Content-Type': 'text/plain' });
    res.end('not found');
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      resolve({ server, url: `http://127.0.0.1:${port}` });
    });
  });
}

async function launch(): Promise<E2EBundle> {
  const bundlePath = await bundleHarness();
  const { server, url } = await startServer(bundlePath);
  const browser = await chromium.launch({
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage'],
  });
  const context = await browser.newContext();
  const page = await context.newPage();
  const pageErrors: string[] = [];
  page.on('pageerror', (error) => pageErrors.push(String(error)));
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForFunction(
    () => (window as unknown as { __e2eReady?: boolean }).__e2eReady === true,
  );
  const originalClose = browser.close.bind(browser);
  return {
    page,
    server,
    browser,
    url,
    async close() {
      expect(pageErrors, `uncaught page errors: ${pageErrors.join('; ')}`).toEqual([]);
      await originalClose();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

interface RunResult {
  loadedBeforeDispose: boolean;
  loadedAfterDispose: boolean;
  loadMs: number;
  forecastMs: number;
  point: number[];
  quantiles: number[][];
  logs: string[];
  bufferInfo: {
    byteLength: number;
    sizeBytes: number;
    contentType: string;
    progressEvents: number;
    lastProgress: [number, number] | null;
  } | null;
  userAgent: string;
}

const INPUT = Float32Array.from({ length: 100 }, (_, i) => 10 + Math.sin(i / 5) * 3);
const LAST_INPUT = INPUT[INPUT.length - 1]!;

async function runInPage(e2e: E2EBundle, options: Record<string, unknown>): Promise<RunResult> {
  return e2e.page.evaluate(
    async (opts) =>
      (
        window as unknown as {
          __timesfmE2E: { run(options: unknown): Promise<RunResult> };
        }
      ).__timesfmE2E.run(opts),
    options,
  );
}

describe('TimesFM web browser E2E (Chromium + onnxruntime-web WASM)', () => {
  let e2e: E2EBundle;

  beforeAll(async () => {
    e2e = await launch();
  }, 120000);

  afterAll(async () => {
    if (e2e) await e2e.close();
  });

  it('exposes the browser-safe surface and reports runtime capabilities', async () => {
    const info = await e2e.page.evaluate(() =>
      (
        window as unknown as {
          __timesfmE2E: {
            inspectExports(): Promise<{
              hasModel: boolean;
              hasForecaster: boolean;
              hasChronos2: boolean;
              hasChronos3: boolean;
              hasOrchestration: boolean;
              hasLearnedRouter: boolean;
              isTimesFMError: boolean;
              webgpuAvailable: boolean;
              sharedMemory: boolean;
              crossOriginIsolated: boolean;
            }>;
          };
        }
      ).__timesfmE2E.inspectExports(),
    );
    expect(info.hasModel).toBe(true);
    expect(info.hasForecaster).toBe(true);
    expect(info.hasChronos2).toBe(true);
    expect(info.hasChronos3).toBe(true);
    expect(info.hasOrchestration).toBe(true);
    expect(info.hasLearnedRouter).toBe(true);
    expect(info.isTimesFMError).toBe(true);
    expect(info.crossOriginIsolated).toBe(true);
  });

  it('runs the full forecast pipeline with WASM in Chromium', async () => {
    const result = await runInPage(e2e, {
      modelUrl: '/models/tiny-timesfm.onnx',
      wasmPath: '/vendor/ort/',
      providers: ['wasm'],
      input: Array.from(INPUT),
      horizon: 24,
      maxContext: 256,
      maxHorizon: 128,
    });
    expect(result.loadedBeforeDispose).toBe(true);
    expect(result.point).toHaveLength(24);
    expect(result.quantiles).toHaveLength(10);
    for (const pathValues of result.quantiles) {
      expect(pathValues).toHaveLength(24);
      for (const value of pathValues) expect(Number.isFinite(value)).toBe(true);
    }
    // The tiny fixture repeats the last normalized input value across all
    // output channels, so the denormalized forecast equals the last context
    // value (naive forecaster) — verifying the whole numeric pipeline.
    for (const value of result.point) {
      expect(value).toBeCloseTo(LAST_INPUT, 5);
    }
    expect(result.quantiles[0]![0]!).toBeCloseTo(LAST_INPUT, 5);
    expect(result.logs.some((line) => line.includes('Loaded model with wasm'))).toBe(true);
    expect(result.userAgent).toContain('Chrome');
  });

  it('auto-regresses beyond one output patch in the browser', async () => {
    const result = await runInPage(e2e, {
      modelUrl: '/models/tiny-timesfm.onnx',
      wasmPath: '/vendor/ort/',
      providers: ['wasm'],
      input: Array.from(INPUT),
      horizon: 200,
      maxContext: 256,
      maxHorizon: 256,
    });
    expect(result.point).toHaveLength(200);
    for (const value of result.point) {
      expect(Number.isFinite(value)).toBe(true);
      expect(value).toBeCloseTo(LAST_INPUT, 5);
    }
  });

  it('is deterministic across repeated browser runs', async () => {
    const opts = {
      modelUrl: '/models/tiny-timesfm.onnx',
      wasmPath: '/vendor/ort/',
      providers: ['wasm'],
      input: Array.from(INPUT),
      horizon: 24,
      maxContext: 256,
      maxHorizon: 128,
    };
    const first = await runInPage(e2e, opts);
    const second = await runInPage(e2e, opts);
    expect(second.point).toEqual(first.point);
    expect(second.quantiles).toEqual(first.quantiles);
  });

  it('propagates context changes into the forecast', async () => {
    const inputA = new Array<number>(80).fill(3.5);
    const inputB = new Array<number>(80).fill(-7.25);
    const a = await runInPage(e2e, {
      modelUrl: '/models/tiny-timesfm.onnx',
      wasmPath: '/vendor/ort/',
      providers: ['wasm'],
      input: inputA,
      horizon: 16,
      maxContext: 256,
      maxHorizon: 128,
    });
    const b = await runInPage(e2e, {
      modelUrl: '/models/tiny-timesfm.onnx',
      wasmPath: '/vendor/ort/',
      providers: ['wasm'],
      input: inputB,
      horizon: 16,
      maxContext: 256,
      maxHorizon: 128,
    });
    expect(a.point[0]).toBeCloseTo(3.5, 5);
    expect(b.point[0]).toBeCloseTo(-7.25, 5);
    expect(a.point[0]).not.toBeCloseTo(b.point[0]!, 3);
  });

  it('preloads the model via loadModelFromUrl with progress and loads the buffer', async () => {
    const result = await runInPage(e2e, {
      modelUrl: '/models/tiny-timesfm.onnx',
      wasmPath: '/vendor/ort/',
      providers: ['wasm'],
      preload: 'buffer',
      input: Array.from(INPUT),
      horizon: 12,
      maxContext: 256,
      maxHorizon: 128,
    });
    expect(result.bufferInfo).not.toBeNull();
    expect(result.bufferInfo!.byteLength).toBe(FULL_MODEL_BYTES);
    expect(result.bufferInfo!.sizeBytes).toBe(FULL_MODEL_BYTES);
    expect(result.bufferInfo!.contentType).toContain('application/octet-stream');
    expect(result.bufferInfo!.progressEvents).toBeGreaterThan(0);
    expect(result.bufferInfo!.lastProgress).toEqual([FULL_MODEL_BYTES, FULL_MODEL_BYTES]);
    expect(result.point).toHaveLength(12);
    expect(result.point[0]).toBeCloseTo(LAST_INPUT, 5);
  });

  it('falls back across execution providers (webgpu -> wasm)', async () => {
    const result = await runInPage(e2e, {
      modelUrl: '/models/tiny-timesfm.onnx',
      wasmPath: '/vendor/ort/',
      providers: ['webgpu', 'wasm'],
      input: Array.from(INPUT),
      horizon: 12,
      maxContext: 256,
      maxHorizon: 128,
    });
    expect(result.point).toHaveLength(12);
    expect(result.point[0]).toBeCloseTo(LAST_INPUT, 5);
    expect(result.logs.some((line) => line.includes('Loaded model with'))).toBe(true);
  });

  it('surfaces InferenceError for invalid model bytes', async () => {
    const result = await e2e.page.evaluate(async () =>
      (
        window as unknown as {
          __timesfmE2E: {
            loadInvalidModel(options: Record<string, unknown>): Promise<{
              ok: boolean;
              name?: string;
              code?: string;
              message?: string;
              isTimesFMError?: boolean;
              logs: string[];
            }>;
          };
        }
      ).__timesfmE2E.loadInvalidModel({ wasmPath: '/vendor/ort/', providers: ['wasm'] }),
    );
    expect(result.ok).toBe(false);
    expect(result.name).toBe('InferenceError');
    expect(result.isTimesFMError).toBe(true);
    expect(result.code).toBe('ERR_INFERENCE_FAILED');
    expect(result.message).toContain('All execution providers failed');
    expect(result.logs.some((line) => line.startsWith('warn:'))).toBe(true);
  });

  it('runs Chronos-3 inference with the full enhancement pipeline in Chromium', async () => {
    const input = [5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5];
    const result = await e2e.page.evaluate(
      (options) =>
        (
          window as unknown as {
            __timesfmE2E: {
              runChronos3(options: Record<string, unknown>): Promise<{
                point: number[];
                quantiles: number[][];
                nativeMedian: number[];
                nativeLevels: number;
              }>;
            };
          }
        ).__timesfmE2E.runChronos3(options),
      { modelUrl: '/models/tiny-chronos3.onnx', wasmPath: '/vendor/ort/', input, horizon: 8 },
    );
    expect(result.nativeLevels).toBe(103);
    expect(result.point).toHaveLength(8);
    expect(result.quantiles).toHaveLength(10);
    for (const value of result.point) expect(value).toBeCloseTo(5.5, 4);
    for (const value of result.nativeMedian) expect(value).toBeCloseTo(5.5, 4);
    // Median native level has zero offset; quantile spread is preserved by
    // symmetric averaging and reduced to the standard grid.
    const q10 = result.quantiles[1]!;
    const q90 = result.quantiles[9]!;
    for (let h = 0; h < 8; h++) {
      expect(q90[h]!).toBeGreaterThan(q10[h]!);
    }
  });

  it('applies Chronos-3 trend differencing in Chromium', async () => {
    const input = Array.from({ length: 12 }, (_, i) => 10 + i);
    const run = (trendDifferencing: boolean) =>
      e2e.page.evaluate(
        (options) =>
          (
            window as unknown as {
              __timesfmE2E: {
                runChronos3(options: Record<string, unknown>): Promise<{ nativeMedian: number[] }>;
              };
            }
          ).__timesfmE2E.runChronos3(options),
        {
          modelUrl: '/models/tiny-chronos3.onnx',
          wasmPath: '/vendor/ort/',
          input,
          horizon: 4,
          trendDifferencing,
        },
      );
    const off = await run(false);
    const on = await run(true);
    expect(off.nativeMedian).toEqual([21, 21, 21, 21]);
    // Differencing forecast cumulates unit steps and averages with the level forecast.
    expect(on.nativeMedian[0]!).toBeCloseTo(21.5, 4);
    expect(on.nativeMedian[1]!).toBeCloseTo(22, 4);
    expect(on.nativeMedian[2]!).toBeCloseTo(22.5, 4);
    expect(on.nativeMedian[3]!).toBeCloseTo(23, 4);
  });

  it('runs Chronos-2 joint inference in Chromium', async () => {
    const input = Array.from({ length: 16 }, (_, i) => i + 1);
    const result = await e2e.page.evaluate(
      (options) =>
        (
          window as unknown as {
            __timesfmE2E: {
              runChronos2(options: Record<string, unknown>): Promise<{
                point: number[];
                quantiles: number[][];
                nativeMedian: number[];
                nativeLevels: number;
              }>;
            };
          }
        ).__timesfmE2E.runChronos2(options),
      { modelUrl: '/models/tiny-chronos2.onnx', wasmPath: '/vendor/ort/', input, horizon: 4 },
    );
    expect(result.nativeLevels).toBe(21);
    expect(result.point).toHaveLength(4);
    expect(result.quantiles).toHaveLength(10);
    for (const value of result.point) expect(value).toBeCloseTo(8.5, 4);
    for (const value of result.nativeMedian) expect(value).toBeCloseTo(8.5, 4);
    for (let h = 0; h < 4; h++) {
      expect(result.quantiles[9]![h]!).toBeGreaterThan(result.quantiles[1]![h]!);
    }
  });

  it('trains and serves a learned router with orchestration inside Chromium', async () => {
    const result = await e2e.page.evaluate(() =>
      (
        window as unknown as {
          __timesfmE2E: {
            runOrchestration(): Promise<{
              modelNames: string[];
              source: string;
              decisions: number;
              seriesDecisions: number;
              selectedModels: (string | null)[];
              recommendedWindows: number;
              featureCount: number;
              expectedFeatureCount: number;
              alpha: number;
              roundTripEqual: boolean;
            }>;
          };
        }
      ).__timesfmE2E.runOrchestration(),
    );
    expect(result.modelNames).toEqual(['naive', 'trend']);
    expect(result.source).toBe('learned');
    expect(result.decisions).toBe(2);
    expect(result.seriesDecisions).toBe(2);
    for (const model of result.selectedModels) {
      expect(['naive', 'trend']).toContain(model);
    }
    expect(result.recommendedWindows).toBe(2);
    expect(result.featureCount).toBe(result.expectedFeatureCount);
    expect(result.alpha).toBe(10);
    expect(result.roundTripEqual).toBe(true);
  });

  it.skipIf(!FULL_MODEL || !fs.existsSync(FULL_MODEL))(
    'loads the full TimesFM 2.5 model in Chromium and forecasts',
    async () => {
      const input = Float32Array.from({ length: 400 }, (_, i) => 20 + Math.sin(i / 12) * 10);
      const result = await runInPage(e2e, {
        modelUrl: '/models/full-timesfm.onnx',
        wasmPath: '/vendor/ort/',
        providers: ['wasm'],
        input: Array.from(input),
        horizon: 24,
        maxContext: 512,
        maxHorizon: 128,
      });
      expect(result.loadedBeforeDispose).toBe(true);
      expect(result.point).toHaveLength(24);
      for (const value of result.point) expect(Number.isFinite(value)).toBe(true);
      expect(result.logs.some((line) => line.includes('Loaded model with wasm'))).toBe(true);
    },
    300000,
  );
});
