import { describe, it, expect, afterEach } from 'vitest';
import * as http from 'node:http';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { createHash } from 'node:crypto';
import { ChecksumMismatchError, DownloadError } from '@agentix-e/timesfm-core';
import {
  CHRONOS2_DEFAULT_MODEL_BYTES,
  CHRONOS2_DEFAULT_MODEL_SHA256,
  CHRONOS2_DEFAULT_MODEL_URL,
  defaultChronos2ModelPath,
  downloadChronos2Model,
} from '../src/chronos2-downloader';

const PAYLOAD = Buffer.alloc(32 * 1024, 7);
const PAYLOAD_SHA = createHash('sha256').update(PAYLOAD).digest('hex');

interface TestServer {
  url: string;
  hits: () => number;
  close: () => Promise<void>;
}

const openServers: TestServer[] = [];
const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-chronos2-dl-'));
  tempDirs.push(dir);
  return dir;
}

async function startServer(
  handler: (req: http.IncomingMessage, res: http.ServerResponse, hit: number) => void,
): Promise<TestServer> {
  let hitCount = 0;
  const server = http.createServer((req, res) => {
    hitCount += 1;
    handler(req, res, hitCount);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('unexpected server address');
  const url = `http://127.0.0.1:${address.port}/model.onnx`;
  const testServer: TestServer = {
    url,
    hits: () => hitCount,
    close: () =>
      new Promise<void>((resolve, reject) => {
        server.close((error) => (error ? reject(error) : resolve()));
      }),
  };
  openServers.push(testServer);
  return testServer;
}

afterEach(async () => {
  while (openServers.length > 0) {
    const server = openServers.pop()!;
    await server.close();
  }
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('Chronos-2 model downloader', () => {
  it('exports the pinned fp32 model metadata', () => {
    expect(CHRONOS2_DEFAULT_MODEL_URL).toBe(
      'https://huggingface.co/OpenSTEF/chronos-2-onnx/resolve/main/chronos-2.onnx',
    );
    expect(CHRONOS2_DEFAULT_MODEL_SHA256).toBe(
      '753116fbb02e99278650fa685bd419529cda0e446961f836014f1ac9588b9627',
    );
    expect(CHRONOS2_DEFAULT_MODEL_BYTES).toBe(478_545_310);
  });

  it('resolves the default cache path from XDG_CACHE_HOME and home directory', () => {
    const previous = process.env.XDG_CACHE_HOME;
    const dir = makeTempDir();
    process.env.XDG_CACHE_HOME = dir;
    try {
      expect(defaultChronos2ModelPath()).toBe(path.join(dir, 'timesfm-ts', 'chronos-2.onnx'));
      delete process.env.XDG_CACHE_HOME;
      expect(defaultChronos2ModelPath()).toBe(
        path.join(os.homedir(), '.cache', 'timesfm-ts', 'chronos-2.onnx'),
      );
    } finally {
      if (previous === undefined) delete process.env.XDG_CACHE_HOME;
      else process.env.XDG_CACHE_HOME = previous;
    }
  });

  it('downloads to the configured cache directory when outputPath is omitted', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    });
    const dir = makeTempDir();
    const previous = process.env.XDG_CACHE_HOME;
    process.env.XDG_CACHE_HOME = dir;
    try {
      const result = await downloadChronos2Model({
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
      });
      expect(result).toBe(path.join(dir, 'timesfm-ts', 'chronos-2.onnx'));
      expect(fs.readFileSync(result).equals(PAYLOAD)).toBe(true);
    } finally {
      if (previous === undefined) delete process.env.XDG_CACHE_HOME;
      else process.env.XDG_CACHE_HOME = previous;
    }
  });

  it('uses default checksum and byte-size expectations when omitted', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    let caught: unknown;
    try {
      await downloadChronos2Model({ outputPath, url: server.url, maxAttempts: 1 });
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(ChecksumMismatchError);
    expect((caught as Error).message).toContain(CHRONOS2_DEFAULT_MODEL_SHA256);

    let sizeError: unknown;
    try {
      await downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        maxAttempts: 1,
      });
    } catch (error) {
      sizeError = error;
    }
    expect(sizeError).toBeInstanceOf(ChecksumMismatchError);
    expect((sizeError as Error).message).toContain(
      `expected ${CHRONOS2_DEFAULT_MODEL_BYTES} bytes`,
    );
  });

  it('downloads, verifies and caches the model', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.setHeader('Content-Length', String(PAYLOAD.length));
      res.end(PAYLOAD);
    });
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'nested', 'chronos-2.onnx');
    const progress: Array<[number, number | null]> = [];
    const logs: string[] = [];

    const result = await downloadChronos2Model({
      outputPath,
      url: server.url,
      sha256: PAYLOAD_SHA.toUpperCase(),
      expectedBytes: PAYLOAD.length,
      onProgress: (received, total) => progress.push([received, total]),
      log: (message) => logs.push(message),
    });

    expect(result).toBe(outputPath);
    expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
    expect(fs.existsSync(`${outputPath}.partial`)).toBe(false);
    expect(progress.at(-1)).toEqual([PAYLOAD.length, PAYLOAD.length]);
    expect(logs.some((line) => line.includes('Downloaded Chronos-2 model'))).toBe(true);
    expect(server.hits()).toBe(1);

    // Second call must reuse the verified cache without any HTTP request.
    const cachedLogs: string[] = [];
    const cached = await downloadChronos2Model({
      outputPath,
      url: server.url,
      sha256: PAYLOAD_SHA,
      expectedBytes: PAYLOAD.length,
      log: (message) => cachedLogs.push(message),
    });
    expect(cached).toBe(outputPath);
    expect(server.hits()).toBe(1);
    expect(cachedLogs.some((line) => line.includes('Using cached Chronos-2 model'))).toBe(true);
  });

  it('reports an unknown total size when content-length is absent', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.setHeader('Transfer-Encoding', 'chunked');
      res.write(PAYLOAD.subarray(0, 1024));
      res.end(PAYLOAD.subarray(1024));
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    const totals: Array<number | null> = [];
    await downloadChronos2Model({
      outputPath,
      url: server.url,
      sha256: PAYLOAD_SHA,
      expectedBytes: null,
      onProgress: (_received, total) => totals.push(total),
      log: () => {},
    });
    expect(totals.length).toBeGreaterThan(0);
    expect(totals.every((total) => total === null)).toBe(true);
    expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
  });

  it('re-downloads when force is set even with a valid cache', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    const base = {
      outputPath,
      url: server.url,
      sha256: PAYLOAD_SHA,
      expectedBytes: PAYLOAD.length,
    };
    await downloadChronos2Model(base);
    expect(server.hits()).toBe(1);
    await downloadChronos2Model({ ...base, force: true });
    expect(server.hits()).toBe(2);
  });

  it('re-downloads when the cached file is corrupted', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    fs.writeFileSync(outputPath, 'corrupted');
    const logs: string[] = [];
    await downloadChronos2Model({
      outputPath,
      url: server.url,
      sha256: PAYLOAD_SHA,
      expectedBytes: PAYLOAD.length,
      log: (message) => logs.push(message),
    });
    expect(server.hits()).toBe(1);
    expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
    expect(logs.some((line) => line.includes('failed checksum verification'))).toBe(true);
  });

  it('rejects checksum mismatches and removes the partial file', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    await expect(
      downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: '0'.repeat(64),
        expectedBytes: PAYLOAD.length,
        log: () => {},
      }),
    ).rejects.toBeInstanceOf(ChecksumMismatchError);
    expect(fs.existsSync(outputPath)).toBe(false);
    expect(fs.existsSync(`${outputPath}.partial`)).toBe(false);
    // Checksum failures are deterministic and must not be retried.
    expect(server.hits()).toBe(1);
  });

  it('rejects size mismatches after checksum verification', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    await expect(
      downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length + 1,
      }),
    ).rejects.toThrow(/size mismatch/);
    expect(fs.existsSync(outputPath)).toBe(false);
    expect(fs.existsSync(`${outputPath}.partial`)).toBe(false);
  });

  it('retries transient HTTP failures until success', async () => {
    const server = await startServer((_req, res, hit) => {
      if (hit === 1) {
        res.statusCode = 503;
        res.end('unavailable');
        return;
      }
      res.statusCode = 200;
      res.end(PAYLOAD);
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    const logs: string[] = [];
    await downloadChronos2Model({
      outputPath,
      url: server.url,
      sha256: PAYLOAD_SHA,
      expectedBytes: PAYLOAD.length,
      maxAttempts: 2,
      retryDelayMs: 0,
      log: (message) => logs.push(message),
    });
    expect(server.hits()).toBe(2);
    expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
    expect(logs.some((line) => line.includes('attempt 1/2 failed'))).toBe(true);
  });

  it('fails after exhausting retries on HTTP errors', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 500;
      res.end('server error');
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    const logs: string[] = [];
    let caught: unknown;
    try {
      await downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
        maxAttempts: 3,
        retryDelayMs: 1,
        log: (message) => logs.push(message),
      });
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(DownloadError);
    expect((caught as DownloadError).httpStatus).toBe(500);
    expect((caught as Error).message).toContain('HTTP 500');
    expect(server.hits()).toBe(3);
    expect(logs.filter((line) => line.includes('failed'))).toHaveLength(2);
    expect(fs.existsSync(outputPath)).toBe(false);
  });

  it('rejects empty response bodies', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 204;
      res.end();
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    let caught: unknown;
    try {
      await downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
        maxAttempts: 1,
      });
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(DownloadError);
    expect((caught as DownloadError).httpStatus).toBe(204);
    expect((caught as Error).message).toContain('response body is empty');
  });

  it('wraps network failures in DownloadError after retries', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    });
    const url = server.url;
    await server.close();
    openServers.pop();

    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    const logs: string[] = [];
    let caught: unknown;
    try {
      await downloadChronos2Model({
        outputPath,
        url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
        maxAttempts: 2,
        retryDelayMs: 0,
        log: (message) => logs.push(message),
      });
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(DownloadError);
    expect((caught as DownloadError).httpStatus).toBe(0);
    expect((caught as Error).message).toContain('after 2 attempt(s)');
    expect(logs.length).toBeGreaterThan(0);
  });

  it('uses the default no-op logger and options', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    await downloadChronos2Model({
      outputPath,
      url: server.url,
      sha256: PAYLOAD_SHA,
      expectedBytes: PAYLOAD.length,
    });
    expect(fs.existsSync(outputPath)).toBe(true);
  });
});
