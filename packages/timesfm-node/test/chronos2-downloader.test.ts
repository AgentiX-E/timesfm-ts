import { describe, it, expect, afterEach, vi } from 'vitest';
import * as http from 'node:http';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { createHash } from 'node:crypto';
import { execSync } from 'node:child_process';
import { ChecksumMismatchError, DownloadError } from '@agentix-e/timesfm-core';
import {
  CHRONOS2_DEFAULT_MODEL_BYTES,
  CHRONOS2_DEFAULT_MODEL_SHA256,
  CHRONOS2_DEFAULT_MODEL_URL,
  CHRONOS2_DESCRIPTOR_FILENAME,
  CHRONOS2_GITHUB_RELEASE_URL,
  CHRONOS2_HUGGINGFACE_URL,
  CHRONOS2_ONNX_FILENAME,
  CHRONOS2_RELEASE_ASSET,
  CHRONOS2_RELEASE_TAG,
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
  urlPath = '/model.onnx',
): Promise<TestServer> {
  let hitCount = 0;
  const server = http.createServer((req, res) => {
    hitCount += 1;
    handler(req, res, hitCount);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('unexpected server address');
  const url = `http://127.0.0.1:${address.port}${urlPath}`;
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

function createZipFromFiles(files: Record<string, Buffer | string>): Buffer {
  const dir = makeTempDir();
  for (const [name, content] of Object.entries(files)) {
    fs.writeFileSync(path.join(dir, name), content);
  }
  const zipPath = path.join(dir, 'bundle.zip');
  execSync(`cd "${dir}" && zip -q -r "${zipPath}" .`, { stdio: 'pipe' });
  return fs.readFileSync(zipPath);
}

function releaseZip(onnx: Buffer, descriptor?: Record<string, unknown> | null): Buffer {
  const files: Record<string, Buffer | string> = { [CHRONOS2_ONNX_FILENAME]: onnx };
  if (descriptor !== null) {
    files[CHRONOS2_DESCRIPTOR_FILENAME] = JSON.stringify(descriptor ?? {});
  }
  return createZipFromFiles(files);
}

function stagingArtifacts(dir: string): string[] {
  return fs
    .readdirSync(dir)
    .filter((name) => name.includes('.partial') || name.includes('.chronos2-extract-'));
}

function releaseDescriptor(onnx: Buffer, overrides: Record<string, unknown> = {}) {
  return {
    schema: 1,
    model: { family: 'chronos-2' },
    onnx: {
      sha256: createHash('sha256').update(onnx).digest('hex'),
      size_bytes: onnx.length,
      ...overrides,
    },
  };
}

describe('Chronos-2 sources and release archives', () => {
  it('handles an unparseable custom URL', async () => {
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    await expect(
      downloadChronos2Model({
        outputPath,
        source: 'custom',
        url: 'not a url',
        maxAttempts: 1,
        retryDelayMs: 0,
      }),
    ).rejects.toBeInstanceOf(DownloadError);
  });

  it('accepts a zip whose descriptor lacks optional onnx fields', async () => {
    const onnx = PAYLOAD;
    const zip = createZipFromFiles({
      [CHRONOS2_ONNX_FILENAME]: onnx,
      [CHRONOS2_DESCRIPTOR_FILENAME]: JSON.stringify({ schema: 1 }),
    });
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    }, '/chronos-2-onnx.zip');
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-2.onnx');
    try {
      await downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: onnx.length,
      });
      expect(fs.readFileSync(outputPath).equals(onnx)).toBe(true);
      expect(fs.existsSync(path.join(dir, CHRONOS2_DESCRIPTOR_FILENAME))).toBe(true);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('rejects unknown sources and custom sources without a URL', async () => {
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    await expect(
      downloadChronos2Model({
        outputPath,
        source: 'ftp' as 'auto',
      }),
    ).rejects.toThrow('Unknown Chronos-2 download source');

    await expect(downloadChronos2Model({ outputPath, source: 'custom' })).rejects.toThrow(
      'requires a URL',
    );
  });

  it('reads TIMESFM_CHRONOS2_DOWNLOAD_SOURCE when source is omitted', async () => {
    const previous = process.env.TIMESFM_CHRONOS2_DOWNLOAD_SOURCE;
    process.env.TIMESFM_CHRONOS2_DOWNLOAD_SOURCE = 'custom';
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    try {
      await expect(downloadChronos2Model({ outputPath })).rejects.toThrow('requires a URL');
    } finally {
      if (previous === undefined) delete process.env.TIMESFM_CHRONOS2_DOWNLOAD_SOURCE;
      else process.env.TIMESFM_CHRONOS2_DOWNLOAD_SOURCE = previous;
    }
  });

  it('selects the pinned GitHub release or Hugging Face URL per source', async () => {
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    try {
      fetchSpy.mockImplementation(async () => new Response('missing', { status: 404 }));
      await expect(
        downloadChronos2Model({
          outputPath,
          source: 'github',
          maxAttempts: 1,
          retryDelayMs: 0,
        }),
      ).rejects.toBeInstanceOf(DownloadError);
      expect(fetchSpy.mock.calls[0]?.[0]).toBe(CHRONOS2_GITHUB_RELEASE_URL);

      await expect(
        downloadChronos2Model({
          outputPath,
          source: 'huggingface',
          maxAttempts: 1,
          retryDelayMs: 0,
        }),
      ).rejects.toBeInstanceOf(DownloadError);
      expect(fetchSpy.mock.calls[1]?.[0]).toBe(CHRONOS2_HUGGINGFACE_URL);
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it('installs a zip release asset from a custom .zip URL and caches it', async () => {
    const onnx = PAYLOAD;
    const descriptor = releaseDescriptor(onnx);
    const zip = releaseZip(onnx, descriptor);
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.setHeader('Content-Length', String(zip.length));
      res.end(zip);
    }, '/chronos-2-onnx.zip');
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'nested', 'chronos-2.onnx');
    const logs: string[] = [];
    try {
      const result = await downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: onnx.length,
        log: (m) => logs.push(m),
      });
      expect(result).toBe(outputPath);
      expect(fs.readFileSync(outputPath).equals(onnx)).toBe(true);
      expect(stagingArtifacts(path.dirname(outputPath))).toEqual([]);
      expect(fs.existsSync(path.join(dir, 'nested', CHRONOS2_DESCRIPTOR_FILENAME))).toBe(true);
      expect(fs.existsSync(`${outputPath}.integrity.json`)).toBe(true);
      expect(logs.some((line) => line.includes('Downloaded Chronos-2 model'))).toBe(true);
      expect(server.hits()).toBe(1);

      const cached = await downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: onnx.length,
      });
      expect(cached).toBe(outputPath);
      expect(server.hits()).toBe(1);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('accepts a zip release asset without a descriptor file', async () => {
    const onnx = PAYLOAD;
    const zip = releaseZip(onnx, null);
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    }, '/release.zip');
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-2.onnx');
    try {
      await downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: onnx.length,
      });
      expect(fs.readFileSync(outputPath).equals(onnx)).toBe(true);
      expect(fs.existsSync(path.join(dir, CHRONOS2_DESCRIPTOR_FILENAME))).toBe(false);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('rejects a release zip without the expected ONNX file', async () => {
    const zip = createZipFromFiles({ 'other.onnx': PAYLOAD });
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    }, '/chronos-2-onnx.zip');
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-2.onnx');
    try {
      await expect(
        downloadChronos2Model({ outputPath, url: server.url, sha256: PAYLOAD_SHA }),
      ).rejects.toThrow(`did not contain ${CHRONOS2_ONNX_FILENAME}`);
      expect(stagingArtifacts(dir)).toEqual([]);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('rejects a release zip whose descriptor checksum or size disagrees', async () => {
    const onnx = PAYLOAD;
    const badShaZip = releaseZip(onnx, releaseDescriptor(onnx, { sha256: '0'.repeat(64) }));
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(badShaZip);
    }, '/chronos-2-onnx.zip');
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-2.onnx');
    try {
      await expect(
        downloadChronos2Model({ outputPath, url: server.url, sha256: PAYLOAD_SHA }),
      ).rejects.toThrow(/checksum mismatch/);
      expect(server.hits()).toBe(1);

      const badSizeZip = releaseZip(onnx, releaseDescriptor(onnx, { size_bytes: onnx.length + 1 }));
      const sizeServer = await startServer((_req, res) => {
        res.statusCode = 200;
        res.end(badSizeZip);
      }, '/chronos-2-onnx.zip');
      await expect(
        downloadChronos2Model({ outputPath, url: sizeServer.url, sha256: PAYLOAD_SHA }),
      ).rejects.toThrow(/size mismatch/);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('rejects release zips with mismatched pinned checksum or byte size', async () => {
    const onnx = PAYLOAD;
    const zip = releaseZip(onnx, releaseDescriptor(onnx));
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    }, '/chronos-2-onnx.zip');
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-2.onnx');
    try {
      await expect(
        downloadChronos2Model({
          outputPath,
          url: server.url,
          sha256: 'f'.repeat(64),
          expectedBytes: onnx.length,
        }),
      ).rejects.toBeInstanceOf(ChecksumMismatchError);

      await expect(
        downloadChronos2Model({
          outputPath,
          url: server.url,
          sha256: PAYLOAD_SHA,
          expectedBytes: onnx.length + 1,
        }),
      ).rejects.toBeInstanceOf(ChecksumMismatchError);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('auto mode falls back to Hugging Face on GitHub transport errors', async () => {
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    const logs: string[] = [];
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    try {
      fetchSpy.mockImplementation(async (input) => {
        const url = typeof input === 'string' ? input : String(input);
        if (url === CHRONOS2_GITHUB_RELEASE_URL) {
          return new Response('missing', { status: 404, statusText: 'Not Found' });
        }
        return new Response(new Uint8Array(PAYLOAD), {
          status: 200,
          headers: { 'content-length': String(PAYLOAD.length) },
        });
      });
      const result = await downloadChronos2Model({
        outputPath,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
        maxAttempts: 1,
        retryDelayMs: 0,
        log: (m) => logs.push(m),
      });
      expect(result).toBe(outputPath);
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
      expect(logs.some((line) => line.includes('trying next source'))).toBe(true);
      expect(fetchSpy).toHaveBeenCalledTimes(2);
    } finally {
      fetchSpy.mockRestore();
      fs.rmSync(path.dirname(outputPath), { recursive: true, force: true });
    }
  });

  it('auto mode does not fall back on checksum mismatches', async () => {
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    const zip = releaseZip(PAYLOAD, releaseDescriptor(PAYLOAD));
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    try {
      fetchSpy.mockImplementation(
        async () =>
          new Response(new Uint8Array(zip), {
            status: 200,
            headers: { 'content-length': String(zip.length) },
          }),
      );
      await expect(
        downloadChronos2Model({
          outputPath,
          sha256: 'f'.repeat(64),
          expectedBytes: PAYLOAD.length,
          maxAttempts: 1,
          retryDelayMs: 0,
        }),
      ).rejects.toBeInstanceOf(ChecksumMismatchError);
      expect(fetchSpy).toHaveBeenCalledTimes(1);
    } finally {
      fetchSpy.mockRestore();
      fs.rmSync(path.dirname(outputPath), { recursive: true, force: true });
    }
  });

  it('respects explicit source with a custom URL and forwards proxy settings', async () => {
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    const previousProxy = process.env.TIMESFM_PROXY_URL;
    const previousHttps = process.env.HTTPS_PROXY;
    process.env.TIMESFM_PROXY_URL = 'http://chronos-proxy.internal:8080';
    delete process.env.HTTPS_PROXY;
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    let proxyDuringFetch: string | undefined;
    try {
      fetchSpy.mockImplementation(async (_input, init) => {
        proxyDuringFetch = process.env.HTTPS_PROXY;
        const dispatcher = (init as { dispatcher?: unknown } | undefined)?.dispatcher;
        expect(dispatcher).toBeDefined();
        return new Response(new Uint8Array(PAYLOAD), {
          status: 200,
          headers: { 'content-length': String(PAYLOAD.length) },
        });
      });
      await downloadChronos2Model({
        outputPath,
        source: 'github',
        url: 'http://localhost/chronos-2.onnx',
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
        maxAttempts: 1,
      });
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
      expect(proxyDuringFetch).toBeUndefined();
      expect(process.env.HTTPS_PROXY).toBeUndefined();

      // Explicit source huggingface with a custom URL also works.
      await downloadChronos2Model({
        outputPath,
        source: 'huggingface',
        url: 'http://localhost/chronos-2.onnx',
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
        force: true,
      });
    } finally {
      fetchSpy.mockRestore();
      if (previousProxy === undefined) delete process.env.TIMESFM_PROXY_URL;
      else process.env.TIMESFM_PROXY_URL = previousProxy;
      if (previousHttps === undefined) delete process.env.HTTPS_PROXY;
      else process.env.HTTPS_PROXY = previousHttps;
      fs.rmSync(path.dirname(outputPath), { recursive: true, force: true });
    }
  });

  it('repairs a stale integrity sidecar and re-downloads tampered caches', async () => {
    const onnx = PAYLOAD;
    const zip = releaseZip(onnx, releaseDescriptor(onnx));
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    }, '/chronos-2-onnx.zip');
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-2.onnx');
    try {
      await downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: onnx.length,
      });
      const sidecarPath = `${outputPath}.integrity.json`;
      fs.writeFileSync(sidecarPath, 'not-json');
      await downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: onnx.length,
      });
      expect(server.hits()).toBe(1);
      const repaired = JSON.parse(fs.readFileSync(sidecarPath, 'utf-8')) as { sha256: string };
      expect(repaired.sha256).toBe(PAYLOAD_SHA);

      // Tamper with the model file while keeping the old sidecar.
      fs.appendFileSync(outputPath, Buffer.from([1, 2, 3]));
      await downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: null,
      });
      expect(server.hits()).toBe(2);
      expect(fs.readFileSync(outputPath).equals(onnx)).toBe(true);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('Chronos-2 model downloader', () => {
  it('exports the pinned fp32 model metadata', () => {
    expect(CHRONOS2_RELEASE_TAG).toBe('chronos2-latest');
    expect(CHRONOS2_RELEASE_ASSET).toBe('chronos-2-onnx.zip');
    expect(CHRONOS2_GITHUB_RELEASE_URL).toBe(
      'https://github.com/AgentiX-E/timesfm-ts/releases/download/chronos2-latest/chronos-2-onnx.zip',
    );
    expect(CHRONOS2_HUGGINGFACE_URL).toBe(
      'https://huggingface.co/OpenSTEF/chronos-2-onnx/resolve/aaef5a553dbbf6e94c3427c2c6bdd7280ede495c/chronos-2.onnx',
    );
    expect(CHRONOS2_DEFAULT_MODEL_URL).toBe(CHRONOS2_GITHUB_RELEASE_URL);
    expect(CHRONOS2_DESCRIPTOR_FILENAME).toBe('chronos-2-descriptor.json');
    expect(CHRONOS2_ONNX_FILENAME).toBe('chronos-2.onnx');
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
    expect(stagingArtifacts(path.dirname(outputPath))).toEqual([]);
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
    expect(stagingArtifacts(path.dirname(outputPath))).toEqual([]);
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
    expect(stagingArtifacts(path.dirname(outputPath))).toEqual([]);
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

describe('Chronos-2 downloader — Windows replacement, fail-fast HTTP and concurrency', () => {
  it('replaces existing raw and zip targets on Windows', async () => {
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-2.onnx');
    const rawServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    });
    const zip = releaseZip(PAYLOAD, releaseDescriptor(PAYLOAD));
    const zipServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    }, '/chronos-2-onnx.zip');
    const original = Object.getOwnPropertyDescriptor(process, 'platform')!;
    Object.defineProperty(process, 'platform', { value: 'win32', configurable: true });
    try {
      fs.writeFileSync(outputPath, 'stale-raw');
      await downloadChronos2Model({
        outputPath,
        url: rawServer.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
        maxAttempts: 1,
      });
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);

      fs.writeFileSync(outputPath, 'stale-zip');
      await downloadChronos2Model({
        outputPath,
        url: zipServer.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
        force: true,
        maxAttempts: 1,
      });
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
    } finally {
      Object.defineProperty(process, 'platform', original);
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('does not retry permanent HTTP 404 responses', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 404;
      res.end('missing');
    });
    const outputPath = path.join(makeTempDir(), 'chronos-2.onnx');
    await expect(
      downloadChronos2Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
        retryDelayMs: 0,
      }),
    ).rejects.toThrow(/HTTP 404/);
    expect(server.hits()).toBe(1);
    expect(fs.existsSync(outputPath)).toBe(false);
  });

  it('supports concurrent downloads to the same destination without staging collisions', async () => {
    const zip = releaseZip(PAYLOAD, releaseDescriptor(PAYLOAD));
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    }, '/chronos-2-onnx.zip');
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-2.onnx');
    try {
      const [first, second] = await Promise.all([
        downloadChronos2Model({
          outputPath,
          url: server.url,
          sha256: PAYLOAD_SHA,
          expectedBytes: PAYLOAD.length,
          maxAttempts: 1,
        }),
        downloadChronos2Model({
          outputPath,
          url: server.url,
          sha256: PAYLOAD_SHA,
          expectedBytes: PAYLOAD.length,
          maxAttempts: 1,
        }),
      ]);
      expect(first).toBe(outputPath);
      expect(second).toBe(outputPath);
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
      expect(stagingArtifacts(dir)).toEqual([]);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
