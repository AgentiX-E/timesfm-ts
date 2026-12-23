import { describe, it, expect, afterEach } from 'vitest';
import * as http from 'node:http';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { createHash } from 'node:crypto';
import { execSync } from 'node:child_process';
import { ChecksumMismatchError, DownloadError } from '@agentix-e/timesfm-core';
import {
  CHRONOS3_DEFAULT_MODEL_SIZE,
  CHRONOS3_MODEL_SIZES,
  chronos3DescriptorFilename,
  chronos3GithubReleaseUrl,
  chronos3OnnxFilename,
  chronos3ReleaseAsset,
  chronos3ReleaseTag,
  defaultChronos3ModelPath,
  downloadChronos3Model,
} from '../src/chronos3-downloader';

const PAYLOAD = Buffer.alloc(32 * 1024, 9);
const PAYLOAD_SHA = createHash('sha256').update(PAYLOAD).digest('hex');
const SMALL = 'small' as const;
const ONNX_NAME = chronos3OnnxFilename(SMALL);
const DESCRIPTOR_NAME = chronos3DescriptorFilename(SMALL);

interface TestServer {
  url: string;
  hits: () => number;
  close: () => Promise<void>;
}

const openServers: TestServer[] = [];
const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-chronos3-dl-'));
  tempDirs.push(dir);
  return dir;
}

async function startServer(
  handler: (req: http.IncomingMessage, res: http.ServerResponse, hit: number) => void,
  urlPath = '/chronos-3-small-onnx.zip',
): Promise<TestServer> {
  let hitCount = 0;
  const server = http.createServer((req, res) => {
    hitCount += 1;
    handler(req, res, hitCount);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  if (!address || typeof address === 'string') throw new Error('unexpected server address');
  const testServer: TestServer = {
    url: `http://127.0.0.1:${address.port}${urlPath}`,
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
  while (openServers.length > 0) await openServers.pop()!.close();
  while (tempDirs.length > 0) fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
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

function releaseDescriptor(onnx: Buffer, overrides: Record<string, unknown> = {}) {
  return {
    schema: 1,
    model: { family: 'chronos-3', size: 'small', ...(overrides.model as object | undefined) },
    onnx: {
      sha256: createHash('sha256').update(onnx).digest('hex'),
      size_bytes: onnx.length,
      ...(overrides.onnx as object | undefined),
    },
  };
}

function releaseZip(
  onnx: Buffer,
  descriptor: Record<string, unknown> | null = releaseDescriptor(onnx),
): Buffer {
  const files: Record<string, Buffer | string> = { [ONNX_NAME]: onnx };
  if (descriptor !== null) files[DESCRIPTOR_NAME] = JSON.stringify(descriptor);
  return createZipFromFiles(files);
}

function stagingArtifacts(dir: string): string[] {
  return fs
    .readdirSync(dir)
    .filter((name) => name.includes('.partial') || name.includes('-extract-'));
}

describe('Chronos-3 downloader metadata', () => {
  it('exposes per-size release channels and default paths', () => {
    expect([...CHRONOS3_MODEL_SIZES]).toEqual(['tiny', 'mini', 'small', 'base', 'large']);
    expect(CHRONOS3_DEFAULT_MODEL_SIZE).toBe('small');
    expect(chronos3ReleaseTag('small')).toBe('chronos3-small-latest');
    expect(chronos3ReleaseAsset('large')).toBe('chronos-3-large-onnx.zip');
    expect(chronos3OnnxFilename('tiny')).toBe('chronos-3-tiny.onnx');
    expect(chronos3DescriptorFilename('base')).toBe('chronos-3-base-descriptor.json');
    expect(chronos3GithubReleaseUrl('small')).toBe(
      'https://github.com/AgentiX-E/timesfm-ts/releases/download/chronos3-small-latest/chronos-3-small-onnx.zip',
    );

    const previous = process.env.XDG_CACHE_HOME;
    const dir = makeTempDir();
    process.env.XDG_CACHE_HOME = dir;
    try {
      expect(defaultChronos3ModelPath()).toBe(path.join(dir, 'timesfm-ts', 'chronos-3-small.onnx'));
      expect(defaultChronos3ModelPath('mini')).toBe(
        path.join(dir, 'timesfm-ts', 'chronos-3-mini.onnx'),
      );
      delete process.env.XDG_CACHE_HOME;
      expect(defaultChronos3ModelPath()).toBe(
        path.join(os.homedir(), '.cache', 'timesfm-ts', 'chronos-3-small.onnx'),
      );
    } finally {
      if (previous === undefined) delete process.env.XDG_CACHE_HOME;
      else process.env.XDG_CACHE_HOME = previous;
    }
  });

  it('validates size and source selectors from options and environment', async () => {
    const outputPath = path.join(makeTempDir(), 'model.onnx');
    await expect(downloadChronos3Model({ outputPath, size: 'huge' as 'small' })).rejects.toThrow(
      'Unknown Chronos-3 model size',
    );
    await expect(downloadChronos3Model({ outputPath, source: 'ftp' as 'auto' })).rejects.toThrow(
      'Unknown Chronos-3 download source',
    );
    await expect(downloadChronos3Model({ outputPath, source: 'custom' })).rejects.toThrow(
      'requires a URL',
    );

    const previousSize = process.env.TIMESFM_CHRONOS3_MODEL_SIZE;
    const previousSource = process.env.TIMESFM_CHRONOS3_DOWNLOAD_SOURCE;
    process.env.TIMESFM_CHRONOS3_MODEL_SIZE = 'mini';
    process.env.TIMESFM_CHRONOS3_DOWNLOAD_SOURCE = 'custom';
    try {
      await expect(downloadChronos3Model({ outputPath })).rejects.toThrow('requires a URL');
    } finally {
      if (previousSize === undefined) delete process.env.TIMESFM_CHRONOS3_MODEL_SIZE;
      else process.env.TIMESFM_CHRONOS3_MODEL_SIZE = previousSize;
      if (previousSource === undefined) delete process.env.TIMESFM_CHRONOS3_DOWNLOAD_SOURCE;
      else process.env.TIMESFM_CHRONOS3_DOWNLOAD_SOURCE = previousSource;
    }
  });
});

describe('Chronos-3 transport error reporting', () => {
  it('downloads into the default cache path derived from XDG_CACHE_HOME', async () => {
    const previous = process.env.XDG_CACHE_HOME;
    const cacheDir = makeTempDir();
    process.env.XDG_CACHE_HOME = cacheDir;
    const miniDescriptor = {
      schema: 1,
      model: { family: 'chronos-3', size: 'mini' },
      onnx: { sha256: PAYLOAD_SHA, size_bytes: PAYLOAD.length },
    };
    const zip = createZipFromFiles({
      'chronos-3-mini.onnx': PAYLOAD,
      'chronos-3-mini-descriptor.json': JSON.stringify(miniDescriptor),
    });
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    }, '/chronos-3-mini-onnx.zip');
    try {
      const expected = path.join(cacheDir, 'timesfm-ts', 'chronos-3-mini.onnx');
      const result = await downloadChronos3Model({
        size: 'mini',
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
      });
      expect(result).toBe(expected);
      expect(fs.readFileSync(expected).equals(PAYLOAD)).toBe(true);
      await downloadChronos3Model({ size: 'mini', url: server.url });
      expect(server.hits()).toBe(1);
    } finally {
      if (previous === undefined) delete process.env.XDG_CACHE_HOME;
      else process.env.XDG_CACHE_HOME = previous;
    }
  });

  it('surfaces empty body, checksum and size errors from the transport layer', async () => {
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-3-small.onnx');

    const emptyServer = await startServer((_req, res) => {
      res.statusCode = 204;
      res.end();
    });
    await expect(
      downloadChronos3Model({
        outputPath,
        url: emptyServer.url,
        maxAttempts: 1,
        retryDelayMs: 0,
      }),
    ).rejects.toThrow('response body is empty');

    const rawServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    }, '/raw-errors.onnx');
    await expect(
      downloadChronos3Model({
        outputPath,
        url: rawServer.url,
        sha256: 'a'.repeat(64),
        maxAttempts: 1,
        retryDelayMs: 0,
      }),
    ).rejects.toThrow(/Chronos-3 model checksum mismatch/);
    await expect(
      downloadChronos3Model({
        outputPath,
        url: rawServer.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length + 7,
        maxAttempts: 1,
        retryDelayMs: 0,
      }),
    ).rejects.toThrow(/Chronos-3 model size mismatch/);
  });

  it('fails before any network request when the output directory cannot be created', async () => {
    await expect(
      downloadChronos3Model({
        outputPath: path.join('/dev/null', 'chronos3', 'chronos-3-small.onnx'),
      }),
    ).rejects.toThrow(/ENOTDIR|EEXIST|not a directory/i);
  });
});

describe('Chronos-3 release zip downloads', () => {
  it('downloads, verifies, caches and repairs a release zip', async () => {
    const descriptor = releaseDescriptor(PAYLOAD);
    const zip = releaseZip(PAYLOAD, descriptor);
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.setHeader('Content-Length', String(zip.length));
      res.end(zip);
    });
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'nested', 'chronos-3-small.onnx');
    const logs: string[] = [];
    let progress = 0;
    try {
      const result = await downloadChronos3Model({
        outputPath,
        size: 'small',
        source: 'github',
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length,
        log: (line) => logs.push(line),
        onProgress: (received) => {
          progress = received;
        },
      });
      expect(result).toBe(outputPath);
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
      expect(progress).toBeGreaterThan(0);
      expect(fs.existsSync(path.join(dir, 'nested', DESCRIPTOR_NAME))).toBe(true);
      expect(fs.existsSync(`${outputPath}.integrity.json`)).toBe(true);
      expect(stagingArtifacts(path.dirname(outputPath))).toEqual([]);
      expect(logs.some((line) => line.includes('Downloaded Chronos-3 small model'))).toBe(true);
      expect(server.hits()).toBe(1);

      const cached = await downloadChronos3Model({ outputPath, url: server.url });
      expect(cached).toBe(outputPath);
      expect(server.hits()).toBe(1);

      fs.appendFileSync(outputPath, Buffer.from([1, 2, 3]));
      await downloadChronos3Model({ outputPath, url: server.url });
      expect(server.hits()).toBe(2);
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);

      await downloadChronos3Model({ outputPath, url: server.url, force: true });
      expect(server.hits()).toBe(3);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('accepts descriptorless and sparse zips and verifies sidecar caches', async () => {
    const zip = releaseZip(PAYLOAD, null);
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    });
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-3-small.onnx');
    try {
      await downloadChronos3Model({ outputPath, url: server.url, sha256: PAYLOAD_SHA });
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
      expect(fs.existsSync(path.join(dir, DESCRIPTOR_NAME))).toBe(false);
      const cached = await downloadChronos3Model({ outputPath, url: server.url });
      expect(cached).toBe(outputPath);
      expect(server.hits()).toBe(1);
      fs.rmSync(`${outputPath}.integrity.json`);
      await downloadChronos3Model({ outputPath, url: server.url });
      expect(server.hits()).toBe(2);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }

    const sparseZip = releaseZip(PAYLOAD, { schema: 1 });
    const sparseServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(sparseZip);
    });
    const sparseDir = makeTempDir();
    const sparsePath = path.join(sparseDir, 'chronos-3-small.onnx');
    try {
      await downloadChronos3Model({
        outputPath: sparsePath,
        url: sparseServer.url,
        sha256: PAYLOAD_SHA,
      });
      expect(fs.existsSync(path.join(sparseDir, DESCRIPTOR_NAME))).toBe(true);
      expect(fs.readFileSync(sparsePath).equals(PAYLOAD)).toBe(true);
    } finally {
      fs.rmSync(sparseDir, { recursive: true, force: true });
    }
  });

  it('downloads raw ONNX URLs only with an explicit checksum', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(PAYLOAD);
    }, '/raw-chronos-3.onnx');
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-3-small.onnx');
    try {
      await expect(
        downloadChronos3Model({ outputPath, url: server.url, maxAttempts: 1 }),
      ).rejects.toThrow('require an explicit sha256 checksum');
      await downloadChronos3Model({
        outputPath,
        url: server.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: null,
      });
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
      await expect(
        downloadChronos3Model({
          outputPath,
          source: 'custom',
          url: 'not a url',
          sha256: PAYLOAD_SHA,
          force: true,
          maxAttempts: 1,
          retryDelayMs: 0,
        }),
      ).rejects.toBeInstanceOf(DownloadError);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('rejects malformed release archives and checksum mismatches', async () => {
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-3-small.onnx');

    const noOnnxServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(createZipFromFiles({ 'other.onnx': PAYLOAD }));
    });
    await expect(
      downloadChronos3Model({ outputPath, url: noOnnxServer.url, sha256: PAYLOAD_SHA }),
    ).rejects.toThrow(`did not contain ${ONNX_NAME}`);
    expect(stagingArtifacts(dir)).toEqual([]);

    const badShaServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(
        releaseZip(PAYLOAD, releaseDescriptor(PAYLOAD, { onnx: { sha256: '0'.repeat(64) } })),
      );
    });
    await expect(
      downloadChronos3Model({ outputPath, url: badShaServer.url, sha256: PAYLOAD_SHA }),
    ).rejects.toThrow(/checksum mismatch/);

    const badSizeServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(releaseZip(PAYLOAD, releaseDescriptor(PAYLOAD, { onnx: { size_bytes: 1 } })));
    });
    await expect(
      downloadChronos3Model({ outputPath, url: badSizeServer.url, sha256: PAYLOAD_SHA }),
    ).rejects.toThrow(/size mismatch/);

    const badLabelServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(releaseZip(PAYLOAD, releaseDescriptor(PAYLOAD, { model: { size: 'mini' } })));
    });
    await expect(
      downloadChronos3Model({ outputPath, url: badLabelServer.url, sha256: PAYLOAD_SHA }),
    ).rejects.toThrow(/size label mismatch/);

    const validZip = releaseZip(PAYLOAD, releaseDescriptor(PAYLOAD));
    const validServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(validZip);
    });
    await expect(
      downloadChronos3Model({
        outputPath,
        url: validServer.url,
        sha256: 'f'.repeat(64),
        expectedBytes: PAYLOAD.length,
      }),
    ).rejects.toBeInstanceOf(ChecksumMismatchError);
    await expect(
      downloadChronos3Model({
        outputPath,
        url: validServer.url,
        sha256: PAYLOAD_SHA,
        expectedBytes: PAYLOAD.length + 1,
      }),
    ).rejects.toBeInstanceOf(ChecksumMismatchError);
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('reports HTTP errors and exhausted transport errors', async () => {
    const server = await startServer((_req, res) => {
      res.statusCode = 404;
      res.statusMessage = 'Not Found';
      res.end('missing');
    });
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-3-small.onnx');
    try {
      await expect(
        downloadChronos3Model({
          outputPath,
          url: server.url,
          maxAttempts: 1,
          retryDelayMs: 0,
        }),
      ).rejects.toThrow(/HTTP 404/);
      expect(server.hits()).toBe(1);
      await expect(
        downloadChronos3Model({
          outputPath,
          url: 'http://127.0.0.1:1/chronos-3-small-onnx.zip',
          maxAttempts: 1,
          retryDelayMs: 0,
        }),
      ).rejects.toBeInstanceOf(DownloadError);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('ignores a companion descriptor whose size label does not match', async () => {
    const zip = releaseZip(PAYLOAD, releaseDescriptor(PAYLOAD));
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    });
    const dir = makeTempDir();
    const outputPath = path.join(dir, 'chronos-3-small.onnx');
    try {
      await downloadChronos3Model({ outputPath, url: server.url, sha256: PAYLOAD_SHA });
      const descriptorPath = path.join(dir, DESCRIPTOR_NAME);
      fs.writeFileSync(
        descriptorPath,
        JSON.stringify(releaseDescriptor(PAYLOAD, { model: { size: 'mini' } })),
      );
      fs.rmSync(`${outputPath}.integrity.json`);
      await downloadChronos3Model({ outputPath, url: server.url });
      expect(server.hits()).toBe(2);
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('Chronos-3 external data packages', () => {
  const DATA = Buffer.alloc(8 * 1024, 7);
  const DATA_SHA = createHash('sha256').update(DATA).digest('hex');
  const DATA_NAME = `${ONNX_NAME}.data`;

  function externalDescriptor(
    external: Record<string, unknown> | null = {
      filename: DATA_NAME,
      sha256: DATA_SHA,
      size_bytes: DATA.length,
    },
  ) {
    return {
      ...releaseDescriptor(PAYLOAD),
      ...(external === null ? {} : { external_data: external }),
    };
  }

  function externalZip(
    descriptor: Record<string, unknown>,
    files: Record<string, Buffer | string> = {},
  ): Buffer {
    return createZipFromFiles({
      [ONNX_NAME]: PAYLOAD,
      [DESCRIPTOR_NAME]: JSON.stringify(descriptor),
      ...files,
    });
  }

  it('verifies, extracts and caches external data files', async () => {
    const zip = externalZip(externalDescriptor(), { [DATA_NAME]: DATA });
    const server = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(zip);
    });
    const dir = makeTempDir();
    const outputPath = path.join(dir, ONNX_NAME);
    const dataPath = path.join(dir, DATA_NAME);
    try {
      await downloadChronos3Model({ outputPath, url: server.url });
      expect(fs.readFileSync(outputPath).equals(PAYLOAD)).toBe(true);
      expect(fs.readFileSync(dataPath).equals(DATA)).toBe(true);
      expect(fs.existsSync(`${dataPath}.integrity.json`)).toBe(true);
      expect(stagingArtifacts(dir)).toEqual([]);

      await downloadChronos3Model({ outputPath, url: server.url });
      expect(server.hits()).toBe(1);

      fs.appendFileSync(dataPath, Buffer.from([1]));
      await downloadChronos3Model({ outputPath, url: server.url });
      expect(server.hits()).toBe(2);
      expect(fs.readFileSync(dataPath).equals(DATA)).toBe(true);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('rejects missing, unchecksummed and mismatched external data', async () => {
    const dir = makeTempDir();
    const outputPath = path.join(dir, ONNX_NAME);

    const missingZip = externalZip(externalDescriptor());
    const missingServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(missingZip);
    });
    await expect(downloadChronos3Model({ outputPath, url: missingServer.url })).rejects.toThrow(
      `did not contain ${DATA_NAME}`,
    );

    const noShaZip = externalZip(externalDescriptor({ filename: DATA_NAME }), {
      [DATA_NAME]: DATA,
    });
    const noShaServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(noShaZip);
    });
    await expect(downloadChronos3Model({ outputPath, url: noShaServer.url })).rejects.toThrow(
      /missing sha256/,
    );

    const badShaZip = externalZip(
      externalDescriptor({ filename: DATA_NAME, sha256: '0'.repeat(64), size_bytes: DATA.length }),
      { [DATA_NAME]: DATA },
    );
    const badShaServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(badShaZip);
    });
    await expect(downloadChronos3Model({ outputPath, url: badShaServer.url })).rejects.toThrow(
      /external data checksum mismatch/,
    );

    const badSizeZip = externalZip(
      externalDescriptor({ filename: DATA_NAME, sha256: DATA_SHA, size_bytes: DATA.length + 1 }),
      { [DATA_NAME]: DATA },
    );
    const badSizeServer = await startServer((_req, res) => {
      res.statusCode = 200;
      res.end(badSizeZip);
    });
    await expect(downloadChronos3Model({ outputPath, url: badSizeServer.url })).rejects.toThrow(
      /external data size mismatch/,
    );
  });
});
