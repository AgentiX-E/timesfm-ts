import { describe, it, expect, afterEach, vi } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import * as http from 'node:http';
import { createHash } from 'node:crypto';
import { DownloadError } from '../src/errors';
import {
  downloadFile,
  readIntegrityRecordSync,
  recordVerifiedFile,
  resolveProxyConfig,
  verifyFileIntegrity,
  type DownloadMessageBuilders,
} from '../src/downloader';

const tempDirs: string[] = [];
const servers: http.Server[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-downloader-'));
  tempDirs.push(dir);
  return dir;
}

function sha256(buffer: Buffer): string {
  return createHash('sha256').update(buffer).digest('hex');
}

function startServer(payload: Buffer): Promise<string> {
  return new Promise((resolve, reject) => {
    const server = http.createServer((_req, res) => {
      res.statusCode = 200;
      res.setHeader('content-length', String(payload.length));
      res.end(payload);
    });
    servers.push(server);
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (!addr || typeof addr === 'string') {
        reject(new Error('unexpected address'));
        return;
      }
      resolve(`http://127.0.0.1:${addr.port}/file.bin`);
    });
  });
}

const messages: DownloadMessageBuilders = {
  networkError: ({ url, message }) => new Error(`network: ${url}: ${message}`),
  httpError: ({ url, response }) =>
    new DownloadError(`http ${response.status}: ${url}`, response.status),
  noBody: ({ url, status }) => new DownloadError(`no body ${status}: ${url}`, status),
  incomplete: ({ expected, received }) =>
    new DownloadError(`incomplete: expected ${expected}, got ${received}`, 0),
  checksumMismatch: ({ expected, received }) =>
    new DownloadError(`checksum: expected ${expected}, got ${received}`, 0),
};

const PROXY_KEYS = [
  'TIMESFM_PROXY_URL',
  'TIMESFM_PROXY_USERNAME',
  'TIMESFM_PROXY_PASSWORD',
  'TIMESFM_PROXY_PASSWORD_FILE',
  'HTTPS_PROXY',
  'https_proxy',
  'HTTP_PROXY',
  'http_proxy',
  'NO_PROXY',
  'no_proxy',
];

afterEach(async () => {
  vi.restoreAllMocks();
  for (const key of PROXY_KEYS) delete process.env[key];
  while (servers.length > 0) {
    const server = servers.pop()!;
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('shared downloader helpers', () => {
  it('resolves explicit, environment and no-proxy configurations', () => {
    expect(resolveProxyConfig()).toBeNull();
    expect(resolveProxyConfig({ proxy: { url: 'http://explicit:8080' } })).toEqual({
      url: 'http://explicit:8080',
    });

    process.env.HTTPS_PROXY = 'http://standard:3128';
    process.env.NO_PROXY = 'github.com';
    expect(resolveProxyConfig({ url: 'not a url' })).toBeNull();
    expect(resolveProxyConfig()).toBeNull();
    expect(resolveProxyConfig({ url: 'https://huggingface.co/model.onnx' })).toEqual({
      url: 'http://standard:3128',
    });

    process.env.TIMESFM_PROXY_URL = 'http://timesfm:9000';
    process.env.TIMESFM_PROXY_USERNAME = 'user';
    process.env.TIMESFM_PROXY_PASSWORD = 'pass';
    expect(resolveProxyConfig({ url: 'https://huggingface.co/model.onnx' })).toEqual({
      url: 'http://timesfm:9000',
      username: 'user',
      password: 'pass',
    });
  });

  it('streams with headers, beforeAttempt, progress logging and integrity hashing', async () => {
    const payload = Buffer.alloc(4096, 9);
    const url = await startServer(payload);
    const tempPath = path.join(makeTempDir(), 'partial.bin');
    const logLines: string[] = [];
    const progress: Array<[number, number | null, boolean]> = [];
    let beforeAttemptCalls = 0;

    const result = await downloadFile({
      url,
      tempPath,
      messages,
      label: 'test model',
      headers: { 'X-Test': 'yes' },
      expectedSha256: sha256(payload),
      expectedBytes: payload.length,
      maxAttempts: 1,
      beforeAttempt: () => {
        beforeAttemptCalls += 1;
      },
      logEveryBytes: 1024,
      formatProgressLog: (received, total, speed) =>
        `${received}/${total}@${Math.floor(speed >= 0 ? 1 : 0)}`,
      log: (line) => logLines.push(line),
      onProgress: (received, total, speed) => progress.push([received, total, speed >= 0]),
    });

    expect(beforeAttemptCalls).toBe(1);
    expect(result.receivedBytes).toBe(payload.length);
    expect(result.sha256).toBe(sha256(payload));
    expect(result.contentLength).toBe(payload.length);
    expect(fs.readFileSync(tempPath).equals(payload)).toBe(true);
    expect(progress.at(-1)).toEqual([payload.length, payload.length, true]);
    expect(logLines.length).toBeGreaterThan(0);
  });

  it('normalizes non-Error failures and retries with a default no-op logger', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockRejectedValueOnce(new Error('unused'))
      .mockRejectedValue('plain failure');
    const tempPath = path.join(makeTempDir(), 'partial.bin');
    const stringMessages: DownloadMessageBuilders = {
      ...messages,
      networkError: () => 'plain failure' as unknown as Error,
    };
    try {
      await expect(
        downloadFile({
          url: 'https://example.test/model.bin',
          tempPath,
          messages: stringMessages,
          label: 'test',
          maxAttempts: 2,
        }),
      ).rejects.toThrow('plain failure');
      expect(fetchSpy.mock.calls.length).toBeGreaterThanOrEqual(1);
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it('uses default verification errors when factories are omitted', async () => {
    const minimalMessages: DownloadMessageBuilders = {
      networkError: ({ url, message }) => new Error(`${url}: ${message}`),
      httpError: ({ url, response }) =>
        new DownloadError(`http ${response.status}: ${url}`, response.status),
      noBody: ({ url, status }) => new DownloadError(`no body ${status}: ${url}`, status),
    };
    const incompleteResponse = {
      ok: true,
      status: 200,
      statusText: 'OK',
      headers: new Headers({ 'content-length': '10' }),
      body: {
        getReader: () => {
          let sent = false;
          return {
            read: async () => {
              if (!sent) {
                sent = true;
                return { done: false, value: new Uint8Array([1, 2, 3]) };
              }
              return { done: true };
            },
          };
        },
      },
    } as unknown as Response;
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const dir = makeTempDir();
    const tempPath = path.join(dir, 'partial.bin');
    try {
      fetchSpy.mockResolvedValueOnce(incompleteResponse);
      await expect(
        downloadFile({
          url: 'https://example.test/a',
          tempPath,
          messages: minimalMessages,
          label: 'test',
          verifyContentLength: true,
        }),
      ).rejects.toThrow('Download incomplete: expected 10 bytes, got 3 bytes.');

      fetchSpy.mockResolvedValueOnce(
        new Response(new Uint8Array([1, 2, 3]), {
          status: 200,
          headers: { 'content-length': '3' },
        }),
      );
      await expect(
        downloadFile({
          url: 'https://example.test/b',
          tempPath,
          messages: minimalMessages,
          label: 'test',
          expectedSha256: '0'.repeat(64),
        }),
      ).rejects.toThrow('Checksum mismatch!');

      fetchSpy.mockResolvedValueOnce(
        new Response(new Uint8Array([1, 2, 3]), {
          status: 200,
          headers: { 'content-length': '3' },
        }),
      );
      await expect(
        downloadFile({
          url: 'https://example.test/c',
          tempPath,
          messages: minimalMessages,
          label: 'test',
          expectedBytes: 4,
        }),
      ).rejects.toThrow('Download incomplete: expected 4 bytes, got 3 bytes.');
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it('ignores undefined stream chunks before finishing', async () => {
    const response = {
      ok: true,
      status: 200,
      statusText: 'OK',
      headers: new Headers({ 'content-length': '0' }),
      body: {
        getReader: () => {
          let step = 0;
          return {
            read: async () => {
              step += 1;
              if (step === 1) return { done: false, value: undefined };
              return { done: true };
            },
          };
        },
      },
    } as unknown as Response;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(response);
    const tempPath = path.join(makeTempDir(), 'empty.bin');
    try {
      const result = await downloadFile({
        url: 'https://example.test/empty',
        tempPath,
        messages,
        label: 'test',
      });
      expect(result.receivedBytes).toBe(0);
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it('rethrows the last Error when no exhaustedError is configured', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockRejectedValueOnce(new Error('boom'));
    const tempPath = path.join(makeTempDir(), 'partial.bin');
    try {
      await expect(
        downloadFile({ url: 'https://example.test/model.bin', tempPath, messages, label: 'test' }),
      ).rejects.toThrow('network: https://example.test/model.bin: boom');
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it('falls back to the incomplete message when sizeMismatch is omitted', async () => {
    const payload = Buffer.from('1234567890');
    const url = await startServer(payload);
    const tempPath = path.join(makeTempDir(), 'partial.bin');
    await expect(
      downloadFile({
        url,
        tempPath,
        messages,
        label: 'test',
        expectedBytes: payload.length + 1,
      }),
    ).rejects.toThrow(`incomplete: expected ${payload.length + 1}, got ${payload.length}`);
  });

  it('verifies cached files and maintains the integrity sidecar', async () => {
    const dir = makeTempDir();
    const missing = path.join(dir, 'missing.bin');
    const expected = sha256(Buffer.from('x'));
    expect(await verifyFileIntegrity(missing, { sha256: expected })).toBe(false);

    const file = path.join(dir, 'model.bin');
    const content = Buffer.from('verified-model');
    fs.writeFileSync(file, content);
    const digest = sha256(content);
    expect(
      await verifyFileIntegrity(file, { sha256: digest, expectedBytes: content.length + 1 }),
    ).toBe(false);
    expect(await verifyFileIntegrity(file, { sha256: digest, expectedBytes: content.length })).toBe(
      true,
    );
    expect(readIntegrityRecordSync(file)?.sha256).toBe(digest);
    // Sidecar hit path (no rehash needed).
    expect(await verifyFileIntegrity(file, { sha256: digest })).toBe(true);

    // Corrupt sidecar shapes are ignored rather than trusted.
    const sidecarPath = `${file}.integrity.json`;
    fs.writeFileSync(sidecarPath, '{"sha256": "abc"}');
    expect(readIntegrityRecordSync(file)).toBeNull();
    fs.writeFileSync(sidecarPath, 'not-json');
    expect(readIntegrityRecordSync(file)).toBeNull();
    expect(await verifyFileIntegrity(file, { sha256: digest })).toBe(true);

    // Wrong digest fails without touching the verified file.
    expect(await verifyFileIntegrity(file, { sha256: '0'.repeat(64) })).toBe(false);

    // Recording a nonexistent file is a best-effort no-op.
    expect(() => recordVerifiedFile(path.join(dir, 'ghost.bin'), digest)).not.toThrow();
  });
});
