/**
 * Tests for the browser model loader, exercised against a real local HTTP
 * server (no module mocks) with progress reporting and abort support.
 */

import { describe, it, expect, beforeAll, afterAll, vi } from 'vitest';
import * as http from 'node:http';
import type { AddressInfo } from 'node:net';
import { loadModelFromUrl, checkModelAvailability } from '../src/model-loader';

interface ServerHandle {
  server: http.Server;
  baseUrl: string;
  requests: string[];
}

function startServer(): Promise<ServerHandle> {
  const requests: string[] = [];
  const payload = Buffer.from(Array.from({ length: 1024 }, (_, i) => i % 251));

  const server = http.createServer((req, res) => {
    requests.push(`${req.method} ${req.url}`);
    if (req.url === '/ok') {
      res.writeHead(200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(payload.length),
      });
      res.write(payload.subarray(0, 400));
      res.write(payload.subarray(400));
      res.end();
      return;
    }
    if (req.url === '/no-length') {
      res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
      res.end(payload);
      return;
    }
    if (req.url === '/no-type') {
      res.writeHead(200, { 'Content-Length': String(payload.length) });
      res.end(payload);
      return;
    }
    if (req.url === '/head-ok') {
      res.writeHead(200, { 'Content-Length': '4096' });
      res.end();
      return;
    }
    if (req.url === '/head-no-length') {
      res.writeHead(200);
      res.end();
      return;
    }
    res.writeHead(404, { 'Content-Type': 'text/plain' });
    res.end('not found');
  });

  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address() as AddressInfo;
      resolve({ server, baseUrl: `http://127.0.0.1:${port}`, requests });
    });
  });
}

describe('loadModelFromUrl (real HTTP server)', () => {
  let handle: ServerHandle;

  beforeAll(async () => {
    handle = await startServer();
  });

  afterAll(async () => {
    await new Promise<void>((resolve) => handle.server.close(() => resolve()));
  });

  it('streams a response with progress callbacks and returns the bytes', async () => {
    const progress: Array<[number, number]> = [];
    const result = await loadModelFromUrl(`${handle.baseUrl}/ok`, {
      onProgress: (received, total) => progress.push([received, total]),
    });

    expect(result.sizeBytes).toBe(1024);
    expect(new Uint8Array(result.buffer).length).toBe(1024);
    expect(new Uint8Array(result.buffer)[255]).toBe(255 % 251);
    expect(result.contentType).toBe('application/octet-stream');
    expect(progress.length).toBeGreaterThan(0);
    expect(progress[progress.length - 1]).toEqual([1024, 1024]);
    // Progress must be monotonically non-decreasing
    for (let i = 1; i < progress.length; i++) {
      expect(progress[i]![0]).toBeGreaterThanOrEqual(progress[i - 1]![0]);
    }
  });

  it('uses the non-streaming path when content-length is absent', async () => {
    let calls = 0;
    const result = await loadModelFromUrl(`${handle.baseUrl}/no-length`, {
      onProgress: () => calls++,
    });
    expect(result.sizeBytes).toBe(1024);
    expect(calls).toBe(0);
  });

  it('uses the non-streaming path when no progress callback is provided', async () => {
    const result = await loadModelFromUrl(`${handle.baseUrl}/ok`);
    expect(result.sizeBytes).toBe(1024);
  });

  it('defaults content-type when the header is absent', async () => {
    const result = await loadModelFromUrl(`${handle.baseUrl}/no-type`);
    expect(result.contentType).toBe('application/octet-stream');
    expect(result.sizeBytes).toBe(1024);
  });

  it('throws a descriptive error for non-2xx responses', async () => {
    await expect(loadModelFromUrl(`${handle.baseUrl}/missing`)).rejects.toThrow(
      /Failed to download model from .*\/missing: HTTP 404/,
    );
  });

  it('forwards AbortSignal cancellation to fetch', async () => {
    const controller = new AbortController();
    controller.abort();
    await expect(
      loadModelFromUrl(`${handle.baseUrl}/ok`, { signal: controller.signal }),
    ).rejects.toThrow();
  });

  it('falls back to arrayBuffer when the body is missing from the response', async () => {
    const originalFetch = globalThis.fetch;
    const fakeResponse = {
      ok: true,
      status: 200,
      statusText: 'OK',
      headers: new Headers({
        'content-length': '3',
        'content-type': 'application/octet-stream',
      }),
      body: null,
      arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer,
    } as unknown as Response;
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(fakeResponse);
    try {
      const result = await loadModelFromUrl('https://example.invalid/body-null', {
        onProgress: () => {},
      });
      expect(result.sizeBytes).toBe(3);
      expect(Array.from(new Uint8Array(result.buffer))).toEqual([1, 2, 3]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it('skips null chunks yielded by the stream reader', async () => {
    const originalFetch = globalThis.fetch;
    const chunks: Array<{ done: boolean; value?: Uint8Array }> = [
      { done: false, value: new Uint8Array([4, 5]) },
      { done: false },
      { done: false, value: new Uint8Array([6]) },
      { done: true },
    ];
    let index = 0;
    const fakeResponse = {
      ok: true,
      status: 200,
      statusText: 'OK',
      headers: new Headers({
        'content-length': '3',
        'content-type': 'application/octet-stream',
      }),
      body: {
        getReader: () => ({
          read: async () => chunks[index++]!,
        }),
      },
      arrayBuffer: async () => {
        throw new Error('arrayBuffer should not be used');
      },
    } as unknown as Response;
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(fakeResponse);
    try {
      const result = await loadModelFromUrl('https://example.invalid/stream', {
        onProgress: () => {},
      });
      expect(Array.from(new Uint8Array(result.buffer))).toEqual([4, 5, 6]);
      expect(result.sizeBytes).toBe(3);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });
});

describe('checkModelAvailability (real HTTP server)', () => {
  let handle: ServerHandle;

  beforeAll(async () => {
    handle = await startServer();
  });

  afterAll(async () => {
    await new Promise<void>((resolve) => handle.server.close(() => resolve()));
  });

  it('returns content-length for a reachable resource', async () => {
    await expect(checkModelAvailability(`${handle.baseUrl}/head-ok`)).resolves.toBe(4096);
    expect(handle.requests).toContain('HEAD /head-ok');
  });

  it('returns null when content-length is missing', async () => {
    await expect(checkModelAvailability(`${handle.baseUrl}/head-no-length`)).resolves.toBeNull();
  });

  it('returns null for a non-2xx response', async () => {
    await expect(checkModelAvailability(`${handle.baseUrl}/missing`)).resolves.toBeNull();
  });

  it('returns null when fetch rejects', async () => {
    await expect(checkModelAvailability('http://127.0.0.1:1/unreachable')).resolves.toBeNull();
  });
});
