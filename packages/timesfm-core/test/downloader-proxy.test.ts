import { describe, it, expect, afterEach } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import * as http from 'node:http';
import * as net from 'node:net';
import { createHash } from 'node:crypto';
import { DownloadError } from '../src/errors';
import { downloadFile, type DownloadMessageBuilders } from '../src/downloader';

interface ProxyServer {
  url: string;
  connectCount: () => number;
  authHeaders: () => Array<string | undefined>;
  close: () => Promise<void>;
}

const closables: Array<() => Promise<void>> = [];
const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-proxy-'));
  tempDirs.push(dir);
  return dir;
}

async function startOrigin(payload: Buffer): Promise<string> {
  const server = http.createServer((_req, res) => {
    res.statusCode = 200;
    res.setHeader('content-length', String(payload.length));
    res.end(payload);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  if (!addr || typeof addr === 'string') throw new Error('unexpected address');
  closables.push(() => new Promise<void>((resolve) => server.close(() => resolve())));
  return `http://127.0.0.1:${addr.port}/model.bin`;
}

async function startConnectProxy(): Promise<ProxyServer> {
  let connects = 0;
  const auths: Array<string | undefined> = [];
  const server = http.createServer((_req, res) => {
    res.statusCode = 405;
    res.end();
  });
  server.on('connect', (req, clientSocket, head) => {
    connects += 1;
    auths.push(req.headers['proxy-authorization']);
    const [host, portText] = (req.url ?? '').split(':');
    const upstream = net.connect(Number(portText), host, () => {
      clientSocket.write('HTTP/1.1 200 Connection Established\r\n\r\n');
      if (head.length > 0) upstream.write(head);
      upstream.pipe(clientSocket);
      clientSocket.pipe(upstream);
    });
    upstream.on('error', () => clientSocket.destroy());
    clientSocket.on('error', () => upstream.destroy());
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  if (!addr || typeof addr === 'string') throw new Error('unexpected address');
  closables.push(() => new Promise<void>((resolve) => server.close(() => resolve())));
  return {
    url: `http://127.0.0.1:${addr.port}`,
    connectCount: () => connects,
    authHeaders: () => auths,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

const messages: DownloadMessageBuilders = {
  networkError: ({ url, message }) => new Error(`network ${url}: ${message}`),
  httpError: ({ url, response }) =>
    new DownloadError(`http ${response.status}: ${url}`, response.status),
  noBody: ({ url, status }) => new DownloadError(`no body ${status}: ${url}`, status),
};

afterEach(async () => {
  while (closables.length > 0) {
    await closables.pop()!();
  }
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('real proxy routing', () => {
  it('tunnels downloads through an authenticated CONNECT proxy via undici', async () => {
    const payload = Buffer.alloc(64 * 1024, 3);
    const url = await startOrigin(payload);
    const proxy = await startConnectProxy();
    const tempPath = path.join(makeTempDir(), 'proxied.bin');
    const previousHttps = process.env.HTTPS_PROXY;

    try {
      const result = await downloadFile({
        url,
        tempPath,
        messages,
        label: 'proxied model',
        proxy: { url: proxy.url, username: 'alice', password: 's3cret' },
        expectedSha256: createHash('sha256').update(payload).digest('hex'),
        expectedBytes: payload.length,
      });

      expect(result.receivedBytes).toBe(payload.length);
      expect(fs.readFileSync(tempPath).equals(payload)).toBe(true);
      expect(proxy.connectCount()).toBe(1);

      const expectedAuth = `Basic ${Buffer.from('alice:s3cret').toString('base64')}`;
      expect(proxy.authHeaders()[0]).toBe(expectedAuth);
      // The runtime dispatcher path must not leak proxy env vars.
      expect(process.env.HTTPS_PROXY).toBe(previousHttps);
    } finally {
      if (previousHttps === undefined) delete process.env.HTTPS_PROXY;
      else process.env.HTTPS_PROXY = previousHttps;
      await proxy.close();
    }
  });
});
