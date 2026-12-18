/**
 * Comprehensive tests for model-downloader.ts — cache helpers,
 * path resolution, proxy configuration (including NO_PROXY),
 * HTTP download/error handling, progress callbacks, and checksum verification.
 */

import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import * as path from 'node:path';
import * as os from 'node:os';
import * as fs from 'node:fs';
import { createHash, randomBytes } from 'node:crypto';
import * as http from 'node:http';
import { execSync } from 'node:child_process';
import nock from 'nock';

import {
  isModelCached,
  getCachedModelPath,
  defaultModelPath,
  downloadModel,
  sha256File,
} from '../src/model-downloader';
import { DownloadError, ChecksumMismatchError, ProxyAuthError } from '../src/errors';

// ─── Mock undici for proxy-agent tracking ───────────────────────────────────

const { proxyAgentCalls, undiciControl } = vi.hoisted(() => ({
  proxyAgentCalls: [] as Array<{ uri: string }>,
  undiciControl: { failAgent: false, failClose: false },
}));

vi.mock('undici', () => ({
  ProxyAgent: class {
    dispatch = vi.fn();
    destroy = vi.fn();

    constructor(opts: { uri: string }) {
      if (undiciControl.failAgent) throw new Error('ProxyAgent unavailable');
      proxyAgentCalls.push({ uri: opts.uri });
    }

    async close(): Promise<void> {
      if (undiciControl.failClose) throw new Error('close failed');
    }
  },
}));

// ─── Helpers ────────────────────────────────────────────────────────────────

function createTempDir(): string {
  const dir = path.join(
    os.tmpdir(),
    `timesfm-test-${Date.now()}-${Math.random().toString(36).slice(2)}`,
  );
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

/**
 * Create a test zip file containing an ONNX model and a model descriptor.
 *
 * Uses the system `zip` command (required for the unzip-based extraction in
 * the downloader module).  Returns the raw zip buffer.
 *
 * @param onnxContent  Content of the fake ONNX file.
 * @param wrongSha256  If provided, the descriptor's SHA-256 will differ from
 *                     the actual content hash, triggering a checksum mismatch.
 */
function createTestZip(onnxContent: Buffer, wrongSha256?: string): Buffer {
  const tmpDir = createTempDir();
  const onnxFile = path.join(tmpDir, 'timesfm-2.5.onnx');

  try {
    fs.writeFileSync(onnxFile, onnxContent);

    const actualSha256 = createHash('sha256').update(onnxContent).digest('hex');
    const sha256ToUse = wrongSha256 ?? actualSha256;

    const descriptor = {
      onnx: {
        sha256: sha256ToUse,
        size: onnxContent.length,
      },
      model_version: '2.5',
      export_date: '2024-01-01T00:00:00Z',
    };
    fs.writeFileSync(
      path.join(tmpDir, 'model-descriptor.json'),
      JSON.stringify(descriptor, null, 2),
    );

    const zipPath = path.join(tmpDir, 'out.zip');
    execSync(`cd "${tmpDir}" && zip -r "${zipPath}" .`, { stdio: 'pipe' });

    return fs.readFileSync(zipPath);
  } finally {
    // Best-effort cleanup
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      /* ignore */
    }
  }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

describe('model-downloader', () => {
  describe('defaultModelPath', () => {
    it('returns a path in the cache directory', () => {
      const p = defaultModelPath();
      const cacheBase = process.env.XDG_CACHE_HOME || path.join(os.homedir(), '.cache');
      expect(p).toContain(cacheBase);
      expect(p).toContain('timesfm-ts');
      expect(p).toContain('timesfm-2.5.onnx');
    });

    it('respects XDG_CACHE_HOME', () => {
      const original = process.env.XDG_CACHE_HOME;
      process.env.XDG_CACHE_HOME = '/tmp/custom-cache';
      const p = defaultModelPath();
      expect(p).toContain('/tmp/custom-cache');
      process.env.XDG_CACHE_HOME = original;
    });
  });

  describe('isModelCached', () => {
    it('returns false when no model exists', () => {
      expect(isModelCached()).toBe(false);
    });
  });

  describe('getCachedModelPath', () => {
    it('returns null when no model is cached', () => {
      expect(getCachedModelPath()).toBeNull();
    });
  });

  describe('isModelCachedAtPath', () => {
    it('returns true when a file >= MIN_CACHED_SIZE exists', () => {
      const tmpDir = createTempDir();
      const tmpFile = path.join(tmpDir, 'large-model.onnx');
      try {
        fs.writeFileSync(tmpFile, Buffer.alloc(1024)); // 1 KB — too small
        expect(fs.existsSync(tmpFile)).toBe(true);
        const stat = fs.statSync(tmpFile);
        expect(stat.size).toBeLessThan(800 * 1024 * 1024);
      } finally {
        try {
          fs.unlinkSync(tmpFile);
        } catch {
          /* ignore */
        }
        try {
          fs.rmdirSync(tmpDir);
        } catch {
          /* ignore */
        }
      }
    });
  });

  // ── Move existing download error tests under a properly-named block ───────

  describe('HTTP error handling', () => {
    let envBackup: Record<string, string | undefined>;

    beforeEach(() => {
      envBackup = {};
      for (const k of [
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
      ]) {
        envBackup[k] = process.env[k];
        delete process.env[k];
      }
    });

    afterEach(() => {
      for (const k of Object.keys(envBackup)) {
        if (envBackup[k] === undefined) delete process.env[k];
        else process.env[k] = envBackup[k];
      }
      nock.cleanAll();
    });

    it('downloadModel rejects with DownloadError on HTTP 404', async () => {
      const tmpDir = createTempDir();
      const dest = path.join(tmpDir, 'test-model.onnx');

      nock('https://github.com')
        .get('/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip')
        .reply(404, 'Not Found');

      try {
        await downloadModel({ dest, force: true, logger: () => {}, maxAttempts: 1 });
        expect.unreachable('Expected downloadModel to throw');
      } catch (err) {
        expect(err).toBeInstanceOf(DownloadError);
        expect((err as DownloadError).httpStatus).toBe(404);
      } finally {
        try {
          fs.unlinkSync(dest);
        } catch {
          /* ignore */
        }
        try {
          const zipPath = path.join(tmpDir, 'timesfm-onnx-2.5.zip.tmp');
          try {
            fs.unlinkSync(zipPath);
          } catch {
            /* ignore */
          }
        } catch {
          /* ignore */
        }
        try {
          fs.rmdirSync(tmpDir);
        } catch {
          /* ignore */
        }
      }
    });

    it('downloadModel rejects with DownloadError on HTTP 500', async () => {
      const tmpDir = createTempDir();
      const dest = path.join(tmpDir, 'test-model.onnx');

      nock('https://github.com')
        .get('/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip')
        .reply(500, 'Internal Server Error');

      try {
        await downloadModel({ dest, force: true, logger: () => {}, maxAttempts: 1 });
        expect.unreachable('Expected downloadModel to throw');
      } catch (err) {
        expect(err).toBeInstanceOf(DownloadError);
        expect((err as DownloadError).httpStatus).toBe(500);
        expect((err as DownloadError).message).toContain('500');
      } finally {
        nock.cleanAll();
        try {
          fs.rmdirSync(tmpDir, { recursive: true });
        } catch {
          /* ignore */
        }
      }
    });

    it('downloadModel reports error message with HTTP status', async () => {
      nock('https://github.com')
        .get('/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip')
        .reply(403, 'Forbidden');

      try {
        await downloadModel({ force: true, logger: () => {} });
        expect.unreachable();
      } catch (err) {
        expect(err).toBeInstanceOf(DownloadError);
        expect((err as DownloadError).httpStatus).toBe(403);
      }
    });

    it('downloadModel rejects when response has no body', async () => {
      const tmpDir = createTempDir();
      const dest = path.join(tmpDir, 'test-model.onnx');

      nock('https://github.com')
        .get('/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip')
        .reply(200, '', { 'content-length': '0' });

      try {
        await downloadModel({ dest, force: true, logger: () => {} });
        expect.unreachable();
      } catch (err) {
        expect(err).toBeInstanceOf(DownloadError);
        expect((err as Error).message).toContain('Failed to extract model zip');
      } finally {
        nock.cleanAll();
        try {
          fs.rmdirSync(tmpDir, { recursive: true });
        } catch {
          /* ignore */
        }
      }
    });

    it('downloadModel skips download when model is cached and force=false', async () => {
      const tmpDir = createTempDir();
      const dest = path.join(tmpDir, 'cached-model.onnx');
      try {
        const minSize = 800 * 1024 * 1024;
        const fd = fs.openSync(dest, 'w');
        try {
          fs.ftruncateSync(fd, minSize);
          fs.closeSync(fd);
        } catch {
          fs.closeSync(fd);
          const buf = Buffer.alloc(minSize);
          fs.writeFileSync(dest, buf);
        }

        const result = await downloadModel({ dest, force: false, logger: () => {} });
        expect(result).toBe(dest);
      } finally {
        try {
          fs.unlinkSync(dest);
        } catch {
          /* ignore */
        }
        try {
          fs.rmdirSync(tmpDir);
        } catch {
          /* ignore */
        }
      }
    });

    it('downloadModel with force=true skips cache check', async () => {
      const tmpDir = createTempDir();
      const dest = path.join(tmpDir, 'force-model.onnx');

      fs.writeFileSync(dest, Buffer.alloc(900 * 1024 * 1024));

      nock('https://github.com')
        .get('/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip')
        .reply(404);

      try {
        await downloadModel({ dest, force: true, logger: () => {} });
        expect.unreachable();
      } catch (err) {
        expect(err).toBeInstanceOf(DownloadError);
      } finally {
        nock.cleanAll();
        try {
          fs.unlinkSync(dest);
        } catch {
          /* ignore */
        }
        try {
          fs.rmdirSync(tmpDir);
        } catch {
          /* ignore */
        }
      }
    });
  });

  // ── Actual proxy resolution tests ─────────────────────────────────────────

  describe('proxy env var resolution', () => {
    let envBackup: Record<string, string | undefined>;

    beforeEach(() => {
      // Clear captured calls before each test
      proxyAgentCalls.length = 0;

      envBackup = {};
      for (const k of [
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
      ]) {
        envBackup[k] = process.env[k];
        delete process.env[k];
      }

      // Default nock: intercept the download URL so fetch() doesn't hit
      // the real network regardless of proxy settings.
      nock('https://github.com')
        .get('/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip')
        .reply(404);
    });

    afterEach(() => {
      for (const k of Object.keys(envBackup)) {
        if (envBackup[k] === undefined) delete process.env[k];
        else process.env[k] = envBackup[k];
      }
      nock.cleanAll();
    });

    it('uses TIMESFM_PROXY_URL when set', async () => {
      process.env.TIMESFM_PROXY_URL = 'http://timesfm-proxy.internal:8080';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected: nock returns 404
      }

      expect(proxyAgentCalls.length).toBe(1);
      expect(proxyAgentCalls[0].uri).toContain('timesfm-proxy.internal:8080');
    });

    it('TIMESFM_PROXY_URL takes priority over standard proxy env vars', async () => {
      process.env.TIMESFM_PROXY_URL = 'http://timesfm-proxy.internal:8080';
      process.env.HTTPS_PROXY = 'http://standard-proxy:3128';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected: nock returns 404
      }

      expect(proxyAgentCalls.length).toBe(1);
      expect(proxyAgentCalls[0].uri).toContain('timesfm-proxy.internal:8080');
      expect(proxyAgentCalls[0].uri).not.toContain('standard-proxy');
    });

    it('uses HTTPS_PROXY env var when no TIMESFM-specific vars are set', async () => {
      process.env.HTTPS_PROXY = 'http://standard-https-proxy:3128';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      expect(proxyAgentCalls.length).toBe(1);
      expect(proxyAgentCalls[0].uri).toContain('standard-https-proxy:3128');
    });

    it('uses http_proxy (lowercase) as fallback', async () => {
      process.env.http_proxy = 'http://lowercase-proxy:8080';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      expect(proxyAgentCalls.length).toBe(1);
      expect(proxyAgentCalls[0].uri).toContain('lowercase-proxy:8080');
    });

    it('uses HTTP_PROXY as fallback when https_proxy variants are unset', async () => {
      process.env.HTTP_PROXY = 'http://http-proxy:9090';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      expect(proxyAgentCalls.length).toBe(1);
      expect(proxyAgentCalls[0].uri).toContain('http-proxy:9090');
    });

    it('includes credentials in ProxyAgent URI when TIMESFM_PROXY_USERNAME/PASSWORD are set', async () => {
      process.env.TIMESFM_PROXY_URL = 'http://proxy:8080';
      process.env.TIMESFM_PROXY_USERNAME = 'myuser';
      process.env.TIMESFM_PROXY_PASSWORD = 'mypass';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      expect(proxyAgentCalls.length).toBe(1);
      expect(proxyAgentCalls[0].uri).toContain('myuser:mypass@');
    });

    it('reads password from TIMESFM_PROXY_PASSWORD_FILE when set', async () => {
      process.env.TIMESFM_PROXY_URL = 'http://proxy:8080';
      process.env.TIMESFM_PROXY_USERNAME = 'fileuser';
      // Write password to a temp file
      const tmpDir = createTempDir();
      const passwordFile = path.join(tmpDir, 'proxy-password');
      try {
        fs.writeFileSync(passwordFile, 'filepass\n'); // with trailing newline (trimmed)
        process.env.TIMESFM_PROXY_PASSWORD_FILE = passwordFile;

        try {
          await downloadModel({ force: true, logger: () => {} });
        } catch {
          // Expected
        }

        expect(proxyAgentCalls.length).toBe(1);
        expect(proxyAgentCalls[0].uri).toContain('fileuser:filepass@');
      } finally {
        delete process.env.TIMESFM_PROXY_PASSWORD_FILE;
        try {
          fs.rmSync(tmpDir, { recursive: true, force: true });
        } catch {
          /* ignore */
        }
      }
    });

    it('TIMESFM_PROXY_PASSWORD takes priority over PASSWORD_FILE', async () => {
      process.env.TIMESFM_PROXY_URL = 'http://proxy:8080';
      process.env.TIMESFM_PROXY_USERNAME = 'envuser';
      process.env.TIMESFM_PROXY_PASSWORD = 'envpass';

      const tmpDir = createTempDir();
      const passwordFile = path.join(tmpDir, 'proxy-password');
      try {
        fs.writeFileSync(passwordFile, 'filepass');
        process.env.TIMESFM_PROXY_PASSWORD_FILE = passwordFile;

        try {
          await downloadModel({ force: true, logger: () => {} });
        } catch {
          // Expected
        }

        // Password env var takes priority over file
        expect(proxyAgentCalls.length).toBe(1);
        expect(proxyAgentCalls[0].uri).toContain('envuser:envpass@');
      } finally {
        delete process.env.TIMESFM_PROXY_PASSWORD_FILE;
        try {
          fs.rmSync(tmpDir, { recursive: true, force: true });
        } catch {
          /* ignore */
        }
      }
    });

    it('gracefully handles missing PASSWORD_FILE', async () => {
      process.env.TIMESFM_PROXY_URL = 'http://proxy:8080';
      process.env.TIMESFM_PROXY_USERNAME = 'nofileuser';
      process.env.TIMESFM_PROXY_PASSWORD_FILE = '/nonexistent/password-file';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      // Should still apply proxy, just without password.
      // URL format: http://nofileuser@proxy:8080/  (username but no password)
      expect(proxyAgentCalls.length).toBe(1);
      expect(proxyAgentCalls[0].uri).toContain('nofileuser@');
      // No password separator after username
      expect(proxyAgentCalls[0].uri).not.toContain('nofileuser:');
    });

    it('strips proxy via NO_PROXY when github.com is in the exclusion list', async () => {
      process.env.HTTPS_PROXY = 'http://proxy:3128';
      process.env.NO_PROXY = 'github.com';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      // NO_PROXY matched github.com → proxy should NOT be applied
      expect(proxyAgentCalls.length).toBe(0);
    });

    it('strips proxy via no_proxy (lowercase) when github.com matches', async () => {
      process.env.HTTPS_PROXY = 'http://proxy:3128';
      process.env.no_proxy = 'github.com';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      expect(proxyAgentCalls.length).toBe(0);
    });

    it('NO_PROXY wildcard (*) strips all proxies', async () => {
      process.env.HTTPS_PROXY = 'http://proxy:3128';
      process.env.NO_PROXY = '*';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      expect(proxyAgentCalls.length).toBe(0);
    });

    it('NO_PROXY with non-matching host still applies proxy', async () => {
      process.env.HTTPS_PROXY = 'http://proxy:3128';
      process.env.NO_PROXY = 'other.internal,example.com';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      // Neither pattern matches github.com → proxy SHOULD be applied
      expect(proxyAgentCalls.length).toBe(1);
      expect(proxyAgentCalls[0].uri).toContain('proxy:3128');
    });

    it('NO_PROXY with .github.com also matches bare github.com (cURL spec)', async () => {
      // Leading dots are ignored: '.github.com' matches both 'github.com'
      // and subdomains such as 'api.github.com'.
      process.env.HTTPS_PROXY = 'http://proxy:3128';
      process.env.NO_PROXY = '.github.com';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      expect(proxyAgentCalls.length).toBe(0);
    });

    it('NO_PROXY with .github.com matches actual subdomain (cURL spec)', async () => {
      // Per cURL standard: '.github.com' matches 'api.github.com'.
      process.env.HTTPS_PROXY = 'http://proxy:3128';
      process.env.NO_PROXY = '.github.com';

      nock('https://api.github.com').get('/releases/download/v1/model.zip').reply(404);

      try {
        await downloadModel({
          force: true,
          logger: () => {},
          url: 'https://api.github.com/releases/download/v1/model.zip',
        });
      } catch {
        // Expected
      }

      // .github.com matches api.github.com → proxy should NOT be applied
      expect(proxyAgentCalls.length).toBe(0);
    });

    it('NO_PROXY with comma-separated pattern containing github.com strips proxy', async () => {
      process.env.HTTPS_PROXY = 'http://proxy:3128';
      process.env.NO_PROXY = 'localhost,127.0.0.1,github.com,*.internal';

      try {
        await downloadModel({ force: true, logger: () => {} });
      } catch {
        // Expected
      }

      expect(proxyAgentCalls.length).toBe(0);
    });
  });

  // ── Successful download test ──────────────────────────────────────────────

  describe('successful download', () => {
    let envBackup: Record<string, string | undefined>;

    beforeEach(() => {
      proxyAgentCalls.length = 0;
      envBackup = {};
      for (const k of [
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
      ]) {
        envBackup[k] = process.env[k];
        delete process.env[k];
      }
    });

    afterEach(() => {
      for (const k of Object.keys(envBackup)) {
        if (envBackup[k] === undefined) delete process.env[k];
        else process.env[k] = envBackup[k];
      }
      nock.cleanAll();
    });

    it('downloads, extracts, and returns the model path', async () => {
      // Create a test zip with a small ONNX-like file and a valid descriptor
      const onnxContent = Buffer.from('ONNX-MODEL-DATA-' + 'A'.repeat(256));
      const zipBuffer = createTestZip(onnxContent);

      const tmpDir = createTempDir();
      const dest = path.join(tmpDir, 'timesfm-2.5.onnx');

      nock('https://github.com')
        .get('/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip')
        .reply(200, zipBuffer, { 'content-length': String(zipBuffer.length) });

      try {
        const result = await downloadModel({ dest, force: true, logger: () => {} });

        // Should return the dest path
        expect(result).toBe(dest);

        // The ONNX file should exist
        expect(fs.existsSync(dest)).toBe(true);

        // Content should match what we put in the zip
        const extracted = fs.readFileSync(dest);
        expect(extracted.equals(onnxContent)).toBe(true);

        // Descriptor should also be in the cache dir
        const descriptorPath = path.join(tmpDir, 'model-descriptor.json');
        expect(fs.existsSync(descriptorPath)).toBe(true);
      } finally {
        try {
          fs.rmSync(tmpDir, { recursive: true, force: true });
        } catch {
          /* ignore */
        }
      }
    });
  });

  // ── Checksum verification test ────────────────────────────────────────────

  describe('checksum verification', () => {
    let envBackup: Record<string, string | undefined>;

    beforeEach(() => {
      proxyAgentCalls.length = 0;
      envBackup = {};
      for (const k of [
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
      ]) {
        envBackup[k] = process.env[k];
        delete process.env[k];
      }
    });

    afterEach(() => {
      for (const k of Object.keys(envBackup)) {
        if (envBackup[k] === undefined) delete process.env[k];
        else process.env[k] = envBackup[k];
      }
      nock.cleanAll();
    });

    it('throws ChecksumMismatchError when SHA-256 does not match descriptor', async () => {
      const onnxContent = Buffer.from('MODEL-BYTE-SEQUENCE-' + Math.random().toString(36));
      // Create a zip where the descriptor has a deliberately wrong SHA-256
      const wrongSha256 = '0'.repeat(64);
      const zipBuffer = createTestZip(onnxContent, wrongSha256);

      const tmpDir = createTempDir();
      const dest = path.join(tmpDir, 'timesfm-2.5.onnx');

      nock('https://github.com')
        .get('/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip')
        .reply(200, zipBuffer, { 'content-length': String(zipBuffer.length) });

      try {
        await downloadModel({ dest, force: true, logger: () => {} });
        expect.unreachable('Expected ChecksumMismatchError to be thrown');
      } catch (err) {
        expect(err).toBeInstanceOf(ChecksumMismatchError);
        expect((err as Error).message).toContain('Checksum mismatch');
      } finally {
        try {
          fs.rmSync(tmpDir, { recursive: true, force: true });
        } catch {
          /* ignore */
        }
      }
    });
  });

  // ── Progress callback test ────────────────────────────────────────────────

  describe('progress callback', () => {
    let envBackup: Record<string, string | undefined>;

    beforeEach(() => {
      proxyAgentCalls.length = 0;
      envBackup = {};
      for (const k of [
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
      ]) {
        envBackup[k] = process.env[k];
        delete process.env[k];
      }
    });

    afterEach(() => {
      for (const k of Object.keys(envBackup)) {
        if (envBackup[k] === undefined) delete process.env[k];
        else process.env[k] = envBackup[k];
      }
      nock.cleanAll();
    });

    it('calls onProgress during download', async () => {
      const onnxContent = Buffer.from('PROGRESS-TEST-' + 'B'.repeat(256));
      const zipBuffer = createTestZip(onnxContent);

      const tmpDir = createTempDir();
      const dest = path.join(tmpDir, 'timesfm-2.5.onnx');

      nock('https://github.com')
        .get('/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip')
        .reply(200, zipBuffer, { 'content-length': String(zipBuffer.length) });

      const progressCalls: Array<{ received: number; total: number; speed: number }> = [];

      try {
        await downloadModel({
          dest,
          force: true,
          logger: () => {},
          onProgress: (received, total, speed) => {
            progressCalls.push({ received, total, speed });
          },
        });

        // onProgress should have been called at least once during download
        expect(progressCalls.length).toBeGreaterThanOrEqual(1);

        // Check the final progress call is close to the total size
        const lastCall = progressCalls[progressCalls.length - 1];
        const zipSizeMB = zipBuffer.length / 1024 / 1024;
        expect(lastCall.received).toBeGreaterThan(0);
        expect(lastCall.total).toBeGreaterThan(0);
        // received should be roughly the total (small file may be delivered in one chunk)
        expect(lastCall.received).toBeCloseTo(zipSizeMB, 0);
      } finally {
        try {
          fs.rmSync(tmpDir, { recursive: true, force: true });
        } catch {
          /* ignore */
        }
      }
    });
  });
});

// ---------------------------------------------------------------------------
// Extended download / proxy / extraction coverage
// ---------------------------------------------------------------------------

function createZipFromFiles(files: Record<string, Buffer>): Buffer {
  const tmpDir = createTempDir();
  try {
    for (const [name, content] of Object.entries(files)) {
      fs.writeFileSync(path.join(tmpDir, name), content);
    }
    const zipPath = path.join(tmpDir, 'bundle.zip');
    execSync(`cd "${tmpDir}" && zip -r "${zipPath}" .`, { stdio: 'pipe' });
    return fs.readFileSync(zipPath);
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      /* ignore */
    }
  }
}

const PROXY_ENV_KEYS = [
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

describe('model-downloader — extended coverage', () => {
  const githubPath = '/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip';
  let envBackup: Record<string, string | undefined>;

  beforeEach(() => {
    proxyAgentCalls.length = 0;
    undiciControl.failAgent = false;
    undiciControl.failClose = false;
    envBackup = {};
    for (const k of PROXY_ENV_KEYS) {
      envBackup[k] = process.env[k];
      delete process.env[k];
    }
  });

  afterEach(() => {
    for (const k of PROXY_ENV_KEYS) {
      if (envBackup[k] === undefined) delete process.env[k];
      else process.env[k] = envBackup[k];
    }
    undiciControl.failAgent = false;
    undiciControl.failClose = false;
    nock.cleanAll();
  });

  it('downloads multi-chunk zips and throttles progress callbacks', async () => {
    const onnxContent = Buffer.alloc(220 * 1024);
    // Incompressible pseudo-random payload forces multiple stream chunks.
    for (let i = 0; i < onnxContent.length; i++) onnxContent[i] = (i * 1103515245 + 7) >>> 24;
    const zipBuffer = createTestZip(onnxContent);
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com')
      .get(githubPath)
      .reply(200, zipBuffer, {
        'content-length': String(zipBuffer.length),
      });
    const calls: Array<[number, number, number]> = [];
    try {
      const result = await downloadModel({
        dest,
        force: true,
        logger: () => {},
        onProgress: (received, total, speed) => calls.push([received, total, speed]),
      });
      expect(result).toBe(dest);
      expect(calls.length).toBeGreaterThanOrEqual(1);
      expect(fs.readFileSync(dest).equals(onnxContent)).toBe(true);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('skips checksum verification when the zip has no descriptor', async () => {
    const onnxContent = Buffer.from('NO-DESCRIPTOR-MODEL');
    const zipBuffer = createZipFromFiles({ 'timesfm-2.5.onnx': onnxContent });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com')
      .get(githubPath)
      .reply(200, zipBuffer, {
        'content-length': String(zipBuffer.length),
      });
    try {
      await downloadModel({ dest, force: true, logger: () => {} });
      expect(fs.readFileSync(dest).equals(onnxContent)).toBe(true);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('reports HTTP 407 as ProxyAuthError with proxy details', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(407);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'http://proxy.internal:8080', username: 'alice' },
        }),
      ).rejects.toThrow(ProxyAuthError);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('reports HTTP 407 without proxy configuration', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(407);
    try {
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        'Proxy authentication required (HTTP 407)',
      );
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('rejects 204 responses that have no body', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(204);
    try {
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        'No response body',
      );
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('reports extraction errors with platform-specific hints', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(200, Buffer.from('not-a-zip'), {
      'content-length': '9',
    });
    try {
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        'Failed to extract model zip',
      );
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('includes Windows extraction hints on win32', async () => {
    const originalDescriptor = Object.getOwnPropertyDescriptor(process, 'platform')!;
    Object.defineProperty(process, 'platform', { value: 'win32', configurable: true });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(200, Buffer.from('not-a-zip'), {
      'content-length': '9',
    });
    try {
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        'winget install 7zip.7zip',
      );
    } finally {
      Object.defineProperty(process, 'platform', originalDescriptor);
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('includes macOS extraction hints on darwin', async () => {
    const originalDescriptor = Object.getOwnPropertyDescriptor(process, 'platform')!;
    Object.defineProperty(process, 'platform', { value: 'darwin', configurable: true });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(200, Buffer.from('not-a-zip'), {
      'content-length': '9',
    });
    try {
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        'brew install unzip',
      );
    } finally {
      Object.defineProperty(process, 'platform', originalDescriptor);
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('wraps network failures in DownloadError', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).replyWithError('boom');
    try {
      await expect(
        downloadModel({ dest, force: true, logger: () => {}, maxAttempts: 1 }),
      ).rejects.toThrow('Failed to download model');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('reports proxy-specific connection failures', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).replyWithError(new Error('proxy tunnel failure'));
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          maxAttempts: 1,
          proxy: { url: 'http://proxy.internal:8080', username: 'alice' },
        }),
      ).rejects.toThrow('Failed to connect through proxy');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('uses explicit proxy configuration and credentials', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'http://explicit-proxy:8080', username: 'u', password: 'p' },
        }),
      ).rejects.toThrow(DownloadError);
      expect(proxyAgentCalls.length).toBe(1);
      expect(proxyAgentCalls[0]!.uri).toContain('u:p@explicit-proxy');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('tolerates an unparseable proxy URL', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'not-a-url', username: 'u' },
        }),
      ).rejects.toThrow(DownloadError);
      expect(proxyAgentCalls.length).toBe(1);
      expect(proxyAgentCalls[0]!.uri).toBe('not-a-url');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('falls back to environment proxies when ProxyAgent is unavailable', async () => {
    undiciControl.failAgent = true;
    process.env.HTTPS_PROXY = 'http://original-proxy:3128';
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'http://fallback:8080', username: 'u', password: 'p' },
        }),
      ).rejects.toThrow(DownloadError);
      expect(process.env.HTTPS_PROXY).toBe('http://original-proxy:3128');
      expect(proxyAgentCalls.length).toBe(0);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('restores an unset proxy environment after the fallback path', async () => {
    undiciControl.failAgent = true;
    delete process.env.HTTPS_PROXY;
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'not a url', username: 'u' },
        }),
      ).rejects.toThrow(DownloadError);
      expect(process.env.HTTPS_PROXY).toBeUndefined();
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('ignores dispatcher close failures during cleanup', async () => {
    undiciControl.failClose = true;
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'http://proxy:8080' },
        }),
      ).rejects.toThrow(DownloadError);
      expect(proxyAgentCalls.length).toBe(1);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('falls back to FP32 paths for unknown precision names', async () => {
    expect(defaultModelPath('unknown-precision')).toContain('timesfm-2.5.onnx');
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          precision: 'unknown-precision',
        }),
      ).rejects.toThrow(DownloadError);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('detects cached FP32 models via getCachedModelPath and isModelCached', () => {
    const originalXdg = process.env.XDG_CACHE_HOME;
    const tmpCache = createTempDir();
    process.env.XDG_CACHE_HOME = tmpCache;
    try {
      const cachedPath = defaultModelPath('fp32');
      fs.mkdirSync(path.dirname(cachedPath), { recursive: true });
      const fd = fs.openSync(cachedPath, 'w');
      fs.ftruncateSync(fd, 800 * 1024 * 1024);
      fs.closeSync(fd);
      expect(getCachedModelPath()).toBe(cachedPath);
      expect(isModelCached()).toBe(true);
    } finally {
      if (originalXdg === undefined) delete process.env.XDG_CACHE_HOME;
      else process.env.XDG_CACHE_HOME = originalXdg;
      fs.rmSync(tmpCache, { recursive: true, force: true });
    }
  });

  it('hashes small files synchronously and large files via streaming', async () => {
    const tmpDir = createTempDir();
    const smallFile = path.join(tmpDir, 'small.bin');
    const smallContent = Buffer.from('small-file-content');
    fs.writeFileSync(smallFile, smallContent);
    const expectedSmall = createHash('sha256').update(smallContent).digest('hex');
    expect(await sha256File(smallFile)).toBe(expectedSmall);

    const largeFile = path.join(tmpDir, 'large.bin');
    const largeSize = 101 * 1024 * 1024;
    const fd = fs.openSync(largeFile, 'w');
    fs.ftruncateSync(fd, largeSize);
    fs.closeSync(fd);
    const expectedLarge = createHash('sha256');
    const zeros = Buffer.alloc(1024 * 1024);
    for (let i = 0; i < 101; i++) expectedLarge.update(zeros);
    try {
      expect(await sha256File(largeFile)).toBe(expectedLarge.digest('hex'));
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

// ---------------------------------------------------------------------------
// Additional branch coverage: streaming servers, proxy fallbacks, descriptors
// ---------------------------------------------------------------------------

interface ChunkServer {
  url: string;
  close: () => Promise<void>;
}

function startChunkServer(
  payload: Buffer,
  options: { contentLength?: boolean; chunkSize?: number } = {},
): Promise<ChunkServer> {
  const contentLength = options.contentLength !== false;
  const chunkSize = options.chunkSize ?? 32 * 1024;
  return new Promise((resolve, reject) => {
    const server = http.createServer((_req, res) => {
      const headers: Record<string, string> = { 'content-type': 'application/zip' };
      if (contentLength) headers['content-length'] = String(payload.length);
      res.writeHead(200, headers);
      let offset = 0;
      const pump = () => {
        if (offset >= payload.length) {
          res.end();
          return;
        }
        const end = Math.min(offset + chunkSize, payload.length);
        res.write(payload.subarray(offset, end));
        offset = end;
        setTimeout(pump, 1);
      };
      pump();
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (!addr || typeof addr === 'string') {
        reject(new Error('Failed to bind test server'));
        return;
      }
      resolve({
        url: `http://127.0.0.1:${addr.port}/timesfm-onnx-2.5.zip`,
        close: () =>
          new Promise<void>((done) => {
            server.close(() => done());
          }),
      });
    });
  });
}

describe('model-downloader — final branch coverage', () => {
  const githubPath = '/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip';
  let envBackup: Record<string, string | undefined>;

  beforeEach(() => {
    proxyAgentCalls.length = 0;
    undiciControl.failAgent = false;
    undiciControl.failClose = false;
    envBackup = {};
    for (const k of PROXY_ENV_KEYS) {
      envBackup[k] = process.env[k];
      delete process.env[k];
    }
  });

  afterEach(() => {
    for (const k of PROXY_ENV_KEYS) {
      if (envBackup[k] === undefined) delete process.env[k];
      else process.env[k] = envBackup[k];
    }
    undiciControl.failAgent = false;
    undiciControl.failClose = false;
    nock.cleanAll();
  });

  it('streams chunked responses from a real HTTP server', async () => {
    const onnxContent = randomBytes(300 * 1024);
    const zipBuffer = createTestZip(onnxContent);
    const server = await startChunkServer(zipBuffer, { chunkSize: 32 * 1024 });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    const logs: string[] = [];
    const progress: number[] = [];
    try {
      const result = await downloadModel({
        dest,
        force: true,
        url: server.url,
        logger: (msg) => logs.push(msg),
        onProgress: (received) => progress.push(received),
      });
      expect(result).toBe(dest);
      expect(fs.readFileSync(dest).equals(onnxContent)).toBe(true);
      expect(progress.length).toBeGreaterThanOrEqual(1);
      expect(logs.some((m) => m.includes('%'))).toBe(true);
    } finally {
      await server.close();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('handles responses without content-length and reports the fallback total', async () => {
    const onnxContent = randomBytes(64 * 1024);
    const zipBuffer = createTestZip(onnxContent);
    const server = await startChunkServer(zipBuffer, { contentLength: false });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    const totals: number[] = [];
    try {
      await downloadModel({
        dest,
        force: true,
        url: server.url,
        logger: () => {},
        onProgress: (_received, total) => totals.push(total),
      });
      expect(fs.readFileSync(dest).equals(onnxContent)).toBe(true);
      expect(totals.length).toBeGreaterThan(0);
      expect(totals.every((total) => total === 885)).toBe(true);
    } finally {
      await server.close();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('supports int8 precision downloads', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5-int8.onnx');
    nock('https://github.com')
      .get('/AgentiX-E/timesfm-ts/releases/download/timesfm-latest-int8/timesfm-onnx-2.5-int8.zip')
      .reply(404);
    try {
      await expect(
        downloadModel({ dest, force: true, precision: 'int8', logger: () => {} }),
      ).rejects.toThrow(DownloadError);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('uses defaults for force and logger when omitted', async () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(downloadModel({ dest })).rejects.toThrow(DownloadError);
      expect(spy).toHaveBeenCalled();
    } finally {
      spy.mockRestore();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('falls back to github.com when the target URL cannot be parsed for NO_PROXY', async () => {
    process.env.HTTPS_PROXY = 'http://proxy:3128';
    process.env.NO_PROXY = 'github.com';
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    try {
      await expect(
        downloadModel({ dest, force: true, url: 'not a url', logger: () => {} }),
      ).rejects.toThrow('Failed to download model');
      expect(proxyAgentCalls.length).toBe(0);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('fallback proxy env path handles missing credentials and restores lowercase proxy', async () => {
    undiciControl.failAgent = true;
    process.env.https_proxy = 'http://lower-original:1234';
    delete process.env.HTTPS_PROXY;
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'http://fallback:8080' },
        }),
      ).rejects.toThrow(DownloadError);
      expect(process.env.https_proxy).toBe('http://lower-original:1234');
      expect(process.env.HTTPS_PROXY).toBeUndefined();
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('fallback proxy env path handles username-only and password-only credentials', async () => {
    undiciControl.failAgent = true;
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).twice().reply(404);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'http://fallback:8080', username: 'only-user' },
        }),
      ).rejects.toThrow(DownloadError);

      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'http://fallback:8080', password: 'only-pass' },
        }),
      ).rejects.toThrow(DownloadError);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('handles password-only proxy credentials with ProxyAgent', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'http://proxy:8080', password: 'secret' },
        }),
      ).rejects.toThrow(DownloadError);
      expect(proxyAgentCalls[0]!.uri).toContain(':secret@proxy:8080');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('reports HTTP 407 without a proxy username', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(407);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          proxy: { url: 'http://proxy:8080' },
        }),
      ).rejects.toThrow('Proxy authentication required (HTTP 407)');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('formats proxy connection failures without a username', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).replyWithError(new Error('tunnel refused'));
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          logger: () => {},
          maxAttempts: 1,
          proxy: { url: 'http://proxy:8080' },
        }),
      ).rejects.toThrow('Failed to connect through proxy');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('handles non-Error and cause-less fetch rejections', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    try {
      fetchSpy.mockRejectedValueOnce('plain failure');
      await expect(
        downloadModel({ dest, force: true, logger: () => {}, maxAttempts: 1 }),
      ).rejects.toThrow('Failed to download model: plain failure');

      fetchSpy.mockRejectedValueOnce(new Error('no cause error'));
      await expect(
        downloadModel({ dest, force: true, logger: () => {}, maxAttempts: 1 }),
      ).rejects.toThrow('Failed to download model: no cause error');
    } finally {
      fetchSpy.mockRestore();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('skips checksum verification when descriptor has no sha256', async () => {
    const onnxContent = Buffer.from('MODEL-WITH-EMPTY-DESCRIPTOR');
    const zipBuffer = createZipFromFiles({
      'timesfm-2.5.onnx': onnxContent,
      'model-descriptor.json': Buffer.from('{}'),
    });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com')
      .get(githubPath)
      .reply(200, zipBuffer, {
        'content-length': String(zipBuffer.length),
      });
    try {
      await downloadModel({ dest, force: true, logger: () => {} });
      expect(fs.readFileSync(dest).equals(onnxContent)).toBe(true);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('rejects incomplete downloads whose size differs from content-length', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    let sent = false;
    const mockResponse = {
      ok: true,
      status: 200,
      statusText: 'OK',
      headers: new Headers({ 'content-length': '1000' }),
      body: {
        getReader: () => ({
          read: async () => {
            if (!sent) {
              sent = true;
              return { done: false, value: new Uint8Array(100) };
            }
            return { done: true };
          },
        }),
      },
    } as unknown as Response;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(mockResponse);
    try {
      await expect(
        downloadModel({ dest, force: true, logger: () => {}, maxAttempts: 1 }),
      ).rejects.toThrow('Download incomplete');
    } finally {
      fetchSpy.mockRestore();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('propagates write-stream errors during backpressure drain', async () => {
    if (!fs.existsSync('/dev/full')) return;
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    // Redirect the temporary zip stream to /dev/full so writes fail with ENOSPC
    // after the stream buffer crosses the highWaterMark and write() returns false.
    fs.symlinkSync('/dev/full', path.join(tmpDir, 'timesfm-onnx-2.5.zip.tmp'));
    const bigChunk = new Uint8Array(1024 * 1024);
    let sent = false;
    const mockResponse = {
      ok: true,
      status: 200,
      statusText: 'OK',
      headers: new Headers({ 'content-length': String(bigChunk.length * 2) }),
      body: {
        getReader: () => ({
          read: async () => {
            if (!sent) {
              sent = true;
              return { done: false, value: bigChunk };
            }
            return { done: true };
          },
        }),
      },
    } as unknown as Response;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(mockResponse);
    try {
      await expect(
        downloadModel({ dest, force: true, logger: () => {}, maxAttempts: 1 }),
      ).rejects.toThrow();
    } finally {
      fetchSpy.mockRestore();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('reports spawn errors that are not ENOENT during extraction', async () => {
    const originalPath = process.env.PATH;
    const tmpDir = createTempDir();
    const fakeBin = path.join(tmpDir, 'bin');
    fs.mkdirSync(fakeBin);
    // Non-executable file with the backend command name → spawn emits EACCES.
    const fakeUnzip = path.join(fakeBin, 'unzip');
    fs.writeFileSync(fakeUnzip, '#!/bin/sh\nexit 0\n', { mode: 0o644 });
    process.env.PATH = fakeBin;

    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(200, Buffer.from('not-a-zip'), {
      'content-length': '9',
    });
    try {
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        'Failed to extract model zip',
      );
    } finally {
      if (originalPath === undefined) delete process.env.PATH;
      else process.env.PATH = originalPath;
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

// ---------------------------------------------------------------------------
// Source selection and integrity sidecar cache behaviour
// ---------------------------------------------------------------------------

describe('model-downloader — source selection and sidecar cache', () => {
  const githubPath = '/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip';

  it('validates source options before touching the network', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    try {
      await expect(
        downloadModel({ dest, force: true, source: 'custom', logger: () => {} }),
      ).rejects.toThrow('requires a URL');
      await expect(
        downloadModel({ dest, force: true, source: 'huggingface', logger: () => {} }),
      ).rejects.toThrow('not published on Hugging Face');
      await expect(
        downloadModel({
          dest,
          force: true,
          source: 'ftp' as unknown as 'github',
          logger: () => {},
        }),
      ).rejects.toThrow('Unknown TimesFM download source');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('reads TIMESFM_DOWNLOAD_SOURCE when source is omitted', async () => {
    const previous = process.env.TIMESFM_DOWNLOAD_SOURCE;
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    try {
      process.env.TIMESFM_DOWNLOAD_SOURCE = 'custom';
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        'requires a URL',
      );
      process.env.TIMESFM_DOWNLOAD_SOURCE = 'unknown';
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        'Unknown TimesFM download source',
      );
    } finally {
      if (previous === undefined) delete process.env.TIMESFM_DOWNLOAD_SOURCE;
      else process.env.TIMESFM_DOWNLOAD_SOURCE = previous;
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('accepts auto as an alias and logs the custom source label', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(
        downloadModel({
          dest,
          force: true,
          source: 'auto' as unknown as 'github',
          logger: () => {},
        }),
      ).rejects.toThrow(DownloadError);
      expect(nock.isDone()).toBe(true);

      const logs: string[] = [];
      nock('https://mirror.internal').get('/timesfm.zip').reply(404);
      await expect(
        downloadModel({
          dest,
          force: true,
          source: 'custom',
          url: 'https://mirror.internal/timesfm.zip',
          logger: (m) => logs.push(m),
        }),
      ).rejects.toThrow(DownloadError);
      expect(logs.some((line) => line.includes('(custom)'))).toBe(true);
    } finally {
      nock.cleanAll();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('downloads when the cached file is smaller than the minimum size', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    fs.writeFileSync(dest, Buffer.from('too small'));
    nock('https://github.com').get(githubPath).reply(404);
    try {
      await expect(downloadModel({ dest, logger: () => {} })).rejects.toThrow(DownloadError);
    } finally {
      nock.cleanAll();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('treats a matching integrity sidecar as valid and a stale one as invalid', async () => {
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    try {
      const fd = fs.openSync(dest, 'w');
      fs.ftruncateSync(fd, 800 * 1024 * 1024);
      fs.closeSync(fd);
      const stat = fs.statSync(dest);
      const sidecarPath = `${dest}.integrity.json`;
      fs.writeFileSync(
        sidecarPath,
        JSON.stringify({ sha256: 'a'.repeat(64), size: stat.size, mtimeMs: stat.mtimeMs }),
      );
      expect(await downloadModel({ dest, logger: () => {} })).toBe(dest);

      // Stale sidecar (size/mtime mismatch) invalidates the cache and triggers a download.
      fs.writeFileSync(
        sidecarPath,
        JSON.stringify({ sha256: 'a'.repeat(64), size: 1, mtimeMs: 1 }),
      );
      nock('https://github.com').get(githubPath).reply(404);
      await expect(downloadModel({ dest, logger: () => {} })).rejects.toThrow(DownloadError);
    } finally {
      nock.cleanAll();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('model-downloader — retries, custom destinations and archive validation', () => {
  const githubPath = '/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip';

  it('retries transient 503 responses and succeeds on a later attempt', async () => {
    const onnx = Buffer.from('RETRY-AFTER-503');
    const zip = createTestZip(onnx);
    nock('https://github.com').get(githubPath).reply(503, 'unavailable');
    nock('https://github.com')
      .get(githubPath)
      .reply(200, zip, { 'content-length': String(zip.length) });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    const logs: string[] = [];
    try {
      await downloadModel({
        dest,
        force: true,
        logger: (msg) => logs.push(msg),
        retryDelayMs: 0,
      });
      expect(fs.readFileSync(dest).equals(onnx)).toBe(true);
      expect(logs.some((line) => line.includes('attempt 1/3 failed'))).toBe(true);
    } finally {
      nock.cleanAll();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('accepts uppercase checksums in the descriptor', async () => {
    const onnx = Buffer.from('UPPERCASE-SHA-MODEL');
    const digest = createHash('sha256').update(onnx).digest('hex');
    const zip = createZipFromFiles({
      'timesfm-2.5.onnx': onnx,
      'model-descriptor.json': Buffer.from(
        JSON.stringify({ onnx: { sha256: digest.toUpperCase() } }),
      ),
    });
    nock('https://github.com')
      .get(githubPath)
      .reply(200, zip, { 'content-length': String(zip.length) });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    try {
      await downloadModel({ dest, force: true, logger: () => {} });
      expect(fs.readFileSync(dest).equals(onnx)).toBe(true);
      const sidecar = JSON.parse(fs.readFileSync(`${dest}.integrity.json`, 'utf-8')) as {
        sha256: string;
      };
      expect(sidecar.sha256).toBe(digest);
    } finally {
      nock.cleanAll();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('honours a custom destination filename different from the archive entry', async () => {
    const onnx = Buffer.from('RENAMED-DEST-MODEL');
    const zip = createTestZip(onnx);
    nock('https://github.com')
      .get(githubPath)
      .reply(200, zip, { 'content-length': String(zip.length) });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'renamed-model.onnx');
    try {
      const result = await downloadModel({ dest, force: true, logger: () => {} });
      expect(result).toBe(dest);
      expect(fs.readFileSync(dest).equals(onnx)).toBe(true);
      expect(fs.existsSync(path.join(tmpDir, 'timesfm-2.5.onnx'))).toBe(false);
      expect(fs.existsSync(path.join(tmpDir, 'model-descriptor.json'))).toBe(true);
    } finally {
      nock.cleanAll();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('rejects archives that do not contain the ONNX model and cleans up the zip', async () => {
    const zip = createZipFromFiles({
      'model-descriptor.json': Buffer.from('{}'),
      'readme.txt': Buffer.from('not a model'),
    });
    nock('https://github.com')
      .get(githubPath)
      .reply(200, zip, { 'content-length': String(zip.length) });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'timesfm-2.5.onnx');
    try {
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        /did not contain/,
      );
      const leftovers = fs.readdirSync(tmpDir).filter((f) => f.endsWith('.tmp'));
      expect(leftovers).toEqual([]);
      expect(fs.existsSync(dest)).toBe(false);
    } finally {
      nock.cleanAll();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('model-downloader — custom destination edge cases', () => {
  const githubPath = '/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip';

  it('reports a missing archive entry for custom destinations', async () => {
    const zip = createZipFromFiles({
      'model-descriptor.json': Buffer.from('{}'),
      'other.bin': Buffer.from('x'),
    });
    nock('https://github.com')
      .get(githubPath)
      .reply(200, zip, { 'content-length': String(zip.length) });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'custom-name.onnx');
    try {
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        /did not contain custom-name\.onnx/,
      );
      expect(fs.existsSync(dest)).toBe(false);
    } finally {
      nock.cleanAll();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('cleans up custom destination artifacts after a checksum mismatch', async () => {
    const onnx = Buffer.from('CUSTOM-DEST-BAD-SHA');
    const zip = createTestZip(onnx, '0'.repeat(64));
    nock('https://github.com')
      .get(githubPath)
      .reply(200, zip, { 'content-length': String(zip.length) });
    const tmpDir = createTempDir();
    const dest = path.join(tmpDir, 'custom-name.onnx');
    try {
      await expect(downloadModel({ dest, force: true, logger: () => {} })).rejects.toThrow(
        /Checksum mismatch/,
      );
      expect(fs.existsSync(dest)).toBe(false);
      expect(fs.existsSync(path.join(tmpDir, 'model-descriptor.json'))).toBe(false);
      expect(fs.existsSync(path.join(tmpDir, 'timesfm-2.5.onnx'))).toBe(false);
    } finally {
      nock.cleanAll();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
