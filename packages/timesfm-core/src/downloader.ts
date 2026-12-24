/**
 * Shared model download engine.
 *
 * Both the TimesFM 2.5 downloader (`model-downloader.ts`) and the Chronos-2
 * downloader (`@agentix-e/timesfm-node/chronos2-downloader.ts`) are built on
 * this module so that proxy handling, streaming, retries, progress reporting,
 * integrity verification, archive extraction and cache validation behave
 * identically across models.
 *
 * The engine is intentionally transport-only: callers describe the error
 * messages and the post-download verification steps, while this module owns
 * the HTTP streaming pipeline.
 */

import * as fs from 'node:fs';
import { createWriteStream } from 'node:fs';
import { rename as renameAsync, rm as rmAsync } from 'node:fs/promises';
import { createHash, type Hash } from 'node:crypto';
import { spawn } from 'node:child_process';
import { finished } from 'node:stream/promises';
import { DownloadError, ChecksumMismatchError } from './errors.js';

// ─── Proxy configuration ─────────────────────────────────────────────────────

/**
 * Proxy configuration for downloading models through corporate firewalls.
 *
 * Resolution priority:
 *   1. Explicit `proxy` parameter
 *   2. `TIMESFM_PROXY_URL` environment variable (+ optional
 *      `TIMESFM_PROXY_USERNAME` / `TIMESFM_PROXY_PASSWORD` /
 *      `TIMESFM_PROXY_PASSWORD_FILE`)
 *   3. Standard `HTTPS_PROXY` / `https_proxy` / `HTTP_PROXY` / `http_proxy`
 *      environment variables (subject to `NO_PROXY` / `no_proxy`)
 */
export interface ProxyConfig {
  /** Proxy URL (e.g. http://proxy.company.com:8080 or socks5://proxy:1080) */
  url: string;
  /** Username for proxy authentication */
  username?: string;
  /**
   * Password for proxy authentication.
   *
   * **Security:** This field is a plain string property and will be
   * serialized by `JSON.stringify()` or structured logging.  Prefer
   * environment variables (`TIMESFM_PROXY_PASSWORD`) or file-based
   * secrets (`TIMESFM_PROXY_PASSWORD_FILE`) over programmatic
   * construction of ProxyConfig objects containing passwords.
   */
  password?: string;
}

/**
 * Download source selector shared by all model downloaders (TimesFM, Chronos-2, Chronos-3).
 *
 * - `github`: GitHub Release asset hosted by this repository.
 * - `huggingface`: upstream file served directly by Hugging Face.
 * - `custom`: explicit `url` provided by the caller (mirror / local server).
 * - `auto`: model-specific preference chain (GitHub with Hugging Face fallback).
 */
export type DownloadSource = 'auto' | 'github' | 'huggingface' | 'custom';

/**
 * Match a single `NO_PROXY` entry against a target hostname.
 *
 * Supports wildcards (`*`), optional leading dots, optional `:port` suffixes
 * (ignored because the target is compared by hostname) and both exact and
 * subdomain-suffix matching, matching cURL's domain suffix behaviour
 * (`.example.com` and `example.com` both match the bare host and subdomains).
 */
function matchesNoProxy(pattern: string, targetHost: string): boolean {
  let candidate = pattern.trim().toLowerCase();
  if (!candidate) return false;
  if (candidate === '*') return true;

  if (candidate.startsWith('[')) {
    // Bracketed IPv6 literal, optionally followed by :port.
    const closing = candidate.indexOf(']');
    if (closing !== -1) candidate = candidate.slice(1, closing);
  } else {
    const firstColon = candidate.indexOf(':');
    if (firstColon !== -1 && firstColon === candidate.lastIndexOf(':')) {
      candidate = candidate.slice(0, firstColon);
    }
  }

  if (candidate.startsWith('.')) candidate = candidate.slice(1);
  if (!candidate) return false;

  let host = targetHost;
  if (host.startsWith('[') && host.endsWith(']')) host = host.slice(1, -1);

  return host === candidate || host.endsWith(`.${candidate}`);
}

/**
 * Resolve proxy configuration with cascading priority.
 *
 * Priority: explicit proxy → TIMESFM_PROXY_* env vars → standard *_proxy env vars.
 * `NO_PROXY` / `no_proxy` excludes the download host (wildcards, domain suffixes,
 * exact hostnames and optional `:port` suffixes supported).
 */
export function resolveProxyConfig(options?: {
  proxy?: ProxyConfig;
  url?: string;
}): ProxyConfig | null {
  // 1. Explicit proxy parameter
  if (options?.proxy?.url) {
    return options.proxy;
  }

  // 2. TIMESFM-specific environment variables
  const timesfmProxyUrl = process.env.TIMESFM_PROXY_URL;
  if (timesfmProxyUrl) {
    let password = process.env.TIMESFM_PROXY_PASSWORD || undefined;
    if (!password) {
      const passwordFile = process.env.TIMESFM_PROXY_PASSWORD_FILE;
      if (passwordFile) {
        try {
          password = fs.readFileSync(passwordFile, 'utf-8').trim();
        } catch {
          // File not found or unreadable — leave password undefined
        }
      }
    }
    return {
      url: timesfmProxyUrl,
      username: process.env.TIMESFM_PROXY_USERNAME || undefined,
      password,
    };
  }

  // 3. Standard environment variables (HTTPS_PROXY first since we use HTTPS)
  const noProxy = (process.env.NO_PROXY || process.env.no_proxy || '').toLowerCase();

  const standardUrl =
    process.env.HTTPS_PROXY ||
    process.env.https_proxy ||
    process.env.HTTP_PROXY ||
    process.env.http_proxy;

  if (standardUrl && noProxy) {
    const noProxyPatterns = noProxy
      .split(',')
      .map((p) => p.trim())
      .filter(Boolean);
    const targetHost = (() => {
      try {
        const url = options?.url ?? 'https://github.com';
        return new URL(url).hostname.toLowerCase();
      } catch {
        return 'github.com';
      }
    })();
    const isExcluded = noProxyPatterns.some((p) => matchesNoProxy(p, targetHost));
    if (!isExcluded) {
      return { url: standardUrl };
    }
    return null;
  }

  if (standardUrl) {
    return { url: standardUrl };
  }

  return null;
}

function withProxyCredentials(proxy: ProxyConfig): string {
  let proxyUrl = proxy.url;
  if (proxy.username || proxy.password) {
    try {
      const parsed = new URL(proxy.url);
      parsed.username = proxy.username || '';
      parsed.password = proxy.password || '';
      proxyUrl = parsed.toString();
    } catch {
      // If URL parsing fails, use the raw URL
    }
  }
  return proxyUrl;
}

function applyProxyEnv(proxy: ProxyConfig): () => void {
  const keys = ['HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy'] as const;
  const saved: Record<string, string | undefined> = {};
  for (const key of keys) saved[key] = process.env[key];

  const proxyUrl = withProxyCredentials(proxy);
  for (const key of keys) process.env[key] = proxyUrl;

  return () => {
    for (const key of keys) {
      if (saved[key] !== undefined) {
        process.env[key] = saved[key];
      } else {
        delete process.env[key];
      }
    }
  };
}

/**
 * Apply proxy configuration to fetch options using Node.js undici dispatcher.
 *
 * Falls back to temporary environment variables when the dynamic import of
 * `undici` fails (bundled environments).  Returns cleanup hooks that callers
 * MUST invoke in a `finally` block.
 */
async function applyProxyToFetch(proxy: ProxyConfig | null): Promise<{
  fetchOptions: Pick<RequestInit, 'dispatcher'>;
  restoreEnv?: () => void;
  dispose?: () => Promise<void>;
}> {
  if (!proxy) return { fetchOptions: {} };

  try {
    const undici = await import('undici');
    const ProxyAgent = undici.ProxyAgent;
    const proxyUrl = withProxyCredentials(proxy);

    const dispatcher = new ProxyAgent({
      uri: proxyUrl,
      keepAliveTimeout: 10_000,
      keepAliveMaxTimeout: 30_000,
    });

    return {
      fetchOptions: { dispatcher: dispatcher as RequestInit['dispatcher'] },
      dispose: async () => {
        try {
          await (dispatcher as { close?: () => Promise<void> }).close?.();
        } catch {
          // Best-effort cleanup
        }
      },
    };
  } catch {
    const restoreEnv = applyProxyEnv(proxy);
    return { fetchOptions: {}, restoreEnv };
  }
}

// ─── Error message contract ──────────────────────────────────────────────────

/** Model-specific error constructors injected into the shared transport. */
export interface DownloadMessageBuilders {
  networkError: (ctx: { url: string; proxy: ProxyConfig | null; message: string }) => Error;
  httpError: (ctx: { url: string; proxy: ProxyConfig | null; response: Response }) => Error;
  noBody: (ctx: { url: string; proxy: ProxyConfig | null; status: number }) => Error;
  /** Optional; falls back to a generic DownloadError mentioning the sizes. */
  incomplete?: (ctx: { expected: number; received: number }) => Error;
  /** Optional; falls back to a generic ChecksumMismatchError. */
  checksumMismatch?: (ctx: { expected: string; received: string }) => Error;
  /** Optional specialized size-mismatch error; falls back to `incomplete`. */
  sizeMismatch?: (ctx: { expected: number; received: number }) => Error;
}

// ─── Download options ────────────────────────────────────────────────────────

export interface DownloadFileOptions {
  /** Source URL. */
  url: string;
  /** Partial file path written while streaming. */
  tempPath: string;
  /** Model-specific error message builders. */
  messages: DownloadMessageBuilders;
  /** Human-readable model label used in retry logs. */
  label: string;
  /** Resolved proxy (use {@link resolveProxyConfig} to build it). */
  proxy?: ProxyConfig | null;
  /** Extra request headers. */
  headers?: Record<string, string>;
  /** When set, the streamed bytes are hashed and compared against this digest. */
  expectedSha256?: string | null;
  /** When set, the streamed byte count must match this exact value. */
  expectedBytes?: number | null;
  /** When true, a Content-Length mismatch throws `messages.incomplete`. */
  verifyContentLength?: boolean;
  /** Total size to expose when the server omits Content-Length. */
  fallbackTotalBytes?: number;
  /** Total attempts including the first. Default `1`. */
  maxAttempts?: number;
  /** Delay between retries in milliseconds. Default `0`. */
  retryDelayMs?: number;
  /** Minimum interval between throttled `onProgress` callbacks. Default `200`. */
  progressIntervalMs?: number;
  /** If set, log progress lines whenever `receivedBytes` crosses these buckets. */
  logEveryBytes?: number;
  /** Progress callback with byte counts and bytes-per-second speed. */
  onProgress?: (receivedBytes: number, totalBytes: number | null, bytesPerSecond: number) => void;
  /** Formats progress log lines when `logEveryBytes` is set. */
  formatProgressLog?: (receivedBytes: number, totalBytes: number, bytesPerSecond: number) => string;
  /** Diagnostic logger. */
  log?: (message: string) => void;
  /** Runs before each attempt (e.g. removing a stale partial file). */
  beforeAttempt?: () => void | Promise<void>;
  /** Builds the error thrown after all attempts fail. Default rethrows the last error. */
  exhaustedError?: (ctx: { url: string; attempts: number; lastError: Error }) => Error;
}

export interface DownloadFileResult {
  receivedBytes: number;
  /** Hex digest of the streamed bytes when `expectedSha256` was provided. */
  sha256: string | null;
  /** Parsed Content-Length header, or 0 when absent. */
  contentLength: number;
}

// ─── Retry classification ────────────────────────────────────────────────────

const NON_RETRYABLE = Symbol('timesfm.nonRetryable');
type MarkedError = Error & { [NON_RETRYABLE]?: boolean };

function markNonRetryable(error: Error): Error {
  if (error && typeof error === 'object') {
    (error as MarkedError)[NON_RETRYABLE] = true;
  }
  return error;
}

/**
 * Decide whether a failed attempt may succeed on retry.
 *
 * Checksum/size verification failures are permanent (retrying would waste a
 * full transfer).  HTTP client errors (except 408 Request Timeout and
 * 429 Too Many Requests) are permanent as well.  Network errors, truncated
 * transfers and 5xx responses are retryable.
 */
function isRetryableError(error: Error): boolean {
  if (error instanceof ChecksumMismatchError) return false;
  if ((error as MarkedError)[NON_RETRYABLE]) return false;
  const status = (error as { httpStatus?: unknown }).httpStatus;
  if (typeof status === 'number' && status > 0) {
    return status >= 500 || status === 408 || status === 429;
  }
  return true;
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function cleanupStream(stream: fs.WriteStream, tempPath: string): Promise<void> {
  stream.on('error', () => {
    /* ignore stream errors during cleanup */
  });
  stream.destroy();
  await finished(stream).catch(() => {
    /* expected ERR_STREAM_PREMATURE_CLOSE after destroy */
  });
  fs.rmSync(tempPath, { force: true });
}

async function downloadFileOnce(
  options: DownloadFileOptions,
  proxyConfig: ProxyConfig | null,
): Promise<DownloadFileResult> {
  const {
    fetchOptions: proxyFetchOpts,
    restoreEnv,
    dispose,
  } = await applyProxyToFetch(proxyConfig);

  try {
    const fetchOptions: RequestInit = {
      redirect: 'follow',
      headers: {
        Accept: 'application/octet-stream',
        'Accept-Encoding': 'identity',
        ...options.headers,
      },
      ...proxyFetchOpts,
    };

    let response: Response;
    try {
      response = await fetch(options.url, fetchOptions);
    } catch (err) {
      const baseMessage = err instanceof Error ? err.message : String(err);
      const cause = err instanceof Error ? err.cause : undefined;
      const message = cause instanceof Error ? `${baseMessage}: ${cause.message}` : baseMessage;
      throw options.messages.networkError({ url: options.url, proxy: proxyConfig, message });
    }

    if (!response.ok) {
      throw options.messages.httpError({
        url: options.url,
        proxy: proxyConfig,
        response,
      });
    }

    const rawLength = parseInt(response.headers.get('content-length') || '0', 10);
    const contentEncoding = response.headers.get('content-encoding')?.trim().toLowerCase();
    const encodedBody = Boolean(contentEncoding && contentEncoding !== 'identity');
    const total = !encodedBody && Number.isFinite(rawLength) && rawLength > 0 ? rawLength : 0;
    const fallbackTotal = options.fallbackTotalBytes;
    const totalBytesForLog = total > 0 ? total : (fallbackTotal ?? 0);
    const totalForCallback: number | null = total > 0 ? total : null;

    const reader = response.body?.getReader();
    if (!reader) {
      throw options.messages.noBody({
        url: options.url,
        proxy: proxyConfig,
        status: response.status,
      });
    }

    const fileStream = createWriteStream(options.tempPath);
    let streamError: Error | null = null;
    fileStream.on('error', (err) => {
      streamError ??= err;
    });
    let received = 0;
    const startTime = Date.now();
    let lastLogBucket = -1;
    let lastProgressAt = 0;
    const progressInterval = options.progressIntervalMs ?? 200;
    const hasher: Hash | null = options.expectedSha256 ? createHash('sha256') : null;

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          if (streamError) throw streamError;
          received += value.length;
          hasher?.update(value);

          const writeOk = fileStream.write(value);
          if (!writeOk) {
            await new Promise<void>((resolve, reject) => {
              const onDrain = () => {
                cleanup();
                resolve();
              };
              const onError = (err: Error) => {
                cleanup();
                reject(err);
              };
              const cleanup = () => {
                fileStream.off('drain', onDrain);
                fileStream.off('error', onError);
              };
              fileStream.once('drain', onDrain);
              fileStream.once('error', onError);
            });
          }
          if (streamError) throw streamError;

          const elapsed = (Date.now() - startTime) / 1000;
          const speed = received / Math.max(elapsed, 1e-3);

          if (options.onProgress) {
            const now = Date.now();
            if (now - lastProgressAt >= progressInterval) {
              lastProgressAt = now;
              options.onProgress(received, totalForCallback, speed);
            }
          }

          if (options.logEveryBytes && options.log && options.formatProgressLog) {
            const logBucket = Math.floor(received / options.logEveryBytes);
            if (logBucket !== lastLogBucket) {
              lastLogBucket = logBucket;
              options.log(options.formatProgressLog(received, totalBytesForLog, speed));
            }
          }
        }
      }

      if (streamError) throw streamError;
      // Wait for 'close' (not the end callback) so asynchronous write errors
      // such as ENOSPC are observed before reporting success.
      await new Promise<void>((resolve, reject) => {
        const onError = (err: Error) => {
          cleanup();
          reject(err);
        };
        const onClose = () => {
          cleanup();
          if (streamError) reject(streamError);
          else resolve();
        };
        const cleanup = () => {
          fileStream.off('error', onError);
          fileStream.off('close', onClose);
        };
        fileStream.once('error', onError);
        fileStream.once('close', onClose);
        fileStream.end();
      });
      if (streamError) throw streamError;

      const finalElapsed = (Date.now() - startTime) / 1000;
      if (options.onProgress) {
        options.onProgress(received, totalForCallback, received / Math.max(finalElapsed, 1e-3));
      }

      if (options.verifyContentLength && total > 0 && received !== total) {
        const mismatch = { expected: total, received };
        throw options.messages.incomplete
          ? options.messages.incomplete(mismatch)
          : new DownloadError(
              `Download incomplete: expected ${mismatch.expected} bytes, got ${mismatch.received} bytes.`,
              0,
            );
      }

      let digest: string | null = null;
      if (hasher) {
        digest = hasher.digest('hex');
        const expected = options.expectedSha256!.toLowerCase();
        if (digest !== expected) {
          const mismatch = { expected, received: digest };
          const checksumError = options.messages.checksumMismatch
            ? options.messages.checksumMismatch(mismatch)
            : new ChecksumMismatchError(
                `Checksum mismatch!\n  Expected: ${mismatch.expected}\n  Got:      ${mismatch.received}`,
              );
          throw markNonRetryable(checksumError);
        }
      }

      if (options.expectedBytes != null && received !== options.expectedBytes) {
        const mismatch = { expected: options.expectedBytes, received };
        const sizeError = options.messages.sizeMismatch
          ? options.messages.sizeMismatch(mismatch)
          : options.messages.incomplete
            ? options.messages.incomplete(mismatch)
            : new DownloadError(
                `Download incomplete: expected ${mismatch.expected} bytes, got ${mismatch.received} bytes.`,
                0,
              );
        throw markNonRetryable(sizeError);
      }

      return { receivedBytes: received, sha256: digest, contentLength: total };
    } catch (err) {
      try {
        await reader.cancel();
      } catch {
        // Reader may already be closed or errored — best-effort cleanup.
      }
      await cleanupStream(fileStream, options.tempPath);
      throw err;
    }
  } finally {
    restoreEnv?.();
    await dispose?.();
  }
}

/**
 * Stream a file download with proxy support, optional retries, progress
 * callbacks and integrity verification.
 *
 * Downloads are written to `tempPath`; callers atomically move or extract the
 * file after this function resolves.  Checksum and size mismatches fail fast
 * (they are never retried).
 */
export async function downloadFile(options: DownloadFileOptions): Promise<DownloadFileResult> {
  const maxAttempts = Math.max(1, Math.floor(options.maxAttempts ?? 1));
  const retryDelayMs = Math.max(0, options.retryDelayMs ?? 0);
  const log = options.log ?? (() => {});
  const proxyConfig = options.proxy ?? null;
  let lastError: Error = new DownloadError(`Failed to download ${options.label}`, 0);

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      await options.beforeAttempt?.();
      return await downloadFileOnce(options, proxyConfig);
    } catch (error) {
      lastError = error instanceof Error ? error : new Error(String(error));
      if (!isRetryableError(lastError)) throw lastError;
      if (attempt < maxAttempts) {
        log(
          `${options.label} download attempt ${attempt}/${maxAttempts} failed: ${lastError.message}; retrying.`,
        );
        if (retryDelayMs > 0) await delay(retryDelayMs);
      }
    }
  }

  if (options.exhaustedError) {
    throw options.exhaustedError({
      url: options.url,
      attempts: maxAttempts,
      lastError,
    });
  }
  throw lastError;
}

// ─── Filesystem helpers ──────────────────────────────────────────────────────

/**
 * Move a verified file into its final location.
 *
 * On POSIX platforms `rename` atomically replaces an existing destination.
 * On Windows `rename` fails when the destination exists, so the old file is
 * removed first (the only window where the final path is absent).
 */
export async function replaceFile(sourcePath: string, targetPath: string): Promise<void> {
  if (process.platform === 'win32') {
    await rmAsync(targetPath, { force: true });
  }
  await renameAsync(sourcePath, targetPath);
}

// ─── SHA-256 helpers ─────────────────────────────────────────────────────────

/**
 * Compute SHA-256 of a file using a streaming pipeline (64 KiB chunks).
 *
 * Exported for unit testing; not part of the package's public API.
 *
 * @internal
 */
export async function sha256File(filePath: string): Promise<string> {
  const { createReadStream } = await import('node:fs');
  const { pipeline } = await import('node:stream/promises');
  const hasher = createHash('sha256');
  await pipeline(createReadStream(filePath, { highWaterMark: 64 * 1024 }), hasher);
  return hasher.digest('hex');
}

// ─── Integrity sidecar ───────────────────────────────────────────────────────

/** Integrity marker persisted next to a verified model file. */
export interface IntegrityRecord {
  sha256: string;
  size: number;
  mtimeMs: number;
}

/** Sidecar path used to cache a verified model's checksum and stat metadata. */
export function integritySidecarPath(filePath: string): string {
  return `${filePath}.integrity.json`;
}

/** Read a sidecar directly (synchronous; used by cache probes). */
export function readIntegrityRecordSync(filePath: string): IntegrityRecord | null {
  try {
    const parsed = JSON.parse(
      fs.readFileSync(integritySidecarPath(filePath), 'utf-8'),
    ) as Partial<IntegrityRecord>;
    if (
      typeof parsed.sha256 === 'string' &&
      typeof parsed.size === 'number' &&
      typeof parsed.mtimeMs === 'number'
    ) {
      return { sha256: parsed.sha256, size: parsed.size, mtimeMs: parsed.mtimeMs };
    }
    return null;
  } catch {
    return null;
  }
}

function writeIntegrityRecord(filePath: string, sha256: string): void {
  try {
    const stat = fs.statSync(filePath);
    const record: IntegrityRecord = {
      sha256: sha256.toLowerCase(),
      size: stat.size,
      mtimeMs: stat.mtimeMs,
    };
    fs.writeFileSync(integritySidecarPath(filePath), JSON.stringify(record));
  } catch {
    // Best-effort: sidecar is an optimization, never required for correctness.
  }
}

/**
 * Record a verified file's checksum in its sidecar.  Call after moving the
 * final file into place.
 */
export function recordVerifiedFile(filePath: string, sha256: string): void {
  writeIntegrityRecord(filePath, sha256);
}

/**
 * Verify a cached model file against the expected checksum and optional byte
 * size, using the integrity sidecar to avoid re-hashing large files on every
 * invocation.
 *
 * The sidecar is only trusted when its size and mtime match the current file
 * and its digest matches the expected checksum; otherwise the full file is
 * re-hashed and the sidecar refreshed.
 */
export async function verifyFileIntegrity(
  filePath: string,
  options: { sha256: string; expectedBytes?: number | null },
): Promise<boolean> {
  const expected = options.sha256.toLowerCase();
  let stat: fs.Stats;
  try {
    stat = fs.statSync(filePath);
  } catch {
    return false;
  }
  if (options.expectedBytes != null && stat.size !== options.expectedBytes) {
    return false;
  }

  const sidecar = readIntegrityRecordSync(filePath);
  if (
    sidecar &&
    sidecar.sha256 === expected &&
    sidecar.size === stat.size &&
    sidecar.mtimeMs === stat.mtimeMs
  ) {
    return true;
  }

  const actual = await sha256File(filePath);
  if (actual !== expected) {
    return false;
  }
  writeIntegrityRecord(filePath, actual);
  return true;
}

// ─── Cross-platform zip extraction ───────────────────────────────────────────

/** Spawn a subprocess for extraction, reject on non-zero exit. */
function spawnExtractor(command: string, args: string[]): Promise<void> {
  return new Promise((resolve, reject) => {
    const proc = spawn(command, args, {
      stdio: ['ignore', 'ignore', 'pipe'],
      timeout: 120_000,
    });
    let stderr = '';
    proc.stderr?.on('data', (d: Buffer) => {
      stderr += d.toString();
    });
    proc.on('error', (err: NodeJS.ErrnoException) => {
      if (err.code === 'ENOENT') {
        reject(new Error(`"${command}" not found on PATH`));
      } else {
        reject(new Error(`${command}: ${err.message}`));
      }
    });
    proc.on('close', (code: number) => {
      if (code === 0) resolve();
      else reject(new Error(`${command} exited with code ${code}: ${stderr.slice(0, 200)}`));
    });
  });
}

/**
 * Extract a zip file to a target directory.
 *
 * Tries multiple extraction backends in platform-aware order:
 *   - Windows: PowerShell Expand-Archive → 7z → unzip
 *   - Unix (Linux / macOS / BSD): unzip → 7z
 */
export async function extractZip(zipPath: string, outDir: string): Promise<void> {
  const platform = process.platform;
  let backends: Array<() => Promise<void>>;

  if (platform === 'win32') {
    backends = [
      () => {
        const escapedZip = zipPath.replace(/'/g, "''");
        const escapedDir = outDir.replace(/'/g, "''");
        const psCmd = `Expand-Archive -Path '${escapedZip}' -DestinationPath '${escapedDir}' -Force`;
        return spawnExtractor('powershell', ['-NoProfile', '-Command', psCmd]);
      },
      () => spawnExtractor('7z', ['x', `-o${outDir}`, '-y', zipPath]),
      () => spawnExtractor('unzip', ['-o', zipPath, '-d', outDir]),
    ];
  } else {
    backends = [
      () => spawnExtractor('unzip', ['-o', zipPath, '-d', outDir]),
      () => spawnExtractor('7z', ['x', `-o${outDir}`, '-y', zipPath]),
    ];
  }

  const errors: string[] = [];

  for (const backend of backends) {
    try {
      await backend();
      return;
    } catch (err) {
      errors.push((err as Error).message);
    }
  }

  const installHint =
    platform === 'win32'
      ? 'Install 7-Zip: winget install 7zip.7zip'
      : platform === 'darwin'
        ? 'Install unzip: brew install unzip'
        : 'Install unzip: apt-get install unzip  or  yum install unzip';

  throw new DownloadError(
    `Failed to extract model zip. Tried ${backends.length} backend(s) — all failed:\n` +
      errors.map((e, i) => `  ${i + 1}. ${e}`).join('\n') +
      `\n\nPlatform-specific fix: ${installHint}` +
      `\n\nAlternatively, extract manually:\n` +
      `  unzip ${zipPath} -d ${outDir}`,
    0,
  );
}
