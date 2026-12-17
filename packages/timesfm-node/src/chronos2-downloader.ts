/**
 * Downloader and cache manager for the Chronos-2 ONNX model
 * (OpenSTEF/chronos-2-onnx dynamic fp32 export, Apache-2.0 weights).
 *
 * The package is code-only; this helper fetches the 478 MB model once,
 * verifies its SHA-256 checksum, and stores it in a user cache directory
 * (`$XDG_CACHE_HOME/timesfm-ts/chronos-2.onnx`, falling back to
 * `~/.cache/timesfm-ts/chronos-2.onnx`).  Repeated calls reuse the cached
 * file unless `force` is set.
 */

import * as fs from 'node:fs';
import * as fsp from 'node:fs/promises';
import * as path from 'node:path';
import * as os from 'node:os';
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import type { ReadableStream as NodeWebReadableStream } from 'node:stream/web';
import { ChecksumMismatchError, DownloadError } from '@agentix-e/timesfm-core';

/** Official Hugging Face URL of the dynamic fp32 Chronos-2 ONNX export. */
export const CHRONOS2_DEFAULT_MODEL_URL =
  'https://huggingface.co/OpenSTEF/chronos-2-onnx/resolve/main/chronos-2.onnx';

/** SHA-256 checksum of the dynamic fp32 Chronos-2 ONNX export. */
export const CHRONOS2_DEFAULT_MODEL_SHA256 =
  '753116fbb02e99278650fa685bd419529cda0e446961f836014f1ac9588b9627';

/** Exact byte size of the dynamic fp32 Chronos-2 ONNX export. */
export const CHRONOS2_DEFAULT_MODEL_BYTES = 478_545_310;

/** Options for {@link downloadChronos2Model}. */
export interface Chronos2DownloadOptions {
  /** Destination file path. Defaults to {@link defaultChronos2ModelPath}. */
  outputPath?: string;
  /** Source URL. Defaults to {@link CHRONOS2_DEFAULT_MODEL_URL}. */
  url?: string;
  /** Expected SHA-256 hex digest (case-insensitive). Defaults to the pinned fp32 hash. */
  sha256?: string;
  /** Expected byte size. Pass `null` to skip the size check. Defaults to the pinned fp32 size. */
  expectedBytes?: number | null;
  /** Re-download even when a valid cached file exists. Default `false`. */
  force?: boolean;
  /** Total download attempts (including the first). Default `3`. */
  maxAttempts?: number;
  /** Delay between retry attempts in milliseconds. Default `1000`. */
  retryDelayMs?: number;
  /** Called as chunks arrive with the cumulative byte count and total size if known. */
  onProgress?: (receivedBytes: number, totalBytes: number | null) => void;
  /** Optional diagnostic logger. */
  log?: (message: string) => void;
}

/** Default cache location for the Chronos-2 ONNX model. */
export function defaultChronos2ModelPath(): string {
  const base = process.env.XDG_CACHE_HOME || path.join(os.homedir(), '.cache');
  return path.join(base, 'timesfm-ts', 'chronos-2.onnx');
}

async function hashFile(filePath: string): Promise<string> {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(filePath)) {
    hash.update(chunk as Buffer);
  }
  return hash.digest('hex');
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function downloadOnce(
  url: string,
  target: string,
  tempPath: string,
  sha256: string,
  expectedBytes: number | null,
  onProgress: Chronos2DownloadOptions['onProgress'],
): Promise<void> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new DownloadError(
      `Failed to download Chronos-2 model from ${url}: HTTP ${response.status} ${response.statusText}`,
      response.status,
    );
  }
  if (!response.body) {
    throw new DownloadError(
      `Failed to download Chronos-2 model from ${url}: response body is empty`,
      response.status,
    );
  }

  const headerLength = response.headers.get('content-length');
  const parsedHeader = headerLength !== null ? Number(headerLength) : Number.NaN;
  const totalBytes = Number.isFinite(parsedHeader) && parsedHeader > 0 ? parsedHeader : null;
  const hash = createHash('sha256');
  let received = 0;

  const tap = new Transform({
    transform(chunk: Buffer, _encoding, callback) {
      hash.update(chunk);
      received += chunk.length;
      onProgress?.(received, totalBytes);
      callback(null, chunk);
    },
  });

  const source = Readable.fromWeb(response.body as unknown as NodeWebReadableStream<Uint8Array>);
  await pipeline(source, tap, createWriteStream(tempPath));

  const digest = hash.digest('hex');
  if (digest !== sha256) {
    throw new ChecksumMismatchError(
      `Chronos-2 model checksum mismatch: expected ${sha256}, got ${digest}.`,
    );
  }
  if (expectedBytes !== null && received !== expectedBytes) {
    throw new ChecksumMismatchError(
      `Chronos-2 model size mismatch: expected ${expectedBytes} bytes, got ${received}.`,
    );
  }
  await fsp.rename(tempPath, target);
}

/**
 * Download (or reuse a cached copy of) the Chronos-2 ONNX model.
 *
 * Downloads are streamed to a `.partial` file and atomically renamed only
 * after SHA-256 and byte-size verification succeed.  Transient network and
 * HTTP errors are retried up to `maxAttempts`; checksum mismatches fail fast.
 *
 * @returns Absolute path to the verified model file.
 */
export async function downloadChronos2Model(
  options: Chronos2DownloadOptions = {},
): Promise<string> {
  const target = path.resolve(options.outputPath ?? defaultChronos2ModelPath());
  const url = options.url ?? CHRONOS2_DEFAULT_MODEL_URL;
  const sha256 = (options.sha256 ?? CHRONOS2_DEFAULT_MODEL_SHA256).toLowerCase();
  const expectedBytes =
    options.expectedBytes === undefined ? CHRONOS2_DEFAULT_MODEL_BYTES : options.expectedBytes;
  const maxAttempts = Math.max(1, Math.floor(options.maxAttempts ?? 3));
  const retryDelayMs = Math.max(0, options.retryDelayMs ?? 1000);
  const log = options.log ?? (() => {});

  if (!options.force && fs.existsSync(target)) {
    const cachedDigest = await hashFile(target);
    if (cachedDigest === sha256) {
      log(`Using cached Chronos-2 model at ${target}`);
      return target;
    }
    log(`Cached Chronos-2 model at ${target} failed checksum verification; re-downloading.`);
  }

  await fsp.mkdir(path.dirname(target), { recursive: true });
  const tempPath = `${target}.partial`;
  let lastError: unknown;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      await fsp.rm(tempPath, { force: true });
      await downloadOnce(url, target, tempPath, sha256, expectedBytes, options.onProgress);
      log(`Downloaded Chronos-2 model to ${target}`);
      return target;
    } catch (error) {
      await fsp.rm(tempPath, { force: true });
      if (error instanceof ChecksumMismatchError) throw error;
      lastError = error;
      if (attempt < maxAttempts) {
        const reason = error instanceof Error ? error.message : String(error);
        log(`Chronos-2 download attempt ${attempt}/${maxAttempts} failed: ${reason}; retrying.`);
        if (retryDelayMs > 0) await delay(retryDelayMs);
      }
    }
  }

  if (lastError instanceof DownloadError) throw lastError;
  const reason = lastError instanceof Error ? lastError.message : String(lastError);
  throw new DownloadError(
    `Failed to download Chronos-2 model from ${url} after ${maxAttempts} attempt(s): ${reason}`,
    0,
  );
}
