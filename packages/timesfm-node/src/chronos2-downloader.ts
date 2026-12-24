/**
 * Downloader and cache manager for the Chronos-2 ONNX model
 * (OpenSTEF/chronos-2-onnx dynamic fp32 export, Apache-2.0 weights).
 *
 * The package is code-only; this helper fetches the 478.5 MB model once,
 * verifies its SHA-256 checksum, and stores it in a user cache directory
 * (`$XDG_CACHE_HOME/timesfm-ts/chronos-2.onnx`, falling back to
 * `~/.cache/timesfm-ts/chronos-2.onnx`).  Repeated calls reuse the cached
 * file unless `force` is set.
 *
 * Sources (select with `source` or `TIMESFM_CHRONOS2_DOWNLOAD_SOURCE`):
 *   - `auto` (default): GitHub Release asset (`chronos2-latest/chronos-2-onnx.zip`),
 *     falling back to the upstream Hugging Face ONNX file on transport errors
 *   - `github`: GitHub Release zip only
 *   - `huggingface`: upstream Hugging Face raw ONNX file only
 *   - `custom`: explicit `url` (zip or raw ONNX)
 *
 * Transport, proxy handling, retries and integrity helpers are shared with
 * the TimesFM downloader through `@agentix-e/timesfm-core`.
 */

import * as fs from 'node:fs';
import * as fsp from 'node:fs/promises';
import * as path from 'node:path';
import * as os from 'node:os';
import { randomUUID } from 'node:crypto';
import {
  ChecksumMismatchError,
  DownloadError,
  downloadFile,
  extractZip,
  recordVerifiedFile,
  replaceFile,
  resolveProxyConfig,
  sha256File,
  verifyFileIntegrity,
  type DownloadMessageBuilders,
  type DownloadSource,
  type ProxyConfig,
} from '@agentix-e/timesfm-core';

/** Rolling GitHub Release channel that hosts the packaged Chronos-2 model. */
export const CHRONOS2_RELEASE_TAG = 'chronos2-latest';

/** Zip asset published on the Chronos-2 GitHub Release. */
export const CHRONOS2_RELEASE_ASSET = 'chronos-2-onnx.zip';

/** Primary GitHub Release URL of the packaged Chronos-2 ONNX model. */
export const CHRONOS2_GITHUB_RELEASE_URL = `https://github.com/AgentiX-E/timesfm-ts/releases/download/${CHRONOS2_RELEASE_TAG}/${CHRONOS2_RELEASE_ASSET}`;

/**
 * Official Hugging Face URL of the dynamic fp32 Chronos-2 ONNX export,
 * pinned to the reviewed revision recorded in `models/chronos-2-descriptor.json`.
 */
export const CHRONOS2_HUGGINGFACE_URL =
  'https://huggingface.co/OpenSTEF/chronos-2-onnx/resolve/aaef5a553dbbf6e94c3427c2c6bdd7280ede495c/chronos-2.onnx';

/**
 * Default source URL.  Points to the verified GitHub Release asset, matching
 * the TimesFM distribution model; the Hugging Face URL remains available via
 * `source: 'huggingface'` or as the `auto` fallback.
 */
export const CHRONOS2_DEFAULT_MODEL_URL = CHRONOS2_GITHUB_RELEASE_URL;

/** SHA-256 checksum of the dynamic fp32 Chronos-2 ONNX export. */
export const CHRONOS2_DEFAULT_MODEL_SHA256 =
  '753116fbb02e99278650fa685bd419529cda0e446961f836014f1ac9588b9627';

/** Exact byte size of the dynamic fp32 Chronos-2 ONNX export. */
export const CHRONOS2_DEFAULT_MODEL_BYTES = 478_545_310;

/** Descriptor filename packaged inside the release zip and cached beside the model. */
export const CHRONOS2_DESCRIPTOR_FILENAME = 'chronos-2-descriptor.json';

/** ONNX filename packaged inside the release zip. */
export const CHRONOS2_ONNX_FILENAME = 'chronos-2.onnx';

const DOWNLOAD_SOURCE_ENV = 'TIMESFM_CHRONOS2_DOWNLOAD_SOURCE';
const DEFAULT_MAX_ATTEMPTS = 3;
const DEFAULT_RETRY_DELAY_MS = 1000;

/** Supported Chronos-2 download sources. */
export type Chronos2DownloadSource = DownloadSource;

/** Options for {@link downloadChronos2Model}. */
export interface Chronos2DownloadOptions {
  /** Destination file path. Defaults to {@link defaultChronos2ModelPath}. */
  outputPath?: string;
  /**
   * Explicit source URL override.  Zip URLs are extracted and verified like
   * release assets; other URLs are treated as raw ONNX files.
   */
  url?: string;
  /**
   * Download source selector.  Defaults to `TIMESFM_CHRONOS2_DOWNLOAD_SOURCE`
   * when set, otherwise `'auto'`.
   */
  source?: Chronos2DownloadSource;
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
  /** Proxy configuration for restricted network environments. */
  proxy?: ProxyConfig;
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

interface Chronos2Candidate {
  kind: 'github' | 'huggingface' | 'custom';
  url: string;
  archive: 'zip' | 'none';
}

function isZipUrl(url: string): boolean {
  try {
    return new URL(url).pathname.toLowerCase().endsWith('.zip');
  } catch {
    return url.split('?')[0]!.toLowerCase().endsWith('.zip');
  }
}

function resolveSource(options: Chronos2DownloadOptions): Chronos2DownloadSource {
  const raw = (options.source ?? process.env[DOWNLOAD_SOURCE_ENV] ?? 'auto').toLowerCase();
  if (raw === 'auto' || raw === 'github' || raw === 'huggingface' || raw === 'custom') {
    return raw;
  }
  throw new DownloadError(
    `Unknown Chronos-2 download source "${raw}". Supported sources: auto, github, huggingface, custom.`,
    0,
  );
}

function buildCandidates(
  source: Chronos2DownloadSource,
  options: Chronos2DownloadOptions,
): Chronos2Candidate[] {
  if (options.url) {
    return [
      {
        kind: source === 'github' || source === 'huggingface' ? source : 'custom',
        url: options.url,
        archive: isZipUrl(options.url) ? 'zip' : 'none',
      },
    ];
  }
  if (source === 'custom') {
    throw new DownloadError(
      'Download source "custom" requires a URL (set Chronos2DownloadOptions.url or --url).',
      0,
    );
  }
  if (source === 'github') {
    return [{ kind: 'github', url: CHRONOS2_GITHUB_RELEASE_URL, archive: 'zip' }];
  }
  if (source === 'huggingface') {
    return [{ kind: 'huggingface', url: CHRONOS2_HUGGINGFACE_URL, archive: 'none' }];
  }
  return [
    { kind: 'github', url: CHRONOS2_GITHUB_RELEASE_URL, archive: 'zip' },
    { kind: 'huggingface', url: CHRONOS2_HUGGINGFACE_URL, archive: 'none' },
  ];
}

function buildMessages(): DownloadMessageBuilders {
  return {
    networkError: ({ url, message }) =>
      new Error(`Failed to download Chronos-2 model from ${url}: ${message}`),
    httpError: ({ url, response }) =>
      new DownloadError(
        `Failed to download Chronos-2 model from ${url}: HTTP ${response.status} ${response.statusText}`.trim(),
        response.status,
      ),
    noBody: ({ url, status }) =>
      new DownloadError(
        `Failed to download Chronos-2 model from ${url}: response body is empty`,
        status,
      ),
    checksumMismatch: ({ expected, received }) =>
      new ChecksumMismatchError(
        `Chronos-2 model checksum mismatch: expected ${expected}, got ${received}.`,
      ),
    sizeMismatch: ({ expected, received }) =>
      new ChecksumMismatchError(
        `Chronos-2 model size mismatch: expected ${expected} bytes, got ${received}.`,
      ),
  };
}

function exhaustedError(url: string, attempts: number, lastError: Error): Error {
  if (lastError instanceof DownloadError) return lastError;
  return new DownloadError(
    `Failed to download Chronos-2 model from ${url} after ${attempts} attempt(s): ${lastError.message}`,
    0,
  );
}

interface ReleaseDescriptor {
  sha256?: string;
  sizeBytes?: number;
}

function readReleaseDescriptor(dir: string): ReleaseDescriptor | null {
  try {
    const parsed = JSON.parse(
      fs.readFileSync(path.join(dir, CHRONOS2_DESCRIPTOR_FILENAME), 'utf-8'),
    ) as { onnx?: { sha256?: unknown; size_bytes?: unknown } };
    const sha256 = typeof parsed?.onnx?.sha256 === 'string' ? parsed.onnx.sha256 : undefined;
    const sizeBytes =
      typeof parsed?.onnx?.size_bytes === 'number' ? parsed.onnx.size_bytes : undefined;
    return { sha256, sizeBytes };
  } catch {
    return null;
  }
}

async function downloadCandidate(
  candidate: Chronos2Candidate,
  target: string,
  tempPath: string,
  options: Chronos2DownloadOptions,
  sha256: string,
  expectedBytes: number | null,
  maxAttempts: number,
  retryDelayMs: number,
  log: (message: string) => void,
): Promise<void> {
  const messages = buildMessages();

  const common = {
    url: candidate.url,
    tempPath,
    messages,
    label: 'Chronos-2 model',
    proxy: resolveProxyConfig({ proxy: options.proxy, url: candidate.url }),
    maxAttempts,
    retryDelayMs,
    log,
    onProgress: options.onProgress,
    exhaustedError: ({
      url,
      attempts,
      lastError,
    }: {
      url: string;
      attempts: number;
      lastError: Error;
    }) => exhaustedError(url, attempts, lastError),
  };

  if (candidate.archive === 'none') {
    await downloadFile({
      ...common,
      beforeAttempt: () => {
        fs.rmSync(tempPath, { force: true });
      },
      expectedSha256: sha256,
      expectedBytes,
    });
    await replaceFile(tempPath, target);
    recordVerifiedFile(target, sha256);
    return;
  }

  // Release zip: download archive, extract, and verify the packaged ONNX.
  const targetDir = path.dirname(target);
  let stageDir: string | null = null;
  try {
    await downloadFile({
      ...common,
      beforeAttempt: () => {
        fs.rmSync(tempPath, { force: true });
      },
    });

    stageDir = await fsp.mkdtemp(path.join(targetDir, '.chronos2-extract-'));
    await extractZip(tempPath, stageDir);
    const onnxPath = path.join(stageDir, CHRONOS2_ONNX_FILENAME);
    if (!fs.existsSync(onnxPath)) {
      throw new DownloadError(
        `Chronos-2 release archive did not contain ${CHRONOS2_ONNX_FILENAME}`,
        0,
      );
    }
    const descriptor = readReleaseDescriptor(stageDir);
    const actualSha = await sha256File(onnxPath);
    const actualSize = fs.statSync(onnxPath).size;
    if (descriptor?.sha256 && descriptor.sha256.toLowerCase() !== actualSha) {
      throw new ChecksumMismatchError(
        `Chronos-2 model checksum mismatch: expected ${descriptor.sha256.toLowerCase()}, got ${actualSha}.`,
      );
    }
    if (descriptor?.sizeBytes !== undefined && descriptor.sizeBytes !== actualSize) {
      throw new ChecksumMismatchError(
        `Chronos-2 model size mismatch: expected ${descriptor.sizeBytes} bytes, got ${actualSize}.`,
      );
    }
    if (actualSha !== sha256) {
      throw new ChecksumMismatchError(
        `Chronos-2 model checksum mismatch: expected ${sha256}, got ${actualSha}.`,
      );
    }
    if (expectedBytes !== null && actualSize !== expectedBytes) {
      throw new ChecksumMismatchError(
        `Chronos-2 model size mismatch: expected ${expectedBytes} bytes, got ${actualSize}.`,
      );
    }
    await replaceFile(onnxPath, target);
    recordVerifiedFile(target, actualSha);
    const stagedDescriptor = path.join(stageDir, CHRONOS2_DESCRIPTOR_FILENAME);
    if (fs.existsSync(stagedDescriptor)) {
      await fsp.copyFile(stagedDescriptor, path.join(targetDir, CHRONOS2_DESCRIPTOR_FILENAME));
    }
  } finally {
    if (stageDir) await fsp.rm(stageDir, { recursive: true, force: true });
    await fsp.rm(tempPath, { force: true });
  }
}

/**
 * Download (or reuse a cached copy of) the Chronos-2 ONNX model.
 *
 * Downloads are streamed to a `.partial` file and atomically renamed only
 * after SHA-256 and byte-size verification succeed.  Release assets are zips
 * containing `chronos-2.onnx` plus `chronos-2-descriptor.json`; the extracted
 * graph is verified against the descriptor and the pinned checksum.  Transient
 * network and HTTP errors are retried up to `maxAttempts`; checksum mismatches
 * fail fast.  In `auto` mode transport failures on the GitHub Release fall
 * back to the Hugging Face source.
 *
 * @returns Absolute path to the verified model file.
 */
export async function downloadChronos2Model(
  options: Chronos2DownloadOptions = {},
): Promise<string> {
  const source = resolveSource(options);
  const candidates = buildCandidates(source, options);
  const target = path.resolve(options.outputPath ?? defaultChronos2ModelPath());
  const sha256 = (options.sha256 ?? CHRONOS2_DEFAULT_MODEL_SHA256).toLowerCase();
  const expectedBytes =
    options.expectedBytes === undefined ? CHRONOS2_DEFAULT_MODEL_BYTES : options.expectedBytes;
  const maxAttempts = Math.max(1, Math.floor(options.maxAttempts ?? DEFAULT_MAX_ATTEMPTS));
  const retryDelayMs = Math.max(0, options.retryDelayMs ?? DEFAULT_RETRY_DELAY_MS);
  const log = options.log ?? (() => {});

  if (!options.force && fs.existsSync(target)) {
    const valid = await verifyFileIntegrity(target, { sha256, expectedBytes });
    if (valid) {
      log(`Using cached Chronos-2 model at ${target}`);
      return target;
    }
    log(`Cached Chronos-2 model at ${target} failed checksum verification; re-downloading.`);
  }

  await fsp.mkdir(path.dirname(target), { recursive: true });
  // Unique partial path keeps concurrent downloads from corrupting each other.
  const tempPath = `${target}.${process.pid}.${randomUUID().slice(0, 8)}.partial`;
  let lastError: Error = new DownloadError('Failed to download Chronos-2 model', 0);

  for (let i = 0; i < candidates.length; i++) {
    const candidate = candidates[i]!;
    try {
      await downloadCandidate(
        candidate,
        target,
        tempPath,
        options,
        sha256,
        expectedBytes,
        maxAttempts,
        retryDelayMs,
        log,
      );
      log(`Downloaded Chronos-2 model to ${target}`);
      return target;
    } catch (error) {
      if (error instanceof ChecksumMismatchError) throw error;
      lastError = error as Error;
      if (i < candidates.length - 1) {
        log(
          `Chronos-2 download from ${candidate.url} failed (${lastError.message}); trying next source.`,
        );
      }
    }
  }

  throw lastError;
}
