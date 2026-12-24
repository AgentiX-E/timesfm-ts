/**
 * Downloader and cache manager for pre-exported Chronos-3 ONNX models
 * (`amazon/chronos-3-*`, Apache-2.0 weights).
 *
 * The npm packages are code-only; this helper fetches a size-specific model
 * package from GitHub Releases, verifies its checksum/size (against the
 * companion descriptor and optional pinned options), extracts the ONNX graph
 * and stores it in a user cache directory (`$XDG_CACHE_HOME/timesfm-ts/` or
 * `~/.cache/timesfm-ts/`).  Repeated calls reuse the cached file unless
 * `force` is set.
 *
 * Release channels (per size):
 *   tag   `chronos3-<size>-latest`
 *   asset `chronos-3-<size>-onnx.zip` containing `chronos-3-<size>.onnx`
 *         and `chronos-3-<size>-descriptor.json`
 *
 * Sizes: tiny (25M), mini (46M), small (156M, default), base (473M),
 * large (1.5B, int8 quantized ONNX graph for CPU).
 *
 * Sources (select with `source` or `TIMESFM_CHRONOS3_DOWNLOAD_SOURCE`):
 *   - `auto` (default): GitHub Release asset
 *   - `github`: GitHub Release zip only
 *   - `custom`: explicit `url` (zip or raw ONNX; raw ONNX requires `sha256`)
 *
 * Transport, proxy handling, retries and integrity helpers are shared with
 * the TimesFM and Chronos-2 downloaders through `@agentix-e/timesfm-core`.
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
  readIntegrityRecordSync,
  recordVerifiedFile,
  replaceFile,
  resolveProxyConfig,
  sha256File,
  verifyFileIntegrity,
  type DownloadMessageBuilders,
  type ProxyConfig,
} from '@agentix-e/timesfm-core';

/** Supported Chronos-3 checkpoint sizes, smallest to largest. */
export const CHRONOS3_MODEL_SIZES = ['tiny', 'mini', 'small', 'base', 'large'] as const;

/** Chronos-3 checkpoint size identifier. */
export type Chronos3ModelSize = (typeof CHRONOS3_MODEL_SIZES)[number];

/** Default model size: Small cross-learning is the best measured CPU point. */
export const CHRONOS3_DEFAULT_MODEL_SIZE: Chronos3ModelSize = 'small';

const REPO = 'AgentiX-E/timesfm-ts';
const DOWNLOAD_SOURCE_ENV = 'TIMESFM_CHRONOS3_DOWNLOAD_SOURCE';
const MODEL_SIZE_ENV = 'TIMESFM_CHRONOS3_MODEL_SIZE';
const DEFAULT_MAX_ATTEMPTS = 3;
const DEFAULT_RETRY_DELAY_MS = 1000;

/** Supported Chronos-3 download sources. */
export type Chronos3DownloadSource = 'auto' | 'github' | 'custom';

/** Options for {@link downloadChronos3Model}. */
export interface Chronos3DownloadOptions {
  /** Destination file path. Defaults to {@link defaultChronos3ModelPath} for the resolved size. */
  outputPath?: string;
  /** Explicit source URL override. Zip URLs are extracted; other URLs are raw ONNX. */
  url?: string;
  /**
   * Download source selector. Defaults to `TIMESFM_CHRONOS3_DOWNLOAD_SOURCE`
   * when set, otherwise `'auto'`.
   */
  source?: Chronos3DownloadSource;
  /** Checkpoint size. Defaults to `TIMESFM_CHRONOS3_MODEL_SIZE` or `'small'`. */
  size?: Chronos3ModelSize;
  /** Expected SHA-256 hex digest (case-insensitive). Overrides descriptor checks. */
  sha256?: string;
  /** Expected byte size. Pass `null` to disable. Defaults to the packaged descriptor when available. */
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

/** Release tag for a Chronos-3 model size, e.g. `chronos3-small-latest`. */
export function chronos3ReleaseTag(size: Chronos3ModelSize): string {
  return `chronos3-${size}-latest`;
}

/** Release asset name for a Chronos-3 model size, e.g. `chronos-3-small-onnx.zip`. */
export function chronos3ReleaseAsset(size: Chronos3ModelSize): string {
  return `chronos-3-${size}-onnx.zip`;
}

/** ONNX filename inside the release archive and cache directory. */
export function chronos3OnnxFilename(size: Chronos3ModelSize): string {
  return `chronos-3-${size}.onnx`;
}

/** Descriptor filename packaged inside the release archive. */
export function chronos3DescriptorFilename(size: Chronos3ModelSize): string {
  return `chronos-3-${size}-descriptor.json`;
}

/** GitHub Release download URL for a Chronos-3 model size package. */
export function chronos3GithubReleaseUrl(size: Chronos3ModelSize): string {
  return `https://github.com/${REPO}/releases/download/${chronos3ReleaseTag(size)}/${chronos3ReleaseAsset(size)}`;
}

/** Default cache location for a Chronos-3 ONNX model. */
export function defaultChronos3ModelPath(
  size: Chronos3ModelSize = CHRONOS3_DEFAULT_MODEL_SIZE,
): string {
  const base = process.env.XDG_CACHE_HOME || path.join(os.homedir(), '.cache');
  return path.join(base, 'timesfm-ts', chronos3OnnxFilename(size));
}

interface Chronos3Candidate {
  kind: 'github' | 'custom';
  url: string;
  archive: 'zip' | 'none';
}

interface ReleaseDescriptor {
  size?: string;
  sha256?: string;
  sizeBytes?: number;
  externalData?: { filename: string; sha256?: string; sizeBytes?: number };
}

function externalDataPath(target: string, external: { filename: string }): string {
  return path.join(path.dirname(target), external.filename);
}

function resolveSize(options: Chronos3DownloadOptions): Chronos3ModelSize {
  const raw = (
    options.size ??
    process.env[MODEL_SIZE_ENV] ??
    CHRONOS3_DEFAULT_MODEL_SIZE
  ).toLowerCase();
  if ((CHRONOS3_MODEL_SIZES as readonly string[]).includes(raw)) {
    return raw as Chronos3ModelSize;
  }
  throw new DownloadError(
    `Unknown Chronos-3 model size "${raw}". Supported sizes: ${CHRONOS3_MODEL_SIZES.join(', ')}.`,
    0,
  );
}

function resolveSource(options: Chronos3DownloadOptions): Chronos3DownloadSource {
  const raw = (options.source ?? process.env[DOWNLOAD_SOURCE_ENV] ?? 'auto').toLowerCase();
  if (raw === 'auto' || raw === 'github' || raw === 'custom') return raw;
  throw new DownloadError(
    `Unknown Chronos-3 download source "${raw}". Supported sources: auto, github, custom.`,
    0,
  );
}

function isZipUrl(url: string): boolean {
  try {
    return new URL(url).pathname.toLowerCase().endsWith('.zip');
  } catch {
    return url.split('?')[0]!.toLowerCase().endsWith('.zip');
  }
}

function resolveCandidate(
  source: Chronos3DownloadSource,
  options: Chronos3DownloadOptions,
  size: Chronos3ModelSize,
): Chronos3Candidate {
  if (options.url) {
    return {
      kind: source === 'github' ? 'github' : 'custom',
      url: options.url,
      archive: isZipUrl(options.url) ? 'zip' : 'none',
    };
  }
  if (source === 'custom') {
    throw new DownloadError(
      'Download source "custom" requires a URL (set Chronos3DownloadOptions.url or --url).',
      0,
    );
  }
  return { kind: 'github', url: chronos3GithubReleaseUrl(size), archive: 'zip' };
}

function buildMessages(): DownloadMessageBuilders {
  return {
    networkError: ({ url, message }) =>
      new Error(`Failed to download Chronos-3 model from ${url}: ${message}`),
    httpError: ({ url, response }) =>
      new DownloadError(
        `Failed to download Chronos-3 model from ${url}: HTTP ${response.status} ${response.statusText}`.trim(),
        response.status,
      ),
    noBody: ({ url, status }) =>
      new DownloadError(
        `Failed to download Chronos-3 model from ${url}: response body is empty`,
        status,
      ),
    checksumMismatch: ({ expected, received }) =>
      new ChecksumMismatchError(
        `Chronos-3 model checksum mismatch: expected ${expected}, got ${received}.`,
      ),
    sizeMismatch: ({ expected, received }) =>
      new ChecksumMismatchError(
        `Chronos-3 model size mismatch: expected ${expected} bytes, got ${received}.`,
      ),
  };
}

function exhaustedError(url: string, attempts: number, lastError: Error): Error {
  if (lastError instanceof DownloadError) return lastError;
  return new DownloadError(
    `Failed to download Chronos-3 model from ${url} after ${attempts} attempt(s): ${lastError.message}`,
    0,
  );
}

function readReleaseDescriptor(filePath: string): ReleaseDescriptor | null {
  try {
    const parsed = JSON.parse(fs.readFileSync(filePath, 'utf-8')) as {
      model?: { size?: unknown };
      onnx?: { sha256?: unknown; size_bytes?: unknown };
      external_data?: { filename?: unknown; sha256?: unknown; size_bytes?: unknown };
    };
    const sha256 = typeof parsed?.onnx?.sha256 === 'string' ? parsed.onnx.sha256 : undefined;
    const sizeBytes =
      typeof parsed?.onnx?.size_bytes === 'number' ? parsed.onnx.size_bytes : undefined;
    const size = typeof parsed?.model?.size === 'string' ? parsed.model.size : undefined;
    const external = parsed?.external_data;
    const externalData =
      external && typeof external.filename === 'string'
        ? {
            filename: path.basename(external.filename),
            sha256: typeof external.sha256 === 'string' ? external.sha256.toLowerCase() : undefined,
            sizeBytes: typeof external.size_bytes === 'number' ? external.size_bytes : undefined,
          }
        : undefined;
    return { size, sha256, sizeBytes, externalData };
  } catch {
    return null;
  }
}

function readCompanionDescriptor(
  target: string,
  size: Chronos3ModelSize,
): ReleaseDescriptor | null {
  const descriptorPath = path.join(path.dirname(target), chronos3DescriptorFilename(size));
  const descriptor = readReleaseDescriptor(descriptorPath);
  if (descriptor?.size !== undefined && descriptor.size !== size) return null;
  return descriptor;
}

async function isCachedModelValid(
  target: string,
  expectedSha256: string | undefined,
  expectedBytes: number | null,
  external: { filename: string; sha256?: string; sizeBytes?: number } | undefined,
): Promise<boolean> {
  let valid: boolean;
  if (expectedSha256) {
    valid = await verifyFileIntegrity(target, { sha256: expectedSha256, expectedBytes });
  } else {
    const stat = fs.statSync(target);
    if (expectedBytes !== null && stat.size !== expectedBytes) return false;
    const sidecar = readIntegrityRecordSync(target);
    valid = sidecar !== null && sidecar.size === stat.size && sidecar.mtimeMs === stat.mtimeMs;
  }
  if (!valid) return false;
  if (!external?.sha256) return external === undefined;
  return verifyFileIntegrity(externalDataPath(target, external), {
    sha256: external.sha256,
    expectedBytes: external.sizeBytes ?? null,
  });
}

async function downloadCandidate(
  candidate: Chronos3Candidate,
  target: string,
  tempPath: string,
  options: Chronos3DownloadOptions,
  size: Chronos3ModelSize,
  expectedSha256: string | undefined,
  expectedBytes: number | null,
  maxAttempts: number,
  retryDelayMs: number,
  log: (message: string) => void,
): Promise<string> {
  const messages = buildMessages();
  const common = {
    url: candidate.url,
    tempPath,
    messages,
    label: 'Chronos-3 model',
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
    if (!expectedSha256) {
      throw new DownloadError(
        'Chronos-3 raw ONNX downloads require an explicit sha256 checksum.',
        0,
      );
    }
    await downloadFile({
      ...common,
      beforeAttempt: () => {
        fs.rmSync(tempPath, { force: true });
      },
      expectedSha256,
      expectedBytes,
    });
    await replaceFile(tempPath, target);
    recordVerifiedFile(target, expectedSha256);
    return expectedSha256;
  }

  const targetDir = path.dirname(target);
  const onnxFilename = chronos3OnnxFilename(size);
  const descriptorFilename = chronos3DescriptorFilename(size);
  let stageDir: string | null = null;
  try {
    await downloadFile({
      ...common,
      beforeAttempt: () => {
        fs.rmSync(tempPath, { force: true });
      },
    });

    stageDir = await fsp.mkdtemp(path.join(targetDir, `.${size}-extract-`));
    await extractZip(tempPath, stageDir);
    const onnxPath = path.join(stageDir, onnxFilename);
    if (!fs.existsSync(onnxPath)) {
      throw new DownloadError(`Chronos-3 release archive did not contain ${onnxFilename}`, 0);
    }
    const descriptorPath = path.join(stageDir, descriptorFilename);
    const descriptor = readReleaseDescriptor(descriptorPath);
    if (descriptor?.size !== undefined && descriptor.size !== size) {
      throw new ChecksumMismatchError(
        `Chronos-3 model size label mismatch: expected ${size}, got ${descriptor.size}.`,
      );
    }
    const actualSha = await sha256File(onnxPath);
    const actualSize = fs.statSync(onnxPath).size;
    if (descriptor?.sha256 && descriptor.sha256.toLowerCase() !== actualSha) {
      throw new ChecksumMismatchError(
        `Chronos-3 model checksum mismatch: expected ${descriptor.sha256.toLowerCase()}, got ${actualSha}.`,
      );
    }
    if (descriptor?.sizeBytes !== undefined && descriptor.sizeBytes !== actualSize) {
      throw new ChecksumMismatchError(
        `Chronos-3 model size mismatch: expected ${descriptor.sizeBytes} bytes, got ${actualSize}.`,
      );
    }
    if (expectedSha256 && actualSha !== expectedSha256) {
      throw new ChecksumMismatchError(
        `Chronos-3 model checksum mismatch: expected ${expectedSha256}, got ${actualSha}.`,
      );
    }
    if (expectedBytes !== null && actualSize !== expectedBytes) {
      throw new ChecksumMismatchError(
        `Chronos-3 model size mismatch: expected ${expectedBytes} bytes, got ${actualSize}.`,
      );
    }
    const external = descriptor?.externalData;
    let externalSha: string | null = null;
    if (external) {
      if (!external.sha256) {
        throw new ChecksumMismatchError(
          `Chronos-3 descriptor external_data is missing sha256 for ${external.filename}.`,
        );
      }
      const stagedExternal = path.join(stageDir, external.filename);
      if (!fs.existsSync(stagedExternal)) {
        throw new DownloadError(
          `Chronos-3 release archive did not contain ${external.filename}`,
          0,
        );
      }
      externalSha = await sha256File(stagedExternal);
      const externalSize = fs.statSync(stagedExternal).size;
      if (externalSha !== external.sha256) {
        throw new ChecksumMismatchError(
          `Chronos-3 external data checksum mismatch: expected ${external.sha256}, got ${externalSha}.`,
        );
      }
      if (external.sizeBytes !== undefined && external.sizeBytes !== externalSize) {
        throw new ChecksumMismatchError(
          `Chronos-3 external data size mismatch: expected ${external.sizeBytes} bytes, got ${externalSize}.`,
        );
      }
      await replaceFile(stagedExternal, externalDataPath(target, external));
      recordVerifiedFile(externalDataPath(target, external), externalSha);
    }
    await replaceFile(onnxPath, target);
    recordVerifiedFile(target, actualSha);
    if (fs.existsSync(descriptorPath)) {
      await fsp.copyFile(descriptorPath, path.join(targetDir, descriptorFilename));
    }
    return actualSha;
  } finally {
    if (stageDir) await fsp.rm(stageDir, { recursive: true, force: true });
    await fsp.rm(tempPath, { force: true });
  }
}

/**
 * Download (or reuse a cached copy of) a Chronos-3 ONNX model.
 *
 * Downloads are streamed to a `.partial` file and atomically renamed only
 * after SHA-256 and byte-size verification succeed.  Release assets are zips
 * containing `chronos-3-<size>.onnx` plus `chronos-3-<size>-descriptor.json`;
 * the extracted graph is verified against both the packaged descriptor and
 * any caller-provided `sha256`/`expectedBytes`.  Transient network and HTTP
 * errors are retried up to `maxAttempts`; integrity mismatches fail fast.
 *
 * @returns Absolute path to the verified model file.
 */
export async function downloadChronos3Model(
  options: Chronos3DownloadOptions = {},
): Promise<string> {
  const size = resolveSize(options);
  const source = resolveSource(options);
  const candidate = resolveCandidate(source, options, size);
  const target = path.resolve(options.outputPath ?? defaultChronos3ModelPath(size));
  const companion = readCompanionDescriptor(target, size);
  const expectedSha256 = (options.sha256 ?? companion?.sha256 ?? undefined)?.toLowerCase();
  const expectedBytes =
    options.expectedBytes === undefined ? (companion?.sizeBytes ?? null) : options.expectedBytes;
  const maxAttempts = Math.max(1, Math.floor(options.maxAttempts ?? DEFAULT_MAX_ATTEMPTS));
  const retryDelayMs = Math.max(0, options.retryDelayMs ?? DEFAULT_RETRY_DELAY_MS);
  const log = options.log ?? (() => {});

  if (!options.force && fs.existsSync(target)) {
    const valid = await isCachedModelValid(
      target,
      expectedSha256,
      expectedBytes,
      companion?.externalData,
    );
    if (valid) {
      log(`Using cached Chronos-3 ${size} model at ${target}`);
      return target;
    }
    log(`Cached Chronos-3 ${size} model at ${target} failed verification; re-downloading.`);
  }

  await fsp.mkdir(path.dirname(target), { recursive: true });
  const tempPath = `${target}.${process.pid}.${randomUUID().slice(0, 8)}.partial`;

  await downloadCandidate(
    candidate,
    target,
    tempPath,
    options,
    size,
    expectedSha256,
    expectedBytes,
    maxAttempts,
    retryDelayMs,
    log,
  );
  log(`Downloaded Chronos-3 ${size} model to ${target}`);
  return target;
}
