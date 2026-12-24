/**
 * TimesFM Model Downloader
 *
 * Downloads the pre-exported TimesFM 2.5 200M ONNX model from:
 *   1. GitHub Releases (default, `source: 'github'`) —
 *      timesfm-latest/timesfm-onnx-2.5.zip
 *   2. A custom mirror (`source: 'custom'` with an explicit `url`)
 *
 * The npm packages are code-only (~100 KB).  The 928.5 MB ONNX model
 * (shipped as an 858.8 MB release zip) is stored as a GitHub Release
 * asset under the timesfm-latest channel and fetched on first use.  The
 * zip contains the ONNX file and model-descriptor.json for integrity
 * verification.  TimesFM 2.5 is published in FP32 only; no quantized
 * TimesFM release asset exists.
 *
 * The transport (proxy handling, streaming, retries, progress throttling,
 * atomic cleanup, SHA-256 and zip extraction) is shared with the Chronos-2
 * downloader through `downloader.ts`.
 *
 * Usage:
 *   // Auto-download to default path (GitHub Releases)
 *   const modelPath = await downloadModel();
 *
 *   // Specify destination with progress
 *   const modelPath = await downloadModel({
 *     dest: './my-model.onnx',
 *     onProgress: (received, total) => console.log(`${received}/${total} MB`),
 *   });
 *
 *   // Corporate mirror
 *   const modelPath = await downloadModel({
 *     source: 'custom',
 *     url: 'https://mirror.internal/timesfm-onnx-2.5.zip',
 *   });
 *
 *   // With proxy (corporate network)
 *   const modelPath = await downloadModel({
 *     proxy: { url: 'http://proxy.company.com:8080', username: 'user', password: 'pass' },
 *   });
 *
 *   // Proxy via environment variables:
 *   //   TIMESFM_PROXY_URL=http://proxy:8080
 *   //   TIMESFM_PROXY_USERNAME=user
 *   //   TIMESFM_PROXY_PASSWORD=pass
 *   //   # or for Docker/K8s secrets:
 *   //   TIMESFM_PROXY_PASSWORD_FILE=/run/secrets/proxy-password
 *   //   (or standard HTTP_PROXY / HTTPS_PROXY / http_proxy / https_proxy)
 *
 *   // Download source via environment variable:
 *   //   TIMESFM_DOWNLOAD_SOURCE=github|custom
 *
 *   // From CLI: npx timesfm setup
 *   //   timesfm setup --source github
 *   //   timesfm setup --source custom --url https://mirror.internal/timesfm-onnx-2.5.zip
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import * as os from 'node:os';
import { ChecksumMismatchError, DownloadError, ProxyAuthError } from './errors.js';
import {
  downloadFile,
  extractZip,
  readIntegrityRecordSync,
  recordVerifiedFile,
  replaceFile,
  resolveProxyConfig,
  sha256File,
  type DownloadMessageBuilders,
  type ProxyConfig,
} from './downloader.js';

export { sha256File };
export type { ProxyConfig };

// ─── Configuration ──────────────────────────────────────────────────────────

const REPO = 'AgentiX-E/timesfm-ts';
const DESCRIPTOR_FILENAME = 'model-descriptor.json';
const DOWNLOAD_SOURCE_ENV = 'TIMESFM_DOWNLOAD_SOURCE';

const ZIP_FILENAME = 'timesfm-onnx-2.5.zip';
const ONNX_FILENAME = 'timesfm-2.5.onnx';
/** Exact byte size of the published `timesfm-latest/timesfm-onnx-2.5.zip` asset (858.8 MB). */
const EXPECTED_ZIP_BYTES = 858_824_468;
/** Minimum size of a valid extracted ONNX model (the published FP32 ONNX is 928.5 MB). */
const MIN_CACHED_BYTES = 800 * 1024 * 1024;

/** Supported download sources for the TimesFM ONNX model. */
export type TimesFMDownloadSource = 'github' | 'custom';

function releaseUrl(): string {
  return `https://github.com/${REPO}/releases/download/timesfm-latest/${ZIP_FILENAME}`;
}

/** Default cache directory (platform-aware). */
function defaultCacheDir(): string {
  const base = process.env.XDG_CACHE_HOME || path.join(os.homedir(), '.cache');
  return path.join(base, 'timesfm-ts');
}

/** Default model path. */
export function defaultModelPath(): string {
  return path.join(defaultCacheDir(), ONNX_FILENAME);
}

/** Return the default cache path when it holds a valid model, otherwise `null`. */
export function getCachedModelPath(): string | null {
  const p = defaultModelPath();
  return isModelCachedAtPath(p) ? p : null;
}

// ─── Download Options ───────────────────────────────────────────────────────

export interface DownloadOptions {
  /** Target file path (default: ~/.cache/timesfm-ts/timesfm-2.5.onnx) */
  dest?: string;
  /** Force re-download even if file exists */
  force?: boolean;
  /** Progress callback: (receivedMB, totalMB, speedMBs) */
  onProgress?: (received: number, total: number, speed: number) => void;
  /** Alternative download URL (for mirrors) */
  url?: string;
  /** Custom logger (defaults to console.error) */
  logger?: (msg: string) => void;
  /** Proxy configuration for restricted network environments */
  proxy?: ProxyConfig;
  /** Total download attempts (including the first). Default `3`. */
  maxAttempts?: number;
  /** Delay between retry attempts in milliseconds. Default `1000`. */
  retryDelayMs?: number;
  /**
   * Download source. `'github'` (default) fetches the pre-exported release
   * asset; `'custom'` requires `url`.  Overrides `TIMESFM_DOWNLOAD_SOURCE`.
   */
  source?: TimesFMDownloadSource;
}

// ─── Source resolution ──────────────────────────────────────────────────────

function resolveTimesFmSource(options: DownloadOptions): TimesFMDownloadSource {
  const raw = (options.source ?? process.env[DOWNLOAD_SOURCE_ENV] ?? 'github').toLowerCase();
  if (raw === 'github' || raw === 'auto') return 'github';
  if (raw === 'custom') {
    if (!options.url) {
      throw new DownloadError(
        'Download source "custom" requires a URL (set DownloadOptions.url or --url).',
        0,
      );
    }
    return 'custom';
  }
  if (raw === 'huggingface') {
    throw new DownloadError(
      'TimesFM ONNX models are not published on Hugging Face; use source "github" or "custom" with an explicit URL.',
      0,
    );
  }
  throw new DownloadError(
    `Unknown TimesFM download source "${raw}". Supported sources: github, custom.`,
    0,
  );
}

// ─── Error message builders ─────────────────────────────────────────────────

function buildDownloadMessages(dest: string): DownloadMessageBuilders {
  return {
    networkError: ({ url, proxy, message }) => {
      if (proxy && /proxy|ECONNREFUSED|ENOTFOUND|tunnel|407/i.test(message)) {
        return new DownloadError(
          `Failed to connect through proxy (${proxy.url}): ${message}\n` +
            `Verify proxy configuration and connectivity.` +
            (proxy.username ? `\nAuthenticating as: ${proxy.username}` : ''),
          0,
        );
      }
      return new DownloadError(
        `Failed to download model: ${message}\n` +
          `URL: ${url}\n` +
          `If the model is not available, export it locally:\n` +
          `  pip install "timesfm[torch]" onnx onnxruntime torch\n` +
          `  python scripts/export-onnx.py --output ${dest}`,
        0,
      );
    },
    httpError: ({ url, proxy, response }) => {
      if (response.status === 407) {
        const proxyHint = proxy
          ? `\nProxy: ${proxy.url}` + (proxy.username ? ` (user: ${proxy.username})` : '')
          : '';
        return new ProxyAuthError(
          `Proxy authentication required (HTTP 407).${proxyHint}\n` +
            `Set proxy credentials via environment variables:\n` +
            `  TIMESFM_PROXY_URL=http://proxy:8080\n` +
            `  TIMESFM_PROXY_USERNAME=user\n` +
            `  TIMESFM_PROXY_PASSWORD=pass\n` +
            `Or pass them as DownloadOptions.proxy.`,
          response.status,
        );
      }
      const proxyHint = proxy
        ? `\nProxy was configured (${proxy.url}). Verify proxy credentials and connectivity.`
        : '';
      return new DownloadError(
        `Failed to download model (HTTP ${response.status}): ${url}\n` +
          `If the model is not available as a GitHub Release, export it locally:\n` +
          `  pip install "timesfm[torch]" onnx onnxruntime torch\n` +
          `  python scripts/export-onnx.py --output ${dest}` +
          proxyHint,
        response.status,
      );
    },
    noBody: ({ status }) => new DownloadError('No response body — cannot download model', status),
    incomplete: ({ expected, received }) =>
      new DownloadError(
        `Download incomplete: expected ${expected} bytes, got ${received} bytes.`,
        0,
      ),
  };
}

// ─── Core download function ─────────────────────────────────────────────────

/**
 * Download the TimesFM ONNX model as a zip, extract, and verify.
 *
 * The model is distributed as `timesfm-onnx-2.5.zip` containing:
 *   - timesfm-2.5.onnx
 *   - model-descriptor.json
 *
 * After download, the zip is extracted to the cache directory.  The ONNX
 * file is verified against the SHA-256 in the descriptor.  Only then is
 * the zip deleted.
 */
export async function downloadModel(options: DownloadOptions = {}): Promise<string> {
  const dest = path.resolve(options.dest ?? defaultModelPath());
  const force = options.force ?? false;
  const log = options.logger ?? ((msg: string) => console.error(msg));
  const source = resolveTimesFmSource(options);

  // Already have a valid cached model?
  if (!force && isModelCachedAtPath(dest)) {
    return dest;
  }

  const cacheDir = path.dirname(dest);
  fs.mkdirSync(cacheDir, { recursive: true });

  const url = options.url ?? releaseUrl();
  const zipDest = path.join(cacheDir, ZIP_FILENAME);
  const tmpZip = zipDest + '.tmp';

  const MB = 1_000_000;
  log(`Downloading TimesFM 2.5 200M model (${(EXPECTED_ZIP_BYTES / MB).toFixed(0)} MB zip)...`);
  log(`  From: ${url} (${source})`);
  log(`  To:   ${dest}`);

  const startTime = Date.now();

  const { receivedBytes } = await downloadFile({
    url,
    tempPath: tmpZip,
    messages: buildDownloadMessages(dest),
    label: 'TimesFM model',
    proxy: resolveProxyConfig({ proxy: options.proxy, url }),
    headers: { Accept: 'application/octet-stream' },
    verifyContentLength: true,
    fallbackTotalBytes: EXPECTED_ZIP_BYTES,
    maxAttempts: Math.max(1, Math.floor(options.maxAttempts ?? 3)),
    retryDelayMs: Math.max(0, options.retryDelayMs ?? 1000),
    logEveryBytes: 50 * MB,
    onProgress: options.onProgress
      ? (received, total, speed) =>
          options.onProgress!(received / MB, (total ?? EXPECTED_ZIP_BYTES) / MB, speed / MB)
      : undefined,
    formatProgressLog: (received, total, speed) => {
      const receivedMB = received / MB;
      const totalMB = total / MB;
      const pct = ((received / total) * 100).toFixed(0);
      return `  ${receivedMB.toFixed(0)} / ${totalMB.toFixed(0)} MB (${pct}%) @ ${(speed / MB).toFixed(1)} MB/s`;
    },
    log,
  });

  // Extract zip → cacheDir (gives timesfm-2.5.onnx + model-descriptor.json)
  log('  Extracting...');
  try {
    await extractZip(tmpZip, cacheDir);
  } catch (err) {
    fs.rmSync(tmpZip, { force: true });
    throw err;
  }

  // Honour a custom destination filename when it differs from the archive entry.
  const extractedOnnx = path.join(cacheDir, ONNX_FILENAME);
  if (extractedOnnx !== dest) {
    if (fs.existsSync(extractedOnnx)) {
      await replaceFile(extractedOnnx, dest);
    }
  }

  if (!fs.existsSync(dest)) {
    cleanupPartial(dest);
    fs.rmSync(tmpZip, { force: true });
    throw new DownloadError(
      `Downloaded archive did not contain ${path.basename(dest)} (expected ${ONNX_FILENAME}).`,
      0,
    );
  }

  // Read descriptor for SHA verification
  let expectedSha256: string | null = null;
  const descriptorPath = path.join(cacheDir, DESCRIPTOR_FILENAME);
  try {
    const desc = JSON.parse(fs.readFileSync(descriptorPath, 'utf-8'));
    const descriptorSha = desc?.onnx?.sha256;
    expectedSha256 = typeof descriptorSha === 'string' ? descriptorSha.toLowerCase() : null;
  } catch {
    // Descriptor missing — skip checksum verification
  }

  // Verify SHA-256 of extracted ONNX (async streaming for large files)
  if (expectedSha256) {
    const actualSha256 = await sha256File(dest);
    if (actualSha256 !== expectedSha256) {
      cleanupPartial(dest);
      fs.rmSync(tmpZip, { force: true });
      throw new ChecksumMismatchError(
        `Checksum mismatch!\n  Expected: ${expectedSha256}\n  Got:      ${actualSha256}`,
      );
    }
    recordVerifiedFile(dest, actualSha256);
  }

  // Clean up zip
  fs.rmSync(tmpZip, { force: true });

  const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
  log(`  Downloaded & extracted ${(receivedBytes / MB).toFixed(0)} MB in ${elapsed}s → ${dest}`);
  return dest;
}

/** Clean up partial extraction artifacts. */
function cleanupPartial(dest: string): void {
  const dir = path.dirname(dest);
  fs.rmSync(dest, { force: true });
  fs.rmSync(path.join(dir, DESCRIPTOR_FILENAME), { force: true });
  const extractedOnnx = path.join(dir, ONNX_FILENAME);
  if (extractedOnnx !== dest) fs.rmSync(extractedOnnx, { force: true });
}

// ─── Cache helpers ──────────────────────────────────────────────────────────

/**
 * Check if a valid model exists at the given path.
 * Uses the extracted-model size floor (800 MiB, well below the 928.5 MB
 * FP32 ONNX) rather than a loose 100 MB heuristic.  When an integrity
 * sidecar exists, it must describe the current file size and mtime
 * (detects post-download edits).
 */
function isModelCachedAtPath(p: string): boolean {
  try {
    const stat = fs.statSync(p);
    if (stat.size < MIN_CACHED_BYTES) return false;
    const sidecar = readIntegrityRecordSync(p);
    if (sidecar && (sidecar.size !== stat.size || sidecar.mtimeMs !== stat.mtimeMs)) {
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

/**
 * Check if the default model is already cached.
 */
export function isModelCached(): boolean {
  const cached = getCachedModelPath();
  return cached !== null;
}
