#!/usr/bin/env node
/**
 * Download and verify the Chronos-3 ONNX model.
 *
 * Usage:
 *   tsx scripts/download-chronos3-model.mts [--output models/chronos-2.onnx]
 *     [--source auto|github|huggingface|custom] [--url URL] [--sha256 HEX]
 *     [--force] [--quiet]
 *
 * Sources:
 *   auto (default)  GitHub Release asset, falling back to Hugging Face
 *   github          GitHub Release zip (chronos3-latest/chronos-2-onnx.zip)
 *   huggingface     Upstream Hugging Face ONNX file
 *   custom          Explicit --url (zip or raw ONNX)
 *
 * Proxy configuration is read from TIMESFM_PROXY_URL / HTTPS_PROXY and
 * friends (see resolveProxyConfig in @agentix-e/timesfm-core).
 *
 * CI caches the destination file; this script is only invoked on cache misses.
 */

import { parseArgs } from 'node:util';
import {
  CHRONOS3_MODEL_SIZES,
  chronos3GithubReleaseUrl,
  downloadChronos3Model,
  type Chronos3DownloadSource,
  type Chronos3ModelSize,
} from '../packages/timesfm-node/src/chronos3-downloader.ts';

const { values } = parseArgs({
  options: {
    output: { type: 'string', short: 'o' },
    size: { type: 'string', default: 'small' },
    source: { type: 'string' },
    url: { type: 'string' },
    sha256: { type: 'string' },
    force: { type: 'boolean', default: false },
    quiet: { type: 'boolean', default: false },
    help: { type: 'boolean', default: false, short: 'h' },
  },
  allowPositionals: false,
});

if (values.help) {
  console.log(`Download a Chronos-3 ONNX model from GitHub Releases.

Options:
  -o, --output <path>   Destination path (default: cache directory)
      --size <name>     Model size: ${CHRONOS3_MODEL_SIZES.join(', ')} (default: small)
      --source <name>   Download source: auto, github, custom (default: auto)
      --url <url>       Explicit source URL (required for --source custom)
      --sha256 <hex>    Expected SHA-256 checksum
      --force           Re-download even if a cached model exists
      --quiet           Suppress progress and log output
  -h, --help            Show this help

Sources:
  auto          GitHub Release asset (${chronos3GithubReleaseUrl('small')})
  github        GitHub Release asset only
  custom        Explicit --url (zip or raw ONNX; raw needs --sha256)`);
  process.exit(0);
}

const quiet = values.quiet === true;
let lastPercent = -1;

const outputPath = await downloadChronos3Model({
  size: (values.size as Chronos3ModelSize) ?? 'small',
  outputPath: values.output,
  source: values.source as Chronos3DownloadSource | undefined,
  url: values.url,
  sha256: values.sha256,
  force: values.force === true,
  log: quiet ? undefined : (message) => console.log(`[chronos3-model] ${message}`),
  onProgress: quiet
    ? undefined
    : (received, total) => {
        if (total === null || total <= 0) return;
        const percent = Math.floor((received / total) * 100);
        if (percent !== lastPercent && percent % 10 === 0) {
          lastPercent = percent;
          console.log(`[chronos3-model] ${percent}% (${received}/${total} bytes)`);
        }
      },
});

if (!quiet) {
  console.log(`[chronos3-model] Ready: ${outputPath}`);
}
