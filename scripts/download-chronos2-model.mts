#!/usr/bin/env node
/**
 * Download and verify the Chronos-2 ONNX model.
 *
 * Usage:
 *   tsx scripts/download-chronos2-model.mts [--output models/chronos-2.onnx]
 *     [--source auto|github|huggingface|custom] [--url URL] [--sha256 HEX]
 *     [--force] [--quiet]
 *
 * Sources:
 *   auto (default)  GitHub Release asset, falling back to Hugging Face
 *   github          GitHub Release zip (chronos2-latest/chronos-2-onnx.zip)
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
  CHRONOS2_DEFAULT_MODEL_SHA256,
  CHRONOS2_DEFAULT_MODEL_URL,
  CHRONOS2_HUGGINGFACE_URL,
  downloadChronos2Model,
  type Chronos2DownloadSource,
} from '../packages/timesfm-node/src/chronos2-downloader.ts';

const { values } = parseArgs({
  options: {
    output: { type: 'string', short: 'o' },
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
  console.log(`Download the Chronos-2 ONNX model (${CHRONOS2_DEFAULT_MODEL_SHA256})

Options:
  -o, --output <path>   Destination path (default: cache directory)
      --source <name>   Download source: auto, github, huggingface, custom (default: auto)
      --url <url>       Explicit source URL (required for --source custom)
      --sha256 <hex>    Expected SHA-256 checksum
      --force           Re-download even if a verified cache exists
      --quiet           Suppress progress and log output
  -h, --help            Show this help

Sources:
  auto          GitHub Release asset (${CHRONOS2_DEFAULT_MODEL_URL})
                with Hugging Face fallback (${CHRONOS2_HUGGINGFACE_URL})
  github        GitHub Release asset only
  huggingface   Hugging Face ONNX file only
  custom        Explicit --url (zip or raw ONNX)`);
  process.exit(0);
}

const quiet = values.quiet === true;
let lastPercent = -1;

const outputPath = await downloadChronos2Model({
  outputPath: values.output,
  source: values.source as Chronos2DownloadSource | undefined,
  url: values.url,
  sha256: values.sha256,
  force: values.force === true,
  log: quiet ? undefined : (message) => console.log(`[chronos2-model] ${message}`),
  onProgress: quiet
    ? undefined
    : (received, total) => {
        if (total === null || total <= 0) return;
        const percent = Math.floor((received / total) * 100);
        if (percent !== lastPercent && percent % 10 === 0) {
          lastPercent = percent;
          console.log(`[chronos2-model] ${percent}% (${received}/${total} bytes)`);
        }
      },
});

if (!quiet) {
  console.log(`[chronos2-model] Ready: ${outputPath}`);
}
