#!/usr/bin/env node
/**
 * Download and verify the Chronos-2 ONNX model.
 *
 * Usage:
 *   tsx scripts/download-chronos2-model.mts [--output models/chronos-2.onnx]
 *     [--url URL] [--sha256 HEX] [--force] [--quiet]
 *
 * CI caches the destination file; this script is only invoked on cache misses.
 */

import { parseArgs } from 'node:util';
import {
  CHRONOS2_DEFAULT_MODEL_SHA256,
  CHRONOS2_DEFAULT_MODEL_URL,
  downloadChronos2Model,
} from '../packages/timesfm-node/src/chronos2-downloader.ts';

const { values } = parseArgs({
  options: {
    output: { type: 'string', short: 'o' },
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
      --url <url>       Source URL (default: ${CHRONOS2_DEFAULT_MODEL_URL})
      --sha256 <hex>    Expected SHA-256 checksum
      --force           Re-download even if a verified cache exists
      --quiet           Suppress progress and log output
  -h, --help            Show this help`);
  process.exit(0);
}

const quiet = values.quiet === true;
let lastPercent = -1;

const outputPath = await downloadChronos2Model({
  outputPath: values.output,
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
