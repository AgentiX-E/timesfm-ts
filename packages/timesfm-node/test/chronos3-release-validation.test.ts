/**
 * Release validation for Chronos-3 ONNX assets.
 *
 * Runs only in the chronos3-model-release workflow when
 * TIMESFM_CHRONOS3_RELEASE_ZIP points at the packaged release zip.  It serves
 * the zip from a loopback HTTP server and downloads it through the public
 * downloader, verifying extraction, descriptor checks and cache layout.
 */

import { describe, it, expect, afterAll } from 'vitest';
import * as http from 'node:http';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import {
  chronos3OnnxFilename,
  downloadChronos3Model,
  type Chronos3ModelSize,
} from '../src/chronos3-downloader';

const ZIP_PATH = process.env.TIMESFM_CHRONOS3_RELEASE_ZIP;
const SIZE = (process.env.TIMESFM_CHRONOS3_RELEASE_SIZE ?? 'small') as Chronos3ModelSize;
const describeIf = ZIP_PATH ? describe : describe.skip;

describeIf('Chronos-3 packaged release asset', () => {
  let server: http.Server | null = null;
  let tempDir: string | null = null;

  afterAll(async () => {
    if (server) await new Promise<void>((resolve) => server!.close(() => resolve()));
    if (tempDir) fs.rmSync(tempDir, { recursive: true, force: true });
  });

  it('downloads and verifies the packaged zip through downloadChronos3Model', async () => {
    const zip = fs.readFileSync(ZIP_PATH!);
    server = http.createServer((_req, res) => {
      res.statusCode = 200;
      res.setHeader('Content-Length', String(zip.length));
      res.end(zip);
    });
    await new Promise<void>((resolve) => server!.listen(0, '127.0.0.1', resolve));
    const address = server.address();
    if (!address || typeof address === 'string') throw new Error('unexpected server address');

    tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-chronos3-release-'));
    const outputPath = path.join(tempDir, chronos3OnnxFilename(SIZE));
    const result = await downloadChronos3Model({
      outputPath,
      size: SIZE,
      url: `http://127.0.0.1:${address.port}/chronos-3-${SIZE}-onnx.zip`,
      maxAttempts: 1,
    });
    expect(result).toBe(outputPath);
    expect(fs.statSync(outputPath).size).toBeGreaterThan(0);
  }, 120000);
});
