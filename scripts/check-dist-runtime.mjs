#!/usr/bin/env node
/**
 * Verify that built ESM artifacts run under plain Node.js.
 *
 * The packages publish with `"type": "module"`, so every relative import in
 * `dist/` must carry a file extension and every package entry point must be
 * importable without a bundler. This guard runs at the end of `pnpm build`
 * so a broken build can neither pass CI nor be published.
 */
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const packages = ['timesfm-core', 'timesfm-node', 'timesfm-web'];

for (const name of packages) {
  const entry = resolve(root, 'packages', name, 'dist', 'index.js');
  await import(pathToFileURL(entry).href);
}

const cli = resolve(root, 'packages', 'timesfm-cli', 'dist', 'cli.js');
const version = execFileSync(process.execPath, [cli, '--version'], { encoding: 'utf-8' }).trim();
const pkg = JSON.parse(
  readFileSync(resolve(root, 'packages', 'timesfm-cli', 'package.json'), 'utf-8'),
);
if (version !== pkg.version) {
  throw new Error(`CLI --version returned ${version}, expected ${pkg.version}`);
}

console.log(`ESM runtime check passed (${packages.length} packages + CLI ${version}).`);
