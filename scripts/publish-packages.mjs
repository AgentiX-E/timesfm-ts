#!/usr/bin/env node
/**
 * Stage, verify and publish the four workspace packages.
 *
 * Publishing directly from the workspace packages is unsafe:
 *   - `workspace:*` dependency ranges are not rewritten by `npm publish`,
 *   - lifecycle scripts such as `prepublishOnly: rm -rf dist && tsc -b` can
 *     silently emit nothing when a stale `tsconfig.tsbuildinfo` remains,
 *   - repo-only files or missing build output can slip into the tarball.
 *
 * This script therefore stages every package into `.release-staging/<name>`
 * with workspace ranges pinned to the current version, validates the staged
 * manifests and the exact file list `npm pack` would upload, and only then
 * runs `npm publish --provenance --ignore-scripts` in each staging directory.
 *
 * Usage:
 *   node scripts/publish-packages.mjs --dry-run   # stage + verify only
 *   node scripts/publish-packages.mjs             # stage + verify + publish
 */
import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const dryRun = process.argv.includes('--dry-run');
const packageDirs = ['timesfm-core', 'timesfm-node', 'timesfm-web', 'timesfm-cli'];
const stagingRoot = join(root, '.release-staging');
const registry = 'https://registry.npmjs.org/';

const rootManifest = JSON.parse(readFileSync(join(root, 'package.json'), 'utf-8'));
const records = packageDirs.map((dirName) => {
  const dir = join(root, 'packages', dirName);
  const manifest = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf-8'));
  return { dir, dirName, manifest };
});
const versions = new Map(records.map((record) => [record.manifest.name, record.manifest.version]));

for (const record of records) {
  if (record.manifest.version !== rootManifest.version) {
    throw new Error(
      `Version mismatch: root is ${rootManifest.version} but ${record.manifest.name} is ${record.manifest.version}`,
    );
  }
}

/** Collect every string path referenced by `exports` (recursively). */
function collectExportPaths(value, paths = []) {
  if (typeof value === 'string') {
    paths.push(value);
  } else if (value && typeof value === 'object') {
    for (const nested of Object.values(value)) collectExportPaths(nested, paths);
  }
  return paths;
}

function requiredPaths(manifest) {
  const required = new Set(['package.json', 'README.md', 'LICENSE']);
  if (manifest.main) required.add(manifest.main.replace(/^\.\//, ''));
  if (manifest.types) required.add(manifest.types.replace(/^\.\//, ''));
  if (manifest.bin) {
    for (const target of Object.values(manifest.bin)) {
      required.add(target.replace(/^\.\//, ''));
    }
  }
  if (manifest.exports) {
    for (const target of collectExportPaths(manifest.exports)) {
      required.add(target.replace(/^\.\//, ''));
    }
  }
  return required;
}

function validateStaging(record, stageDir, manifest) {
  const errors = [];
  const required = requiredPaths(manifest);
  for (const rel of required) {
    if (!existsSync(join(stageDir, rel))) errors.push(`missing required file ${rel}`);
  }

  if (JSON.stringify(manifest).includes('workspace:')) {
    errors.push('staged manifest still contains a workspace: dependency range');
  }
  for (const field of ['dependencies', 'optionalDependencies', 'peerDependencies']) {
    const deps = manifest[field] ?? {};
    for (const [dep, spec] of Object.entries(deps)) {
      const pinned = versions.get(dep);
      if (pinned && spec !== pinned) {
        errors.push(`${field}.${dep} is ${spec}, expected ${pinned}`);
      }
    }
  }

  for (const fanout of Object.values(manifest.bin ?? {})) {
    const target = join(stageDir, fanout);
    if (existsSync(target) && !readFileSync(target, 'utf-8').startsWith('#!/usr/bin/env node')) {
      errors.push(`bin target ${fanout} is missing the node shebang`);
    }
  }

  const packOutput = execFileSync(
    'npm',
    ['pack', '--dry-run', '--json', '--ignore-scripts', '--registry', registry],
    { cwd: stageDir, encoding: 'utf-8' },
  );
  let packInfo;
  try {
    const parsed = JSON.parse(packOutput);
    // npm <=10 returns an object keyed by package name; npm >=11 returns an array.
    packInfo = Array.isArray(parsed) ? parsed[0] : Object.values(parsed)[0];
    if (!packInfo || !Array.isArray(packInfo.files)) {
      errors.push('npm pack dry run returned no file manifest');
      packInfo = undefined;
    }
  } catch {
    errors.push(`unable to parse npm pack output: ${packOutput.slice(0, 200)}`);
  }
  if (packInfo) {
    const packed = new Set(packInfo.files.map((file) => file.path));
    for (const rel of required) {
      if (!packed.has(rel)) errors.push(`npm pack would omit required file ${rel}`);
    }
    for (const rel of packed) {
      if (rel.endsWith('.tsbuildinfo') || rel.startsWith('node_modules/')) {
        errors.push(`npm pack would include forbidden file ${rel}`);
      }
    }
    console.log(
      `  verified ${manifest.name}@${manifest.version}: ${packInfo.entryCount} files, ${packInfo.size} bytes packed`,
    );
  }

  if (errors.length > 0) {
    throw new Error(`Invalid release staging for ${manifest.name}:\n  - ${errors.join('\n  - ')}`);
  }

  record.stageDir = stageDir;
  record.stagedManifest = manifest;
}

function versionExists(name, version) {
  try {
    const out = execFileSync(
      'npm',
      ['view', `${name}@${version}`, 'version', '--registry', registry],
      { encoding: 'utf-8', stdio: ['ignore', 'pipe', 'ignore'] },
    ).trim();
    return out === version;
  } catch {
    return false;
  }
}

rmSync(stagingRoot, { recursive: true, force: true });
mkdirSync(stagingRoot, { recursive: true });

// Phase 1: stage and validate every package before publishing anything.
for (const record of records) {
  const { manifest } = record;
  const stageDir = join(stagingRoot, record.dirName);
  mkdirSync(stageDir, { recursive: true });

  const entries = new Set([...(manifest.files ?? []), 'README.md', 'LICENSE']);
  for (const entry of entries) {
    let source = join(record.dir, entry);
    if (!existsSync(source) && entry === 'LICENSE') {
      // The workspace keeps a single LICENSE at the repository root.
      source = join(root, 'LICENSE');
    }
    if (!existsSync(source)) {
      throw new Error(`${manifest.name}: required publish entry "${entry}" does not exist`);
    }
    cpSync(source, join(stageDir, entry), { recursive: true });
  }

  const staged = structuredClone(manifest);
  if (staged.scripts) {
    for (const lifecycle of ['prepublishOnly', 'prepack', 'prepare', 'postpack']) {
      delete staged.scripts[lifecycle];
    }
  }
  for (const field of [
    'dependencies',
    'optionalDependencies',
    'peerDependencies',
    'devDependencies',
  ]) {
    const deps = staged[field];
    if (!deps) continue;
    for (const [dep, spec] of Object.entries(deps)) {
      if (!spec.startsWith('workspace:')) continue;
      const pinned = versions.get(dep);
      if (!pinned || spec !== 'workspace:*') {
        throw new Error(`${manifest.name}: cannot rewrite ${field}.${dep} = ${spec}`);
      }
      deps[dep] = pinned;
    }
  }
  writeFileSync(join(stageDir, 'package.json'), `${JSON.stringify(staged, null, 2)}\n`);

  validateStaging(record, stageDir, staged);
}

if (dryRun) {
  console.log(`Release staging verified for ${records.length} package(s) (dry run).`);
  process.exit(0);
}

// Phase 2: publish packages in dependency order.
for (const record of records) {
  const { name, version } = record.stagedManifest;
  if (versionExists(name, version)) {
    console.log(`Skipping ${name}@${version}: already published.`);
    continue;
  }
  console.log(`Publishing ${name}@${version}...`);
  execFileSync(
    'npm',
    ['publish', '--access', 'public', '--provenance', '--ignore-scripts', '--registry', registry],
    { cwd: record.stageDir, stdio: 'inherit' },
  );
  console.log(`Published ${name}@${version}.`);
}

console.log('All packages published successfully.');
