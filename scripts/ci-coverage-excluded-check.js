#!/usr/bin/env node
/**
 * ci-coverage-excluded-check.js — Verify the coverage exclusion allowlist
 *
 * The integration coverage config (vitest.config.ts) must measure every
 * runtime source file. Only files with no testable logic of their own may be
 * excluded. This script parses the actual `coverage.exclude` list from
 * vitest.config.ts and fails closed if:
 *   - an exclusion is not on the documented allowlist, or
 *   - an allowlisted exclusion is missing from the config, or
 *   - an allowlisted path no longer exists in the repository.
 *
 * A JSON report is written to docs/coverage/excluded-coverage.json for the
 * published coverage dashboard.
 *
 * Usage:
 *   node scripts/ci-coverage-excluded-check.js [--verbose]
 */

import * as fs from 'node:fs';
import * as path from 'node:path';

const VERBOSE = process.argv.includes('--verbose');

/** Documented allowlist of coverage exclusions (integration tier). */
const ALLOWED_EXCLUSIONS = {
  'packages/*/src/index.ts': 'Barrel re-exports only — no runtime logic',
  'packages/timesfm-core/src/browser.ts': 'Browser-safe barrel re-exports only — no runtime logic',
  'packages/timesfm-cli/src/cli.ts': 'Commander/stdio entry point — covered by CLI flows',
  'packages/timesfm-core/src/types/': 'TypeScript .d.ts declarations only',
  'packages/timesfm-core/src/types.ts': 'Type aliases/interfaces only',
  'packages/timesfm-core/src/*/index.ts': 'Nested barrel re-exports only — no runtime logic',
  'packages/timesfm-core/src/hierarchical/types.ts': 'Type aliases only',
  'packages/timesfm-core/src/multivariate/types.ts': 'Type aliases only',
  'packages/timesfm-core/src/benchmarks/types.ts': 'Type aliases only',
  'packages/timesfm-node/src/benchmarks.ts': 'Subpath barrel re-export only',
  'packages/timesfm-web/src/benchmarks.ts': 'Subpath barrel re-export only',
};

/** Extract the `exclude` array entries from the coverage block of a vitest config. */
function parseCoverageExcludes(configPath) {
  const source = fs.readFileSync(configPath, 'utf-8');
  const coverageIndex = source.indexOf('coverage: {');
  if (coverageIndex === -1) return null;
  const rest = source.slice(coverageIndex);
  const excludeMatch = rest.match(/exclude:\s*\[([\s\S]*?)\]/);
  if (!excludeMatch) return null;
  const entries = [];
  const literal = /'([^']+)'/g;
  let match;
  while ((match = literal.exec(excludeMatch[1])) !== null) {
    entries.push(match[1]);
  }
  return entries;
}

function pathExistsPattern(pattern) {
  if (!pattern.includes('*')) return fs.existsSync(path.resolve(pattern));
  // Simple wildcard support for `packages/*/src/index.ts`
  const [prefix, suffix] = pattern.split('*');
  const base = prefix.endsWith('/') ? prefix.slice(0, -1) : prefix;
  if (!fs.existsSync(base)) return false;
  for (const name of fs.readdirSync(base)) {
    const candidate = path.join(prefix + name + suffix);
    if (fs.existsSync(candidate)) return true;
  }
  return false;
}

function main() {
  const configPath = path.resolve('vitest.config.ts');
  const configured = parseCoverageExcludes(configPath);
  const errors = [];

  if (!configured) {
    errors.push('Could not parse coverage.exclude from vitest.config.ts');
  } else {
    const configuredSet = new Set(configured);
    const allowedSet = new Set(Object.keys(ALLOWED_EXCLUSIONS));

    for (const pattern of configured) {
      if (!allowedSet.has(pattern)) {
        errors.push(`Unexpected coverage exclusion (not allowlisted): ${pattern}`);
      }
      if (!pathExistsPattern(pattern)) {
        errors.push(`Excluded path no longer exists: ${pattern}`);
      }
    }
    for (const pattern of allowedSet) {
      if (!configuredSet.has(pattern)) {
        errors.push(`Allowlisted exclusion missing from vitest.config.ts: ${pattern}`);
      }
    }
  }

  const details = Object.entries(ALLOWED_EXCLUSIONS).map(([source, reason]) => ({
    source,
    exclusion_reason: reason,
    path_exists: pathExistsPattern(source),
  }));

  console.log('[coverage-excluded] Coverage exclusion allowlist verification');
  console.log(`  Configured exclusions: ${configured ? configured.length : 'unparseable'}`);
  console.log(`  Allowlisted entries:   ${Object.keys(ALLOWED_EXCLUSIONS).length}`);
  if (VERBOSE) {
    for (const entry of details) {
      console.log(`    - ${entry.source}: ${entry.exclusion_reason}`);
    }
  }

  const report = {
    generated_at: new Date().toISOString(),
    total_excluded: details.length,
    verified: details.filter((d) => d.path_exists).length,
    missing: details.filter((d) => !d.path_exists).length,
    errors,
    details,
  };

  const reportsDir = 'docs/coverage';
  fs.mkdirSync(reportsDir, { recursive: true });
  fs.writeFileSync(
    path.join(reportsDir, 'excluded-coverage.json'),
    JSON.stringify(report, null, 2),
  );
  console.log(`  Report written to ${reportsDir}/excluded-coverage.json`);

  if (errors.length > 0) {
    console.error(`  FAIL: ${errors.length} coverage exclusion error(s):`);
    for (const error of errors) console.error(`    - ${error}`);
    process.exit(1);
  }
  console.log('  OK: coverage exclusions match the documented allowlist.');
}

main();
