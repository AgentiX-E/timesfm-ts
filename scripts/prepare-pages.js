#!/usr/bin/env node
/**
 * prepare-pages.js — Generate GitHub Pages static HTML files
 *
 * Creates:
 *   1. docs/index.html              — Root landing page with navigation cards
 *   2. docs/coverage/index.html     — Coverage dashboard (lines/branches/functions/statements)
 *   3. docs/web-benchmark/          — Ensures directory for WASM benchmark data
 *
 * Used by the CI deploy-pages job as an independent script to avoid shell escaping
 * issues that arise with inline `node -e '...'` containing JS template literals.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';

// ── Helpers ───────────────────────────────────────────────────────────────

function ensureDir(dirPath) {
  if (!fs.existsSync(dirPath)) {
    fs.mkdirSync(dirPath, { recursive: true });
  }
}

// ── Web benchmark data directory ─────────────────────────────────────────

function ensureWebBenchmarkDir() {
  ensureDir('docs/web-benchmark');
  console.log('[prepare-pages] Ensured docs/web-benchmark/ directory');
}

// ── Coverage index ───────────────────────────────────────────────────────

function writeCoverageIndex() {
  ensureDir('docs/coverage');

  let html;
  try {
    const summaryPath = path.join('docs', 'coverage', 'coverage-summary.json');
    const summary = JSON.parse(fs.readFileSync(path.resolve(summaryPath), 'utf-8')).total;
    const pct = (k) => summary[k].pct.toFixed(1);
    const hasLcov = fs.existsSync(path.join('docs', 'coverage', 'lcov-report', 'index.html'));

    const lines = [
      '<!DOCTYPE html>',
      '<html lang="en">',
      '<head>',
      '<meta charset="UTF-8">',
      '<title>Coverage Report &middot; timesfm-ts</title>',
      '<style>',
      'body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;line-height:1.6;color:#1a1a2e}',
      'h1{border-bottom:3px solid #2563eb;padding-bottom:.5rem}',
      'h2{margin-top:2rem;color:#1e40af}',
      '.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:1.5rem 0}',
      '.card{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:1.25rem;text-align:center;box-shadow:0 1px 3px rgba(0,0,0,0.05)}',
      '.card .pct{font-size:2.5rem;font-weight:700;color:#16a34a}',
      '.card .label{color:#6b7280;font-size:.875rem;margin-top:.25rem}',
      '.btn{display:inline-block;padding:0.75rem 2rem;background:#2563eb;color:#fff;border-radius:6px;text-decoration:none;font-weight:600;margin-top:1rem}',
      '.btn:hover{background:#1d4ed8}',
      '</style>',
      '</head>',
      '<body>',
      '<h1>&#x1F4C8; Coverage Report</h1>',
      '<p>Generated ' +
        new Date().toISOString() +
        ' &middot; <a href="https://github.com/AgentiX-E/timesfm-ts">timesfm-ts</a></p>',
      '<div class=grid>',
      '  <div class=card><div class=pct>' +
        pct('lines') +
        '%</div><div class=label>Lines</div></div>',
      '  <div class=card><div class=pct>' +
        pct('branches') +
        '%</div><div class=label>Branches</div></div>',
      '  <div class=card><div class=pct>' +
        pct('functions') +
        '%</div><div class=label>Functions</div></div>',
      '  <div class=card><div class=pct>' +
        pct('statements') +
        '%</div><div class=label>Statements</div></div>',
      '</div>',
      '<p>Thresholds: &ge;95% lines &middot; functions &middot; branches &middot; statements</p>',
      hasLcov
        ? '<a class="btn" href="lcov-report/index.html">&#x1F4CA; View Detailed Report</a>'
        : '',
      '</body>',
      '</html>',
    ];
    html = lines.join('\n') + '\n';
    console.log(
      '[prepare-pages] Coverage report generated (lines: ' +
        pct('lines') +
        '%, branches: ' +
        pct('branches') +
        '%, functions: ' +
        pct('functions') +
        '%, statements: ' +
        pct('statements') +
        '%)',
    );
  } catch (e) {
    html =
      [
        '<!DOCTYPE html>',
        '<html lang="en">',
        '<head><meta charset="UTF-8"><title>Coverage</title></head>',
        '<body>',
        '<h1>&#x1F4C8; Coverage</h1>',
        '<p>Report pending &mdash; check back after CI completes.</p>',
        '</body>',
        '</html>',
      ].join('\n') + '\n';
    console.log(
      '[prepare-pages] Coverage report pending (summary JSON not found: ' + e.message + ')',
    );
  }

  fs.writeFileSync('docs/coverage/index.html', html);
}

// ── Root landing page ─────────────────────────────────────────────────────
//
// The root docs/index.html is a hand-crafted SEO-optimized template
// committed to the repository.  prepare-pages.js does NOT regenerate it —
// TypeDoc, benchmark, and coverage content are linked via stable URLs
// and deployed independently by the CI pipeline.
//
// We only ensure the file exists; if missing (e.g. fresh checkout),
// a minimal placeholder is written so the Pages deployment never 404s.

function ensureRootLandingPage() {
  ensureDir('docs');
  const indexPath = path.join('docs', 'index.html');
  if (fs.existsSync(indexPath)) {
    console.log('[prepare-pages] Root landing page exists — preserving hand-crafted template');
    return;
  }
  // Absolute minimal fallback — the real template should be in the repo.
  const html =
    [
      '<!DOCTYPE html>',
      '<html lang="en">',
      '<head><meta charset="UTF-8"><title>timesfm-ts</title></head>',
      '<body><h1>timesfm-ts</h1><p>Node.js/TypeScript TimesFM 2.5. <a href="api/">API Docs</a> &middot; <a href="benchmark/">Benchmarks</a> &middot; <a href="coverage/">Coverage</a></p></body>',
      '</html>',
    ].join('\n') + '\n';
  fs.writeFileSync(indexPath, html);
  console.log('[prepare-pages] Wrote minimal fallback docs/index.html');
}

// ── Main ─────────────────────────────────────────────────────────────────

ensureWebBenchmarkDir();
writeCoverageIndex();
ensureRootLandingPage();
console.log('[prepare-pages] All pages generated successfully.');
