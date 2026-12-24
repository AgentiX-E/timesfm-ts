# Contributing to timesfm-ts

## Development Environment

```bash
git clone https://github.com/AgentiX-E/timesfm-ts.git
cd timesfm-ts
pnpm install && pnpm build
```

**Prerequisites**: Node.js ≥ 22.x, pnpm ≥ 12.x

## Project Structure

```
timesfm-ts/
├── packages/
│   ├── timesfm-core/           # Core engine + Chronos-2/3 forecasters, XReg, hierarchical, multivariate, ensemble, orchestration/advisor, benchmark adapters
│   ├── timesfm-node/           # Node.js ONNX Runtime engine + Chronos-2/Chronos-3 backends & downloaders
│   ├── timesfm-web/            # Browser inference engine (WASM/WebGPU/WebGL) + Chronos-2/3 loaders
│   └── timesfm-cli/            # CLI tool (model setup, forecast, multi-model orchestrate)
├── docs/                   # Documentation
├── scripts/                # Pipeline/export scripts
├── .github/workflows/      # CI/CD automation
└── models/                 # ONNX models (gitignored)
```

## Development Workflow

```bash
# Install dependencies and build
pnpm install && pnpm build

# Before committing — auto lint + format via pre-commit hook
# (husky + lint-staged run automatically on git commit)

# Run all tests (requires ONNX model)
pnpm test

# Watch mode
pnpm test:watch

# Unit tests only (no model needed, fast — covers pure logic)
pnpm test:unit

# Unit tests with coverage (≥95% thresholds enforced)
pnpm test:unit:coverage

# Full coverage report (unit + integration, requires ONNX model, ≥95% thresholds)
pnpm test:coverage

# Lint
pnpm lint
pnpm lint:fix

# Format
pnpm format
pnpm format:check

# Local CI simulation (mirrors CI unit-test job: build + lint + format + unit tests with coverage)
pnpm ci:local

# Same as ci:local — fast pre-merge check with coverage thresholds
pnpm ci

# Full CI simulation (adds integration tests with real ONNX model + full coverage)
# **IMPORTANT**: Run this before submitting a PR to ensure CI will pass.
# Requires an exported ONNX model at models/timesfm-2.5.onnx.
pnpm ci:full

# One-click full pipeline (model export + tests + benchmarks)
pnpm run pipeline

# Manual precommit check (same checks that git hook runs)
pnpm precommit
```

### Pre-submit Checklist

Before submitting a PR, ensure:

1. **Unit tests pass with ≥95% coverage**: `pnpm ci:local`
2. **Integration tests pass with ≥95% coverage** (requires ONNX model): `pnpm test:coverage`
3. **Full CI simulation**: `pnpm ci:full`
4. **Benchmarks run successfully**: `pnpm benchmark` (requires TimesFM ONNX model) and `pnpm benchmark:multivariate` (synthetic multivariate DGP suite)

> **Local ↔ CI parity**: The local `pnpm ci:local` and `pnpm ci:full` commands use the exact same vitest configs as CI. If it passes locally, it will pass on CI — no surprises.

### Setting Up the ONNX Model Locally

For integration tests and benchmarks, you need the 928.5 MB TimesFM 2.5 ONNX model (858.8 MB release zip, FP32 only):

```bash
# Option A: One-click pipeline (exports model, runs tests, runs benchmarks)
pnpm run pipeline

# Option B: Export only (requires Python 3.10+ and PyTorch)
pnpm export:model

# Option C: Download from GitHub Releases (requires network)
node -e "const {downloadModel}=require('@agentix-e/timesfm-core');downloadModel({dest:'./models/timesfm-2.5.onnx'})"
```

The model file is gitignored — it should be at `models/timesfm-2.5.onnx` for local development.

For the optional Chronos-2 integration tests, download and verify the external Chronos-2 ONNX graph (478.5 MB, 448.3 MB release zip):

```bash
pnpm download:chronos2-model --output models/chronos-2.onnx
# Then run integration tests with:
TIMESFM_CHRONOS2_MODEL=models/chronos-2.onnx pnpm test:coverage
```

For the optional Chronos-3 integration tests, download a checkpoint (`tiny|mini|small|base|large`, default `small`; `large` is an int8 CPU graph) or export it locally:

```bash
pnpm download:chronos3-model -- --size small   # -> ~/.cache/timesfm-ts/chronos-3-small.onnx
python3 scripts/export-chronos3-onnx.py --model amazon/chronos-3-small --output models/chronos-3-small.onnx
TIMESFM_CHRONOS3_MODEL=models/chronos-3-small.onnx pnpm test:coverage
```

Toto-2.0 (4M / 22M / 313M, Apache-2.0) is export-only — `pnpm export:toto2 -- --size 313m` and `pnpm benchmark:toto2` produce and score its ONNX graph; no TypeScript runtime loader is shipped.

### Pre-commit Hook

On `git commit`, **husky + lint-staged** auto-runs:

- `eslint --fix` on staged `.ts/.js` files
- `prettier --write` on staged `.ts/.js/.json/.md/.yaml` files

This guarantees format/lint issues never reach CI. To bypass in emergencies:

```bash
git commit --no-verify
```

## Model Management

```bash
# Export ONNX model
pnpm export:model

# Check latest HuggingFace version
pnpm check:latest

# Validate existing models
pnpm check:model

# Run inference benchmarks (results in benchmark-report.{json,md,html})
pnpm benchmark

# View benchmark results
cat benchmark-report.md

# Run with custom iterations (default 10)
BENCH_ITERATIONS=5 pnpm benchmark
```

## Commit Convention

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add new feature
fix: fix bug in X
docs: update documentation
test: add tests for Y
chore: update dependencies
perf: improve performance of Z
refactor: restructure module W
```

## Code Style

- TypeScript strict mode
- Functions over classes (utils module)
- Float32Array/Uint8Array for all tensor operations
- No `any` types (unless required by ONNX Runtime interfaces)
- Clear export naming: `camelCase` function names, `PascalCase` class names
- Interfaces use `I` prefix (e.g. `ITimesFMModel`, `IInferenceEngine`)

## Adding New Features

1. Implement in the corresponding `packages/*/src/`
2. Write vitest tests (unit + integration)
3. Run `pnpm ci` to confirm CI passes
4. Update relevant documentation
5. Submit PR

## Model Updates

TimesFM model versions are published on HuggingFace. Check for updates:

```bash
pnpm check:latest
```

Export new model and run full regression:

```bash
pnpm run pipeline
```

## Versioning & Publishing

This project uses [Changesets](https://github.com/changesets/changesets) for version management:

```bash
# 1. Create a changeset (describes your changes)
pnpm changeset

# 2. Version packages (updates package.json versions + CHANGELOGs)
pnpm changeset version

# 3. Publish to npm (run by CI on release)
pnpm changeset publish
```

All four packages (`timesfm-core`, `timesfm-node`, `timesfm-web`, `timesfm-cli`) are **fixed together** — they always share the same version number. When creating a changeset, specify which packages are affected; the version bump will be applied uniformly.

**Important**: CI automatically publishes to npm when release tags are pushed. The release workflow (`release.yml`) handles OIDC-based npm provenance attestation.
