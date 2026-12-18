# TimesFM Model Update Guide

> This document describes the automated and manual model update flows for timesfm-ts.

---

## Automated Model Updates (Default)

The project uses a **dual-channel release architecture**:

### Code Channel

```
git tag v* → release.yml
              ├─ quality (lint + test)
              ├─ publish-npm (OIDC + provenance)
              └─ github-release (TypeDoc + release notes)
```

Code releases publish npm packages only. They do **not** include ONNX model files.

### Model Channel

```
nightly.yml (cron: 2 AM UTC daily)
    │
    ├─ Compare HF revision of google/timesfm-2.5-200m-pytorch
    │  against committed models/model-descriptor.json
    │
    ├─ New revision detected? → Trigger model-release.yml
    │     ├─ detect (idempotency check via model-<sha> tag)
    │     ├─ export-model (PyTorch → ONNX with validation)
    │     ├─ validate (full test suite + benchmark)
    │     ├─ github-release (model-<sha> + model-latest tags)
    │     └─ update-manifest (commit descriptor → auto-close issue)
    │
    └─ No change → no-op
```

### Download Channel

```
npm install @agentix-e/timesfm-cli
npx timesfm setup
    │
    └─ Downloads from: github.com/.../releases/download/model-latest/timesfm-2.5.onnx
       + model-descriptor.json for SHA-256 verification
```

The `timesfm-latest` tag is a rolling pointer that always points to the most recently validated TimesFM model release; `timesfm-2.5-<rev>` preserves a permanent tag per revision.

### Chronos-2 Model Channel

```
.github/workflows/chronos2-model-release.yml (workflow_dispatch)
    │
    ├─ check: HF revision of OpenSTEF/chronos-2-onnx vs models/chronos-2-descriptor.json
    ├─ package: download pinned revision → verify SHA-256 + bytes → zip
    │           chronos-2-onnx.zip (chronos-2.onnx + chronos-2-descriptor.json)
    ├─ validate: run Chronos-2 integration tests against the packaged graph
    └─ release: chronos2-<rev> + rolling chronos2-latest asset
```

`downloadChronos2Model()` defaults to `source: 'auto'`, which downloads
`chronos2-latest/chronos-2-onnx.zip` and falls back to the upstream Hugging Face
ONNX file pinned to the descriptor revision (`resolve/aaef5a553dbbf6e94c3427c2c6bdd7280ede495c/chronos-2.onnx`) on transport errors. Retries apply only to transient failures (network errors, HTTP 5xx/408/429); 4xx responses and integrity mismatches fail fast. Other sources (`github`, `huggingface`, `custom`
with an explicit URL) can be selected via the API, `--source` on the CLI, or
`TIMESFM_CHRONOS2_DOWNLOAD_SOURCE`. TimesFM uses the same selector through
`TIMESFM_DOWNLOAD_SOURCE` (`github` / `custom`).

---

## Manual Model Update

If you need to manually trigger a model export and release:

### 1. Trigger model release workflow

```bash
# Automatic (force re-release of current HF revision)
gh workflow run model-release.yml -f force=true

# Or via GitHub UI: Actions → Model Release → Run workflow
```

### 2. Local export for testing

```bash
# Full pipeline: check HF → export → validate → test → benchmark
pnpm run pipeline

# Export only (skip tests)
pnpm run pipeline:export

# Export with descriptor only (no ONNX regeneration)
python3 scripts/export-onnx.py --descriptor-only
```

### 3. Update the committed descriptor

```bash
# After local export with a new HF revision
git add models/model-descriptor.json
git commit -m "chore(model): update descriptor to HF rev <sha>"
```

---

## ModelDescriptor Contract

The `model-descriptor.json` file (committed to the repo and distributed with each ONNX release) defines the architecture contract between the model and the TypeScript engine:

| Field               | Source                  | Purpose                                  |
| ------------------- | ----------------------- | ---------------------------------------- |
| `schema`            | Constant (1)            | Forward compatibility version            |
| `model.hf_revision` | HuggingFace API         | Traceability to exact PyTorch checkpoint |
| `onnx.input_shape`  | ONNX graph              | Runtime shape validation                 |
| `onnx.sha256`       | Computed from ONNX file | Download integrity verification          |
| `architecture.*`    | PyTorch model params    | Configures the TypeScript engine         |
| `processing.*`      | Hardcoded per model     | Pre/post-processing strategy flags       |

The engine reads this descriptor at runtime via `loadModelDescriptor()` and converts it to a `ModelConfig` via `descriptorToModelConfig()`. All hardcoded architecture constants in the TypeScript code have been eliminated — the descriptor is the single source of truth.

---

## Version Compatibility

| Schema | Engine Requirement                | Notes                                                     |
| ------ | --------------------------------- | --------------------------------------------------------- |
| 1      | `@agentix-e/timesfm-core` ≥ 0.2.1 | Current                                                   |
| > 1    | Upgrade required                  | Engine logs warning and falls back to `TIMESFM_25_CONFIG` |

If a future TimesFM model version has a different architecture, updating `export-onnx.py` to generate the new descriptor is sufficient — no TypeScript code changes are needed as long as the schema version is compatible.

---

## Troubleshooting

| Issue                                    | Solution                                                                                                                                          |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Nightly check not detecting changes      | Verify `models/model-descriptor.json` is committed with the current HF revision                                                                   |
| Model release fails                      | Check the workflow run logs; force re-run with `force: true`                                                                                      |
| `downloadModel()` fails                  | Verify `timesfm-latest` release contains `timesfm-onnx-2.5.zip` (ONNX + `model-descriptor.json`); try `source: 'custom'` with a mirror URL        |
| `downloadModel()` fails behind proxy     | Set `HTTPS_PROXY` or `TIMESFM_PROXY_URL` environment variables (shared by TimesFM and Chronos-2 downloaders)                                      |
| `downloadModel()` fails with 407         | Proxy authentication required — set `TIMESFM_PROXY_USERNAME` and `TIMESFM_PROXY_PASSWORD`                                                         |
| `downloadChronos2Model()` fails          | Check `chronos2-latest` release or use `--source huggingface`; `auto` falls back on transport errors                                              |
| `downloadChronos2Model()` checksum error | Do not retry blindly — verify the pinned SHA-256 in `models/chronos-2-descriptor.json` and `chronos2-downloader.ts`; use `--force` to re-download |
| Engine rejects model                     | Descriptor schema > `ENGINE_SUPPORTED_SCHEMA` — upgrade `@agentix-e/timesfm-core`                                                                 |
| Local tests need model                   | Export locally: `python3 scripts/export-onnx.py` or `pnpm run pipeline:export`                                                                    |
