# TimesFM Model Update Guide

> This document describes the automated and manual model update flows for timesfm-ts, covering every shipped model family: TimesFM 2.5, Chronos-2, Chronos-3 and the exported Toto-2.0 checkpoints.

---

## Automated Model Updates (Default)

The project uses a **two-channel release architecture**:

### Code Channel

```
git tag v* → release.yml
              ├─ quality (lint + build + unit/integration tests + coverage)
              ├─ benchmark (TimesFM accuracy gate + Node benchmark)
              ├─ web-benchmark (WASM benchmark + Web accuracy gate)
              └─ publish-npm (OIDC + provenance via scripts/publish-packages.mjs,
                              staged .release-staging/<name> + install/import smoke)
```

Code releases publish the four npm packages only. They do **not** include ONNX model files.

### Model Channels

Four independent `workflow_dispatch` workflows publish model weights as GitHub Release assets. Every workflow runs on a GitHub-hosted `ubuntu-latest` runner, writes a descriptor, packages a zip below the 2 GiB release-asset limit, validates the packaged artifact, and publishes both a permanent revision tag and a rolling `*-latest` pointer.

| Family    | Workflow                     | Trigger input                                                        | Permanent tag                  | Rolling tag              | Release zip                 | Contents                                                             |
| --------- | ---------------------------- | -------------------------------------------------------------------- | ------------------------------ | ------------------------ | --------------------------- | -------------------------------------------------------------------- |
| TimesFM   | `model-release.yml`          | `force` (boolean)                                                    | `timesfm-2.5-<hf_revision_12>` | `timesfm-latest`         | `timesfm-onnx-2.5.zip`      | `timesfm-2.5.onnx` + `model-descriptor.json`                         |
| Chronos-2 | `chronos2-model-release.yml` | `force` (boolean)                                                    | `chronos2-<hf_revision_12>`    | `chronos2-latest`        | `chronos-2-onnx.zip`        | `chronos-2.onnx` + `chronos-2-descriptor.json`                       |
| Chronos-3 | `chronos3-model-release.yml` | `size` (`tiny\|mini\|small\|base\|large`, default `small`) + `force` | `chronos3-<size>-<commit_7>`   | `chronos3-<size>-latest` | `chronos-3-<size>-onnx.zip` | `chronos-3-<size>.onnx` (+ `.onnx.data` for Base/Large) + descriptor |
| Toto-2.0  | `toto2-model-release.yml`    | `size` (`4m\|22m\|313m`, default `313m`) + `force`                   | `toto2-<size>-<commit_7>`      | `toto2-<size>-latest`    | `toto-2.0-<size>-onnx.zip`  | `toto-2.0-<size>.onnx` (+ `.onnx.data` for 313m) + descriptor        |

Per-family details:

- **TimesFM 2.5** (`model-release.yml`): compares the `google/timesfm-2.5-200m-pytorch`
  Hugging Face revision with `models/model-descriptor.json`
  (`model.hf_revision: "1d952420fba8"`), exports `timesfm-2.5.onnx` with
  `scripts/export-onnx.py`, packages `timesfm-onnx-2.5.zip`, validates the zip
  through the downloader and model tests on the runner, publishes the release,
  then opens/updates a descriptor-update PR. The rolling channel pointer is
  `timesfm-latest/timesfm-onnx-2.5.zip`; TimesFM 2.5 is distributed in FP32 only
  (no quantized TimesFM release asset exists).
- **Chronos-2** (`chronos2-model-release.yml`): compares `OpenSTEF/chronos-2-onnx`
  with `models/chronos-2-descriptor.json` (`aaef5a553dbb`), downloads the pinned
  `chronos-2.onnx` revision, verifies the pinned SHA-256
  `753116fbb02e99278650fa685bd419529cda0e446961f836014f1ac9588b9627` and byte
  size `478,545,310`, checks that `chronos2-downloader.ts` pins match the
  descriptor, packages `chronos-2-onnx.zip`, runs the Chronos-2 integration
  test, and publishes `chronos2-<rev>` plus the rolling `chronos2-latest`.
- **Chronos-3** (`chronos3-model-release.yml`): exports the requested size from
  `amazon/chronos-3-<size>`. Base and Large use the low-memory export path, and
  Large is exported in float16 and converted on the runner by
  `scripts/quantize-chronos3-onnx.py` to the int8 CPU graph before packaging.
  The packaged zip is validated through the Chronos-3 downloader and ONNX
  Runtime CPU session on the same runner.
- **Toto-2.0** (`toto2-model-release.yml`): exports the selected checkpoint
  with `scripts/export-toto2-onnx.py` and publishes the release package. Toto-2
  is **export-only**: it has no TypeScript runtime loader; the benchmark scripts
  consume the exported graph directly. 1B and 2.5B checkpoints exceed the 2 GiB
  release-asset limit and are not published on GitHub-hosted runners.

`nightly.yml` (cron: 02:00 UTC daily, plus `workflow_dispatch`) checks only the
TimesFM Hugging Face revision against `models/model-descriptor.json`. When it
changes, it runs `gh workflow run model-release.yml --ref master` and opens (or
reuses) a `model-update` issue. Chronos-2, Chronos-3 and Toto-2 releases are
manual `workflow_dispatch` runs.

### Download Channel

```
npm install @agentix-e/timesfm-cli
npx timesfm setup
    │
    └─ Downloads github.com/AgentiX-E/timesfm-ts/releases/download/timesfm-latest/timesfm-onnx-2.5.zip
       (858.8 MB zip → 928.5 MB ONNX + model-descriptor.json for SHA-256 verification)
       and caches the verified file at ~/.cache/timesfm-ts/timesfm-2.5.onnx
```

Equivalent channels:

```bash
# Chronos-2 (auto = GitHub Release zip, Hugging Face fallback)
npx timesfm chronos2 setup
# Chronos-3 (tiny | mini | small | base | large; default small)
npx timesfm chronos3 setup --size small
npx timesfm chronos3 setup --size large
```

`timesfm-latest` is a rolling pointer tag; the permanent `timesfm-2.5-<hf_revision>`
tag preserves the exact release per revision. Chronos channels follow the same
pattern (`chronos2-<rev>`/`chronos2-latest`, `chronos3-<size>-<commit>`/`chronos3-<size>-latest`,
`toto2-<size>-<commit>`/`toto2-<size>-latest`).

The shared download engine (`packages/timesfm-core/src/downloader.ts`) handles
streaming downloads, retries for transient failures only, proxy resolution,
SHA-256 + byte verification, zip extraction and integrity sidecars. TimesFM
sources are `github` (default) and `custom` via `TIMESFM_DOWNLOAD_SOURCE`.
Chronos-2 sources are `auto` (default, GitHub Release with Hugging Face fallback),
`github`, `huggingface` and `custom` via `TIMESFM_CHRONOS2_DOWNLOAD_SOURCE`.
Chronos-3 sources are `auto` (default), `github` and `custom` via
`TIMESFM_CHRONOS3_DOWNLOAD_SOURCE` (plus `TIMESFM_CHRONOS3_MODEL_SIZE`).

---

## Manual Model Update

If you need to manually trigger a model export and release:

### 1. Trigger a model release workflow

```bash
# TimesFM: automatic (force re-release of current HF revision)
gh workflow run model-release.yml -f force=true

# Chronos-2
gh workflow run chronos2-model-release.yml -f force=true

# Chronos-3 (sizes: tiny | mini | small | base | large)
gh workflow run chronos3-model-release.yml -f size=small

# Toto-2.0 (sizes: 4m | 22m | 313m)
gh workflow run toto2-model-release.yml -f size=313m

# Or via GitHub UI: Actions → <Model> Release → Run workflow
```

### 2. Local export for testing

```bash
# TimesFM full pipeline: check HF → export → validate → test → benchmark
pnpm run pipeline

# TimesFM export only (skip tests)
pnpm run pipeline:export

# Export with descriptor only (no ONNX regeneration)
python3 scripts/export-onnx.py --descriptor-only

# Chronos-2 / Chronos-3 / Toto-2.0
pnpm download:chronos2-model
pnpm export:chronos3                         # Tiny → models/chronos-3-tiny.onnx
python3 scripts/export-chronos3-onnx.py --model amazon/chronos-3-base \
  --output models/chronos-3-base.onnx
pnpm export:toto2                            # 313m → models/toto-2.0-313m.onnx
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

Chronos-2, Chronos-3 and Toto-2.0 packages carry their own descriptor
(`chronos-2-descriptor.json`, `chronos-3-<size>-descriptor.json`,
`toto-2.0-<size>-descriptor.json`) with `onnx.sha256`/`size_bytes` and, when the
graph uses external data, an `external_data` block with the data filename,
SHA-256 and byte size.

---

## Version Compatibility

| Schema | Engine Requirement                | Notes                                                     |
| ------ | --------------------------------- | --------------------------------------------------------- |
| 1      | `@agentix-e/timesfm-core` ≥ 0.2.1 | Current                                                   |
| > 1    | Upgrade required                  | Engine logs warning and falls back to `TIMESFM_25_CONFIG` |

If a future TimesFM model version has a different architecture, updating `export-onnx.py` to generate the new descriptor is sufficient — no TypeScript code changes are needed as long as the schema version is compatible.

---

## Troubleshooting

| Issue                                    | Solution                                                                                                                                                 |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Nightly check not detecting changes      | Verify `models/model-descriptor.json` is committed with the current HF revision                                                                          |
| Model release fails                      | Check the workflow run logs; force re-run the matching workflow with `force=true`                                                                        |
| `downloadModel()` fails                  | Verify `timesfm-latest` release contains `timesfm-onnx-2.5.zip` (ONNX + `model-descriptor.json`); try `source: 'custom'` with a mirror URL               |
| `downloadModel()` fails behind proxy     | Set `HTTPS_PROXY` or `TIMESFM_PROXY_URL` environment variables (shared by all model downloaders)                                                         |
| `downloadModel()` fails with 407         | Proxy authentication required — set `TIMESFM_PROXY_USERNAME` and `TIMESFM_PROXY_PASSWORD`                                                                |
| `downloadChronos2Model()` fails          | Check `chronos2-latest` release or use `--source huggingface`; `auto` falls back on transport errors                                                     |
| `downloadChronos2Model()` checksum error | Do not retry blindly — verify the pinned SHA-256 in `models/chronos-2-descriptor.json` and `chronos2-downloader.ts`; use `--force` to re-download        |
| `downloadChronos3Model()` fails          | Check `chronos3-<size>-latest` release for the requested size; pass `--size`, use `--source custom --url`, or export locally with `pnpm export:chronos3` |
| Engine rejects model                     | Descriptor schema > `ENGINE_SUPPORTED_SCHEMA` — upgrade `@agentix-e/timesfm-core`                                                                        |
| Local tests need model                   | Export locally: `python3 scripts/export-onnx.py` or `pnpm run pipeline:export`                                                                           |
