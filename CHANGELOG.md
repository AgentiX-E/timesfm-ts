# Changelog

All notable changes to timesfm-ts will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.0] — 2026-12-24

- **Documentation and package metadata accuracy** (`README.md`,
  `docs/ARCHITECTURE.md`, `docs/GETTING-STARTED.md`, `docs/MODEL-UPDATE.md`,
  `docs/benchmark/GIFT-EVAL.md`, `docs/llms.txt`, `docs/llms-full.txt`,
  `docs/index.html`, package READMEs, `package.json`,
  `packages/timesfm-core/src/model-downloader.ts`,
  `packages/timesfm-cli/src/cli.ts`): rewrote the product documentation for
  the multi-model runtime (TimesFM 2.5 200M, Chronos-2 120M, Chronos-3
  25M–1.5B, Toto-2.0 export-only) and corrected every quoted model fact to
  verified release values (TimesFM ONNX 928,507,482 bytes from the 858,824,468
  byte zip, FP32 only; Chronos-2 478,545,310 bytes from the 448,286,652 byte
  zip, 120M parameters; Chronos-3 Base 473M and Large 1.5B; Toto-2.0 313m
  0.6415 normMASE on the 940-window subset). Removed the phantom TimesFM int8
  path (int8 precision profiles, `--precision`, `TIMESFM_PRECISION` and its
  tests) because no int8 release asset exists and dynamic int8 quantization
  degraded accuracy. Fixed `publish:all` to stage packages through
  `scripts/publish-packages.mjs` (rewriting `workspace:*`, validating
  contents and publishing with provenance), deleted the stale `release` script
  that contradicted the OIDC release workflow, raised the pnpm engine to
  `>=12`, and documented the four model-release workflows, their tags and
  asset names in `docs/MODEL-UPDATE.md`.
- **Agentic advisor layer** (`packages/timesfm-core/src/agentic.ts`,
  `orchestration.ts`, `errors.ts`, `timesfm-cli`, `scripts/benchmark-advisor.mts`):
  new bounded tool-using `AgenticAdvisor` implementing `ForecastAdvisor` with
  an injectable `AgentTool` registry (`model_overview`, `list_groups`,
  `group_metrics`, `bootstrap_margins`, `evaluate_candidate`), a reserved
  `submit_plan` action, per-step audit `trace`, `AdvisorRecommendContext`
  (validation run/series passed by `orchestrateForecasts({ backtest })`),
  `createAgentPlanEvaluator`, `buildAgentWindowLosses`/`buildAgentEvidence`,
  a deterministic CPU policy (`createDeterministicAgentPolicy`) and an LLM
  ReAct policy (`createLlmAgentPolicy`) over the provider-agnostic
  `AdvisorLlmClient`. Failures fall back to the heuristic plan or raise
  `AgenticAdvisorError` (`ERR_AGENTIC_ADVISOR`) with `allowFallback: false`.
  The CLI adds `--advisor agentic|agentic-llm` plus `--agentic-max-steps`,
  `--agentic-gate` and `--agentic-bootstrap-samples`;
  `benchmark-advisor.mts` adds `--agentic`, `--agentic-llm`,
  `--agentic-gate`, `--agentic-max-steps`, `--agentic-bootstrap-samples` and
  paired config-cluster bootstrap comparisons (`--bootstrap-samples`). On the
  97-configuration 50-window split the deterministic agent reproduces the
  heuristic selection on both objectives (WQL 0.0685 / 0.6885 / 767.34; MASE
  0.0691 / 0.6819 / 767.34) with an 8-step trace; covered by 40 tests with 100%
  statement/branch/function/line coverage for `agentic.ts`. Live validation
  via `.github/workflows/llm-advisor.yml` (`advisor=agentic-llm`, DeepSeek
  `deepseek-chat`, 97-configuration 4-window subset): run `51585859256`
  recovered from two invalid tool calls but submitted a degenerate gate-0.9
  plan (0.0482 / 0.6735 / 211.11); after prompt guidance requiring a baseline
  `select` evaluation (commit `cfeaa03`), run `51586882517` finished in 5
  steps and matched the heuristic selection at 0.0478 / 0.6701 / 210.25,
  beating best-fixed Tiny (0.0482 / 0.6735 / 211.11).
- **Confidence-gate stability study** (`scripts/benchmark-gate-stability.mts`):
  sweeps gates `0–0.2` across validation fractions `0.2–0.8` and five random
  stratified seeds per fraction with paired config-cluster bootstrap on the
  primary 50/50 split. The gate helps mainly at moderate-to-large validation
  fractions on the MASE objective, hurts at fraction 0.2, and all paired
  intervals versus Chronos-3 Small cross zero, so `minConfidence: 0` remains
  the default and `0.05` stays the documented opt-in trade-off. Results are
  recorded in `docs/ORCHESTRATION.md` and `docs/benchmark/GIFT-EVAL.md`.
- **Heterogeneous LLM advisor workflow and validation**
  (`.github/workflows/llm-advisor.yml`): new `models` input (`chronos3` or
  `all`, where `all` adds TimesFM 2.5 and Chronos-2 to the two Chronos-3
  checkpoints). Run `51574381530` (DeepSeek `deepseek-chat`, 180 s timeout,
  `max_tokens` 8192, 97 configurations × 4 windows) returned a valid plan
  (`sources=llm`, 95 `select` decisions plus 2 omitted groups inheriting
  `defaultModel` `chronos-2`) that matched the heuristic on all 97 groups and
  routed across all four models (42 Small, 22 Chronos-2, 18 TimesFM, 13 Tiny):
  WQL 0.0487 / normMASE 0.6721 / MAE 214.67 on the 192-window holdout versus
  best-fixed Chronos-2 (0.0469 / 0.6871 / 212.40) and heuristic blend
  (0.0472 / 0.6674 / 211.24). Recorded in `docs/ORCHESTRATION.md` and
  `docs/benchmark/GIFT-EVAL.md`.
- **Heuristic confidence gate and CLI heuristic options** (`orchestration.ts`,
  `timesfm-cli`, `scripts/benchmark-advisor.mts`): `HeuristicAdvisorOptions`
  gains `minConfidence` (default `0`, validated in `[0, 1]`); groups whose
  relative margin to the runner-up is below the gate inherit `defaultModel`
  with `mode: 'default'` for both select and blend policies. On the
  97-configuration 50-window holdout a 0.05 gate (WQL objective, 80/97 groups
  gated) scores 0.0682 WQL / 0.6804 normMASE / 761.00 MAE and a 0.08 gate
  (MASE objective, 88/97 gated) scores 0.0682 / 0.6791 / 761.19, beating
  Small and ungated selection on all three metrics (bootstrap gain over Small
  is not significant, so the default stays ungated; see
  `docs/benchmark/GIFT-EVAL.md`). The CLI exposes `--heuristic-policy`,
  `--heuristic-temperature`, `--heuristic-top-k` and
  `--heuristic-min-confidence`, and `benchmark-advisor.mts` adds
  `--heuristic-min-confidence` plus gate-aware plan labels.
- **LLM truncation diagnostics and compact prompts** (`orchestration.ts`,
  `errors.ts`): the OpenAI-compatible client now inspects `finish_reason` and
  fails with a non-retryable `LlmAdvisorError` (`LLM response was truncated
(finish_reason=length)`) instead of handing a truncated plan to the JSON
  parser; invalid JSON bodies and missing content are also non-retryable, while
  transport errors, timeouts and HTTP 408/429/5xx remain retryable.
  `LlmAdvisorError` accepts an optional `retryable` override, and the advisor
  system prompt now uses a minimal schema with compact JSON (per-decision
  rationale and confidence optional, rationales at most 12 words) to keep
  plans inside typical completion caps. The integration workflow defaults to
  `glm-4-flash` with `max_tokens` 8192.
- **Live LLM advisor validation**: `.github/workflows/llm-advisor.yml` now has
  successful end-to-end runs against both DeepSeek and Zhipu on the
  97-configuration 4-window subset (192 validation / 192 holdout windows).
  DeepSeek `deepseek-chat` (runs `51557892379` and `51567170641`, 90 s timeout,
  `max_tokens` 8192) returned a valid 97-decision `select` plan (66 small / 31
  tiny) that matched the heuristic on every group and scored WQL 0.0478 /
  normMASE 0.6701 / MAE 210.25 on the holdout half (single Tiny 0.0482 /
  0.6735 / 211.11, Small 0.0492 / 0.6775 / 232.29). Zhipu `glm-4-flash` (run
  `51565995623`, 300 s timeout, `max_tokens` 8192) returned a valid plan that
  chose Tiny for every group (31/97 agreement) and scored 0.0482 / 0.6735,
  equal to best-fixed Tiny; its verbose rationales had hit
  `finish_reason=length` at 8192 and 16384 tokens before the minimal schema,
  and `glm-4.5-flash` timed out after 240 s. Results are recorded in
  `docs/ORCHESTRATION.md` and `docs/benchmark/GIFT-EVAL.md`.
- **CLI multi-model orchestration**
  (`packages/timesfm-cli/src/orchestrate.ts`): `timesfm orchestrate <csv>` runs
  TimesFM, Chronos-2 and Chronos-3 over the same series, cuts a causal
  rolling-origin backtest (`--backtest-folds`, `--no-backtest`) for label-free
  evidence, derives a plan with the deterministic heuristic, a serialized
  `LearnedRouterModel` (`--advisor learned --router-model`, select/blend) or
  the OpenAI-compatible LLM advisor (`--advisor llm`; credentials only from
  `TIMESFM_LLM_*`), and writes JSON (`plan`, per-series
  `model`/`weights`/`confidence`/`rationale`, `point_forecast`, `q10`..`q90`,
  `models_summary`, `errors`, `backtest.models_summary`) or CSV
  (`series_id,horizon_step,model,point_forecast,q10,q50,q90`). The programmatic
  `orchestrateCSV()` entry point accepts injectable model factories, advisor
  instances and LLM clients; every loaded model is disposed on error and
  failures are logged. Covered by 32 tests (100% statements/functions/lines,
  > 96% branches for `orchestrate.ts`) and documented in the CLI README,
  > `docs/ORCHESTRATION.md` and `docs/GETTING-STARTED.md`.
- **LLM client retry and error diagnostics** (`orchestration.ts`): the
  OpenAI-compatible client accepts `retries` / `retryDelayMs` (transient
  network errors, timeouts and HTTP 408/429/5xx are retried with a delay;
  other 4xx fail fast) and includes a bounded, whitespace-collapsed,
  API-key-redacted HTTP body snippet in failure messages. Exposed as
  `--llm-retries` / `--llm-retry-delay-ms` in `scripts/benchmark-advisor.mts`
  and `timesfm orchestrate`, and as a `retries` input in the new
  `.github/workflows/llm-advisor.yml` integration workflow, which scores two
  Chronos-3 checkpoints on a small GIFT-Eval subset and evaluates the LLM
  advisor against a real provider.
- **TW3Cast calibration proxy and learned-router blend ablation**: a CPU proxy
  for TW3Cast-style specialists — per-(configuration, model) point/quantile
  shift calibration fitted on the 25 validation windows — degrades holdout
  normalized MASE from 0.6815 to 0.7183 (paired config-cluster bootstrap 95%
  CI [+0.0189, +0.1488]) with unchanged WQL and only a 6-point MAE gain, and
  gated selection over raw forecasts (0.6847–0.6907) also trails best-fixed
  Small; the learned router's blend mode matches select mode (0.6814 / 0.0704
  / 851.30). Neither is shipped as a default; results are recorded in
  `docs/benchmark/GIFT-EVAL.md` and `docs/ORCHESTRATION.md`.

- **Security and supply-chain hardening**: removes the two quadratic-regex
  alerts (`js/polynomial-redos`) by replacing trailing-slash regexes in
  `model-descriptor.ts` (`dirnameOf`) and `orchestration.ts`
  (`stripTrailingSlashes`) with linear scans; removes the two
  prototype-pollution alerts (`js/prototype-polluting-assignment`) by keeping
  parallel-run forecasts in a `Map` and materializing the public record with
  `Object.fromEntries`; and removes the shell-injection alert
  (`js/shell-command-injection-from-environment`) by switching
  `scripts/pipeline.js` from `execSync` to `execFileSync` with argument
  vectors. All 32 Dependabot alerts are fixed through a consolidated dev-tooling
  refresh (direct `rimraf`/`typedoc`/`typedoc-plugin-markdown` bumps plus
  pnpm overrides for `vite`, `js-yaml`, `minimatch`, `glob`,
  `brace-expansion`, `markdown-it`, `source-map-js`, `postcss`, `linkify-it`,
  `protobufjs` and `cross-spawn`); a minimal `typedoc` patch adapts its glob
  recursion to minimatch 11, and CI workflows move to pnpm 12 to match the
  lockfile format. New tests cover `__proto__` model names, 100k-character
  slash runs and the descriptor fallback when `node:fs/promises` is
  unavailable, keeping `model-descriptor.ts`, `orchestration.ts` and
  `learned-router.ts` at 100% coverage.
- **Learned router for multi-model orchestration**
  (`packages/timesfm-core/src/learned-router.ts`,
  `packages/timesfm-core/src/orchestration.ts`): adds a dependency-free,
  deterministic ridge router with label-free `48 + 3K` feature extraction
  (`extractRouterFeatures`, `routerFeatureCount`), closed-form Cholesky
  fitting on log losses relative to the per-window median
  (`fitLearnedRouter`), a portable validated JSON model (`LearnedRouterModel`
  with `predict`/`choose`/`weights`/`toJSON`/`fromJSON`), leave-one-out
  training sample construction (`buildLearnedRouterSamples`), external
  group-metric series evidence (`buildAdvisorSeriesEvidence`) and a
  `ForecastAdvisor` implementation (`LearnedRouterAdvisor`,
  `source: 'learned'`) emitting per-series `select`/`blend` decisions.
  `resolveAdvisorDecision` now resolves series → group → global decisions and
  `orchestrateForecasts({ backtest })` combines backtest group evidence with
  production-run series features. `scripts/benchmark-advisor.mts
--learned-router` evaluates the router end to end (`--learned-alpha auto`,
  `--learned-mode`, `--learned-temperature`, `--learned-top-k`). On the
  97-configuration × 50-window holdout the built-in router reaches 0.6811
  normMASE / 0.0707 WQL / 851.52 MAE (WQL objective) and 0.6843 / 0.0736 /
  933.61 (MASE objective), behind best-fixed Chronos-3 Small (0.6815 / 0.0683
  / 764.63); no pre-fitted weights are shipped. 39 new tests keep
  `learned-router.ts` at 100% statement/branch/function/line coverage and
  `orchestration.ts` remains 100% across all dimensions.
- **Full 97-configuration × 50-window GIFT-Eval replication**: the primary
  benchmark now scores all 4145 deterministic windows (4128–4129 after
  NaN-future masking): Chronos-3 Small normMASE 0.6855 / WQL 0.2002,
  Chronos-3 Mini 0.6990 (lowest MAE 542.20), Tiny 0.7029, Chronos-2 0.7091,
  TimesFM 2.5 0.7135; no equal-weight ensemble beats Small on normalized MASE
  (best 0.6897–0.6900) and adaptive Hedge does not improve WQL. Excluding
  `bitbrains_fast_storage_5T_short` (96 configs) the ordering matches the
  public leaderboard (Small 0.6744, Mini 0.6861, Tiny 0.6951, Chronos-2
  0.7017, TimesFM 0.7133); per-config ratios recomputed from the official
  `all_results.csv` files correlate at 0.76–0.89 in log space (50–51/97 within
  5%), with the remaining offset attributable to the deterministic subsample
  and shared 2048-step context cap. On the 25/25 validation/holdout split
  (2077/2068 windows) the best fixed Small model leads holdout normalized
  MASE/MAE (0.6815 / 764.63), per-config selection reaches 0.6819, and the
  softmax blend improves WQL by 0.0005–0.0006 at higher MAE/normMASE; the
  earlier 10-window pass's blend win (0.6537 vs 0.6560) did not replicate and
  validation/holdout winners agree on only 45/97 configurations. Holdout
  per-config oracle 0.6634, per-window oracle 0.6206. CI LLM advisor runs
  were exercised end-to-end but both providers failed to complete (DeepSeek
  HTTP 401, Zhipu 60 s timeout) and fell back to the heuristic plan.
- **Streaming forecast cache** (`scripts/lib/forecast-cache.mts`,
  `scripts/gift-eval-benchmark.mts`, `scripts/benchmark-advisor.mts`): the
  `--forecast-cache` file is now schema 4 NDJSON (one header line + one line
  per `{model, windowIndex, forecast}`) written through an atomic temp-file
  rename and read line by line. The previous single-document `JSON.stringify`
  crashed with `RangeError: Invalid string length` once a 97-config × 50-window
  run held three long-horizon checkpoints (~1 GB of forecasts). Legacy schema
  1–3 caches remain readable and are upgraded on the next write; 9 new tests
  cover round-trips, legacy compatibility, malformed caches and write-failure
  atomicity.
- **Self-backtesting for unlabeled orchestration** (`createRollingOriginSeries`
  and `orchestrateForecasts({ backtest })` in
  `packages/timesfm-core/src/orchestration.ts`): causal, sequential,
  non-overlapping rolling-origin windows are cut from the tail of each
  series' history (`folds` default 1, `horizon` default per-series) and scored
  as advisor evidence, so the adaptive plan works on new datasets without
  future labels; the main run still forecasts full histories and the outcome
  reports the backtest summary (`backtest.windows`, `backtest.seriesCount`,
  `backtest.run`, `backtest.input`). Empty backtests raise
  `ConfigValidationError`. Exported as `createRollingOriginSeries` with
  `RollingOriginOptions` / `OrchestrationBacktest` types from core, node, web
  and browser entries; 87 orchestration tests keep 100% coverage.
- **Resilient ensemble application** (`applyAdvisorPlan`): a known ensemble
  member whose forecast is missing on a series is now skipped and the
  remaining weights are renormalized, preserving per-job error isolation
  instead of failing the whole series; references to unknown models and series
  with no available member still land in `errors`, and `choices` records the
  weights actually applied.
- **Softmax blend policy for the deterministic advisor**
  (`packages/timesfm-core/src/orchestration.ts`): `heuristicAdvisorPlan(input,
metric, options)` accepts `HeuristicAdvisorOptions` (`policy: 'select' |
'blend'`, `temperature` default 0.2, `topK` default 3) and
  `orchestrateForecasts({ heuristic })` forwards them when no advisor is
  injected. The blend policy emits a per-group `mode: 'ensemble'` decision with
  scale-free softmax weights `exp(-(loss_i - loss_best) / (temperature ·
loss_best))` over the top-K finite-loss models and falls back to selection
  when fewer than two models qualify or the best loss is zero. On the
  97-configuration GIFT-Eval validation/holdout split (471/468 windows) with
  MASE evidence it reaches holdout normalized MASE 0.6537, WQL 0.0506 and MAE
  157.42, beating every single model (best 0.6560) and pure selection (0.6583
  / 0.0520 / 159.55) on all three metrics; under WQL evidence it gives 0.6548
  / 0.0506 / 160.67. A temperature/topK sweep stays within 0.650–0.652.
  `scripts/benchmark-advisor.mts` evaluates the blend plan alongside selection
  and exposes `--blend-temperature` / `--blend-top-k`. `LlmForecastAdvisor`
  accepts `heuristic` options so its deterministic fallback can use the same
  blend policy; `orchestration.test.ts` has 87 tests at 100% coverage.
- **Fix advisor scoring history and bound cache loading**
  (`scripts/benchmark-advisor.mts`): cached forecasts are generated from the
  context capped at `contextCap`, but MASE scaling and the seasonal-naive
  baseline now use the full observed history from the subset, matching the
  GIFT-Eval scorer and `scoreOrchestrationForecasts` (previously the history
  was truncated to the context cap, which corrupted MASE denominators for 38
  configurations and shifted holdout normalized MASE). Windows are now loaded
  by streaming the JSONL and retaining only cache signatures, keeping memory
  bounded on the 97-configuration subset. Corrected 97-configuration
  validation/holdout results: Chronos-3 Small 0.6560, Mini 0.6630, Tiny
  0.6692, Chronos-2 0.6804, TimesFM 2.5 0.6804, best fixed 0.6804, heuristic
  per-config selection 0.6562 (WQL 0.0519, MAE 159.41), holdout per-config
  oracle 0.6268. Follow-up pilot: a five-seed gradient-boosted router over 155
  label-free features plus 20 validation-evidence features reached 0.6478–0.6523
  holdout normMASE on the WQL objective (seed spread up to 0.010 across
  objectives), not significant at 95%, so no pre-fitted router weights ship and
  hosts inject their own routers through `ForecastAdvisor`; knobs and results
  are documented in `docs/ORCHESTRATION.md` and `docs/benchmark/GIFT-EVAL.md`.
- **Generic `ForecastAdvisor` contract and injectable LLM hooks**
  (`packages/timesfm-core/src/orchestration.ts`): `orchestrateForecasts({ advisor })`
  now accepts any `ForecastAdvisor` (`readonly metric?` +
  `recommend(input, metricOverride?)`), and `createForecastAdvisor` adapts a
  host-supplied function into one; host plans are recorded with
  `AdvisorPlan.source: 'custom'` (new union member). `LlmForecastAdvisor`
  implements the contract and gains optional `buildPrompt` and `parsePlan`
  hooks for non-OpenAI protocols or self-hosted schemas, alongside the existing
  `AdvisorLlmClient` transport and `fetchFn` injection. Both types and the new
  `FunctionAdvisorOptions` are exported from the core, browser and node
  entries; `orchestration.test.ts` grows to 72 tests (100% statements /
  branches / functions / lines on `orchestration.ts`). `docs/ORCHESTRATION.md`
  documents the contract, a custom router example and the hooks.
- **Multi-model orchestration, offline adaptive recommendation and LLM advisor**
  (`packages/timesfm-core/src/orchestration.ts`,
  `packages/timesfm-core/src/errors.ts`, `scripts/benchmark-advisor.mts`,
  `.github/workflows/gift-eval.yml`, `docs/ORCHESTRATION.md`):
  `runParallelOrchestration` runs an arbitrary list of model runners over the
  same series with a bounded worker pool, deterministic result caching,
  per-job error isolation, per-model coverage/error summaries and normalized
  MASE. `scoreOrchestrationForecasts` / `normalizedMaseForForecasts` score
  candidate forecasts on the GIFT-Eval conventions. `buildAdvisorInput`
  derives compact, privacy-safe series profiles and metric evidence (no raw
  observations or labels), `heuristicAdvisorPlan` produces a deterministic
  offline plan (per-group best model, confidence from runner-up margin,
  overall default), and `applyAdvisorPlan` executes it in `default`,
  `select` or `ensemble` mode through `combineQuantileForecasts` (normalized
  weights, zero-weight pruning). `createOpenAiCompatibleAdvisorClient` and
  `LlmForecastAdvisor` add an optional provider-agnostic LLM advisor
  (OpenAI-compatible `/chat/completions`, `response_format: json_object`,
  env-based `TIMESFM_LLM_BASE_URL` / `TIMESFM_LLM_MODEL` /
  `TIMESFM_LLM_API_KEY` with DeepSeek/Zhipu compatibility, abort timeouts,
  `LlmAdvisorError` for HTTP/parse failures, strict JSON plan validation and
  `allowFallback` control returning the heuristic plan otherwise);
  `orchestrateForecasts` wires profiling, recommendation and application into
  one pipeline. New `LlmAdvisorError` (`ERR_LLM_ADVISOR`) exported from core,
  browser and node entries; API keys are never logged or embedded in docs.
  81 new unit tests (`orchestration.test.ts`: 72, 100% statements / branches /
  functions / lines; `benchmarks-gift-eval-configs.test.ts`: 9).
  `scripts/benchmark-advisor.mts` evaluates `best-fixed`, `heuristic` and
  optional `--llm` plans on alternating validation / holdout windows from a
  benchmark forecast cache (97 configs: validation 471 and holdout 468
  windows at the 10-per-config cap — per-config selection lands within 0.0002
  of Chronos-3 Small's held-out normMASE, 0.6562 vs 0.6560, and lowers MAE to
  159.41; full-sample per-config oracle bound 0.6431, holdout oracle 0.6268).
  `.github/workflows/gift-eval.yml`
  runs the 97-config benchmark manually and, when `llm_provider` is
  `deepseek` or `zhipu`, evaluates the LLM advisor using repository secrets
  (`DEEPSEEK_API_KEY` / `ZHIPU_API_KEY`).
- **Full 97-configuration GIFT-Eval coverage**
  (`packages/timesfm-core/src/benchmarks/gift-eval-configs.ts`,
  `scripts/prepare-gift-eval-subset.py`, `scripts/gift-eval-benchmark.mts`):
  the new catalogue freezes all 97 GIFT-Eval configurations with domain
  (Energy 32, Web/CloudOps 20, Nature 15, Transport 15, Econ/Fin 6,
  Healthcare 5, Sales 4), frequency, term (short 55, medium 21, long 21) and
  variate count plus `normalizeGiftEvalConfigName`, `giftEvalConfigInfo` and
  `giftEvalVariates`. The subset builder gains a streaming remote mode
  (`--remote-base-url`, configuration discovery from the Hugging Face tree
  API, per-config part files with resume, temporary parquet cleanup,
  `--max-history` tail truncation) and accepts both
  `<config>.parquet` and `<config>/train.parquet` local layouts while keeping
  two-phase, low-memory SHA-1 sampling. The 97-configuration dataset used
  here holds 4145 windows (up to 50 per config, history capped at 32768,
  horizons up to 900, all 97 configs present). `gift-eval-benchmark.mts`
  derives protocol metadata from the catalogue, accepts repeatable
  `--chronos3-model` (all pairwise / triple / full ensemble combinations and
  every pairwise head-to-head), flushes the forecast cache after each model
  finishes, and writes schema 6 reports. Measured on 97 configurations × 10
  windows (939 evaluated windows, context 2048, Chronos-3 cross-learning on):
  Chronos-3 Small is the best single model (normMASE 0.6838 / WQL 0.5733 /
  MAE 257.59), ahead of TimesFM 2.5 (0.6984 / 0.2160 / 242.59), Chronos-3
  Mini (0.6996), Chronos-3 Tiny (0.7042) and Chronos-2 (0.7079); the best
  ensemble is TimesFM 2.5 + Chronos-3 Small (0.6863 / WQL 0.3902). A
  50-window recheck of `bitbrains_fast_storage_5T_short` (45 windows with
  finite futures) shows the 10-window config-level WQL was dominated by one
  scale-shift window; at 50 windows TimesFM 2.5 leads that config
  (normMASE 0.7332, WQL 0.5087 vs Chronos-3 Small 3.3211 / 0.6501).
  Excluding that configuration (96 configs), normal MASE is Small 0.6626,
  Mini 0.6731, Tiny 0.6842, Chronos-2 0.6911 and TimesFM 2.5 0.6959 with
  macro WQL 0.175–0.184 for every model. Per-config winners are spread across
  all five checkpoints (Small 44/97, TimesFM 16, Chronos-2 13, Mini 13, Tiny
  11 by normMASE), giving a per-config routing oracle bound of 0.6431.
  Public leaderboard snapshot, protocol limits and the remaining gap are
  documented in `docs/benchmark/GIFT-EVAL.md` and the regenerated
  `docs/benchmark/gift-eval-head-to-head.{json,md}`.
- **External-data support for Chronos-3 release packages**
  (`packages/timesfm-node/src/chronos3-downloader.ts`,
  `.github/workflows/chronos3-model-release.yml`): Chronos-3 Base and Large
  exports use ONNX external data (`chronos-3-<size>.onnx.data`). The release
  workflow now includes that file and records its SHA-256/size in the
  descriptor, and the downloader verifies, atomically installs, sidecar-caches
  and repairs the external data file alongside the graph. Previously the zip
  omitted the data file, which surfaced when the workflow's ONNX Runtime smoke
  load failed for Base and Large; the new tests cover valid, tampered,
  missing, unchecksummed and size-mismatched data files.
- **Toto-2 ONNX evaluation and standardized model releases**
  (`scripts/benchmark-toto2-onnx.py`): the exported Toto-2 graphs are scored
  on the 940-window GIFT-Eval subset with the same metric code path as the
  TypeScript benchmark. Toto-2 313m at native 4096 context reaches normMASE
  0.6415 / WQL 0.1803 / MAE 150.96 (4m: 0.6841 / 0.1915 / 153.02), beating
  Chronos-3 Tiny on normMASE but trailing Chronos-3 Small cross-learning
  (0.6153 / 0.1725 / 142.70), so it is not added as a runtime backend.
  GitHub Releases now contain validated `chronos3-<size>-onnx.zip` and
  `toto2-<size>-onnx.zip` assets published by the workflows, matching the
  downloader channels (`chronos3-<size>-latest`, `toto2-<size>-latest`).
- **Chronos-3 downloader/release pipeline and Toto-2 ONNX export**
  (`packages/timesfm-node/src/chronos3-downloader.ts`,
  `scripts/download-chronos3-model.mts`,
  `packages/timesfm-node/src/chronos3.ts`,
  `scripts/export-toto2-onnx.py`): Chronos-3 checkpoints (`tiny`, `mini`,
  `small`, `base`, `large`) now have a verified release-asset downloader
  (`chronos3-<size>-latest/chronos-3-<size>-onnx.zip` with a packaged
  descriptor, optional custom mirror zips or raw ONNX with explicit SHA-256,
  sidecar-backed cache reuse) exposed as `downloadChronos3Model()`,
  `pnpm download:chronos3-model` and `timesfm chronos3 setup --size <size>`.
  Toto-2.0 (`Datadog/Toto-2.0-*`, Apache-2.0) gained a dynamic univariate ONNX
  exporter with symbolic `batch`/`ctx`/`pred`, int64 `GatherND` casting for
  ONNX Runtime CPU, external data for 313m+, and PyTorch/ORT parity checks
  (wrapper vs `forecast` maxdiff 0.0; ORT diff ~1e-6 on 4m and 313m). New
  `Chronos-3 Model Release` and `Toto-2 Model Release` workflows standardize
  export, zip packaging (< 2 GiB asset limit), validation and immutable +
  rolling `-latest` GitHub Releases on GitHub-hosted runners instead of the
  8 GB sandbox.
- **Chronos-3 Large fp16/int8 CPU path, third-party ONNX survey and agentic forecast advisor**
  (`scripts/export-chronos3-onnx.py`, `scripts/quantize-chronos3-onnx.py`,
  `packages/timesfm-core/src/forecast-advisor.ts`): the exporter gains
  `--dtype float16` (Chronos-3 Large 1.5B loads in ~1.0 GB and exports in
  190.8 s to a 31 MiB graph + 2.90 GB external data because fp32 export is
  OOM-killed in 8 GB and ONNX Runtime CPU has no fp16 MatMul/CastLike
  kernels). The new quantization script streams fp16 → fp32 and replaces each
  MatMul(Transpose(W))/Gemm weight with per-output-channel int8
  (`DynamicQuantizeLinear` + `MatMulInteger`; 31 MiB + 1.52 GB, 0.34 s per
  2048-step CPU row, 0.45 % relative weight error; `--fp32-only` is exact,
  Tiny max abs diff 0.0). Large int8 cross-learning with 8-row batches
  reaches normMASE **0.6237** / WQL 0.1749 / MAE 145.89 (949 s, ~3.3 GB RSS);
  a matched 8-row-batch control on Small gives 0.6197 / 0.1728 / 143.94, so
  Small at 128 rows remains the best CPU point (**0.6153** / **0.1725** /
  **142.70**). Third-party survey: TiRex-2 (Apache-2.0 ONNX) scores 0.6672
  raw and 0.6623 with its official post-processor (trend differencing on
  78/940 windows + bandwidth recalibration); Toto-2 is Apache-2.0 but not
  yet exported; ChakraTS is non-commercial, PDM-Nano API-only, Acto-Agent-1
  agentic and TimesFM-3 unsupported. Learned combiner study: causal Hedge
  (WQL 0.1737), per-config weight oracles (0.1705–0.1721), the 0.1-step
  global grid (0.1725, optimum at Small) and leave-one-config-out feature
  gating (0.1746, in-sample 0.1706) do not beat Small alone, so no fitted
  weights are shipped. `forecast-advisor.ts` exports `profileSeries`,
  `recommendForecastPlan`, `memoryAwareBatchSize`,
  `isDailyOrCoarserFrequency` and `FeatureGatedCombiner` (softmax gate with
  strict validation, max-shifted softmax) from core and browser entries; 42
  new unit tests cover every branch (100 % statements/branches/functions/
  lines). `docs/benchmark/GIFT-EVAL.md`, README, ARCHITECTURE,
  GETTING-STARTED, llms files and package READMEs updated with the Large
  results, quantization contract, TiRex-2 comparison, licence table and
  combiner negative results.

- **Chronos-3 cross-learning size scaling and native-context combination**
  (`scripts/gift-eval-benchmark.mts`, `scripts/export-chronos3-onnx.py`
  contract): added `--chronos3-batch-size <n>` and a row·patch² memory-aware
  batcher (128-row canonical batches at 2048 context; 2 rows at 32768 so CPU
  memory stays bounded) and exported dynamic-batch `group_ids` graphs for Mini
  and Base (Base uses the low-memory dynamo + external-data path). On the
  940-window GIFT-Eval subset: Mini independent normMASE 0.6448 / WQL 0.1774 /
  MAE 149.59 → cross-learning **0.6398** / **0.1756** / **145.13** (paired
  WQL ratio 0.9753, 505W/341L); Base independent 0.6608 /
  0.1763 / 163.67 → cross-learning **0.6492** / **0.1756** / 164.80 with
  16-row batches (paired WQL 0.9673, 522W/325L; MASE 3.510 → 3.411, coverage
  0.855 → 0.823). Small cross-learning at native context (`--max-context
32768`) reaches 0.6164 / 0.1741 / 142.07 and does not improve on the 2048
  cross-learning result (0.6153 / 0.1725 / 142.70; paired WQL ratio 1.0001),
  so Small cross-learning at 2048 remains the best CPU configuration; blends
  of cross-learning checkpoints also stay above it (Small + Mini 0.6247 /
  0.1735).
- **Chronos-3 cross-learning group attention (CPU accuracy breakthrough)**
  (`@agentix-e/timesfm-core`, `scripts/export-chronos3-onnx.py`,
  `scripts/gift-eval-benchmark.mts`): the exporter now emits a dynamic-batch
  graph with `context [B,T]`, `future_covariates [B,H]` and `group_ids [B]`
  int64 → `quantile_preds [B,103,H]` (legacy two-input graphs still load).
  `Chronos3Forecaster` adds `crossLearning` / `batchSize` options and the
  `supportsCrossLearning` getter, reproducing the official
  `cross_learning=True` pipeline (rows left NaN-padded to a common length,
  per-group upsampling, symmetric averaging on non-floored rows, trend
  differencing only on the trending subset as an independent group, clip/snap
  and all-NaN fallback per row). ONNX↔PyTorch parity verified on Tiny and
  Small (max absolute difference 1.0 = integer-rounding, relative error
  ≤4.6e-4). The benchmark enables cross-learning automatically for graphs
  with `group_ids` (`--chronos3-cross-learning auto|on|off`, cache schema 2)
  and groups targets by rolling-window index in batches of 128 (within each
  configuration). On the 940-window GIFT-Eval subset: Chronos-3 Tiny normMASE
  0.6603 → **0.6520**, WQL 0.1825 → **0.1798**, MAE 151.26 → **146.70**
  (paired WQL ratio 0.9713, 507W/346L); Chronos-3 Small normMASE 0.6422 →
  **0.6153**, WQL 0.1747 → **0.1725**, MASE 3.051 → **2.933**, MAE 151.51 →
  **142.70** (paired WQL ratio 0.9508, 553W/296L). The benchmark's canonical
  report now uses cross-learning Tiny (MAE 146.70, RMSE 182.33, MASE 3.135,
  WQL 0.1798, 80% coverage 0.834, normMASE 0.6520) and refreshes TimesFM 2.5 /
  Chronos-2 after the `null`→`NaN` fix. Base native-context (32768) completes
  the ablation: normMASE 0.6608 → **0.6542**, MAE 163.67 → 158.00, MASE 3.510
  → 3.428, WQL 0.1763. `truncateGiftEvalContext` now converts
  JSON `null` observations to `NaN` instead of zero.
- **GIFT-Eval metric fidelity and CPU accuracy study (schema 5)**
  (`@agentix-e/timesfm-core`, `scripts/gift-eval-benchmark.mts`,
  `scripts/export-chronos3-onnx.py`): `summarizeGiftEval` now aggregates WQL as
  total weighted pinball loss / total `|y|` per configuration (GluonTS
  `MeanWeightedSumQuantileLoss`) and `averageGiftEvalSummaries` macro-averages
  per-config metrics across configurations, matching the public leaderboard.
  Per-config WQL now correlates at r = 0.997–0.998 with the official
  `gift-eval` results CSV on the 21 overlapping configs. Added the
  native-context ablation (`--max-context 32768`: Small independent normMASE
  0.6422 → **0.6407**, MAE 151.51 → 149.38, WQL 0.1747 → 0.1764) and Base
  (473M) CPU evaluation via the low-memory dynamo + external-data export
  path; cross-learning is recorded in the entry above.
- **Chronos-3 CSV forecasting in the CLI** (`@agentix-e/timesfm-cli`):
  `timesfm forecast --backend chronos3 --model ./models/chronos-3-tiny.onnx`
  (plus `--trend-differencing`) runs every CSV series through
  `createChronos3Forecaster`, supports CSV/JSON output (JSON reports
  `"model": "chronos-3"`) and rejects unknown backends before any file or
  model I/O.

### Added

- **Chronos-2 and Chronos-3 in the browser** (`@agentix-e/timesfm-web`,
  `@agentix-e/timesfm-core/browser`): the Chronos forecasters and their ONNX
  session abstraction now live in `@agentix-e/timesfm-core` (`onnx-session.ts`,
  `chronos2.ts`, `chronos3.ts`), so identical logic runs on
  `onnxruntime-node` (Node wrappers keep `loadChronos2Session` /
  `loadChronos3Session` and re-export the same symbols) and on
  `onnxruntime-web`. `createChronos2Forecaster`, `createChronos3Forecaster`,
  `loadWebOnnxSession` and `configureOrtWebWasm` add provider fallback
  (`webgpu → wasm`), shared WASM path resolution and serialized `session.run()`
  for Web WASM; the Chromium E2E suite now also verifies Chronos-3 (symmetric
  averaging, upsampling, quantile spread, trend differencing) and Chronos-2
  joint inference against deterministic ONNX fixtures.

- **Chronos-3 trend differencing** (`@agentix-e/timesfm-node`): mirrored the
  official `chronos.chronos3.trend` pipeline (linear-R² ≥ 0.7 or monotone
  running-total detection, first-difference re-forecast, cumulative-spread
  reconstruction) behind `trendDifferencing` / `trendMinR2` /
  `trendMinObservations` options and a per-call override. Verified against the
  official PyTorch pipeline on a trending series; the benchmark defaults to
  `auto` (daily or coarser, matching `predict_df`) with
  `--chronos3-trend-differencing auto|on|off`. On the 940-window GIFT-Eval
  subset (official config-level WQL, macro over configs, independent
  forecasts) Tiny improves MAE 156.93 → **151.26**, WQL 0.1834 → **0.1825**
  and normMASE 0.6646 → **0.6603**; Small reaches WQL **0.1747** / normMASE
  **0.6422** / MAE 151.51 (Mini independent 0.1774 / 0.6448 / 149.59).
- **Chronos-3 ONNX backend** (`@agentix-e/timesfm-node`): `Chronos3Forecaster`,
  `createChronos3Forecaster` and `loadChronos3Session` run a local fp32 export
  of the Apache-2.0 `amazon/chronos-3-*` univariate graph, with the official
  pipeline's inference-time enhancements (negation-symmetric averaging, 4×
  context upsampling for histories ≤1024 steps, non-negativity clipping,
  half-to-even integer snapping, all-NaN fallback) exposed as toggleable
  options. On the 940-window GIFT-Eval subset Chronos-3 Tiny independent
  reaches WQL **0.1825**, MAE **151.26** and MASE **3.143** (leaderboard-
  definition per-config WQL, macro over configs); cross-learning reaches
  0.1798 / 146.70 / 3.135.
- **Chronos-3 ONNX exporter**: `scripts/export-chronos3-onnx.py` /
  `pnpm export:chronos3` produces `models/chronos-3-tiny.onnx` from the public
  Apache-2.0 weights, with dynamic context/horizon axes and ONNX Runtime
  verification.
- **GIFT-Eval three-backend benchmark** (`scripts/gift-eval-benchmark.mts`,
  schema 5): adds `--chronos3-model`, incremental per-model forecast caches,
  generic paired head-to-head blocks, and label-free equal-weight ensemble
  combinations across all enabled backends. Reports and docs updated
  (`docs/benchmark/GIFT-EVAL.md`, `docs/benchmark/gift-eval-head-to-head.*`);
  with the cross-learning Tiny checkpoint the best config-averaged normMASE
  of the canonical pairs is **0.6484** (Chronos-2 + Chronos-3 Tiny, WQL
  0.1776).
- **Chronos-3 size scaling and generic report labels**: the benchmark derives
  the Chronos-3 row/title from `--chronos3-model`, and the size-agnostic loader
  was evaluated on CPU for Mini (46M: WQL 0.1774, normMASE 0.6448, MAE 149.59)
  and Small (156M: WQL **0.1747**, MASE **3.051**, normMASE **0.6422**), with
  equal-weight ensembles reaching normMASE **0.6413** (Small + Mini) and
  **0.6443** (Chronos-2 + Small); Base (473M) is CPU-feasible with the
  low-memory dynamo + external-data export path and Large remains impractical
  in the 8 GB CPU sandbox.
- 32 new unit tests for the Chronos-3 backend (100% statements/branches/
  functions/lines).

### Notes

- TimesFM-3 is intentionally not supported because of its license restrictions;
  the accuracy roadmap now focuses on Apache-2.0 Chronos-3 sizes and
  ensemble combinations.

## [Unreleased]

### Added

- **GIFT-Eval head-to-head benchmark (`packages/timesfm-core/src/benchmarks/gift-eval.ts`, `scripts/gift-eval-benchmark.mts`, `scripts/prepare-gift-eval-subset.py`, `pnpm benchmark:gift-eval`)** — scores raw `Salesforce/GiftEvalParquet` windows with the leaderboard metric definitions (`scoreGiftEvalWindow` MASE/WQL/MAE/RMSE/80% coverage, NaN-label masking, finite-forecast requirement), deterministic SHA-1-ranked per-config subsampling, paired `compareGiftEvalScores` ratios/win-counts, and `giftEvalBaselineForecast`/`truncateGiftEvalContext`. The committed report (`docs/benchmark/gift-eval-head-to-head.{json,md}`, methodology `docs/benchmark/GIFT-EVAL.md`) covers 21 short-term configs across all seven GIFT-Eval domains (940 windows): TimesFM 2.5 normMASE 0.6765 vs Chronos-2 0.6621, WQL ratio 1.0318 (Chronos-2 lower), MAE ratio 0.9845 (TimesFM lower), plus the gap to the public leaderboard (current canonical report adds Chronos-3 Tiny cross-learning).
- **Forecast ensembling (`packages/timesfm-core/src/ensemble.ts`)** — `combineQuantileForecasts` (weighted Vincentized averaging over point + q10..q90 with per-position finite-weight renormalization), `normalizeEnsembleWeights` and `AdaptiveEnsemble` (log-domain Hedge `w_i ← w_i·exp(−η·loss_i)` with `minWeight` floor, initial weights and `reset()`). Wired into `scripts/gift-eval-benchmark.mts`: `ensemble-equal` reaches WQL **0.1822** / normMASE **0.6580** vs 0.1913/0.6765 (TimesFM 2.5) and 0.1799/0.6621 (Chronos-2), with paired bootstrap geometric-mean WQL ratio 0.9715 [0.9605, 0.9837] vs TimesFM 2.5; fixed-weight and `(η, minWeight)` sweeps plus `--forecast-cache` forecast reuse are included in the report.
- **`TimesFMModel.createForecastConfig(overrides?)`** — builds a config validated against the descriptor loaded with the model (`this.modelConfig`) instead of the canonical 16-patch default, removing the ambiguity when dynamic-sequence exports have a different patch capacity.
- **Browser-safe core entry (`@agentix-e/timesfm-core/browser`)** — re-exports the full portable API without Node-only modules; `config.ts` and `model-descriptor.ts` now resolve `node:os`/`node:fs` dynamically with browser fallbacks (`navigator.deviceMemory`, `ENOENT`-compatible descriptor errors), and `@agentix-e/timesfm-web` re-exports this entry so `platform: browser` bundles exclude downloaders and Node built-ins.
- **Real-browser E2E suite (`vitest.e2e.config.ts`, `packages/timesfm-web/test-e2e/`, `pnpm test:e2e`)** — esbuild browser bundle + Playwright/Chromium with COOP/COEP headers and onnxruntime-web WASM; deterministic tiny ONNX fixture covers the full pipeline with exact numeric assertions, cross-patch autoregressive decoding, determinism, buffer preloading with progress events, `webgpu → wasm` fallback and structured `InferenceError`s; optional `TIMESFM_WEB_E2E_MODEL` runs the full 928.5 MB model.
- **Chronos-2 patch-aligned context** — context width is rounded up to a multiple of the output patch size (16) with NaN left-padding and mask `0`, matching the graph's reshape contract while keeping the latest observation right-aligned.
- **Rolling-origin accuracy suite (`packages/timesfm-core/src/benchmarks/accuracy.ts`)** — `buildAccuracyEpisodes`, `baselineForecast`, `scoreAccuracyForecast`, `toAccuracyForecastValues`, `evaluateAccuracySuite` and `ACCURACY_BASELINES`. Generates strictly causal windows with the shared cutoff rules, scores the model and naive/seasonal-naive/mean baselines with `giftEvalMetrics` on identical episodes, adds empirical 80% interval coverage, and reports model/baseline ratios (`mae_vs_naive`, `wql_vs_naive`, …).
- **Accuracy benchmark (`scripts/accuracy-benchmark.mts`, `pnpm benchmark:accuracy`)** — evaluates bundled monthly/daily/hourly datasets and deterministic fixtures with a `--check` gate (`mae_vs_naive < 1`, `wql_vs_naive < 1`, `mase < 1`, 80% coverage in `0.70..0.95`); wired into the CI benchmark job with JSON/Markdown reports uploaded as artifacts.
- **Tests** — `benchmarks-accuracy.test.ts` covers window generation, baseline quantile construction, scoring, ratio handling and suite aggregation at 100% statements/branches/functions/lines.
- `BenchmarkFormat` now includes `'rolling-origin'` for suite-generated episodes.
- **Benchmark page** — `scripts/generate-combined-report.js` accepts `--accuracy` and renders the rolling-origin accuracy table alongside latency reports (wired into the Pages deploy step).

- **Deterministic forecasting (`packages/timesfm-core/src/deterministic.ts`)** — `roundDeterministic`, `roundForecastOutput`, `canonicalizeValue`, `serializeForecast`, `forecastFingerprint`, `validateRoundDigits`, `MAX_DETERMINISTIC_DIGITS` and `DEFAULT_WALL_CLOCK_FIELDS`. Rounding defaults to 6 decimals, normalises `-0`, leaves non-finite values untouched and supports point/quantile/backcast/xreg arrays without mutating inputs. Canonical JSON sorts keys, converts typed arrays, omits `undefined` properties and excludes wall-clock fields (`predictedAt`, `generatedAt`, `createdAt`, `updatedAt`, `timestamp`, `serverTime`) unless `excludeWallClock: false`.
- **Forecast validation (`packages/timesfm-core/src/validation.ts`)** — `validateForecastRequest`, `assertForecastable`, `forecastValidationError`, `MIN_CONTEXT_LENGTH`, `RECOMMENDED_CONTEXT_LENGTH`, `RECOMMENDED_MIN_CONTEXT_PER_HORIZON` with `minContextLength`, `minContextPerHorizon` and `maxHorizon` gates and typed error mapping.
- **Lifecycle forecaster (`packages/timesfm-core/src/forecaster.ts`)** — `TimesFMForecaster` / `createTimesfmForecaster({ model, seed, deterministic, roundDigits, minContextLength, minContextPerHorizon, ownsModel, defaultForecastOptions })`, seed inheritance for `forecastJoint`, ordered `forecastBatch`, covariate/joint delegation, canonical `serialize()` and idempotent `dispose()`.
- **Batch API** — `TimesFMModel.forecastBatch(requests, sharedOptions?)` and index-aligned per-series `forecaster.forecastBatch(inputs, horizon, options?)`; all requests are validated before inference and results preserve input order (empty input returns `[]`).
- **Deterministic model option and engine guard** — `ModelLoadOptions.deterministic` defaults the Node engine to `intraOpNumThreads: 1` unless overridden; `TimesFMNodeEngine.load()` validates the model path before session creation and raises `ModelNotFoundError`.
- **Stable error taxonomy** — `ERROR_CODES`, `isTimesFMError`, `RuntimeUnavailableError`, `InvalidHorizonError`, `InvalidContextError`, `ForecasterDisposedError`, and typed `code` on every `TimesFMError`; missing optional runtime now rejects with `RuntimeUnavailableError` instead of a generic `Error`.
- **Documentation** — README, GETTING-STARTED, ARCHITECTURE (new section 13), docs/llms.txt, docs/llms-full.txt, landing page and package READMEs document the lazy-load contract, deterministic mode, context requirements, model lifecycle/caching, batch API and error taxonomy.
- **Tests** — unit suites for deterministic helpers, validation, forecaster lifecycle and expanded error hierarchy (100% statements/lines/functions, 100% branches on new modules); integration coverage for `forecastBatch` ordering/validation/option merging and deterministic thread forwarding.

### Fixed

- **GIFT-Eval seasonality alignment** — `seasonalityFromFreq` mirrors GluonTS `get_seasonality` (optional multipliers, `D → 1`, `W → 1`, `M → 12`, `Q → 4`, `A → 1`, `B → 5`, `15T → 96`, `10T → 144`); `scoreGiftEvalWindow` and `giftEvalBaselineForecast` now derive the seasonal period from the window frequency when `seasonality` is omitted instead of silently using period 1.
- **onnxruntime-web concurrent session runs** — `TimesFMWebInferenceEngine` serializes `session.run()` calls through a promise queue, fixing `Session already started` errors in browsers when flip-invariance runs parallel decodes; CDN WASM paths derive their version from the loaded runtime (`ort.env.version`).
- **Pair-safe head-to-head aggregation** — the GIFT-Eval benchmark keys window scores by index so a failed window for one model never misaligns comparisons; normalized MASE ratios use paired windows.
- **`xreg + timesfm` with empty target histories** — public `TimesFMModel.forecast()` now rejects empty series (`InvalidContextError`), so `forecastWithCovariates()` builds zero residual forecasts for empty/mixed-empty residual slots instead of passing empty series into TimesFM; regression tests cover both all-empty and mixed inputs.

## [2.0.1] — 2026-12-18

### Fixed

- **Release packaging (2.0.0 tarballs were unusable)** — `npm publish` was invoked directly in each workspace package, which shipped unresolved `workspace:*` dependency ranges in `timesfm-node`/`timesfm-web`/`timesfm-cli` and omitted `dist/` from `timesfm-core`/`timesfm-node`/`timesfm-cli` because `prepublishOnly` ran `rm -rf dist && tsc -b` while a stale `tsconfig.tsbuildinfo` made `tsc -b` emit nothing. All four packages now publish through `scripts/publish-packages.mjs`, which stages each package with workspace ranges pinned to the release version, deletes lifecycle scripts from the staged manifest, verifies the exact `npm pack` file list (required entry points, shebang, no build info, no workspace ranges) before publishing anything, and publishes with `--ignore-scripts --provenance`. `prepublishOnly` now uses `tsc -b --force`.
- **CI Pages deployment on tag pushes** — `deploy-pages` no longer runs for `refs/tags/v*` (the `github-pages` environment rejects tag deployments) and `CI` only triggers on branch pushes, pull requests, schedule and manual dispatch; releases are handled by the tag-triggered `Release` workflow.
- `@agentix-e/timesfm-node` now declares an explicit `files` allowlist, and all packages declare `repository.directory`.

> **Note**: `2.0.0` on npm is broken and should not be used. npm versions are immutable, so the first installable release of the 2.x line is `2.0.1`.

## [2.0.0] — 2026-12-18

### Breaking Changes

- **Consolidated from eight packages to four** — `@agentix-e/timesfm-core`, `@agentix-e/timesfm-node`, `@agentix-e/timesfm-web`, `@agentix-e/timesfm-cli`. Removed `@agentix-e/timesfm-xreg`, `@agentix-e/timesfm-hierarchical`, `@agentix-e/timesfm-multivariate` and `@agentix-e/timesfm-chronos2` to eliminate install/versioning/cognitive overhead.
  - XReg, hierarchical reconciliation, the multivariate dependence layer and benchmark protocol adapters now live in `@agentix-e/timesfm-core` with subpath exports `./xreg`, `./hierarchical`, `./multivariate`, `./benchmarks`, plus full root re-exports.
  - The Chronos-2 ONNX backend and its new model downloader live in `@agentix-e/timesfm-node`; `@agentix-e/timesfm-node` and `@agentix-e/timesfm-web` re-export the entire core API from their root entries and expose `./benchmarks`.
  - `TimesFMModel.forecastWithCovariates()` now delegates to the built-in XReg engine (no dynamic optional-package import).
  - `@agentix-e/timesfm-core` adds `ml-matrix` (XReg/reconciliation) and `undici` (real `ProxyAgent` tunneling) as runtime dependencies; `@agentix-e/timesfm-cli` drops the removed xreg dependency.

### Added

- **Shared model download engine (`packages/timesfm-core/src/downloader.ts`)** — one transport for the TimesFM and Chronos-2 downloaders: 3-tier proxy cascade (undici `ProxyAgent` + env fallback), streaming with backpressure, retry/backoff with fast-fail on checksum mismatches, progress throttling, byte/checksum verification, cross-platform zip extraction and integrity sidecar caching (`*.integrity.json`, avoids re-hashing 478–928 MB models on every invocation). Public exports include `downloadFile`, `extractZip`, `resolveProxyConfig`, `replaceFile`, `verifyFileIntegrity`, `recordVerifiedFile`, `readIntegrityRecordSync`, `integritySidecarPath`, `sha256File`. Retries only transient failures (network errors, 5xx, 408/429) and fail fast on 4xx, checksum and size mismatches; requests use `Accept-Encoding: identity`, cancel the response reader on failure, and ignore `Content-Length` for encoded bodies.
- **Chronos-2 model downloader (`packages/timesfm-node/src/chronos2-downloader.ts`)** — rebuilt on the shared engine with source selection: `auto` (default; GitHub Release zip with Hugging Face fallback on transport errors), `github`, `huggingface`, `custom` (explicit URL). Release zips (`chronos2-latest/chronos-2-onnx.zip`) carry `chronos-2.onnx` + `chronos-2-descriptor.json` and are verified against the descriptor and pinned SHA-256 + byte count. Public API adds `CHRONOS2_RELEASE_TAG`, `CHRONOS2_RELEASE_ASSET`, `CHRONOS2_GITHUB_RELEASE_URL`, `CHRONOS2_HUGGINGFACE_URL`, `CHRONOS2_DESCRIPTOR_FILENAME`, `CHRONOS2_ONNX_FILENAME`; `CHRONOS2_DEFAULT_MODEL_URL` now points at the release asset.
- **TimesFM downloader source selection** — `DownloadOptions.source` and `TIMESFM_DOWNLOAD_SOURCE` accept `github` (default) or `custom` (requires `url`); `auto` aliases `github`; `huggingface` returns an actionable error. The downloader now uses the shared engine (same proxy/retry/progress/zip semantics) and records integrity sidecars.
- **Chronos-2 release channel** — `models/chronos-2-descriptor.json` plus `.github/workflows/chronos2-model-release.yml` (package → validate → publish `chronos2-<rev>` and rolling `chronos2-latest` assets). CI caches Chronos-2 keyed by the descriptor.
- **CLI** — `timesfm setup` adds `--source`/`--url`; new `timesfm chronos2 setup` command with `--source`, `--url`, `--output`, `--force` and proxy flags.
- **`pnpm download:chronos2-model` script** (`scripts/download-chronos2-model.mts`) updated with `--source` and source-aware help.
- **Downloader tests** — extended real-HTTP and mocked-transport suites covering source selection, release-zip extraction/verification, auto fallback, proxy forwarding, sidecar repair and error taxonomy.
- **Benchmark protocol adapters & runner (`packages/timesfm-core/src/benchmarks/`)**:
  - Loaders: `loadFevEpisodes` (native & grouped rows, multiple target columns, known-future covariates), `loadGiftEvalEpisodes`, `loadProbtsEpisodes`; JSON array or JSONL exports; strict rolling/explicit cutoff validation and `validateEpisode`.
  - Metrics: `fevMetrics` (MASE/SQL/MQL matching `fev`), `giftEvalMetrics` with `axis=None` pooling, MSIS and official 15-column CSV output (`giftEvalResultRow`, `formatGiftEvalCsv`), `probtsCombinedMetrics` (ND/weighted_ND/CRPS/NRMSE/MSE/MASE plus `-Sum` variants matching ProbTS `Evaluator`), deterministic percentile `bootstrapCI`.
  - Runner: `evaluateEpisode` (strictly causal rolling-origin calibration, optional covariates, joint sample scoring, fev/GIFT/ProbTS metrics, weighted aggregate metrics) and `evaluateSuite` (per-metric bootstrap summaries).
- Unit and real-model integration test suites for the downloader, loaders, metrics/runner and benchmark protocol end-to-end paths.
- Docs updated for the four-package 2.0.0 architecture.

### Fixed

- **Published ESM packages now load in plain Node.js** — all relative imports in `packages/*/src` carry explicit `.js` extensions (`module`/`moduleResolution` switched to `NodeNext` for Node targets; the browser build keeps `ESNext`/`bundler`), fixing `ERR_MODULE_NOT_FOUND` when importing `@agentix-e/timesfm-*` or running the `timesfm` CLI outside a bundler. `pnpm build` now finishes with `scripts/check-dist-runtime.mjs`, which imports every built entry point and runs `timesfm --version` under plain Node so a broken build can never pass CI or be published.
- Documented `quantileForecast` layout corrected to `[series][quantileIndex][horizon]` (shape `(B, 10, H)`) across README and package docs; `quantileForecast[b][0]` is the mean, `[1..9]` map to q10..q90 and `[5]` is the median.

## [1.0.0] — 2026-07-03

### Added

- **Integrated benchmark jobs in `ci.yml`** — Node.js and WASM benchmarks run as part of the main CI pipeline with GitHub Pages deployment, accuracy gate, and regression detection. All benchmark functionality is consolidated in `ci.yml` (no standalone benchmark workflow needed).
- **`--proxy-password` CLI flag** for `timesfm setup` — proxy authentication password can now be passed via CLI argument (in addition to the existing `TIMESFM_PROXY_PASSWORD` environment variable).
- Coverage threshold enforcement in CI unit-test and integration-test jobs — both workflows now explicitly check ≥95% on all four metrics (lines, branches, functions, statements) with gate failure.
- `vitest.unit.config.ts` now generates `lcov` coverage format for CI artifact compatibility.
- **`web-engine.ts`** and **`model-loader.ts`** added to TypeDoc entry points for comprehensive browser API documentation.
- `vitest.globalSetup.ts` migrated to ESM-compatible `import.meta.url` pattern (replaced `__dirname`).
- **Sixth package `@agentix-e/timesfm-node`** — Node.js ONNX Runtime engine extracted as a standalone package for clean dependency management.
- **Seven package `@agentix-e/timesfm-hierarchical`** — Hierarchical time series reconciliation (bottom-up, OLS, WLS, MinT).
- **`suggestBatchSize` options-object overload** — New `SuggestBatchSizeOptions` interface for cleaner API (backward-compatible).
- **`docs/CUSTOM-ENGINE.md`** — Comprehensive guide for implementing custom `IInferenceEngine` backends.
- Coverage & Benchmark badge links in all 6 package READMEs for uniform navigation.

### Changed

- **Removed standalone web-benchmark landing page** per project requirements — WASM benchmark data is now only presented in the combined Node.js vs WASM comparison report (`docs/benchmark/index.html`).
- **`prepare-pages.js`** — simplified to no longer generate `docs/web-benchmark/index.html` (only ensures directory exists for WASM data files).
- **`docs/index.html` root landing page** — merged Web/WASM benchmark link into the main Benchmark Reports card for consolidated navigation.
- **CI `deploy-pages` job** — generate-combined-report step now has file-existence fallback for missing benchmark data.
- **`pnpm ci` and `pnpm ci:local`** commands unified — both now run build + lint + format + unit tests with coverage (matching CI pre-merge checks exactly).
- **`pnpm ci:full`** — consolidated to build + lint + format + unit coverage + full coverage (removed redundant intermediate test run).
- **`vitest.config.ts` coverage excludes** — no longer excludes `model.ts`, `onnx-engine.ts`, and `timesfm-web/src/**` from coverage (these are covered by integration tests with real ONNX model).
- **`model-release.yml`** — fixed Node.js version from non-existent `24` to `22`; initial `timesfm-latest` release creation no longer pushes a git tag (avoids protected-branch conflicts).
- **`web-engine.ts`** — output name resolution now uses dynamic `resolveOutputName()` matching the ONNX engine, supporting models with non-standard naming conventions.
- **`benchmark-ci.js`** — fixture generators now imported from `test-fixtures.ts` instead of inline duplication (single source of truth, same seed=42 determinism).

### Fixed

- **P0 — Critical doc fix**: Quantile forecast output shape corrected in `timesfm-core` & `timesfm-web` READMEs (`[1, 10, 24]` → `[1, 24, 10]`).
- **P0-P2 comprehensive fixes** by @Lambertyan — comprehensive audit-driven quality improvements
  - Accuracy Gate in CI benchmark workflow (fails if TimesFM MAE ≥ naive baseline)
  - Real-world test fixtures in accuracy benchmark (businessMetric, stockPrice, hourlyTemp, eCommerce, regimeShift)
  - Auto-discovering test globs in vitest.unit.config.ts (wildcard include + exclude)
  - Coverage landing page with link to detailed lcov-report on GitHub Pages
- **P2 improvements** by @Lambertyan — concurrency safety and benchmark precision
  - `skipWarmup` option on `TimesFMModel.fromPretrained()` / `IInferenceEngine.load()` for precise benchmark cold-start measurement
  - Concurrency stress test: 4 test scenarios verifying ONNX Runtime session concurrent safety (concurrent forecasts, different inputs, flip invariance, high-concurrency batch)
  - CI deploy-pages shell-escaping fix: inline `node -e` replaced with `scripts/prepare-pages.js`
  - Unit test coverage config with 95% thresholds in `vitest.unit.config.ts`, `pnpm test:unit:coverage` command
- CLI proxy support documentation in `packages/timesfm-cli/README.md`
- **xreg-engine.ts**: Normalization uses numerically-stable two-pass variance algorithm (was one-pass E[X²]−E[X]², susceptible to catastrophic cancellation)
- **onnx-engine.ts**: `load()` now accepts `{ skipWarmup?: boolean }` option for benchmark precision; `IInferenceEngine` interface updated
- **ci.yml**: Removed redundant `pnpm test` step (coverage run already validates all tests, saving ~3 min CI wall time)
- **model-release.yml**: Replaced `gh release delete` + `git push -f` (breaks on protected branches) with unique HF-revision tags and `gh release upload --clobber` for `timesfm-latest`
- CI `deploy-pages` job shell-escaping error (inline `node -e` with JS template literals interpreted as bash command substitution)
- Prettier formatting consistency across all modified files (v3.8.4, matching lockfile)
- Local/CI test consistency: `pnpm ci:local` now runs with coverage checks matching CI behavior
- ARCHITECTURE.md: replaced non-existent 'top-down' strategy reference with actual implemented strategies
- CONTRIBUTING.md: updated package count (four → six), added timesfm-node to project structure
- Disk space requirements corrected: 1 GB → 2 GB across docs (model is ~928 MB extracted + temp zip)

## [Unreleased]

## [0.3.1] — 2026-06-26

### Added

- Combined Node.js vs WASM benchmark report on GitHub Pages
- Web (WASM) inference engine with WebGPU / WASM / WebGL backends
- Model descriptor system for self-describing ONNX models
- autoregressive decode loop with KV cache support
- RevIN normalization (Reversible Instance Normalization)
- NaN handling utilities (strip, interpolate, clean)
- Continuous quantile head for calibrated prediction intervals
- Flip invariance enforcement (f(−x) = −f(x))
- Quantile crossing fix for monotonic quantile bands
- CLI tool with `timesfm setup` and `timesfm forecast` commands
- CSV input/output support with auto NaN interpolation
- Model downloader with proxy support (3-tier cascade: options → env vars → standard vars)
- SHA-256 checksum verification for downloaded models
- Welford-style running statistics for numerically stable inference
- 5-package monorepo: `@agentix-e/timesfm-core`, `@agentix-e/timesfm-xreg`, `@agentix-e/timesfm-cli`, `@agentix-e/timesfm-web`, `@agentix-e/timesfm-hierarchical`
- Full CI/CD pipeline: lint, unit test (Node 20 + 22), build check, integration test, benchmark, deploy to GitHub Pages
- Nightly model version monitoring workflow
- Model release workflow with automated validation
- TypeScript strict mode with 95%+ coverage thresholds

### Documentation

- Comprehensive README with architecture diagram, quick start, config reference
- API documentation via TypeDoc, auto-published to GitHub Pages
- Getting Started and Model Update guides
- Individual package READMEs with API doc links

## [0.1.0] — Initial

- Initial project scaffold
- Core TimesFM model architecture definition
- ONNX Runtime inference engine integration
- Basic forecast pipeline (preprocess → inference → postprocess)
