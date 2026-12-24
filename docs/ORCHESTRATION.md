# Multi-Model Orchestration and Offline Adaptive Recommendation

`@agentix-e/timesfm-core` ships an orchestration layer that runs several
forecasting backends over the same series in one call, condenses the result
into label-free evidence, optionally asks an LLM for per-group routing or
ensemble decisions, and applies the resulting plan to produce a single
recommended forecast per series. Everything works offline: the LLM advisor is
optional and always has a deterministic heuristic fallback.

The module lives in `packages/timesfm-core/src/orchestration.ts` and is
re-exported from `@agentix-e/timesfm-core`, `@agentix-e/timesfm-node`,
`@agentix-e/timesfm-web` and the `./browser` entry. It has no Node-only
dependencies (the HTTP client takes an injectable `fetchFn`).

## Why an orchestration layer

No single public checkpoint dominates every GIFT-Eval configuration or domain:
across the 97-configuration leaderboard the strongest overall systems are
agentic or routed (`Acto-Agent-1`, `TSRouter`, `TIMEHEDGE`, `TSOrchestra`),
while fixed-model checkpoints trade places by domain and frequency. The
orchestration layer makes that routing explicit, reproducible and testable:

- **Same-data parallelism** — every enabled model forecasts every series with a
  bounded worker pool; failures are isolated per `(model, series)` job.
- **Deterministic offline policy** — `heuristicAdvisorPlan` selects the
  lowest-loss model per group under a chosen metric (`wql`, `mase`, `mae`) with
  a margin-derived confidence, or with `{ policy: 'blend' }` hedges across the
  `topK` lowest-loss models using scale-free softmax weights.
- **Optional LLM guidance** — `LlmForecastAdvisor` wraps any
  OpenAI-compatible chat-completions endpoint (DeepSeek, a local server, etc.)
  behind a provider-agnostic `AdvisorLlmClient` interface with injectable
  prompt-builder and response-parser hooks.
- **Injectable advisor contract** — `orchestrateForecasts` accepts any
  `ForecastAdvisor` implementation, so a host-side router, optimizer or
  remote service can replace the built-in LLM/heuristic advisor.
- **Ensemble decisions** — an advisor can request a weighted blend per group;
  weights are validated, normalized and applied with
  `combineQuantileForecasts` (Vincentized quantile averaging).
- **Validation evidence, then deployment** — evidence is computed from windows
  that include future labels (a rolling-origin backtest), supplied by the host
  or cut automatically from each history with `backtest` options
  (`createRollingOriginSeries`). The resulting plan only stores group ids,
  model names and weights, so it can be applied later to new, unlabeled series
  in the same group. Groups without a decision fall back to
  `plan.defaultModel`.

## Pipeline

```
OrchestrationSeries[] ──► runParallelOrchestration() ──► OrchestrationRunResult
                                                              │
                          ┌───────────────────────────────────┘
                          ▼
                   buildAdvisorInput() ──► AdvisorInput (aggregate metrics + profiles only)
                          │
              ┌───────────┴────────────┐
              ▼                        ▼
   heuristicAdvisorPlan()     ForecastAdvisor.recommend()
              │                        │ (LlmForecastAdvisor or custom)
              └───────────┬────────────┘
                          ▼
                    AdvisorPlan
                          │
                          ▼
                  applyAdvisorPlan() ──► recommended forecasts per series
                          │
                          ▼
             scoreOrchestrationForecasts() / normalizedMaseForForecasts()
```

`orchestrateForecasts()` wires all of these steps together and returns the full
`OrchestrationOutcome` (`run`, `input`, `plan`, `application`,
`recommendedMetrics`, `recommendedNormalizedMase`, and `backtest` when
self-backtesting is enabled).

## Quick start

```ts
import {
  orchestrateForecasts,
  type OrchestrationModel,
  type OrchestrationSeries,
} from '@agentix-e/timesfm-core';

const series: OrchestrationSeries[] = [
  {
    id: 'store-1',
    group: 'retail_daily',
    frequency: 'D',
    history: [
      /* numbers; NaN marks missing */
    ],
    horizon: 28,
    future: [
      /* labels for validation windows, omit for deployment */
    ],
  },
];

const models: OrchestrationModel[] = [
  { name: 'timesfm-2.5', forecast: (s) => runTimesfm(s) },
  { name: 'chronos-2', forecast: (s) => runChronos2(s) },
  { name: 'chronos-3-small', forecast: (s) => runChronos3(s) },
];

const outcome = await orchestrateForecasts({
  models,
  series,
  concurrency: 2,
  metric: 'wql', // 'wql' | 'mase' | 'mae'
});

console.log(outcome.plan);
// {
//   source: 'heuristic',
//   metric: 'wql',
//   defaultModel: 'chronos-3-small',
//   decisions: [{ groupId: 'retail_daily', mode: 'select', model: 'chronos-3-small', ... }],
//   rationale: 'heuristic selection by wql: ...'
// }

const recommended = outcome.application.forecasts; // GiftEvalForecast | undefined per series
```

Each model's `forecast()` returns a `GiftEvalForecast` (`point` plus nine
quantile paths `q10..q90`). The runner does not assume a particular ONNX model
or backend — adapters for TimesFM 2.5, Chronos-2 and Chronos-3 are thin wrappers
around the existing forecasters.

### Applying a saved plan to new data

```ts
import { applyAdvisorPlan } from '@agentix-e/timesfm-core';

// The plan may be persisted as JSON: it contains no raw observations.
const application = applyAdvisorPlan({
  plan: outcome.plan,
  forecastsByModel, // same shape as outcome.run.forecasts, aligned with new series
  series: newSeries,
});
// application.forecasts, application.choices, application.errors
```

### Running models only

```ts
import { runParallelOrchestration, normalizedMaseForForecasts } from '@agentix-e/timesfm-core';

const cache = new Map(); // keyed as "<model>\u0000<seriesId>"
const run = await runParallelOrchestration({ models, series, concurrency: 4, cache });
const ratio = normalizedMaseForForecasts(series, run.forecasts['chronos-3-small']!);
```

`run.summaries` reports per-model forecast counts, error counts and aggregated
GIFT-Eval metrics (`mae`, `rmse`, `mase`, `wql`, `coverage80`) when future
labels are present. `errors` is sorted by model and series id so outputs are
deterministic regardless of completion order.

### Self-backtesting on unlabeled series

When a new dataset arrives without labels, pass `backtest` to
`orchestrateForecasts`: causal rolling-origin windows are cut from the tail of
each series' history (each fold's tail becomes a temporary `future`, the
preceding prefix becomes its `history`), the models are scored on those
windows, and the resulting evidence drives the same heuristic or injected
advisor plan. The main run still forecasts the full history of every series.

```ts
const outcome = await orchestrateForecasts({
  models,
  series, // future labels optional
  metric: 'mase',
  heuristic: { policy: 'blend', temperature: 0.2, topK: 3 },
  backtest: { folds: 1 }, // default horizon = each series' horizon
});

console.log(outcome.backtest?.windows, outcome.backtest?.run.summaries);
```

`createRollingOriginSeries(series, { folds, horizon })` exposes the window
splitter directly (useful for pre-computing or caching backtest evidence).
Folds are sequential and non-overlapping; windows that would leave no
historical prefix are skipped, and an empty result raises
`ConfigValidationError` inside the pipeline.

## Offline recommendation semantics

- **Metric** — `heuristicAdvisorPlan(input, metric)` picks the model with the
  lowest average metric per group. Confidence is the relative margin to the
  runner-up, `(runnerUp - best) / runnerUp`, clamped to `[0, 1]`; a group with
  a single finite model gets confidence `1`.
- **Ties** — the first listed model wins, so model order is a deterministic
  tie-breaker.
- **Groups** — `series.group` (default `'default'`) defines the routing unit;
  the usual choice is a dataset configuration, domain, or frequency bucket.
- **Normalized MASE** — `normalizedMaseForForecasts` computes per-group MASE
  against the seasonal-naive baseline on the same windows and returns the
  geometric mean of positive ratios, mirroring the GIFT-Eval leaderboard
  statistic. A perfect forecast (ratio 0) yields 0; groups without a positive
  baseline are skipped.
- **Softmax blend policy** — `heuristicAdvisorPlan(input, metric, { policy:
'blend', temperature, topK })` ranks the finite-loss models per group and
  emits `mode: 'ensemble'` with weights
  `w_i ∝ exp(-(loss_i - loss_best) / (temperature · loss_best))` over the top
  `topK` models (defaults: `temperature` 0.2, `topK` 3). Because the
  temperature is relative to the best loss, the policy is scale free across
  WQL, MASE and MAE and needs no per-dataset tuning; it falls back to
  `select` when fewer than two models have a positive finite loss, when
  `topK` is 1, or when the best loss is zero. The confidence still reports
  the selection margin.
- **Ensembles** — `mode: 'ensemble'` with `weights` over model names; weights
  must be finite and non-negative, are normalized to sum to 1, and the blended
  forecast is produced by `combineQuantileForecasts`. A single positive weight
  returns that member's forecast unchanged. When a known member's forecast is
  missing for one series (a failed isolated job), that member is skipped, the
  remaining weights are renormalized and the choice records the applied
  weights; a reference to an unknown model or a series with no available
  member is recorded in `errors`.

## LLM advisor

### Generic advisor contract

`orchestrateForecasts({ advisor })` accepts any implementation of:

```ts
interface ForecastAdvisor {
  /** Default metric used when the pipeline passes no explicit metric. */
  readonly metric?: AdvisorMetric;
  /** Produce a recommendation plan from label-free evidence. */
  recommend(input: AdvisorInput, metricOverride?: AdvisorMetric): Promise<AdvisorPlan>;
}
```

`LlmForecastAdvisor` is the built-in LLM implementation; the deterministic
`heuristicAdvisorPlan` is used when no advisor is supplied. Hosts can inject a
learned router, an SLSQP weight optimizer, a rules engine or a remote service.
`createForecastAdvisor` adapts a plain function, and `AdvisorPlan.source`
records `'custom'` for host-supplied plans:

```ts
import { createForecastAdvisor } from '@agentix-e/timesfm-core';

const router = createForecastAdvisor(
  async (input) => {
    const defaultModel = input.modelNames[0]!;
    return {
      source: 'custom',
      metric: input.metric,
      defaultModel,
      decisions: input.groups.map((group) => {
        // Host logic, e.g. a frequency rule or a pre-trained meta-model.
        const preferred = group.profile.frequency === 'D' ? 'chronos-3-small' : defaultModel;
        const model = input.modelNames.includes(preferred) ? preferred : defaultModel;
        return {
          groupId: group.id,
          mode: 'select' as const,
          model,
          confidence: 0.5,
          rationale: 'frequency rule',
        };
      }),
      rationale: 'host router',
      model: 'freq-router-v1',
    };
  },
  { metric: 'wql' },
);

const outcome = await orchestrateForecasts({ models, series, advisor: router });
```

An advisor only ever receives the label-free `AdvisorInput` evidence. Its plan
must use candidate model names and known group ids; JSON-returning services can
validate their payload with `parseAdvisorPlan`. `createForecastAdvisor` throws
`ConfigValidationError` when the supplied value is not a function.

### Provider-agnostic LLM transport

`LlmForecastAdvisor` depends only on this minimal chat contract, so any
provider or protocol can be plugged in without touching the pipeline:

```ts
interface AdvisorLlmClient {
  readonly model?: string;
  complete(
    messages: readonly AdvisorChatMessage[],
    options?: { timeoutMs?: number },
  ): Promise<string>;
}
```

The built-in OpenAI-compatible client also accepts a `fetchFn` override, so
tests and hosts can inject any fetch-compatible HTTP stack.

### OpenAI-compatible client

```ts
import { createOpenAiCompatibleAdvisorClient, LlmForecastAdvisor } from '@agentix-e/timesfm-core';

const client = createOpenAiCompatibleAdvisorClient({
  // Defaults read TIMESFM_LLM_BASE_URL / TIMESFM_LLM_MODEL / TIMESFM_LLM_API_KEY
  baseUrl: 'https://api.deepseek.com/v1',
  model: 'deepseek-chat',
  apiKey: process.env.TIMESFM_LLM_API_KEY,
  timeoutMs: 30_000,
  temperature: 0,
});

const advisor = new LlmForecastAdvisor(client, {
  metric: 'wql',
  allowFallback: true, // default: fall back to the heuristic on any failure
});

const outcome = await orchestrateForecasts({
  models,
  series,
  advisor,
  metric: 'wql',
});
```

The client sends a single `POST {baseUrl}/chat/completions` with
`response_format: { type: 'json_object' }` and `temperature: 0` by default.
Credentials come from options or the `TIMESFM_LLM_*` environment variables and
are only attached as an `Authorization: Bearer` header; they are never placed
in request bodies, prompts, returned plans or error messages.

### Custom prompt and parser hooks

`LlmForecastAdvisorOptions` accepts optional `buildPrompt` and `parsePlan`
hooks for non-OpenAI protocols, local model templates or self-hosted JSON
schemas:

```ts
const advisor = new LlmForecastAdvisor(client, {
  metric: 'wql',
  buildPrompt: (input, metric) => [
    { role: 'system', content: 'Return routing decisions as JSON.' },
    { role: 'user', content: JSON.stringify({ metric, models: input.modelNames }) },
  ],
  parsePlan: (content, context /*, model */) => {
    // context: { modelNames, groupIds, metric, defaultModel, maxRationaleLength? }
    return JSON.parse(content) as AdvisorPlan; // host-defined validation
  },
});
```

The hooks receive the same evidence and parse context as the defaults
(`buildAdvisorPrompt` and `parseAdvisorPlan`). Errors thrown by either hook go
through the normal fallback / `allowFallback: false` policy.

### Evidence and prompt safety

`buildAdvisorInput()` emits only aggregate numbers per group: the mean
`SeriesProfile` (history length, horizon, frequency, missing fraction,
seasonality, trend R², trend score, volatility, seasonal autocorrelation) and
per-model metric summaries. Raw histories, futures and item ids are not part of
`AdvisorInput`; `buildAdvisorPrompt()` additionally rounds numbers to six
decimals and converts non-finite values to `null`.

### Strict response validation

`parseAdvisorPlan(content, context, model?)` rejects:

- non-JSON or non-object payloads, non-array `decisions`;
- unknown group ids (or non-string/non-null ids) and duplicate decisions;
- unknown models in `select`, `defaultModel` or weights;
- unknown modes (only `select`, `ensemble`, `default`);
- negative, non-finite or non-numeric weights and all-zero weight maps;
- non-numeric or non-finite confidence values.

Valid weights are normalized to sum to 1; confidence is clamped to `[0, 1]`;
rationale strings are truncated (500 characters by default,
`maxRationaleLength` overrides). Every failure is a typed `LlmAdvisorError`
(`ERROR_CODES.LLM_ADVISOR`).

### Fallback behaviour

`LlmForecastAdvisor.recommend(input, metricOverride?)` calls the client with the
prompt and validates the response. When the client throws, times out, returns
invalid JSON or an invalid plan:

- with `allowFallback !== false` (default), it returns
  `heuristicAdvisorPlan(input, metric, options.heuristic)` with a rationale
  suffix `(LLM unavailable: <reason>)`; pass `heuristic: { policy: 'blend' }`
  to fall back to the softmax blend instead of selection;
- with `allowFallback: false`, it throws the `LlmAdvisorError` (generic client
  errors are wrapped as `LLM advisor failed: <message>`).

The optional `metricOverride` lets a pipeline pass its explicit metric so the
plan and the evidence always use the same objective.

### Measured results on GIFT-Eval

`scripts/benchmark-advisor.mts` (with or without `--llm`) evaluates plans on
the 97-configuration GIFT-Eval sample (all 50 deterministic windows per
configuration, 4145 windows) using alternating validation / holdout windows
per configuration. The full 50-window split has 2077 validation and 2068
holdout windows (25/25 per configuration; 2059–2060 holdout windows scored per
plan after masking windows without finite futures). With five models (TimesFM
2.5, Chronos-2, Chronos-3 Tiny/Mini/Small):

| Plan                                         | Holdout WQL | Holdout normMASE | Holdout MAE | Decisions |
| -------------------------------------------- | ----------: | ---------------: | ----------: | --------: |
| Best fixed model (validation overall)        |      0.0683 |       **0.6815** |  **764.63** |         0 |
| Heuristic per-config selection (MASE)        |      0.0691 |           0.6819 |      767.34 |        97 |
| Heuristic per-config blend (MASE, T=0.2 K=3) |      0.0678 |           0.6821 |      791.33 |        97 |
| Heuristic per-config selection (WQL)         |      0.0685 |           0.6885 |      767.34 |        97 |
| Heuristic per-config blend (WQL, T=0.2 K=3)  |  **0.0677** |           0.6829 |      779.46 |        97 |
| Chronos-3 Small alone (best single)          |      0.0683 |       **0.6815** |  **764.63** |         – |

With 25 validation windows per configuration the best fixed model
(Chronos-3 Small, chosen on validation) stays best on normalized MASE and MAE.
Per-configuration selection lands within 0.0004 normalized MASE of Small but
loses WQL (0.0691 / 0.0685 vs 0.0683). The deterministic softmax blend
(`--blend-temperature 0.2 --blend-top-k 3`) improves holdout WQL slightly
(0.0677–0.0678, 0.0005–0.0006 below Small) at a cost of 15–27 MAE and
0.0006–0.0014 normalized MASE. This larger-sample result supersedes the
earlier 10-window pass (5 validation windows per configuration, 471/468
windows), where the same MASE-evidence blend reached 0.6537 / 0.0506 / 157.42
and beat Small (0.6560 / 0.0521 / 169.68) and selection (0.6583 / 0.0520 /
159.55) on all three metrics; the reversal is selection noise (validation and
holdout per-configuration winners agree on only 45 of 97 configurations on the
50-window split). The defaults are therefore not tuned to either split:
`policy: 'select'` remains the backward-compatible default and
`policy: 'blend'` is an optional WQL-leaning trade-off.

The in-sample per-configuration oracle over the full 50-window sample reaches
normalized MASE 0.6598 (macro WQL 0.1967, MAE 518.87); on the holdout half the
per-configuration oracle is 0.6634 (2.65% below Small) and the per-window
oracle 0.6206 (8.9% below) — unrealizable upper bounds showing that config-level
routing headroom over these five frozen candidates is small (inside FairAMO's
`< 6 %` bound). Realizing it needs substantially better validation evidence
than 25 windows per configuration or more complementary/fine-tuned candidates,
which is why the orchestration layer supports supplying plans from a larger
backtest, an LLM advisor, or a host-trained router. The benchmark's own
macro-averaged tables (different aggregation; see
`docs/benchmark/GIFT-EVAL.md`) are not comparable in absolute value.

### Learned-router pilot (10-window split)

On the earlier 97-configuration 10-window validation/holdout split (471
validation and 468 holdout windows) we also tested whether a learned
label-free per-window router beats deterministic per-config selection. Features
combine 155 label-free series/regime/forecast-shape statistics with 20
validation-evidence features (per-model validation score, rank, gap and winner
indicators); a gradient boosted regression tree (`XGBRegressor`,
median-normalized log-loss targets, five seeds) reached holdout normalized
MASE 0.6478–0.6523 on the WQL objective (0.6510–0.6542 on the MASE objective,
0.6465–0.6567 across seeds on the MAE objective), versus 0.6562 for the
heuristic and 0.6560 for Chronos-3 Small. A paired config-cluster bootstrap
gives a delta of -0.0084 (95% interval [-0.0170, +0.0002], P(better) 0.973)
for the best seed on the WQL objective, but the interval crosses zero,
seed-to-seed spread reaches 0.010 on the MAE objective and the result depends on
a specific gradient-boosting trainer; simpler ridge, k-nearest-neighbour and
random-forest routers reached 0.651–0.661. The pilot was not recomputed on the
50-window split because the deterministic plans already fail to beat the best
fixed model there and the config-level oracle headroom shrinks to 2.7%; the
library therefore keeps `heuristicAdvisorPlan` as the dependency-free default
and does **not** ship pre-fitted router weights. Hosts with an existing trainer
can implement `ForecastAdvisor` (or wrap it with `createForecastAdvisor`) to
inject the same learned router over their own backtests.

## Relation to public systems

- **TSRouter / TIMEHEDGE** route or hedge among model forecasts online. The
  heuristic and LLM advisor implement offline group routing based on validation
  evidence; `AdaptiveEnsemble` in `ensemble.ts` remains the online Hedge
  (multiplicative weights) component.
- **TSOrchestra** optimizes non-negative ensemble weights on cross-validation
  with SLSQP. `applyAdvisorPlan` supports explicit per-group ensemble weights
  (validated and normalized) while `combineQuantileForecasts` performs the
  blending; an LLM or an external optimizer can supply the weights.
- **Acto-Agent-1 / EXAONE-Forecast-Agent / TS-Evolve-v2 / LLDW** are the
  agentic leaders on GIFT-Eval (published normMASE 0.6046–0.62); their public
  pipelines are partial, but controlled studies (FairAMO) bound frozen-candidate
  orchestration gains below 6 % relative to the best single model and show that
  evidence saturates after a few recent windows. Our 50-window deterministic
  blend (0.6821 vs 0.6815 best single on MASE evidence; 0.0678 vs 0.0683 WQL)
  and per-config oracle (0.6634, 2.65 % relative) sit inside that bound. **TW3Cast** (best non-agentic entry) freezes a training-split
  routing table over lightly fine-tuned experts, which is the natural next
  step once a host has fine-tuned candidates (inject via `ForecastAdvisor`).

## Limitations

- Evidence needs a historical backtest: either labeled future windows,
  rolling-origin windows cut by the host, or the built-in `backtest` option
  (which doubles inference cost because models are run on both the backtest
  windows and the requested series). The cost of adaptation is therefore one
  extra pass over the history tail; a saved plan can be reused across new
  series by group id.
- The advisor selects among the supplied models and metrics; it does not
  invent new model weights or train parameters.
- CPU concurrency defaults to 1; raise it only when models have enough memory
  headroom (ONNX Runtime sessions can use gigabytes each).
- The LLM advisor adds network latency and nondeterminism when enabled;
  temperature 0 and JSON mode improve stability, but the deterministic heuristic
  remains the reproducible baseline.

## Tests

`packages/timesfm-core/test/orchestration.test.ts` (87 tests) covers every
exported function, validation path, HTTP error/timeout path, prompt
sanitization, response parser branch, custom advisor injection, function
adapter, prompt/parser hooks, rolling-origin splitting, self-backtest evidence,
ensemble member failure isolation and fallback mode (including a blended
fallback) with 100% statement,
branch, function and line coverage for `orchestration.ts`; the
97-configuration catalogue has 9 additional tests.
