# Multi-Model Orchestration and Offline Adaptive Recommendation

`@agentix-e/timesfm-core` ships an orchestration layer that runs several
forecasting backends over the same series in one call, condenses the result
into label-free evidence, optionally asks an LLM for per-group routing or
ensemble decisions, and applies the resulting plan to produce a single
recommended forecast per series. Everything works offline: the LLM advisor is
optional and always has a deterministic heuristic fallback.

The module lives in `packages/timesfm-core/src/orchestration.ts` with the
learned router in `packages/timesfm-core/src/learned-router.ts`, and is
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
- **Agentic tool-using advisor** — `AgenticAdvisor` runs a bounded ReAct-style
  loop over label-free evidence with an injectable `AgentTool` registry and
  policy. The built-in deterministic policy calls `model_overview`,
  `bootstrap_margins` and `evaluate_candidate` on CPU, then submits the
  best-scoring candidate through the reserved `submit_plan` action; an
  `AdvisorLlmClient`-backed policy (`createLlmAgentPolicy`) drives the same
  loop with any OpenAI-compatible model. Every step is recorded in the plan's
  audit `trace`.
- **Learned routing** — `LearnedRouterAdvisor` trains a dependency-free ridge
  router on label-free per-series features plus validation evidence
  (`extractRouterFeatures`, `fitLearnedRouter`,
  `buildLearnedRouterSamples`), emits per-series `select`/`blend` decisions and
  serializes to portable JSON (`LearnedRouterModel.toJSON`/`fromJSON`).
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
              │                        │ (LlmForecastAdvisor, AgenticAdvisor,
              │                        │  LearnedRouterAdvisor or custom)
              └───────────┬────────────┘
                          ▼
                    AdvisorPlan (+ optional audit trace)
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
- **Confidence gate** — `minConfidence` (default `0`, disabled) makes groups
  whose selection margin is below the threshold inherit `defaultModel`
  (`mode: 'default'`) for either policy. This curbs per-configuration
  selection overfitting when validation evidence is thin (see
  [Measured results](#measured-results-on-gift-eval)); the default stays `0`
  for backward compatibility and `0.05` is the documented trade-off.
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
  recommend(
    input: AdvisorInput,
    metricOverride?: AdvisorMetric,
    context?: AdvisorRecommendContext,
  ): Promise<AdvisorPlan>;
}

interface AdvisorRecommendContext {
  /** Validation or backtest run aligned with `validationSeries` (never target data). */
  validationRun?: OrchestrationRunResult;
  validationSeries?: readonly OrchestrationSeries[];
}
```

`LlmForecastAdvisor` is the built-in LLM implementation,
`AgenticAdvisor` is the built-in tool-using advisor (see
[Agentic advisor](#agentic-advisor)) and `LearnedRouterAdvisor` is the
built-in learned router (see [Learned router](#learned-router)); the
deterministic `heuristicAdvisorPlan` is used when no advisor is supplied.
Hosts can inject any other learned router, an SLSQP weight optimizer, a rules
engine or a remote service. `createForecastAdvisor` adapts a plain function,
and `AdvisorPlan.source` records `'agentic'` for the agentic advisor,
`'learned'` for the built-in learned router and `'custom'` for host-supplied
plans. When `orchestrateForecasts({ backtest })` runs, the backtest windows
are passed as `AdvisorRecommendContext` so validation-aware advisors (the
agentic advisor) can score candidate plans and run paired bootstrap tests
without ever seeing the target horizon:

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
tests and hosts can inject any fetch-compatible HTTP stack. It supports
`retries` / `retryDelayMs` for transient failures (network errors, timeouts,
HTTP 408/429/5xx; non-retryable 4xx fail fast) and includes a bounded,
key-redacted HTTP error body snippet in failure messages. Protocol failures
such as invalid JSON, missing content or a completion with
`finish_reason: "length"` are non-retryable and reported explicitly, so a
truncated plan is never misreported as malformed JSON; the advisor prompt asks
for a minimal schema with compact JSON (per-decision rationale and confidence
optional) to keep plans within typical token caps.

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

### Live provider validation

`.github/workflows/llm-advisor.yml` is a focused integration workflow that
scores Chronos-3 Tiny and Small on a 97-configuration, 4-window subset (192
validation / 192 holdout windows, context cap 2048), then runs
`scripts/benchmark-advisor.mts --llm` against the selected provider with
repository/organization secrets (never logged or written to reports). Two
providers have returned valid live plans with the minimal JSON schema
(per-decision rationale and confidence are optional):

- **DeepSeek `deepseek-chat`** (run `51567170641`, 90 s timeout, `max_tokens`
  8192): `sources=llm`, 97 `select` decisions (`defaultModel`
  `chronos-3-small`, 66 small / 31 tiny) matching the heuristic plan on all 97
  groups; holdout WQL 0.0478, normMASE 0.6701, MAE 210.25 versus single Tiny
  (0.0482 / 0.6735 / 211.11) and Small (0.0492 / 0.6775 / 232.29). An earlier
  run (`51557892379`) produced the same decisions with the previous schema.
- **Zhipu `glm-4-flash`** (run `51565995623`, 300 s timeout, `max_tokens`
  8192): `sources=llm`, 97 `select` decisions that all choose
  `chronos-3-tiny` (31/97 agreement with the heuristic), scoring WQL 0.0482 /
  normMASE 0.6735 on the holdout half, equal to best-fixed Tiny. Verbose
  per-decision rationales overflowed the completion cap (the client reported
  `finish_reason=length` at both 8192 and 16384 tokens), which motivated the
  minimal schema; `glm-4.5-flash` timed out after 240 s.
- **Heterogeneous candidates** (`models=all`: TimesFM 2.5, Chronos-2 and
  Chronos-3 Tiny/Small; run `51574381530`, DeepSeek `deepseek-chat`, 180 s
  timeout, `max_tokens` 8192): `sources=llm` with 95 `select` decisions and 2
  omitted groups inheriting `defaultModel` `chronos-2`; the plan matches the
  heuristic on all 97 groups and routes across all four candidates (42
  `chronos-3-small`, 22 `chronos-2`, 18 `timesfm-2.5`, 13 `chronos-3-tiny`).
  Holdout WQL 0.0487, normMASE 0.6721, MAE 214.67, versus best-fixed
  `chronos-2` (0.0469 / 0.6871 / 212.40), heuristic blend (0.0472 / 0.6674 /
  211.24), single Small (0.0492 / 0.6775 / 232.29), Tiny (0.0482 / 0.6735 /
  211.11) and TimesFM 2.5 (0.0474 / 0.7029 / 216.13). On heterogeneous
  candidates the LLM therefore does not collapse to the global winner, but on
  this 4-window split it still reproduces the deterministic per-group winner;
  the workflow input `models=all` makes this configuration repeatable.

DeepSeek reproduces the deterministic per-group winner, while `glm-4-flash`
collapses to the global winner, so the deterministic heuristic remains the
default and the LLM advisor's value is on heterogeneous candidate sets rather
than two closely related checkpoints. Transport, prompt, parsing, truncation
diagnostics and fallback are verified end-to-end.

## Agentic advisor

`packages/timesfm-core/src/agentic.ts` generalises the single-shot heuristic and
LLM advisors into a bounded, tool-using recommendation loop. `AgenticAdvisor`
implements the generic `ForecastAdvisor` contract and runs offline on CPU by
default; the tool registry and policy are both injectable.

### Evidence, evaluation and tools

- `buildAgentWindowLosses(run, series, metric)` extracts per-window validation
  losses per model (`AgentWindowLoss` with `seriesId`, `groupId`, `losses`).
  Windows without future labels or with malformed forecasts are skipped exactly
  like `buildAdvisorInput`. `buildAgentEvidence(run, series, metric)` returns
  the aggregate `AdvisorInput` plus those windows (`AgentEvidence.windows`).
- `createAgentPlanEvaluator(run, series, metric)` simulates a candidate plan on
  the validation/backtest run only and returns the objective value, the full
  `MetricSummary` and normalized MASE. It is never called on the target
  horizon.
- An `AgentTool` is `{ name, description, execute(args, context) }`. The
  context exposes `input` (`AgentEvidence`), `metric`, the candidate store and
  an optional evaluator; tools return `{ content, data? }` with bounded text
  for the policy and structured data for programmatic callers. Tools throw
  `ConfigValidationError` on invalid arguments.

`DEFAULT_AGENT_TOOLS` contains five CPU tools:

| Tool                 | Arguments                                                                | Purpose                                                                                                                          |
| -------------------- | ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `model_overview`     | –                                                                        | Overall validation ranking per model and the default (best) model                                                                |
| `list_groups`        | –                                                                        | Group ids with series counts, frequency, history length and volatility                                                           |
| `group_metrics`      | `groupId`                                                                | Per-model metrics, ranking, selection confidence and profile for one group                                                       |
| `bootstrap_margins`  | `samples` (200), `confidence` (0.95), `seed` (1)                         | Paired per-group bootstrap of the group winner minus the default model over validation windows; lists `significantGroups`        |
| `evaluate_candidate` | `policy` (`select`/`blend`), `gate`, `onlyGroups`, `temperature`, `topK` | Registers a candidate plan, evaluates it on the validation run and returns `candidateId`, objective, normMASE, MAE and decisions |

`bootstrap_margins` computes the winner and the default model's per-window
losses on the group's validation windows, resamples them with a deterministic
seeded RNG and marks a group significant when the upper confidence bound of
`winner - default` is below zero. `evaluate_candidate` builds plans with
`heuristicAdvisorPlan` (`policy: 'select'` or `'blend'`, optional `gate` and
`onlyGroups`), rejects invalid policies or unknown groups, and appends a `-2`,
`-3`, … suffix to duplicate candidate ids so every candidate remains
addressable.

### Bounded loop and audit trace

`new AgenticAdvisor(options)` validates its options at construction time
(`maxSteps` default 8, `maxRationaleLength` 500, `maxObservationLength` 4000,
`maxTraceLength` 300, `model` `agentic-v1`, `allowFallback` default `true`,
`fallback` heuristic options, `policy` default `createDeterministicAgentPolicy()`,
`tools` replacing built-ins by name; `submit_plan` is reserved and rejected in
`tools`). Each iteration asks the policy for one `{ tool, arguments }` step:

- `submit_plan` accepts `{ candidateId }` or `{ plan, rationale? }`; a submitted
  `plan` is validated with `parseAdvisorPlan` and stored with
  `source: 'agentic'`. Invalid submissions, unknown tools and tool exceptions
  are recorded as failed observations and the loop continues, so a policy can
  recover within its budget.
- Every call, including the successful `submit_plan`, is recorded in
  `plan.trace` as `{ step, tool, arguments, content, error? }` (content
  truncated to `maxTraceLength`); full observations are passed to the policy
  up to `maxObservationLength`.
- When the budget is exhausted, the policy throws or the loop otherwise fails,
  the advisor falls back to `heuristicAdvisorPlan(input, metric, fallback)`
  with `source: 'heuristic'` and rationale suffix
  `(agentic advisor unavailable: <reason>)`. With `allowFallback: false` it
  throws `AgenticAdvisorError` (`ERROR_CODES.AGENTIC_ADVISOR`).
- `recommend(input, metricOverride?, context?)` derives per-window losses and
  the validation evaluator from `context.validationRun` /
  `context.validationSeries` when the input carries no `windows`; an explicit
  `options.evaluator` wins. Without a validation context the tools still work
  on aggregate evidence, but candidate evaluation is unavailable.

### Deterministic offline policy

`createDeterministicAgentPolicy(options)` is evidence-driven rather than
step-indexed. It calls `model_overview`, then `bootstrap_margins`, then
evaluates each planned candidate exactly once in this order: `select`;
`select` with `gate` (when `gate > 0`); `select` restricted to the bootstrap
`significantGroups` (when non-empty); `blend` (`temperature` default 0.2,
`topK` default 3); `blend` with `gate`. It then submits the candidate with the
lowest validation objective, preferring the earliest registered candidate on
ties. Without an evaluator it prefers the significance-gated candidate, then
the gated candidate, then the baseline selection; with no candidates at all it
submits the heuristic plan with an explanatory rationale.

### LLM policy

`createLlmAgentPolicy(client, options)` drives the same loop with any
`AdvisorLlmClient` (the OpenAI-compatible client, a local server or a test
double). The policy sends the tool catalogue and observation history and
expects one compact JSON action per turn:
`{"tool":"<name>","arguments":{...}}` (fenced JSON is accepted, omitted
`arguments` default to `{}`). Non-JSON or structurally invalid actions throw
`LlmAdvisorError`, which the advisor records as a failed step and continues.
`systemPrompt` (with a `{{tools}}` placeholder) and `buildPrompt` override the
default prompt.

### CLI and benchmark integration

`timesfm orchestrate --advisor agentic` wires `AgenticAdvisor` with the
deterministic policy (`--agentic-gate` default 0.05, `--agentic-max-steps`
default 8, `--agentic-bootstrap-samples` default 200);
`--advisor agentic-llm` wires the same advisor with `createLlmAgentPolicy`
using the configured OpenAI-compatible client. `scripts/benchmark-advisor.mts`
evaluates both with `--agentic` / `--agentic-llm`, `--agentic-gate`,
`--agentic-max-steps`, `--agentic-bootstrap-samples` and `--bootstrap-samples`
for paired config-cluster bootstrap comparisons against `best-fixed` and
`heuristic`.

### Live agentic-LLM validation

`.github/workflows/llm-advisor.yml` exposes an `advisor` input (`llm`,
`agentic`, `agentic-llm`) and was dispatched twice against DeepSeek
`deepseek-chat` on the 97-configuration 4-window subset (192 validation / 192
holdout windows, Chronos-3 Tiny/Small):

- Run `51585859256` (before prompt guidance): the model explored 7 steps,
  recovered from two invalid `evaluate_candidate` calls (an unsupported
  `group_winner` policy and a string `gate`), evaluated only gated candidates
  (`gate` 0.9 and 0.5, both gating all 97 groups) and submitted one of them,
  landing at WQL 0.0482 / normMASE 0.6735 / MAE 211.11 — equal to best-fixed
  Tiny and worse than heuristic selection (0.0478 / 0.6701 / 210.25). The trace
  made the failure mode explicit.
- The default LLM prompt was then extended (commit `cfeaa03`) to document
  valid `evaluate_candidate` argument types, warn that a high gate collapses to
  the default model and require evaluating the baseline `select` candidate
  before `submit_plan`.
- Run `51586882517` (after guidance): the model finished in 5 steps —
  `evaluate_candidate {"policy":"select"}` (validation WQL 0.039463),
  `bootstrap_margins` (44/97 groups significant at 90 %), two gated/restricted
  candidates (validation WQL 0.040348 and 0.039537) and `submit_plan` for the
  baseline `select`. Holdout WQL 0.0478, normMASE 0.6701, MAE 210.25, matching
  the heuristic selection and beating best-fixed Tiny (0.0482 / 0.6735 /
  211.11). The live loop therefore validates transport, tool use, error
  recovery, candidate comparison and submission end-to-end.

## Learned router

`packages/timesfm-core/src/learned-router.ts` implements a dependency-free,
deterministic learned router: one ridge regression per candidate model trained
on label-free per-series features plus validation evidence. The fitted model is
plain JSON, so it can be trained once, stored and re-used in Node, the browser
and the CLI without any ML runtime.

### Features and targets

`extractRouterFeatures(input)` returns a `routerFeatureCount(K)`-length vector
(`48 + 3K` for `K` candidate models) that never touches the forecast target:

- 18 series statistics: mean, standard deviation, coefficient of variation,
  min, max, range, IQR, skewness, excess kurtosis, lag-1/5/10
  autocorrelation, normalized OLS slope, differenced std, mean absolute
  difference, sign-change rate, turning-point rate and `log1p` history length;
- 8 regime-shift statistics over the two history halves: mean shift, std
  ratio, slope shift, lag-1 autocorrelation difference, maximum jump between
  segment means, two-sample Kolmogorov–Smirnov statistic, drawdown ratio and
  energy (mean squared first difference) ratio;
- 5 context features: horizon, history length, horizon/history ratio,
  `log1p` frequency seconds and number of available forecasts;
- 3 profile features: missing fraction, recent-32 shift in std units and
  seasonal autocorrelation at the frequency's seasonal period;
- 6 forecast-agreement features over the candidate point forecasts normalized
  by the history mean/std (resampled divergence, full divergence, ensemble-mean
  spread, per-model level spread, endpoint spread and mean within-forecast
  spread; zero when fewer than two forecasts are finite);
- `5 + 3K` group-evidence features: best/max/std/count/second-best gap of the
  validation metric and, per model, relative gap to the best, rank and winner
  indicator.

`fitLearnedRouter(samples, options)` standardizes features and fits each model
by closed-form Cholesky solve on
`log((loss + 1e-6) / (median_loss + 1e-6))` targets. Non-finite losses are
skipped, negative losses are clamped to zero and zero-variance columns are left
unscaled, so training is deterministic and safe on degenerate splits.
`options.alpha` is the ridge penalty (default 1); `options.models` fixes the
model order (default: sorted union of sample loss keys). The fitted
`LearnedRouterModel` exposes:

- `predict(features)` — predicted relative log loss per model (lower is
  better);
- `choose(features)` — lowest-predicted-loss model, ties resolved by model
  order;
- `weights(features, { temperature = 0.1, topK = 3 })` — normalized top-K
  softmax weights `exp(-(value - best) / temperature)`;
- `toJSON()` / `fromJSON(data)` — strict, validated JSON round-trip
  (`version: 1`, model names, feature count, alpha, means, scales,
  coefficients and intercepts).

`buildLearnedRouterSamples(run, series, metric)` turns a labeled orchestration
run into training samples. Group-level features use leave-one-out aggregates
over the other windows of the same group, so a window's own score never leaks
into its features. `buildAdvisorSeriesEvidence(run, series, modelNames,
groupMetrics, metric)` builds per-series evidence for a new run from a
caller-supplied group metric table (for example validation metrics from an
earlier backtest).

### Advisor integration

`LearnedRouterAdvisor` implements the generic `ForecastAdvisor` contract and
emits one decision per series with `source: 'learned'` and
`model: 'learned-router-v1'`:

```ts
import {
  LearnedRouterAdvisor,
  LearnedRouterModel,
  buildLearnedRouterSamples,
  fitLearnedRouter,
  orchestrateForecasts,
} from '@agentix-e/timesfm-core';

// 1. Train on a labeled backtest run (labels are used only here).
const dataset = buildLearnedRouterSamples(backtestRun, backtestSeries, 'wql');
const fitted = fitLearnedRouter(dataset.samples, {
  alpha: 100,
  models: dataset.modelNames,
});

// 2. Persist / reload the portable JSON (optional).
const model = LearnedRouterModel.fromJSON(JSON.parse(JSON.stringify(fitted)));

// 3. Route new unlabeled series with per-series decisions.
const outcome = await orchestrateForecasts({
  models,
  series: newSeries,
  advisor: new LearnedRouterAdvisor(model, { metric: 'wql', mode: 'select' }),
  backtest: { folds: 2, horizon: 12 }, // group evidence from causal windows
});
```

`LearnedRouterAdvisorOptions` accepts `metric` (`'wql' | 'mase' | 'mae'`,
default `'wql'`), `mode` (`'select'` default, or `'blend'` for top-K
ensembles), `temperature` (default 0.1), `topK` (default 3), `fallback`
(heuristic options) and `allowFallback` (default `true`). Without
`input.series` it falls back to `heuristicAdvisorPlan` and appends
`(learned router unavailable: no series features)` to the rationale; with
`allowFallback: false` it throws `ConfigValidationError`.

`resolveAdvisorDecision(plan, groupId, seriesId?)` resolves decisions in the
order series → group → global: a decision for `seriesId` wins, otherwise the
group decision (`seriesId` omitted), otherwise the global decision
(`groupId: null`). `applyAdvisorPlan` passes each series id, so one plan can
mix group-level and series-level routing. `orchestrateForecasts({ backtest })`
combines the backtest's group-level evidence with series features extracted
from the production run, so a learned router can use the backtest for group
evidence while still emitting per-series decisions for the requested series.

`scripts/benchmark-advisor.mts --learned-router` evaluates the built-in
learned router end to end: it trains on validation windows with
`--learned-alpha auto` (5-fold grouped cross-validation over the
`[0.1, 1, 10, 100, 1000]` grid by default, or a fixed number) and scores
holdout windows with `--learned-mode select|blend`, `--learned-temperature`
and `--learned-top-k`.

## Measured results on GIFT-Eval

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
| Heuristic selection, gate=0.05 (WQL)         |      0.0682 |           0.6804 |      761.00 |        97 |
| Heuristic blend, gate=0.05 (WQL, T=0.2 K=3)  |      0.0681 |           0.6809 |      761.60 |        97 |
| Heuristic selection, gate=0.08 (MASE)        |      0.0682 |       **0.6791** |  **761.19** |        97 |
| Heuristic blend, gate=0.08 (MASE, T=0.2 K=3) |      0.0682 |           0.6800 |      761.68 |        97 |
| Learned router (WQL, select, alpha=1000)     |      0.0707 |           0.6811 |      851.52 |      2068 |
| Learned router (MASE, select, alpha=100)     |      0.0736 |           0.6843 |      933.61 |      2068 |
| Agentic deterministic (WQL, gate=0.05)       |      0.0685 |           0.6885 |      767.34 |        97 |
| Agentic deterministic (MASE, gate=0.05)      |      0.0691 |           0.6819 |      767.34 |        97 |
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

The confidence gate (`--heuristic-min-confidence`) recovers most of the
selection overfitting. On the WQL objective a `0.05` gate makes 80 of 97
groups inherit the default model and improves every holdout metric over both
Small and ungated selection: WQL 0.0682, normMASE 0.6804, MAE 761.00
(blend: 0.0681 / 0.6809 / 761.60). On the MASE objective a `0.08` gate makes
88 of 97 groups inherit the default and reaches normMASE 0.6791, WQL 0.0682,
MAE 761.19. Paired config-cluster bootstrap (2000 resamples) gives a
normalized-MASE delta of -0.0010 (95% CI [-0.0121, +0.0102], P(better) 0.56)
versus Small and -0.0081 (P(better) 0.99) versus ungated selection for the WQL
gate, so the gain over Small is not statistically established; an inner
validation split (half the validation windows for evidence, the other half for
threshold choice) selected 0.15–0.2 and did not consistently beat Small on
holdout (WQL-objective normMASE 0.6847, MASE-objective 0.6803). The gate is
therefore an opt-in option with `minConfidence: 0` as the default and `0.05`
as the documented trade-off.

#### Confidence-gate stability across validation splits

`scripts/benchmark-gate-stability.mts` repeats the gate experiment on many
deterministic splits of the same 97 × 50 cache: validation fractions
0.2/0.3/0.5/0.7/0.8 per configuration (`max(1, min(n-1, round(n·fraction)))`
windows per configuration), five random stratified seeds per fraction and a
gate sweep of `0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2` (precomputed per-window
scores; plans derived from validation evidence only). The full tables are
reproduced in `docs/benchmark/GIFT-EVAL.md`; key observations:

- At the smallest validation fraction (0.2, 828 validation / 3317 holdout
  windows) every positive gate hurts normalized MASE on the WQL objective
  (Δ +0.0018 to +0.0050 versus Small, gate 0: +0.0005) and on the MASE
  objective (Δ +0.0014 to +0.0031, gate 0: +0.0015): thin validation evidence
  makes the margin threshold gate away genuine winners.
- For fractions 0.3–0.8, gates of 0.05–0.08 usually match or slightly improve
  normalized MASE and reduce WQL/MAE relative to gate 0, but the effect
  fluctuates with the split: on the WQL objective the 5-seed mean Δ normMASE
  versus Small is -0.0020 to -0.0034 at fraction 0.5 (0.05–0.08), -0.0011 to
  -0.0025 at 0.7 and -0.0001 to -0.0034 at 0.8, while the MASE objective is
  consistently negative (-0.0048 to -0.0044 at 0.5). Win rates over five seeds
  range from 20 % to 100 % per cell, and gates of 0.15–0.2 gate 94–97 % of
  groups and collapse to the default model (effect 0).
- On the primary random 50/50 split (25 validation windows per configuration,
  seed 0; 2000 paired config-cluster resamples) no gate separates from Small:
  WQL objective gate 0.05 Δ normMASE -0.0001 (95 % CI [-0.0117, +0.0100],
  P(better) 0.494), Δ WQL -0.0011 ([-0.0029, +0.0000], P 0.964); gate 0.08
  Δ normMASE -0.0035 ([-0.0115, +0.0005], P 0.630), Δ WQL -0.0001 (P 0.952).
  MASE objective gate 0.02 Δ normMASE -0.0037 ([-0.0153, +0.0068], P 0.754)
  and Δ WQL -0.0017 ([-0.0040, -0.0001], P 0.983); gate 0.05 Δ normMASE
  -0.0033 ([-0.0147, +0.0067], P 0.733), Δ WQL -0.0011 (P 0.957); the ungated
  baseline (gate 0) is -0.0048 (P 0.794) on the MASE objective and +0.0015
  (P 0.382) on the WQL objective.
- The random stratified primary split differs from the alternating split used
  by `benchmark-advisor.mts` (gate 0.05 Δ normMASE -0.0010, P 0.56), and both
  agree that the gate's gain is small and not statistically established.

The default therefore stays `minConfidence: 0`. The gate remains an opt-in
trade-off for hosts with at least ~12–15 validation windows per group and a
preference for lower MAE/WQL; `0.05` is the documented setting. Because the
effect is split-dependent, hosts with thin or uncertain validation evidence
should keep the ungated default or select the threshold on an inner split.

The agentic advisor (`--agentic`, deterministic policy, gate 0.05, 12-step
budget) was evaluated on the same 25/25 split and reproduces the heuristic
selection on both objectives after an 8-step audit trace
(`model_overview`, `bootstrap_margins`, five `evaluate_candidate` calls and
`submit_plan`):

- WQL objective: bootstrap screening flags 12/97 significant groups; the
  validation WQL of the five candidates is `select` 0.062015, `blend`
  0.062400, `select+gate` 0.062959, `blend+gate` 0.063139 and
  `select+groups` 0.063759, so the loop submits `select`; holdout WQL 0.0685,
  normMASE 0.6885, MAE 767.34 (97 decisions), identical to heuristic
  selection. Paired bootstrap versus best-fixed: Δ normMASE +0.0070
  ([-0.0067, +0.0209], P 0.148), Δ WQL -0.0033 ([-0.0080, +0.0002], P 0.970).
- MASE objective: 14/97 significant groups; `select` wins on validation
  (`mase` 1.159937, normMASE 0.6478) and reaches holdout WQL 0.0691,
  normMASE 0.6819, MAE 767.34 (97 decisions), identical to heuristic
  selection. Paired bootstrap versus best-fixed: Δ normMASE +0.0004
  ([-0.0124, +0.0123], P 0.477), Δ WQL -0.0016 ([-0.0037, +0.0001], P 0.966).

On this split validation WQL slightly prefers `select` over `blend` while the
holdout prefers `blend` (0.0677 vs 0.0685); the reversal is within noise, so
the deterministic selection criterion is unchanged and the agentic layer is
accepted as an auditable, injectable loop that reproduces the heuristic
baseline rather than as a free holdout gain. The live `--agentic-llm` path
uses the same tools and trace with an LLM policy; provider credentials are
only available in CI, where `.github/workflows/llm-advisor.yml` exposes an
`advisor` input (`llm`, `agentic` or `agentic-llm`).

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

### Learned router on the 50-window split

The built-in ridge router (`--learned-router`, 60 features, 2068 per-series
decisions) was evaluated on the same 25/25 split, with its ridge penalty
chosen by 5-fold grouped cross-validation on the validation half. It does not
beat the best fixed model:

- trained on the WQL objective (`alpha=1000`) it reaches holdout normMASE
  0.6811 (0.0004 below Small) but WQL 0.0707 and MAE 851.52; selections are
  Small 1490, Chronos-2 254, TimesFM 2.5 146, Mini 143, Tiny 35;
- trained on the MASE objective (`alpha=100`) it reaches 0.6843 / 0.0736 /
  933.61; selections are Small 1015, Chronos-2 514, Mini 310, TimesFM 2.5
  146, Tiny 83.

Giving the router per-series freedom therefore overfits 25-window validation
evidence: the series features are weakly predictive and the group-level
heuristic's implicit "default to Small" prior is stronger than the learned
correction. Offline experiments with the same features confirm the ceiling:
on the 155-feature research set, ridge on log relative loss reached 0.6802
(WQL objective) / 0.6828 (MASE objective), compact 60-feature ridge 0.6812 /
0.6849 and group-only ridge 0.6835 / 0.6845; gradient-boosted trees
(`XGBRegressor`, grouped-CV tuned) reached 0.6779 / WQL 0.0668 / MAE 761.81 on
the WQL objective and 0.6798 / 0.0683 / 764.84 on the MASE objective, with
paired bootstrap intervals still crossing zero against Small (WQL objective:
delta -0.0035, 95% interval [-0.0123, +0.0015], P(better) 0.771; MASE
objective: delta -0.0016, 95% interval [-0.0047, +0.0007], P(better) 0.873).
Scikit-learn gradient boosting reproduced 0.6799–0.6861 across objectives.
Confidence gating — falling back to the group heuristic when the predicted
margin between the top two models is below a threshold — did not resolve this:
the best gated variant reached 0.6790–0.6795 normMASE on the MASE objective
(delta -0.0021 vs Small, 95% interval [-0.0131, +0.0081], P(better) 0.64) but
degraded WQL and MAE (0.0728–0.0729 / 928–934), and no gate beat Small on
normalized MASE on the WQL objective.
The earlier 10-window pilot (155 series features + 20 validation features,
five-seed XGBoost 0.6478–0.6523 vs Small 0.6560) also had a bootstrap interval
crossing zero (delta -0.0084, 95% interval [-0.0170, +0.0002], P(better)
0.973). The library therefore ships the trainable, serializable
`LearnedRouterModel` / `LearnedRouterAdvisor` and the
`buildLearnedRouterSamples` pipeline, keeps `heuristicAdvisorPlan` as the
default, and does **not** ship pre-fitted router weights: a host with a
stronger trainer or more labeled windows can train and inject its own router
through `ForecastAdvisor`.

## Relation to public systems

- **TSRouter / TIMEHEDGE** route or hedge among model forecasts online. The
  heuristic and LLM advisor implement offline group routing based on validation
  evidence, the built-in ridge `LearnedRouterAdvisor` adds label-free
  per-series routing, and `AdaptiveEnsemble` in `ensemble.ts` remains the
  online Hedge (multiplicative weights) component.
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
  and per-config oracle (0.6634, 2.65 % relative) sit inside that bound.
  `AgenticAdvisor` mirrors the ReAct tool loop of the agentic leaders on CPU
  (evidence tools, paired bootstrap screening, candidate evaluation on a
  validation run and an audit trace) but remains bounded by the same frozen
  candidates; closing the 0.6046–0.62 gap needs stronger/fine-tuned experts or
  external tools, which hosts can plug in through `AgentTool` and
  `ForecastAdvisor`. **TW3Cast** (best non-agentic entry) freezes a
  training-split routing table over lightly fine-tuned experts, which is the
  natural next step once a host has fine-tuned candidates (inject via
  `ForecastAdvisor`).

## CLI

`@agentix-e/timesfm-cli` exposes the same pipeline as `timesfm orchestrate`:

```bash
# Heuristic routing with a confidence gate across TimesFM, Chronos-2 and Chronos-3
timesfm orchestrate --horizon 24 --models timesfm,chronos2,chronos3 \
  --timesfm-model ./models/timesfm-2.5.onnx \
  --chronos2-model ./models/chronos-2.onnx \
  --chronos3-model ./models/chronos-3-small.onnx \
  --metric wql --heuristic-min-confidence 0.05 \
  --output forecasts.json data.csv

# Serialized learned router with per-series blending
timesfm orchestrate --horizon 24 --models timesfm,chronos2 \
  --advisor learned --router-model router.json \
  --learned-mode blend --learned-temperature 0.1 --learned-top-k 3 data.csv

# LLM advisor (OpenAI-compatible endpoint, credentials from the environment)
TIMESFM_LLM_BASE_URL=https://api.deepseek.com/v1 \
TIMESFM_LLM_MODEL=deepseek-chat \
TIMESFM_LLM_API_KEY=... \
timesfm orchestrate --horizon 24 --models timesfm,chronos2 --advisor llm data.csv

# Deterministic tool-using agentic advisor (CPU, auditable trace)
timesfm orchestrate --horizon 24 --models timesfm,chronos2,chronos3 \
  --advisor agentic --agentic-gate 0.05 --agentic-max-steps 8 \
  --agentic-bootstrap-samples 200 data.csv

# Agentic advisor with an LLM policy on the same tool loop
TIMESFM_LLM_BASE_URL=https://api.deepseek.com/v1 \
TIMESFM_LLM_MODEL=deepseek-chat \
TIMESFM_LLM_API_KEY=... \
timesfm orchestrate --horizon 24 --models timesfm,chronos2,chronos3 \
  --advisor agentic-llm --agentic-max-steps 12 data.csv
```

`orchestrateCSV()` parses the CSV once (`date` column plus numeric value
columns), removes trailing gaps, builds one `OrchestrationSeries` per value
column (shared group `--group`, frequency `--frequency`), loads the requested
backends, runs a causal rolling-origin backtest by default (`--backtest-folds`,
disable with `--no-backtest`), derives the plan through the selected advisor
and writes JSON (`plan`, per-series `model`/`weights`/`confidence`/`rationale`,
`point_forecast`, `q10`..`q90`, `models_summary`, `errors`, `backtest`) or CSV
(`series_id,horizon_step,model,point_forecast,q10,q50,q90`). Every loaded model
is disposed even when a factory or the pipeline throws, and `--concurrency`
controls parallel forecast jobs. Heuristic policy, temperature, top-K and
confidence gate are exposed as `--heuristic-policy`, `--heuristic-temperature`,
`--heuristic-top-k` and `--heuristic-min-confidence`; the agentic advisor is
selected with `--advisor agentic` or `--advisor agentic-llm` and tuned with
`--agentic-gate`, `--agentic-max-steps` and `--agentic-bootstrap-samples`.
The JSON plan includes the agentic `trace` when the advisor produced one. See
`packages/timesfm-cli/README.md` for the full option table.

## Limitations

- Evidence needs a historical backtest: either labeled future windows,
  rolling-origin windows cut by the host, or the built-in `backtest` option
  (which doubles inference cost because models are run on both the backtest
  windows and the requested series). The cost of adaptation is therefore one
  extra pass over the history tail; a saved plan can be reused across new
  series by group id.
- The heuristic and LLM advisors select or blend among the supplied models
  without training; `LearnedRouterAdvisor` trains ridge coefficients from
  labeled backtest windows via `fitLearnedRouter` / `buildLearnedRouterSamples`
  and ships no pre-fitted weights, so a host must provide its own training
  history (or use the `backtest` option for group evidence).
- CPU concurrency defaults to 1; raise it only when models have enough memory
  headroom (ONNX Runtime sessions can use gigabytes each).
- The LLM advisor adds network latency and nondeterminism when enabled;
  temperature 0 and JSON mode improve stability, but the deterministic heuristic
  remains the reproducible baseline.
- Per-(configuration, model) point/quantile shift calibration fitted on the 25
  validation windows was evaluated as a CPU proxy for TW3Cast-style specialists
  and degraded holdout normalized MASE (Chronos-3 Small 0.6815 → 0.7183,
  paired config-cluster bootstrap 95 % CI [+0.0189, +0.1488]) with unchanged
  WQL and only a 6-point MAE improvement; gated selection over raw forecasts
  (0.6847–0.6907) also trails best-fixed Small. It is not shipped; see
  `docs/benchmark/GIFT-EVAL.md`.

## Tests

`packages/timesfm-core/test/orchestration.test.ts` (89 tests) covers every
exported function, validation path, HTTP error/timeout path, prompt
sanitization, response parser branch, custom advisor injection, function
adapter, prompt/parser hooks, rolling-origin splitting, self-backtest evidence,
ensemble member failure isolation and fallback mode (including a blended
fallback), prototype-safe `__proto__` model names and linear-time base-URL
normalization with 100% statement,
branch, function and line coverage for `orchestration.ts`;
`packages/timesfm-core/test/agentic.test.ts` (40 tests) covers window losses,
agent evidence, the validation evaluator, all five built-in tools (argument
validation, missing windows, deterministic seeds, unavailable bootstrap data),
the deterministic policy ladder, tie-breaking and no-evaluator fallback, the
LLM policy (fenced JSON, omitted arguments, prompt overrides, invalid actions),
`AgenticAdvisor` construction validation, end-to-end loops, traces, custom and
failing tools, invalid `submit_plan` retries, truncation, metric precedence,
duplicate candidate ids, partial validation contexts and pipeline context
forwarding with 100% statement, branch, function and line coverage for
`agentic.ts`.
`packages/timesfm-core/test/learned-router.test.ts` (39 tests) covers feature
extraction, ridge fitting, JSON validation, per-series decisions, series/group
precedence, leave-one-out sample construction and end-to-end orchestration with
100% statement, branch, function and line coverage for `learned-router.ts`; the
97-configuration catalogue has 9 additional tests.
`packages/timesfm-cli/test/orchestrate.test.ts` (28 tests) and
`orchestrate-factories.test.ts` (7 tests) cover the CLI orchestration flow
(JSON/CSV output, stdout, learned select/blend, injected and OpenAI-compatible
LLM advisors with fallback, agentic and agentic-llm advisors, option
validation, failure isolation, disposal on error) and the default backend
factories (TimesFM, Chronos-2, Chronos-3 output conversion, context truncation
and disposal) with 100% statement/function/line and >96% branch coverage for
`orchestrate.ts`.
