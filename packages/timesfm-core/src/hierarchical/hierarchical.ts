/**
 * Hierarchical forecast reconciliation entry point.
 *
 * Forecasts every node independently with TimesFM, then reconciles
 * the stacked base forecasts across the hierarchy using the selected
 * strategy (MinT by default).
 *
 * Usage:
 * ```typescript
 * import { TimesFMModel, createForecastConfig } from '@agentix-e/timesfm-core';
 * import { reconcileForecast } from '@agentix-e/timesfm-core';
 *
 * const model = await TimesFMModel.fromPretrained({ modelPath });
 * model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 128 }));
 *
 * const result = await reconcileForecast(model, {
 *   hierarchy: {
 *     nodes: [
 *       { id: 'total', parentId: null },
 *       { id: 'west',  parentId: 'total' },
 *       { id: 'east',  parentId: 'total' },
 *       { id: 's1',    parentId: 'west' },
 *       { id: 's2',    parentId: 'west' },
 *       { id: 's3',    parentId: 'east' },
 *       { id: 's4',    parentId: 'east' },
 *     ],
 *   },
 *   inputs: {
 *     total: totalSeries,
 *     west: westSeries,
 *     east: eastSeries,
 *     s1: store1Series,
 *     s2: store2Series,
 *     s3: store3Series,
 *     s4: store4Series,
 *   },
 *   horizon: 24,
 *   reconcile: { strategy: 'mint' },
 * });
 *
 * // result.reconciled.total.pointForecast — coherent aggregate
 * // result.reconciled.s1.pointForecast — reconciled bottom-level
 * ```
 *
 * @module hierarchical
 */

import { HierarchyValidationError } from '../errors.js';
import type { TimesFMModel } from '../model.js';
import type { ForecastOutput } from '../types.js';
import type { HierarchicalForecastOutput, HierarchicalForecastParams } from './types.js';
import { buildSummingMatrix } from './summing-matrix.js';
import { reconcileBaseForecasts } from './reconciliation.js';

/**
 * Forecast every node independently with TimesFM, then reconcile the
 * stacked base forecasts across the hierarchy.
 *
 * Steps:
 *   1. Validate the hierarchy structure.
 *   2. Build the summing matrix S.
 *   3. Call {@link TimesFMModel.forecast} once for all nodes (batched).
 *   4. Reconcile via the chosen strategy (MinT by default).
 *   5. Reconstruct per-node quantile forecasts from the reconciled
 *      point forecast by shifting the base quantile distribution
 *      (additive adjustment: preserves ordering and handles negative
 *      or near-zero base values without distorting spreads).
 *
 * @param model  A compiled TimesFMModel instance.
 * @param params Forecast parameters including hierarchy definition,
 *               per-node input series, and horizon.
 *
 * @returns A {@link HierarchicalForecastOutput} with per-node reconciled
 *          forecasts and the top-level (unreconciled) raw model output
 *          for backward compatibility.
 *
 * @throws {Error} if the hierarchy is invalid or any node is missing
 *                 from the inputs map.
 */
export async function reconcileForecast(
  model: TimesFMModel,
  params: HierarchicalForecastParams,
): Promise<HierarchicalForecastOutput> {
  const { hierarchy, inputs, horizon, reconcile: recOptions } = params;

  // 1. Validate & build summing matrix
  const summing = buildSummingMatrix(hierarchy);
  const { allNodeIds } = summing;

  // 2. Validate all nodes have input series
  for (const id of allNodeIds) {
    if (!inputs[id]) {
      throw new HierarchyValidationError(
        `Node "${id}" is missing from the inputs map. ` +
          `All ${allNodeIds.length} nodes in the hierarchy must have input data.`,
      );
    }
  }

  // 3. Batch-forecast all nodes via TimesFM
  const inputList: Float32Array[] = [];
  const inputKeys: string[] = [];

  for (const id of allNodeIds) {
    inputList.push(inputs[id]!);
    inputKeys.push(id);
  }

  const rawOutput: ForecastOutput = await model.forecast(horizon, inputList);

  // 4. Extract per-node base forecasts from raw output
  const baseForecasts: Record<string, Float32Array> = {};
  for (let i = 0; i < inputKeys.length; i++) {
    baseForecasts[inputKeys[i]!] = rawOutput.pointForecast[i]!;
  }

  // 5. Reconcile
  const { reconciled: reconciledPoint } = reconcileBaseForecasts(
    summing,
    baseForecasts,
    recOptions,
  );

  // 6. Reconstruct per-node quantile forecasts by shifting each base
  //    quantile forecast by the point reconciliation delta:
  //      quantile_new[q][h] = baseQ[q][h] + (reconciled[h] - basePoint[h])
  //    A constant shift preserves the quantile ordering (monotonicity) and is
  //    well-defined for negative or near-zero base values. Because the model's
  //    point forecast is the median quantile, the shifted median matches the
  //    reconciled point forecast exactly.
  const reconciled: HierarchicalForecastOutput['reconciled'] = {};

  for (let i = 0; i < allNodeIds.length; i++) {
    const id = allNodeIds[i]!;
    const basePoint = baseForecasts[id]!;
    const baseQuantile = rawOutput.quantileForecast[i]!;
    const reconcPoint = reconciledPoint[id]!;

    const adjustedQuantile: Float32Array[] = [];
    for (let q = 0; q < baseQuantile.length; q++) {
      const adjQ = new Float32Array(horizon);
      const baseQ = baseQuantile[q]!;
      for (let h = 0; h < horizon; h++) {
        adjQ[h] = baseQ[h]! + (reconcPoint[h]! - basePoint[h]!);
      }
      adjustedQuantile.push(adjQ);
    }

    reconciled[id] = {
      pointForecast: reconcPoint,
      quantileForecast: adjustedQuantile,
    };
  }

  return {
    pointForecast: rawOutput.pointForecast,
    quantileForecast: rawOutput.quantileForecast,
    backcast: rawOutput.backcast,
    reconciled,
  } satisfies HierarchicalForecastOutput;
}
