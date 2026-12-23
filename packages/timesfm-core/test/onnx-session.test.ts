import { describe, it, expect } from 'vitest';
import { InferenceError } from '../src/errors.ts';
import { wrapOrtSession, type OrtRuntimeLike } from '../src/onnx-session.ts';

interface TensorCall {
  type: string;
  data: unknown;
  dims: readonly number[] | undefined;
}

function makeOrt(outputs: Record<string, unknown> = {}) {
  const created: TensorCall[] = [];
  class Tensor {
    constructor(type: string, data: unknown, dims?: readonly number[]) {
      created.push({ type, data, dims });
    }
  }
  const ort = {
    Tensor,
    InferenceSession: {
      create: async () => ({
        inputNames: ['context'],
        outputNames: ['quantile_preds'],
        run: async () => outputs,
      }),
    },
  } as unknown as OrtRuntimeLike;
  return { ort, created };
}

function makeSession(
  overrides: {
    inputNames?: readonly string[];
    outputNames?: readonly string[];
    outputs?: Record<string, unknown>;
    release?: () => Promise<void>;
  } = {},
) {
  return {
    inputNames: overrides.inputNames ?? ['context'],
    outputNames: overrides.outputNames ?? ['quantile_preds'],
    run: async () => overrides.outputs ?? {},
    ...(overrides.release ? { release: overrides.release } : {}),
  };
}

describe('onnx-session abstraction', () => {
  it('exposes session names and wraps tensor feeds and outputs', async () => {
    const { ort, created } = makeOrt();
    const outputData = new Float32Array([1, 2, 3]);
    const session = wrapOrtSession(
      ort,
      makeSession({
        outputs: {
          quantile_preds: { data: outputData, dims: [1, 3] },
          indices: { data: new BigInt64Array([7n]), dims: Uint32Array.from([1]) },
        },
      }),
    );
    expect(session.inputNames).toEqual(['context']);
    expect(session.outputNames).toEqual(['quantile_preds']);
    const feeds = {
      context: {
        type: 'float32' as const,
        data: new Float32Array([1, 2]),
        dims: [1, 2],
      },
      group_ids: { type: 'int64' as const, data: new BigInt64Array([2n]), dims: [1] },
    };
    const outputs = await session.run(feeds);
    expect(created).toHaveLength(2);
    expect(created[0]).toEqual({ type: 'float32', data: feeds.context.data, dims: [1, 2] });
    expect(created[1]).toEqual({ type: 'int64', data: feeds.group_ids.data, dims: [1] });
    expect(outputs.quantile_preds).toEqual({
      type: 'float32',
      data: outputData,
      dims: [1, 3],
    });
    expect(outputs.indices).toEqual({
      type: 'int64',
      data: new BigInt64Array([7n]),
      dims: [1],
    });
  });

  it('rejects outputs with unsupported tensor data types', async () => {
    const { ort } = makeOrt();
    const session = wrapOrtSession(
      ort,
      makeSession({ outputs: { quantile_preds: { data: new Int32Array([1]), dims: [1] } } }),
    );
    const feeds = {
      context: {
        type: 'float32' as const,
        data: new Float32Array([1]),
        dims: [1, 1],
      },
    };
    await expect(session.run(feeds)).rejects.toThrow(
      'ONNX output "quantile_preds" has unsupported tensor data type.',
    );
  });

  it('tolerates outputs without dims and runtimes without Tensor', async () => {
    const feeds = {
      context: {
        type: 'float32' as const,
        data: new Float32Array([1]),
        dims: [1, 1],
      },
    };
    const withoutTensor = wrapOrtSession(
      {},
      makeSession({ outputs: { quantile_preds: { data: new Float32Array([4]) } } }),
    );
    await expect(withoutTensor.run(feeds)).rejects.toThrow(InferenceError);
    await expect(withoutTensor.run(feeds)).rejects.toThrow(
      'ONNX runtime does not expose a Tensor constructor.',
    );

    const { ort } = makeOrt();
    const withoutDims = wrapOrtSession(
      ort,
      makeSession({ outputs: { quantile_preds: { data: new Float32Array([4]) } } }),
    );
    const outputs = await withoutDims.run(feeds);
    expect(outputs.quantile_preds).toEqual({
      type: 'float32',
      data: new Float32Array([4]),
      dims: [],
    });
  });

  it('forwards release when available and otherwise resolves', async () => {
    const { ort } = makeOrt();
    let released = 0;
    const withRelease = wrapOrtSession(
      ort,
      makeSession({
        release: async () => {
          released++;
        },
      }),
    );
    await withRelease.release!();
    expect(released).toBe(1);

    const withoutRelease = wrapOrtSession(ort, makeSession());
    await expect(withoutRelease.release!()).resolves.toBeUndefined();
  });
});
