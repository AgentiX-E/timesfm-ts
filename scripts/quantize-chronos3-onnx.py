#!/usr/bin/env python3
"""Convert a float16 Chronos-3 ONNX graph into a CPU-friendly fp32 or int8 graph.

The exporter (`scripts/export-chronos3-onnx.py --dtype float16`) writes
float16 weights so that the 3.0 GB Chronos-3 Large checkpoint can be exported
inside an 8 GB host, but ONNX Runtime's CPU execution provider has no fp16
MatMul kernel (`CastLike` has no CPU kernel either), so the raw fp16 graph
fails at run time with `Could not find an implementation for CastLike`.

This script rewrites the graph in a streaming fashion (one tensor at a time,
so peak memory stays close to the size of a single weight matrix):

  1. Every float16 initializer, intermediate tensor type and `Cast(to=FP16)`
     attribute is promoted to float32.  With `--fp32-only` this is the entire
     transformation and is numerically exact (Tiny max abs diff = 0.0 against
     the native fp32 export).
  2. With quantization enabled (default), weights consumed by `MatMul` (through
     a `Transpose [1, 0]`) or `Gemm` are quantized per output channel to int8:

         DynamicQuantizeLinear(A) -> (q_a, s_a, zp_a)
         MatMulInteger(q_a, W_q^T, zp_a) -> int32
         Cast -> Mul(per-column W scale) -> Mul(s_a)

     The weight matrix is stored transposed `[in, out]` int8 plus one fp32
     scale per output column; zero rows keep a unit scale.  Quantization error
     measured on GIFT-Eval windows is small (Small: 0.45 % relative mean error,
     max abs 0.035; see `docs/benchmark/GIFT-EVAL.md`).

Usage (requires `pip install onnx numpy onnxruntime`):

    python3 scripts/quantize-chronos3-onnx.py \
        --input models/chronos-3-large-fp16.onnx \
        --output models/chronos-3-large-int8.onnx

    # float32 promotion without int8 quantization
    python3 scripts/quantize-chronos3-onnx.py \
        --input models/chronos-3-small-fp16.onnx \
        --output models/chronos-3-small-fp32.onnx --fp32-only
"""

from __future__ import annotations

import argparse
import mmap
import os
import sys
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError as error:  # pragma: no cover - dependency guidance
    print(
        "Missing dependency: install onnx and numpy "
        f"(`pip install onnx numpy`). Original error: {error}",
        file=sys.stderr,
    )
    raise SystemExit(1)

FLOAT16 = TensorProto.FLOAT16
FLOAT = TensorProto.FLOAT
INT8 = TensorProto.INT8
UINT8 = TensorProto.UINT8
INT32 = TensorProto.INT32

QUANT_MIN = -127
QUANT_MAX = 127
DEAD_NODE_OPS = ("Transpose", "Reshape", "Cast", "Identity")


def read_external_tensor(init, cache: List[Optional[object]], base_dir: str) -> bytes:
    """Read the raw bytes of an initializer, memory-mapping external data."""
    if init.data_location != TensorProto.EXTERNAL:
        return init.raw_data
    location = None
    offset = 0
    length = None
    for entry in init.external_data:
        if entry.key == "location":
            location = entry.value
        elif entry.key == "offset":
            offset = int(entry.value)
        elif entry.key == "length":
            length = int(entry.value)
    if location is None:
        raise RuntimeError(f"missing external location for {init.name}")
    path = os.path.join(base_dir, location)
    if cache[0] is None or cache[1] != path:
        handle = open(path, "rb")
        cache[0] = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        cache[1] = path
    mapping = cache[0]
    return bytes(mapping[offset : offset + length]) if length is not None else bytes(mapping[offset:])


def tensor_numpy(init, cache, base_dir: str) -> np.ndarray:
    """Decode an initializer into a numpy array (fp16/fp32/int8/uint8)."""
    raw = read_external_tensor(init, cache, base_dir)
    dtypes = {
        FLOAT16: np.float16,
        FLOAT: np.float32,
        INT8: np.int8,
        UINT8: np.uint8,
    }
    try:
        dtype = dtypes[init.data_type]
    except KeyError as error:
        raise RuntimeError(f"unsupported dtype {init.data_type} for {init.name}") from error
    return np.frombuffer(raw, dtype=dtype).reshape(list(init.dims))


class ExternalWriter:
    """Append raw tensors to one external-data file and return their metadata."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.handle = open(path, "wb")
        self.offset = 0

    def add(self, name: str, array: np.ndarray, data_type: int) -> onnx.TensorProto:
        raw = np.ascontiguousarray(array).tobytes()
        offset = self.offset
        self.handle.write(raw)
        self.offset += len(raw)
        tensor = TensorProto()
        tensor.name = name
        tensor.data_type = data_type
        tensor.dims.extend(list(array.shape))
        tensor.data_location = TensorProto.EXTERNAL
        entries = (
            ("location", os.path.basename(self.path)),
            ("offset", str(offset)),
            ("length", str(len(raw))),
        )
        for key, value in entries:
            entry = onnx.StringStringEntryProto()
            entry.key = key
            entry.value = value
            tensor.external_data.append(entry)
        return tensor

    def close(self) -> None:
        self.handle.close()


def quantize_weight(weight: np.ndarray, name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize a `[out, in]` weight to int8 `[in, out]` with per-column scales.

    The returned transposed matrix is the second operand expected by
    `MatMulInteger`; each output channel gets one fp32 scale
    `max(|row|) / 127`.  All-zero rows use a unit scale so division is safe.
    """
    matrix = weight.astype(np.float32)
    if matrix.ndim != 2:
        raise RuntimeError(f"expected 2D weight for {name}, got {matrix.shape}")
    max_abs = np.max(np.abs(matrix), axis=1)
    scale = max_abs / float(QUANT_MAX)
    scale = np.where(scale == 0, np.float32(1.0), scale).astype(np.float32)
    quantized = np.rint(matrix / scale[:, None]).clip(QUANT_MIN, QUANT_MAX).astype(np.int8)
    return np.ascontiguousarray(quantized.T), scale


def transpose_weight_name(node, producer, initializers) -> Optional[object]:
    """Return the `Transpose [1, 0]` node feeding a MatMul weight, if any."""
    if node.op_type != "MatMul" or len(node.input) < 2:
        return None
    transpose = producer.get(node.input[1])
    if transpose is None or transpose.op_type != "Transpose" or len(transpose.input) != 1:
        return None
    weight = initializers.get(transpose.input[0])
    if weight is None or weight.data_type != FLOAT16:
        return None
    permutation = None
    for attribute in transpose.attribute:
        if attribute.name == "perm":
            permutation = list(helper.get_attribute_value(attribute))
    if permutation != [1, 0]:
        return None
    return transpose


def convert_graph(source: str, destination: str, quantize: bool) -> None:
    """Rewrite a fp16 Chronos-3 ONNX graph into fp32 (optionally int8)."""
    source_path = os.path.abspath(source)
    destination_path = os.path.abspath(destination)
    model = onnx.load(source_path, load_external_data=False)
    graph = model.graph
    base_dir = os.path.dirname(source_path)
    cache: List[Optional[object]] = [None, None]

    producer: Dict[str, object] = {}
    for node in graph.node:
        for output in node.output:
            producer[output] = node
    initializers = {init.name: init for init in graph.initializer}

    quantized_cache: Dict[str, Tuple[str, str]] = {}
    new_initializers: List[onnx.TensorProto] = []
    writer = ExternalWriter(destination_path + ".data")
    removed_transposes = set()
    node_counter = 0

    def next_base(prefix: str, fallback: str) -> str:
        nonlocal node_counter
        node_counter += 1
        return prefix or f"{fallback}_{node_counter}"

    def ensure_quantized(weight_name: str) -> Tuple[str, str]:
        cached = quantized_cache.get(weight_name)
        if cached is not None:
            return cached
        weight = tensor_numpy(initializers[weight_name], cache, base_dir)
        quantized, scale = quantize_weight(weight, weight_name)
        quantized_name = weight_name + "__int8"
        scale_name = weight_name + "__scale"
        new_initializers.append(writer.add(quantized_name, quantized, INT8))
        new_initializers.append(writer.add(scale_name, scale, FLOAT))
        quantized_cache[weight_name] = (quantized_name, scale_name)
        return quantized_name, scale_name

    def append_quantized_matmul(
        nodes: List[onnx.NodeProto],
        base: str,
        activation: str,
        weight_name: str,
        output: str,
        bias_name: Optional[str],
    ) -> None:
        quantized_name, scale_name = ensure_quantized(weight_name)
        aq = f"{base}__aq"
        a_scale = f"{base}__ascale"
        a_zero_point = f"{base}__azp"
        int_out = f"{base}__ci"
        float_out = f"{base}__cf"
        scaled_out = f"{base}__c1"
        nodes.append(
            helper.make_node(
                "DynamicQuantizeLinear", [activation], [aq, a_scale, a_zero_point], name=f"{base}__dq"
            )
        )
        nodes.append(
            helper.make_node(
                "MatMulInteger",
                [aq, quantized_name, a_zero_point],
                [int_out],
                name=f"{base}__mi",
            )
        )
        nodes.append(
            helper.make_node("Cast", [int_out], [float_out], to=FLOAT, name=f"{base}__cast")
        )
        nodes.append(
            helper.make_node(
                "Mul", [float_out, scale_name], [scaled_out], name=f"{base}__scale"
            )
        )
        if bias_name is None:
            nodes.append(
                helper.make_node("Mul", [scaled_out, a_scale], [output], name=f"{base}__ascale")
            )
            return
        biased = f"{base}__mm"
        nodes.append(
            helper.make_node("Mul", [scaled_out, a_scale], [biased], name=f"{base}__ascale")
        )
        nodes.append(
            helper.make_node("Add", [biased, bias_name], [output], name=f"{base}__bias")
        )

    def promote_bias(bias_name: str) -> str:
        bias = initializers.get(bias_name)
        if bias is None or bias.data_type != FLOAT16:
            return bias_name
        values = tensor_numpy(bias, cache, base_dir).astype(np.float32)
        promoted_name = bias_name + "__fp32"
        new_initializers.append(writer.add(promoted_name, values, FLOAT))
        return promoted_name

    rewritten: List[onnx.NodeProto] = []
    for node in graph.node:
        if quantize and node.op_type == "Gemm" and len(node.input) >= 2:
            weight = initializers.get(node.input[1])
            if weight is not None and weight.data_type == FLOAT16:
                attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                if attributes.get("transA", 0) != 0 or attributes.get("transB", 1) != 1:
                    raise RuntimeError("unsupported Gemm layout: expected no transA and transB=1")
                alpha = attributes.get("alpha", 1.0)
                beta = attributes.get("beta", 1.0)
                if abs(alpha - 1.0) > 1e-6 or abs(beta - 1.0) > 1e-6:
                    raise RuntimeError("unsupported Gemm alpha/beta (expected 1.0)")
                bias_name = None
                if len(node.input) >= 3 and node.input[2]:
                    bias_name = promote_bias(node.input[2])
                base = next_base(node.name, "gemm")
                append_quantized_matmul(
                    rewritten, base, node.input[0], node.input[1], node.output[0], bias_name
                )
                continue

        transpose = transpose_weight_name(node, producer, initializers) if quantize else None
        if transpose is not None:
            base = next_base(node.name, "matmul")
            append_quantized_matmul(
                rewritten, base, node.input[0], transpose.input[0], node.output[0], None
            )
            removed_transposes.add(transpose.name)
            continue

        rewritten.append(node)

    del graph.node[:]
    graph.node.extend(rewritten)

    def prune_nodes(nodes: List[onnx.NodeProto]) -> List[onnx.NodeProto]:
        used_outputs = {name for node in nodes for name in node.input}
        used_outputs.update(output.name for output in graph.output)
        alive = [
            node
            for node in nodes
            if not (
                node.name in removed_transposes
                and not any(output in used_outputs for output in node.output)
            )
        ]
        changed = True
        while changed:
            changed = False
            used = {name for node in alive for name in node.input}
            used.update(output.name for output in graph.output)
            drop = {
                index
                for index, node in enumerate(alive)
                if node.op_type in DEAD_NODE_OPS
                and not any(name in used for name in node.output)
            }
            if drop:
                alive = [node for index, node in enumerate(alive) if index not in drop]
                changed = True
        return alive

    alive = prune_nodes(rewritten)
    del graph.node[:]
    graph.node.extend(alive)

    referenced = {name for node in graph.node for name in node.input}
    referenced.update(output.name for output in graph.output)

    output_initializers: List[onnx.TensorProto] = list(new_initializers)
    for init in graph.initializer:
        if init.name in quantized_cache or init.name not in referenced:
            continue
        if init.data_type == FLOAT16:
            values = tensor_numpy(init, cache, base_dir).astype(np.float32)
            output_initializers.append(writer.add(init.name, values, FLOAT))
        elif init.data_type == FLOAT:
            values = tensor_numpy(init, cache, base_dir)
            output_initializers.append(writer.add(init.name, values, FLOAT))
        elif init.data_location == TensorProto.EXTERNAL:
            raw = read_external_tensor(init, cache, base_dir)
            dtypes = {1: np.float32, 7: np.int64, 9: np.bool_, 10: np.float16}
            dtype = dtypes.get(init.data_type)
            if dtype is None:
                raise RuntimeError(
                    f"unsupported external dtype {init.data_type} for {init.name}"
                )
            values = np.frombuffer(raw, dtype=dtype).reshape(list(init.dims))
            output_initializers.append(writer.add(init.name, values, init.data_type))
        else:
            output_initializers.append(init)
    del graph.initializer[:]
    graph.initializer.extend(output_initializers)

    for value in list(graph.input) + list(graph.output) + list(graph.value_info):
        if value.type.tensor_type.elem_type == FLOAT16:
            value.type.tensor_type.elem_type = FLOAT
    for node in graph.node:
        if node.op_type == "Cast":
            for attribute in node.attribute:
                if attribute.name == "to" and attribute.i == FLOAT16:
                    attribute.i = FLOAT
        elif node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value" and attribute.t.data_type == FLOAT16:
                    values = numpy_helper.to_array(attribute.t).astype(np.float32)
                    attribute.t.CopyFrom(numpy_helper.from_array(values, attribute.t.name))

    writer.close()
    if cache[0] is not None:
        cache[0].close()
    onnx.save(model, destination_path, save_as_external_data=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="float16 input ONNX file")
    parser.add_argument("--output", required=True, help="output ONNX file path")
    parser.add_argument(
        "--fp32-only",
        action="store_true",
        help="Promote float16 tensors to float32 without int8 weight quantization",
    )
    args = parser.parse_args()
    convert_graph(args.input, args.output, quantize=not args.fp32_only)
    graph_mb = os.path.getsize(args.output) / (1024 * 1024)
    data_path = args.output + ".data"
    data_mb = os.path.getsize(data_path) / (1024 * 1024) if os.path.exists(data_path) else 0.0
    print(f"Wrote {args.output} ({graph_mb:.1f} MiB graph + {data_mb:.1f} MiB external data)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
