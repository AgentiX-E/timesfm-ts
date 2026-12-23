#!/usr/bin/env python3
"""Export a Toto-2.0 checkpoint (Apache-2.0, Datadog) to a dynamic ONNX graph.

Contract (univariate):
    inputs:  target [batch, 1, context] float32, target_mask [batch, 1, context] bool,
             series_ids [batch, 1] int64, future_placeholder [batch, 1, pred_len] float32
    output:  quantiles [9, batch, 1, pred_len] float32 (levels 0.1..0.9, sorted)

context and pred_len must be multiples of the 32-step patch size.  The export
uses symbolic batch/context/pred_len dimensions, casts GatherND indices to
int64 for ONNX Runtime CPU, and verifies ONNX vs PyTorch parity on CPU.

Requires Python >= 3.12 with: pip install toto-2 torch onnx onnxruntime onnxscript numpy
Usage: python3 scripts/export-toto2-onnx.py --size 313m --output models/toto-2.0-313m.onnx
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.export import Dim
from einops import rearrange, reduce, repeat
from toto2 import Toto2Model

class Toto2SinglePass(nn.Module):
    def __init__(self, model: Toto2Model, has_missing_values: bool = True):
        super().__init__()
        self.model = model
        self.has_missing_values = has_missing_values
    def forward(self, target, target_mask, series_ids, future_placeholder):
        m = self.model
        ps = m.config.patch_size
        nop = m.config.num_output_patches
        initial_len = target.shape[-1]
        pred_len = future_placeholder.shape[-1]
        num_patches = pred_len // ps
        n_var = series_ids.shape[-1]
        full_target = torch.cat([target, torch.zeros_like(future_placeholder)], dim=-1)
        full_mask = torch.cat([
            target_mask[..., :-ps],
            torch.ones_like(target_mask[..., :ps]),
            torch.zeros_like(future_placeholder, dtype=torch.bool),
        ], dim=-1)
        initial_patches = initial_len // ps
        max_gids_len = initial_patches + num_patches
        base_gids = series_ids.unsqueeze(-1).expand(-1, -1, max_gids_len)
        ctx_patch_obs = reduce(full_mask[..., :initial_len], "... (s p) -> ... s", "sum", p=ps)
        ctx_gids = torch.where(
            ctx_patch_obs == 0,
            torch.full_like(base_gids[..., :initial_patches], -1),
            base_gids[..., :initial_patches],
        )
        _, loc_all, scale_all = m.scaler(full_target, full_mask)
        raw_ctx = (full_target[..., :initial_len] - loc_all[..., :initial_len]) / scale_all[..., :initial_len]
        scaled_context = torch.where(full_mask[..., :initial_len], raw_ctx, torch.zeros_like(raw_ctx)).asinh()
        context_x = m._embed_patches(scaled_context, full_mask[..., :initial_len], ps)
        raw_pred = (full_target[..., initial_len:] - loc_all[..., initial_len:]) / scale_all[..., initial_len:]
        scaled_pred = torch.where(full_mask[..., initial_len:], raw_pred, torch.zeros_like(raw_pred)).asinh()
        pred_x = m._embed_patches(scaled_pred, full_mask[..., initial_len:], ps)
        combined_x = torch.cat([context_x, pred_x], dim=-2)
        combined_gids = torch.cat([ctx_gids, base_gids[..., initial_patches:max_gids_len]], dim=-1)
        x_out = m.transformer(combined_x, time_ids=None, group_ids=combined_gids, kv_cache=None, kv_read_len=None, has_missing_values=self.has_missing_values)
        pred_out = x_out[..., initial_patches - 1 : initial_patches + num_patches - 1, :]
        block_q = m.output_head(pred_out, q=None)[..., ::nop, :]
        loc = rearrange(loc_all[..., initial_len:], "... (s p) -> ... s p", p=ps)
        scale = rearrange(scale_all[..., initial_len:], "... (s p) -> ... s p", p=ps)
        q_real = m._clamp_nonfinite(block_q.sinh() * scale + loc)
        q_real = q_real.sort(dim=0).values
        return rearrange(q_real, "... s p -> ... (s p)")[..., :n_var, :]

SIZES = ("4m", "22m", "313m", "1B", "2.5B")


def patch_gathernd_int64(path: Path) -> int:
    """Cast GatherND indices to int64 so ONNX Runtime CPU accepts the graph."""
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(path), load_external_data=False)
    nodes = []
    changed = 0
    for node in model.graph.node:
        if node.op_type == "GatherND":
            idx_name = node.input[1]
            cast_out = f"{idx_name}_int64"
            nodes.append(helper.make_node("Cast", [idx_name], [cast_out], to=TensorProto.INT64))
            node.input[1] = cast_out
            changed += 1
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.save(model, str(path))
    return changed


def verify(
    wrapper: Toto2SinglePass,
    model: torch.nn.Module,
    output: Path,
) -> dict:
    """Verify PyTorch, wrapper and ONNX Runtime parity on CPU."""
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    results = {}
    for batch, ctx, pred in ((2, 2048, 64), (3, 512, 64), (1, 1024, 32)):
        torch.manual_seed(batch * 1000 + ctx + pred)
        target = torch.randn(batch, 1, ctx)
        target[:, :, 5:7] = float("nan")
        mask = torch.isfinite(target)
        target = torch.nan_to_num(target, nan=0.0)
        ids = torch.zeros(batch, 1, dtype=torch.long)
        fut = torch.zeros(batch, 1, pred)
        with torch.no_grad():
            ref = wrapper(target, mask, ids, fut).numpy()
            if batch == 2 and ctx == 2048:
                direct = model.forecast(
                    {"target": target, "target_mask": mask, "series_ids": ids},
                    horizon=pred,
                    decode_block_size=768,
                    has_missing_values=True,
                ).numpy()
                results["torch_wrapper_maxdiff"] = float(np.max(np.abs(ref - direct)))
        got = sess.run(
            None,
            {
                "target": target.numpy(),
                "target_mask": mask.numpy(),
                "series_ids": ids.numpy(),
                "future_placeholder": fut.numpy(),
            },
        )[0]
        diff = float(np.max(np.abs(got - ref)))
        results[f"onnx_b{batch}_c{ctx}_h{pred}_maxdiff"] = diff
        if not np.isfinite(got).all():
            raise RuntimeError("ONNX output contains non-finite values")
        if diff > 1e-4:
            raise RuntimeError(f"ONNX parity failed: max abs diff {diff}")
    if results.get("torch_wrapper_maxdiff", 0.0) > 1e-5:
        raise RuntimeError("wrapper diverged from Toto2Model.forecast")
    return results


def main() -> int:
    import argparse
    import json
    import time

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=SIZES, default="313m", help="Toto-2.0 checkpoint size")
    parser.add_argument("--model", default=None, help="Hugging Face model id override")
    parser.add_argument("--output", required=True, help="Destination .onnx path")
    parser.add_argument("--skip-verify", action="store_true", help="Skip ONNX Runtime parity check")
    args = parser.parse_args()

    repo = args.model or f"Datadog/Toto-2.0-{args.size}"
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = Toto2Model.from_pretrained(repo).eval()
    wrapper = Toto2SinglePass(model).eval()
    load_seconds = time.time() - t0

    batch, variants, ctx, pred = 2, 1, 2048, 64
    torch.manual_seed(0)
    target = torch.randn(batch, variants, ctx)
    target[:, :, 10:12] = float("nan")
    mask = torch.isfinite(target)
    target = torch.nan_to_num(target, nan=0.0)
    ids = torch.zeros(batch, variants, dtype=torch.long)
    fut = torch.zeros(batch, variants, pred)

    dynamic = {
        "target": {0: Dim("batch", min=1, max=1024), 2: Dim("ctx", min=64, max=8192)},
        "target_mask": {0: Dim("batch", min=1, max=1024), 2: Dim("ctx", min=64, max=8192)},
        "series_ids": {0: Dim("batch", min=1, max=1024)},
        "future_placeholder": {0: Dim("batch", min=1, max=1024), 2: Dim("pred", min=32, max=1024)},
    }
    external = args.size in ("313m", "1B", "2.5B")
    t1 = time.time()
    torch.onnx.export(
        wrapper,
        (target, mask, ids, fut),
        str(output),
        input_names=["target", "target_mask", "series_ids", "future_placeholder"],
        output_names=["quantiles"],
        opset_version=20,
        dynamo=True,
        optimize=False,
        external_data=external,
        dynamic_shapes=dynamic,
    )
    export_seconds = time.time() - t1
    casts = patch_gathernd_int64(output)
    results = {}
    if not args.skip_verify:
        results = verify(wrapper, model, output)
    payload = {
        "repo": repo,
        "size": args.size,
        "output": str(output),
        "bytes": output.stat().st_size,
        "external_data": external,
        "patch_size": model.config.patch_size,
        "quantile_levels": list(model.output_head.knots),
        "gathernd_casts": casts,
        "load_seconds": round(load_seconds, 2),
        "export_seconds": round(export_seconds, 2),
        "verify": results,
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
