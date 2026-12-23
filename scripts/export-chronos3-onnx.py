#!/usr/bin/env python3
"""Export an Apache-2.0 Chronos-3 checkpoint to a dynamic fp32 ONNX graph.

The exported graph is the contract consumed by
`packages/timesfm-core/src/chronos3.ts`:

    inputs:  context [B, T] float32 (T a multiple of 16, NaN where missing),
             future_covariates [B, H] float32 (H a multiple of 16, NaN = unknown),
             group_ids [B] int64 (rows with the same id attend to each other's
             series in the group attention layers; pass distinct ids for
             independent forecasts, or all zeros to enable cross-learning)
    output:  quantile_preds [B, 103, H] float32 (native q0.001..q0.999 grid)

The script only supports the univariate inference path (no text steering, no
aggregation head, no future covariates). It applies the following export-only
patches to the upstream `chronos-forecasting` reference implementation, which
do not change the mathematical function:

  1. `Patch.forward` uses a reshape instead of `unfold`, and expects the caller
     to have padded the sequence to a multiple of the patch size (the runtime
     left-pads with NaN, which is identical to the model's own left padding).
  2. `InstanceNorm.forward` computes nan-aware location/scale with masked sums
     instead of `torch.nanmean` (no ONNX operator), and writes arcsinh as
     `log(x + sqrt(x^2 + 1))` (no legacy exporter symbolic).
  3. `Chronos3Model.decode` omits the final `cummax` over quantiles; the
     runtime enforces exact monotonicity on the returned native grid. The
     non-crossing construction in `_monotone_quantiles` is retained.
  4. `text_layers._visible` uses boolean `|`/`&` instead of `masked_fill`,
     because ONNX Runtime has no `Where` kernel on BOOL tensors. The no-text
     sentinel token path itself is unchanged.

The wrapper derives `num_output_patches` from the future-covariate length so
one dynamic graph serves every horizon up to 64 output patches (1024 steps).

The exporter writes float32 weights by default.  Pass `--dtype float16` to
export memory-heavy checkpoints such as Chronos-3 Large (3.0 GB of weights):
the fp16 checkpoint loads in about 1 GB of RAM and exports inside an 8 GB host,
while its ONNX graph cannot run directly on ONNX Runtime's CPU provider and
must be converted with `scripts/quantize-chronos3-onnx.py` first.

Usage (requires `pip install "chronos-forecasting==3.0.0" torch numpy`):

    python3 scripts/export-chronos3-onnx.py \
        --model amazon/chronos-3-tiny \
        --output models/chronos-3-tiny.onnx

    # Chronos-3 Large (fp16 export, then CPU int8 conversion)
    python3 scripts/export-chronos3-onnx.py --model amazon/chronos-3-large \
        --dtype float16 --output models/chronos-3-large-fp16.onnx --skip-verify
    python3 scripts/quantize-chronos3-onnx.py \
        --input models/chronos-3-large-fp16.onnx \
        --output models/chronos-3-large-int8.onnx

Then run the benchmark:

    pnpm benchmark:gift-eval --chronos3-model models/chronos-3-tiny.onnx
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

try:
    import torch
    from chronos.chronos3.model import Chronos3Model, Chronos3Output
    import chronos.chronos3.layers as chronos3_layers
    import chronos.chronos3.text_layers as chronos3_text_layers
except ImportError as error:  # pragma: no cover - dependency guidance
    print(
        "Missing dependency: install torch and `chronos-forecasting==3.0.0` "
        f"(`pip install 'chronos-forecasting==3.0.0' torch numpy`). Original error: {error}",
        file=sys.stderr,
    )
    raise SystemExit(1)

SUPPORTED_PATCH_SIZE = 16
EXPECTED_NATIVE_QUANTILES = 103
DEFAULT_EXPORT_CONTEXT = 512
DEFAULT_EXPORT_HORIZON = 48


def patch_patch(module: types.ModuleType) -> None:
    """Replace unfold-based Patch with reshape (requires patch_stride == patch_size)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.patch_stride != self.patch_size:
            raise ValueError("Chronos-3 export requires input_patch_stride == input_patch_size")
        p = self.patch_size
        length = x.shape[-1]
        if length % p != 0:
            raise ValueError(f"sequence length {length} is not a multiple of patch size {p}")
        return x.reshape(*x.shape[:-1], length // p, p)

    module.Patch.forward = forward


def patch_instance_norm(module: types.ModuleType) -> None:
    """Replace nanmean and arcsinh with ONNX-exportable equivalents."""

    def forward(self, x, loc_scale=None, adjust_loc_scale=None, skip=None):
        del adjust_loc_scale  # only used with text steering, which is out of scope
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        if loc_scale is None:
            observed = ~torch.isnan(x)
            observed_f = observed.to(torch.float32)
            count = observed_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            filled = torch.where(observed, x, torch.zeros_like(x))
            loc = torch.where(
                observed.any(dim=-1, keepdim=True),
                filled.sum(dim=-1, keepdim=True) / count,
                torch.zeros_like(count),
            )
            variance = (
                torch.where(observed, x - loc, torch.zeros_like(x)).square().sum(dim=-1, keepdim=True)
            ) / count
            scale = torch.sqrt(variance)
            high = torch.where(observed, x, torch.full_like(x, -torch.inf)).amax(dim=-1, keepdim=True)
            low = torch.where(observed, x, torch.full_like(x, torch.inf)).amin(dim=-1, keepdim=True)
            constant = high == low
            loc = torch.where(constant, high, loc)
            scale = torch.where(constant | (scale == 0), torch.full_like(scale, self.eps), scale)
            loc_scale = module.LocScale(loc, scale)
        loc, scale, skip = loc_scale
        scaled = (x - loc) / scale
        if self.use_arcsinh:
            scaled = module._unless(
                skip, lambda t: torch.log(t + torch.sqrt(t * t + 1.0)), scaled
            )
        return scaled.to(orig_dtype), loc_scale

    module.InstanceNorm.forward = forward


def patch_text_visible(module: types.ModuleType) -> None:
    """Avoid boolean torch.where (masked_fill) that ONNX Runtime cannot run."""

    def visible(mask: torch.Tensor) -> torch.Tensor:
        flat = mask.clone().to(torch.bool)
        positions = torch.arange(flat.shape[1], device=flat.device)
        first = (positions == 0).view(1, flat.shape[1])
        has_any = flat.any(dim=1, keepdim=True)
        return flat | (first & ~has_any)

    module._visible = visible


def patch_decode(module: types.ModuleType) -> None:
    """Omit the final cummax; the runtime applies exact monotonicity."""

    def decode(self, hidden_states, embedding, aggregation_mask=None):
        del aggregation_mask  # aggregation head is out of scope for this export
        batch_size, num_output_patches = hidden_states.shape[0], embedding.num_output_patches
        forecast_embeds = hidden_states[:, -num_output_patches:]
        quantile_preds = self._normalized_quantiles(forecast_embeds)
        quantile_preds = self.instance_norm.inverse(quantile_preds.flatten(1), embedding.loc_scale)
        quantile_preds = quantile_preds.view(batch_size, self.num_quantiles, -1)
        return Chronos3Output(quantile_preds=quantile_preds)

    module.Chronos3Model.decode = decode


class ExportWrapper(torch.nn.Module):
    """Wrap the encoder + quantile head with dynamic horizon derivation.

    ``group_ids`` selects the cross-learning groups: distinct ids reproduce
    independent per-row forecasts (matching the group_ids=None shortcut within
    float32 rounding), while identical ids make the group attention layers read
    the other rows of the batch.
    """

    def __init__(self, model: Chronos3Model, output_patch_size: int) -> None:
        super().__init__()
        self.model = model
        self.output_patch_size = output_patch_size

    def forward(
        self,
        context: torch.Tensor,
        future_covariates: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> torch.Tensor:
        num_output_patches = future_covariates.shape[-1] // self.output_patch_size
        output = self.model(
            context=context,
            future_covariates=future_covariates,
            group_ids=group_ids,
            num_output_patches=num_output_patches,
        )
        return output.quantile_preds


def resolve_checkpoint(model: str) -> str:
    candidate = Path(model)
    if candidate.exists() and candidate.is_dir():
        return str(candidate)
    return model


def build_export_model(
    model_name: str, dtype: torch.dtype = torch.float32
) -> tuple[torch.nn.Module, int]:
    checkpoint = resolve_checkpoint(model_name)
    model = Chronos3Model.from_pretrained(checkpoint, dtype=dtype)
    model.eval()
    config = model.chronos_config
    if config.input_patch_size != SUPPORTED_PATCH_SIZE or config.input_patch_stride != SUPPORTED_PATCH_SIZE:
        raise ValueError(
            "This exporter expects input_patch_size == input_patch_stride == 16, got "
            f"{config.input_patch_size}/{config.input_patch_stride}"
        )
    if config.output_patch_size != config.input_patch_size:
        raise ValueError(
            "This exporter expects matching input/output patch sizes, got "
            f"{config.input_patch_size}/{config.output_patch_size}"
        )
    if model.num_quantiles != EXPECTED_NATIVE_QUANTILES:
        raise ValueError(
            f"Expected {EXPECTED_NATIVE_QUANTILES} native quantiles, got {model.num_quantiles}"
        )
    wrapper = ExportWrapper(model, config.output_patch_size).eval()
    return wrapper, config.output_patch_size


def export(model: torch.nn.Module, output: Path, dtype: torch.dtype = torch.float32) -> None:
    context = torch.randn(2, DEFAULT_EXPORT_CONTEXT, dtype=dtype)
    context[0, :5] = float("nan")
    future = torch.full((2, DEFAULT_EXPORT_HORIZON), float("nan"), dtype=dtype)
    group_ids = torch.zeros(2, dtype=torch.long)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (context, future, group_ids),
        str(output),
        input_names=["context", "future_covariates", "group_ids"],
        output_names=["quantile_preds"],
        dynamic_axes={
            "context": {0: "B", 1: "T"},
            "future_covariates": {0: "B", 1: "H"},
            "group_ids": {0: "B"},
            "quantile_preds": {0: "B", 2: "H"},
        },
        opset_version=20,
        dynamo=True,
        optimize=False,
        external_data=dtype == torch.float16,
    )


def verify(output: Path, dtype: torch.dtype = torch.float32) -> None:
    if dtype == torch.float16:
        print(
            "float16 graph cannot be verified on the CPU execution provider; "
            "convert it first with scripts/quantize-chronos3-onnx.py",
            file=sys.stderr,
        )
        return
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:  # pragma: no cover - optional verification dependency
        print("onnxruntime/numpy not installed; skipping ONNX verification", file=sys.stderr)
        return
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    inputs = {item.name: item.shape for item in session.get_inputs()}
    outputs = {item.name: item.shape for item in session.get_outputs()}
    rng = np.random.default_rng(0)
    for batch, length, horizon, coherent in (
        (1, 512, 48, False),
        (3, 336, 96, False),
        (4, 1024, 192, True),
    ):
        context = rng.normal(size=(batch, length)).astype(np.float32)
        context[0, :3] = np.nan
        future = np.full((batch, horizon), np.nan, dtype=np.float32)
        group_ids = np.zeros(batch, dtype=np.int64) if coherent else np.arange(batch, dtype=np.int64)
        result = session.run(
            None,
            {"context": context, "future_covariates": future, "group_ids": group_ids},
        )[0]
        if result.shape != (batch, EXPECTED_NATIVE_QUANTILES, horizon):
            raise RuntimeError(
                f"unexpected output shape {result.shape} for batch {batch}, horizon {horizon}"
            )
        if not np.isfinite(result).all():
            raise RuntimeError(f"non-finite output for batch {batch}, horizon {horizon}")
        if batch > 1 and not coherent:
            single = session.run(
                None,
                {
                    "context": context[:1],
                    "future_covariates": future[:1],
                    "group_ids": group_ids[:1],
                },
            )[0]
            if not np.allclose(result[:1], single, rtol=1e-4, atol=1e-4):
                raise RuntimeError("batched independent rows differ from the single-row forecast")
    print(f"ONNX verified: inputs={inputs} outputs={outputs}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        default="amazon/chronos-3-tiny",
        help="Hugging Face model id or local checkpoint directory (Apache-2.0 Chronos-3)",
    )
    parser.add_argument(
        "--output",
        default="models/chronos-3-tiny.onnx",
        help="Destination ONNX file path (default: models/chronos-3-tiny.onnx)",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16"),
        default="float32",
        help="Weight dtype of the exported graph (float16 for Chronos-3 Large)",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip dynamic-shape verification with onnxruntime",
    )
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "float16" else torch.float32

    patch_patch(chronos3_layers)
    patch_instance_norm(chronos3_layers)
    patch_text_visible(chronos3_text_layers)
    patch_decode(sys.modules["chronos.chronos3.model"])

    model, _ = build_export_model(args.model, dtype)
    output = Path(args.output).resolve()
    export(model, output, dtype)
    size_mb = os.path.getsize(output) / (1024 * 1024)
    print(f"Exported Chronos-3 ONNX: {output} ({size_mb:.1f} MiB)")
    if not args.skip_verify:
        verify(output, dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
