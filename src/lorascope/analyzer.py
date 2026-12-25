"""High-level adapter inspection, health diagnostics, and checkpoint diffing."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from .loader import AdapterConfig, LoadedAdapter, LoraLayerWeights, load_adapter
from .math_ops import check_merge_precision, compute_low_rank_diff, compute_low_rank_spectrum


@dataclass
class Issue:
    """Single health finding detected on an adapter or layer."""

    severity: str  # "error" | "warn" | "info"
    code: str
    layer: str | None
    message: str


@dataclass
class LayerMetrics:
    """Complete diagnostic metrics for one LoRA target module."""

    name: str
    module_type: str
    layer_index: int | None
    rank: int
    in_features: int
    out_features: int
    params: int
    dtype: str
    scaling: float
    configured_alpha: float | None
    norm_a: float
    norm_b: float
    delta_frobenius: float
    delta_spectral: float
    effective_rank: float
    rank_utilization: float
    rank_90: int
    rank_95: int
    rank_99: int
    singular_values: list[float]
    fp16_rel_error: float | None
    bf16_rel_error: float | None
    fp16_overflow: bool
    fp16_underflow: bool
    has_magnitude: bool
    issues: list[Issue] = field(default_factory=list)


@dataclass
class ModuleGroupSummary:
    """Aggregated statistics grouped by leaf module name (e.g., q_proj, down_proj)."""

    module_type: str
    layer_count: int
    total_params: int
    mean_effective_rank: float
    mean_utilization: float
    mean_delta_frobenius: float
    max_delta_frobenius: float
    untrained_count: int
    collapsed_count: int


@dataclass
class AdapterReport:
    """Complete diagnostic report for an inspected LoRA adapter."""

    source: str
    weights_path: str
    format_name: str
    selected_adapter: str
    adapter_names: list[str]
    disk_bytes: int
    total_params: int
    layer_count: int
    dtypes: dict[str, int]
    config: AdapterConfig
    layers: list[LayerMetrics]
    module_groups: list[ModuleGroupSummary]
    issues: list[Issue]
    unmatched_keys: list[str]
    status: str  # "HEALTHY" | "WARN" | "ERROR"
    mean_effective_rank: float
    mean_utilization: float
    recommended_rank_95: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LayerDiff:
    """Per-layer comparison between two LoRA checkpoints."""

    name: str
    module_type: str
    status: str  # "common" | "only_a" | "only_b" | "incompatible"
    rank_a: int | None
    rank_b: int | None
    norm_a: float | None
    norm_b: float | None
    delta_frobenius: float | None
    relative_change: float | None
    cosine_similarity: float | None
    effective_rank_a: float | None
    effective_rank_b: float | None


@dataclass
class DiffReport:
    """Summary of differences between two LoRA checkpoints."""

    source_a: str
    source_b: str
    common_layers: int
    only_in_a: int
    only_in_b: int
    incompatible_layers: int
    mean_cosine_similarity: float | None
    mean_relative_change: float | None
    layers: list[LayerDiff]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tensor_norm_safe(t: torch.Tensor) -> float:
    f = t.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(f).all():
        return float("nan")
    return float(torch.linalg.vector_norm(f).item())


def _analyze_layer(layer: LoraLayerWeights, collapse_threshold: float) -> LayerMetrics:
    issues: list[Issue] = []

    if layer.lora_a is None or layer.lora_b is None:
        present = layer.lora_a if layer.lora_a is not None else layer.lora_b
        missing_side = "lora_A" if layer.lora_a is None else "lora_B"
        issues.append(
            Issue(
                severity="error",
                code="ORPHAN_WEIGHT",
                layer=layer.name,
                message=f"Missing {missing_side} weight tensor.",
            )
        )
        return LayerMetrics(
            name=layer.name,
            module_type=layer.module_type,
            layer_index=layer.layer_index,
            rank=0,
            in_features=0,
            out_features=0,
            params=int(present.numel()) if present is not None else 0,
            dtype=str(present.dtype).replace("torch.", "") if present is not None else "unknown",
            scaling=layer.scaling,
            configured_alpha=layer.configured_alpha,
            norm_a=_tensor_norm_safe(layer.lora_a) if layer.lora_a is not None else 0.0,
            norm_b=_tensor_norm_safe(layer.lora_b) if layer.lora_b is not None else 0.0,
            delta_frobenius=0.0,
            delta_spectral=0.0,
            effective_rank=0.0,
            rank_utilization=0.0,
            rank_90=0,
            rank_95=0,
            rank_99=0,
            singular_values=[],
            fp16_rel_error=None,
            bf16_rel_error=None,
            fp16_overflow=False,
            fp16_underflow=False,
            has_magnitude=layer.magnitude is not None,
            issues=issues,
        )

    a = layer.lora_a
    b = layer.lora_b
    a_flat_in = int(a.numel() // a.shape[0]) if a.ndim >= 2 and a.shape[0] > 0 else 0
    b_flat_r = int(b.numel() // b.shape[0]) if b.ndim >= 2 and b.shape[0] > 0 else 0
    rank = int(a.shape[0]) if a.ndim >= 2 else 0
    out_features = int(b.shape[0]) if b.ndim >= 2 else 0
    params = int(
        a.numel() + b.numel() + (layer.magnitude.numel() if layer.magnitude is not None else 0)
    )
    dtype_a = str(a.dtype).replace("torch.", "")
    dtype_b = str(b.dtype).replace("torch.", "")
    dtype_str = dtype_a if dtype_a == dtype_b else f"{dtype_a}/{dtype_b}"

    norm_a = _tensor_norm_safe(a)
    norm_b = _tensor_norm_safe(b)

    # Check shape compatibility before running SVD
    if a.ndim < 2 or b.ndim < 2 or b_flat_r != rank:
        issues.append(
            Issue(
                severity="error",
                code="SHAPE_MISMATCH",
                layer=layer.name,
                message=f"Incompatible tensor shapes: A={tuple(a.shape)}, B={tuple(b.shape)}.",
            )
        )
        return LayerMetrics(
            name=layer.name,
            module_type=layer.module_type,
            layer_index=layer.layer_index,
            rank=rank,
            in_features=a_flat_in,
            out_features=out_features,
            params=params,
            dtype=dtype_str,
            scaling=layer.scaling,
            configured_alpha=layer.configured_alpha,
            norm_a=norm_a,
            norm_b=norm_b,
            delta_frobenius=0.0,
            delta_spectral=0.0,
            effective_rank=0.0,
            rank_utilization=0.0,
            rank_90=0,
            rank_95=0,
            rank_99=0,
            singular_values=[],
            fp16_rel_error=None,
            bf16_rel_error=None,
            fp16_overflow=False,
            fp16_underflow=False,
            has_magnitude=layer.magnitude is not None,
            issues=issues,
        )

    has_nonfinite = (
        not torch.isfinite(a).all()
        or not torch.isfinite(b).all()
        or (layer.magnitude is not None and not torch.isfinite(layer.magnitude).all())
    )
    if has_nonfinite:
        issues.append(
            Issue(
                severity="error",
                code="NAN_OR_INF",
                layer=layer.name,
                message="Non-finite (NaN or Inf) values detected in adapter weights.",
            )
        )

    spectrum = compute_low_rank_spectrum(a, b, scaling=layer.scaling)
    prec = check_merge_precision(a, b, scaling=layer.scaling)
    utilization = (spectrum.effective_rank / rank) if rank > 0 else 0.0

    if not has_nonfinite:
        if spectrum.frobenius_norm == 0.0:
            issues.append(
                Issue(
                    severity="warn",
                    code="UNTRAINED_ZERO",
                    layer=layer.name,
                    message=(
                        "Effective delta matrix is identically zero (adapter may be untrained)."
                    ),
                )
            )
        else:
            if rank >= 4 and utilization < collapse_threshold:
                issues.append(
                    Issue(
                        severity="warn",
                        code="RANK_COLLAPSE",
                        layer=layer.name,
                        message=(
                            f"Low rank utilization: effective rank "
                            f"{spectrum.effective_rank:.2f} / {rank} "
                            f"({utilization * 100:.1f}%, 95% energy in {spectrum.rank_95} dims)."
                        ),
                    )
                )
            if prec.fp16_overflow:
                issues.append(
                    Issue(
                        severity="error",
                        code="FP16_OVERFLOW",
                        layer=layer.name,
                        message=(
                            "Casting adapter weights or scaled delta to float16 produces Inf/NaN."
                        ),
                    )
                )
            elif prec.fp16_underflow:
                issues.append(
                    Issue(
                        severity="warn",
                        code="FP16_UNDERFLOW",
                        layer=layer.name,
                        message="Non-zero adapter collapses to zero when cast to float16.",
                    )
                )
            elif prec.fp16_rel_error is not None and prec.fp16_rel_error > 0.05:
                issues.append(
                    Issue(
                        severity="warn",
                        code="FP16_PRECISION_LOSS",
                        layer=layer.name,
                        message=(
                            f"High float16 merge rounding error ({prec.fp16_rel_error * 100:.2f}%)."
                        ),
                    )
                )

    return LayerMetrics(
        name=layer.name,
        module_type=layer.module_type,
        layer_index=layer.layer_index,
        rank=rank,
        in_features=a_flat_in,
        out_features=out_features,
        params=params,
        dtype=dtype_str,
        scaling=layer.scaling,
        configured_alpha=layer.configured_alpha,
        norm_a=norm_a,
        norm_b=norm_b,
        delta_frobenius=spectrum.frobenius_norm,
        delta_spectral=spectrum.spectral_norm,
        effective_rank=spectrum.effective_rank,
        rank_utilization=utilization,
        rank_90=spectrum.rank_90,
        rank_95=spectrum.rank_95,
        rank_99=spectrum.rank_99,
        singular_values=spectrum.singular_values,
        fp16_rel_error=prec.fp16_rel_error,
        bf16_rel_error=prec.bf16_rel_error,
        fp16_overflow=prec.fp16_overflow,
        fp16_underflow=prec.fp16_underflow,
        has_magnitude=layer.magnitude is not None,
        issues=issues,
    )


def inspect_adapter(
    source: str | Path | LoadedAdapter,
    *,
    adapter_name: str | None = None,
    collapse_threshold: float = 0.25,
) -> AdapterReport:
    """Inspect a LoRA adapter and return per-layer metrics, grouped summaries, and health issues."""
    loaded = (
        source
        if isinstance(source, LoadedAdapter)
        else load_adapter(source, adapter_name=adapter_name)
    )
    layer_metrics = [
        _analyze_layer(layer, collapse_threshold=collapse_threshold) for layer in loaded.layers
    ]

    all_issues: list[Issue] = []
    dtypes: dict[str, int] = {}
    groups: dict[str, list[LayerMetrics]] = {}

    for m in layer_metrics:
        all_issues.extend(m.issues)
        dtypes[m.dtype] = dtypes.get(m.dtype, 0) + 1
        groups.setdefault(m.module_type, []).append(m)

    if not layer_metrics:
        all_issues.append(
            Issue(
                severity="error",
                code="NO_LORA_LAYERS",
                layer=None,
                message="No LoRA layer pairs (lora_A/lora_B or lora_down/lora_up) were found.",
            )
        )

    module_groups: list[ModuleGroupSummary] = []
    for mod_type, items in sorted(groups.items()):
        finite_norms = [x.delta_frobenius for x in items if math.isfinite(x.delta_frobenius)]
        eff_ranks = [x.effective_rank for x in items]
        utils = [x.rank_utilization for x in items]
        module_groups.append(
            ModuleGroupSummary(
                module_type=mod_type,
                layer_count=len(items),
                total_params=sum(x.params for x in items),
                mean_effective_rank=sum(eff_ranks) / len(eff_ranks) if eff_ranks else 0.0,
                mean_utilization=sum(utils) / len(utils) if utils else 0.0,
                mean_delta_frobenius=sum(finite_norms) / len(finite_norms) if finite_norms else 0.0,
                max_delta_frobenius=max(finite_norms) if finite_norms else 0.0,
                untrained_count=sum(
                    1 for x in items if any(i.code == "UNTRAINED_ZERO" for i in x.issues)
                ),
                collapsed_count=sum(
                    1 for x in items if any(i.code == "RANK_COLLAPSE" for i in x.issues)
                ),
            )
        )

    if any(i.severity == "error" for i in all_issues):
        status = "ERROR"
    elif any(i.severity == "warn" for i in all_issues):
        status = "WARN"
    else:
        status = "HEALTHY"

    mean_eff = (
        sum(m.effective_rank for m in layer_metrics) / len(layer_metrics) if layer_metrics else 0.0
    )
    mean_util = (
        sum(m.rank_utilization for m in layer_metrics) / len(layer_metrics)
        if layer_metrics
        else 0.0
    )
    rec_rank_95 = max((m.rank_95 for m in layer_metrics), default=0)

    return AdapterReport(
        source=loaded.source,
        weights_path=loaded.weights_path,
        format_name=loaded.format_name,
        selected_adapter=loaded.selected_adapter,
        adapter_names=loaded.adapter_names,
        disk_bytes=loaded.disk_bytes,
        total_params=sum(m.params for m in layer_metrics),
        layer_count=len(layer_metrics),
        dtypes=dtypes,
        config=loaded.config,
        layers=layer_metrics,
        module_groups=module_groups,
        issues=all_issues,
        unmatched_keys=loaded.unmatched_keys,
        status=status,
        mean_effective_rank=mean_eff,
        mean_utilization=mean_util,
        recommended_rank_95=rec_rank_95,
    )


def diff_adapters(
    source_a: str | Path | LoadedAdapter,
    source_b: str | Path | LoadedAdapter,
    *,
    adapter_name_a: str | None = None,
    adapter_name_b: str | None = None,
) -> DiffReport:
    """Compare two LoRA checkpoints layer-by-layer using exact low-rank math."""
    loaded_a = (
        source_a
        if isinstance(source_a, LoadedAdapter)
        else load_adapter(source_a, adapter_name=adapter_name_a)
    )
    loaded_b = (
        source_b
        if isinstance(source_b, LoadedAdapter)
        else load_adapter(source_b, adapter_name=adapter_name_b)
    )

    map_a = {layer.name: layer for layer in loaded_a.layers}
    map_b = {layer.name: layer for layer in loaded_b.layers}
    all_names = sorted(set(map_a) | set(map_b))

    diffs: list[LayerDiff] = []
    cosines: list[float] = []
    rel_changes: list[float] = []
    common = only_a = only_b = incompatible = 0

    for name in all_names:
        la = map_a.get(name)
        lb = map_b.get(name)
        if la is not None and lb is None:
            only_a += 1
            spec_a = (
                compute_low_rank_spectrum(la.lora_a, la.lora_b, la.scaling)
                if la.lora_a is not None and la.lora_b is not None
                else None
            )
            diffs.append(
                LayerDiff(
                    name=name,
                    module_type=la.module_type,
                    status="only_a",
                    rank_a=int(la.lora_a.shape[0])
                    if la.lora_a is not None and la.lora_a.ndim >= 2
                    else None,
                    rank_b=None,
                    norm_a=spec_a.frobenius_norm if spec_a else None,
                    norm_b=None,
                    delta_frobenius=None,
                    relative_change=None,
                    cosine_similarity=None,
                    effective_rank_a=spec_a.effective_rank if spec_a else None,
                    effective_rank_b=None,
                )
            )
            continue

        if lb is not None and la is None:
            only_b += 1
            spec_b = (
                compute_low_rank_spectrum(lb.lora_a, lb.lora_b, lb.scaling)
                if lb.lora_a is not None and lb.lora_b is not None
                else None
            )
            diffs.append(
                LayerDiff(
                    name=name,
                    module_type=lb.module_type,
                    status="only_b",
                    rank_a=None,
                    rank_b=int(lb.lora_a.shape[0])
                    if lb.lora_a is not None and lb.lora_a.ndim >= 2
                    else None,
                    norm_a=None,
                    norm_b=spec_b.frobenius_norm if spec_b else None,
                    delta_frobenius=None,
                    relative_change=None,
                    cosine_similarity=None,
                    effective_rank_a=None,
                    effective_rank_b=spec_b.effective_rank if spec_b else None,
                )
            )
            continue

        assert la is not None and lb is not None
        if la.lora_a is None or la.lora_b is None or lb.lora_a is None or lb.lora_b is None:
            incompatible += 1
            diffs.append(
                LayerDiff(
                    name=name,
                    module_type=la.module_type,
                    status="incompatible",
                    rank_a=None,
                    rank_b=None,
                    norm_a=None,
                    norm_b=None,
                    delta_frobenius=None,
                    relative_change=None,
                    cosine_similarity=None,
                    effective_rank_a=None,
                    effective_rank_b=None,
                )
            )
            continue

        try:
            res = compute_low_rank_diff(
                la.lora_a, la.lora_b, la.scaling, lb.lora_a, lb.lora_b, lb.scaling
            )
            spec_a = compute_low_rank_spectrum(la.lora_a, la.lora_b, la.scaling)
            spec_b = compute_low_rank_spectrum(lb.lora_a, lb.lora_b, lb.scaling)
        except ValueError:
            incompatible += 1
            diffs.append(
                LayerDiff(
                    name=name,
                    module_type=la.module_type,
                    status="incompatible",
                    rank_a=int(la.lora_a.shape[0]) if la.lora_a.ndim >= 2 else None,
                    rank_b=int(lb.lora_a.shape[0]) if lb.lora_a.ndim >= 2 else None,
                    norm_a=None,
                    norm_b=None,
                    delta_frobenius=None,
                    relative_change=None,
                    cosine_similarity=None,
                    effective_rank_a=None,
                    effective_rank_b=None,
                )
            )
            continue

        common += 1
        if res.cosine_similarity is not None and math.isfinite(res.cosine_similarity):
            cosines.append(res.cosine_similarity)
        if math.isfinite(res.relative_change):
            rel_changes.append(res.relative_change)

        diffs.append(
            LayerDiff(
                name=name,
                module_type=la.module_type,
                status="common",
                rank_a=int(la.lora_a.shape[0]),
                rank_b=int(lb.lora_a.shape[0]),
                norm_a=res.norm_a,
                norm_b=res.norm_b,
                delta_frobenius=res.delta_frobenius_norm,
                relative_change=res.relative_change,
                cosine_similarity=res.cosine_similarity,
                effective_rank_a=spec_a.effective_rank,
                effective_rank_b=spec_b.effective_rank,
            )
        )

    return DiffReport(
        source_a=loaded_a.source,
        source_b=loaded_b.source,
        common_layers=common,
        only_in_a=only_a,
        only_in_b=only_b,
        incompatible_layers=incompatible,
        mean_cosine_similarity=sum(cosines) / len(cosines) if cosines else None,
        mean_relative_change=sum(rel_changes) / len(rel_changes) if rel_changes else None,
        layers=diffs,
    )
