"""Exact low-rank linear algebra operations for LoRA weight matrices.

All routines avoid materializing the dense (out_features, in_features) delta matrix
by reducing B @ A to an exact (r, r) core matrix via reduced QR decompositions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LowRankSpectrum:
    """Exact singular value summary of a scaled low-rank product s * B @ A."""

    singular_values: list[float]
    frobenius_norm: float
    spectral_norm: float
    effective_rank: float
    rank_90: int
    rank_95: int
    rank_99: int


@dataclass(frozen=True)
class PrecisionCheckResult:
    """Numerical fidelity of a LoRA delta under float16 and bfloat16 conversion."""

    fp16_rel_error: float | None
    bf16_rel_error: float | None
    fp16_overflow: bool
    fp16_underflow: bool
    bf16_overflow: bool
    bf16_underflow: bool


@dataclass(frozen=True)
class LowRankDiffResult:
    """Exact comparison between two low-rank deltas s1 * B1 @ A1 and s2 * B2 @ A2."""

    delta_frobenius_norm: float
    relative_change: float
    cosine_similarity: float | None
    norm_a: float
    norm_b: float


def _flatten_lora_pair(
    lora_a: torch.Tensor, lora_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert 2D Linear or 4D Conv2d LoRA factors to 2D float32 matrices (A: [r, in], B: [out, r]).

    For Conv2d adapters in PEFT/Diffusers:
      - lora_A has shape (r, in_c, kh, kw) -> reshaped to (r, in_c * kh * kw)
      - lora_B has shape (out_c, r, 1, 1)  -> reshaped to (out_c, r)
    """
    a = lora_a.detach().to(device="cpu", dtype=torch.float32)
    b = lora_b.detach().to(device="cpu", dtype=torch.float32)

    if a.ndim > 2:
        a = a.reshape(a.shape[0], -1)
    if b.ndim > 2:
        b = b.reshape(b.shape[0], -1)

    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(
            f"Expected 2D or ND LoRA tensors, got shapes "
            f"{tuple(lora_a.shape)} and {tuple(lora_b.shape)}"
        )
    if b.shape[1] != a.shape[0]:
        raise ValueError(
            f"Incompatible LoRA rank dimensions: "
            f"B has shape {tuple(b.shape)}, A has shape {tuple(a.shape)}"
        )
    return a, b


def _core_singular_values(a: torch.Tensor, b: torch.Tensor, scaling: float) -> torch.Tensor:
    """Compute exact singular values of scaling * (B @ A) using reduced QR.

    Let B = Q_B R_B and A^T = Q_A R_A. Then:
        scaling * B @ A = Q_B (scaling * R_B @ R_A^T) Q_A^T
    Because Q_B and Q_A have orthonormal columns, the non-zero singular values of
    scaling * B @ A equal the singular values of the tiny (k_B, k_A) matrix scaling * R_B @ R_A^T.
    """
    if scaling == 0.0 or a.numel() == 0 or b.numel() == 0:
        return torch.zeros(min(a.shape[0], b.shape[0], a.shape[1]), dtype=torch.float32)

    _, r_b = torch.linalg.qr(b, mode="reduced")
    _, r_a = torch.linalg.qr(a.T, mode="reduced")
    core = (float(scaling) * r_b) @ r_a.T
    return torch.linalg.svdvals(core)


def _energy_rank(energy: torch.Tensor, threshold: float) -> int:
    """Smallest k such that cumulative squared singular values reach threshold * total_energy."""
    total = float(energy.sum().item())
    if total <= 0.0:
        return 0
    cumsum = torch.cumsum(energy, dim=0) / total
    hits = torch.nonzero(cumsum >= threshold - 1e-12, as_tuple=False)
    if hits.numel() == 0:
        return int(energy.numel())
    return int(hits[0].item()) + 1


def compute_low_rank_spectrum(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float = 1.0,
) -> LowRankSpectrum:
    """Compute exact singular values, norms, spectral effective rank, and energy ranks."""
    a, b = _flatten_lora_pair(lora_a, lora_b)
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return LowRankSpectrum(
            singular_values=[],
            frobenius_norm=float("nan"),
            spectral_norm=float("nan"),
            effective_rank=0.0,
            rank_90=0,
            rank_95=0,
            rank_99=0,
        )

    svals = _core_singular_values(a, b, scaling)
    svals = torch.clamp(svals, min=0.0)
    energy = svals * svals
    frob = float(torch.sqrt(energy.sum()).item())
    spectral = float(svals[0].item()) if svals.numel() > 0 else 0.0

    sv_sum = float(svals.sum().item())
    if sv_sum <= 0.0 or frob <= 0.0:
        eff_rank = 0.0
    else:
        probs = svals / sv_sum
        nonzero = probs[probs > 1e-12]
        entropy = float(-(nonzero * torch.log(nonzero)).sum().item())
        eff_rank = float(math.exp(entropy))

    return LowRankSpectrum(
        singular_values=[float(v) for v in svals.tolist()],
        frobenius_norm=frob,
        spectral_norm=spectral,
        effective_rank=eff_rank,
        rank_90=_energy_rank(energy, 0.90),
        rank_95=_energy_rank(energy, 0.95),
        rank_99=_energy_rank(energy, 0.99),
    )


def compute_low_rank_diff(
    a1: torch.Tensor,
    b1: torch.Tensor,
    s1: float,
    a2: torch.Tensor,
    b2: torch.Tensor,
    s2: float,
) -> LowRankDiffResult:
    """Compute exact Frobenius difference and cosine similarity between two LoRA deltas.

    Works even when the two checkpoints have different ranks r1 != r2, without ever
    forming the dense (out_features, in_features) delta matrix.
    """
    fa1, fb1 = _flatten_lora_pair(a1, b1)
    fa2, fb2 = _flatten_lora_pair(a2, b2)

    if fa1.shape[1] != fa2.shape[1] or fb1.shape[0] != fb2.shape[0]:
        raise ValueError(
            f"Incompatible output/input shapes for diff: "
            f"({fb1.shape[0]}, {fa1.shape[1]}) vs ({fb2.shape[0]}, {fa2.shape[1]})"
        )

    if not (
        torch.isfinite(fa1).all()
        and torch.isfinite(fb1).all()
        and torch.isfinite(fa2).all()
        and torch.isfinite(fb2).all()
    ):
        return LowRankDiffResult(
            delta_frobenius_norm=float("nan"),
            relative_change=float("nan"),
            cosine_similarity=None,
            norm_a=float("nan"),
            norm_b=float("nan"),
        )

    sv1 = _core_singular_values(fa1, fb1, s1)
    sv2 = _core_singular_values(fa2, fb2, s2)
    norm1 = float(torch.linalg.vector_norm(sv1).item())
    norm2 = float(torch.linalg.vector_norm(sv2).item())

    # Cancellation-free norm of (s2 * B2 @ A2 - s1 * B1 @ A1) using concatenated factors
    b_cat = torch.cat([float(s2) * fb2, -float(s1) * fb1], dim=1)
    a_cat = torch.cat([fa2, fa1], dim=0)
    sv_diff = _core_singular_values(a_cat, b_cat, 1.0)
    diff_norm = float(torch.linalg.vector_norm(sv_diff).item())

    # Exact Frobenius inner product: tr((s1 B1 A1)^T (s2 B2 A2)) = s1 * s2 * tr((A1 A2^T)(B2^T B1))
    if norm1 == 0.0 or norm2 == 0.0:
        cosine: float | None = None
    else:
        inner = float(s1) * float(s2) * float(torch.sum((fa1 @ fa2.T) * (fb1.T @ fb2)).item())
        cosine = max(-1.0, min(1.0, inner / (norm1 * norm2)))

    if norm1 > 0.0:
        rel_change = diff_norm / norm1
    elif norm2 > 0.0:
        rel_change = float("inf")
    else:
        rel_change = 0.0

    return LowRankDiffResult(
        delta_frobenius_norm=diff_norm,
        relative_change=rel_change,
        cosine_similarity=cosine,
        norm_a=norm1,
        norm_b=norm2,
    )


def _merged_delta_overflows(
    a: torch.Tensor,
    b: torch.Tensor,
    scaling: float,
    dtype: torch.dtype,
    *,
    chunk_elements: int = 4_000_000,
) -> bool:
    """Whether any entry of scaling * (B @ A) becomes Inf when stored as dtype.

    The spectral norm cannot answer this: a large singular value can be spread over many
    small entries. By Cauchy-Schwarz every entry is at most max||B_i|| * max||A_j||, which
    clears ordinary adapters without a product. Only the others are multiplied out, a few
    rows at a time, so the dense delta is never held in memory.
    """
    if a.numel() == 0 or b.numel() == 0:
        return False
    scaled_b = b.double() * float(scaling)
    a = a.double()
    limit = torch.finfo(dtype).max
    if float(scaled_b.norm(dim=1).max() * a.norm(dim=0).max()) <= limit:
        return False
    rows = max(1, chunk_elements // a.shape[1])
    return any(
        not torch.isfinite((block @ a).to(dtype)).all() for block in torch.split(scaled_b, rows)
    )


def _check_dtype_fidelity(
    fa: torch.Tensor,
    fb: torch.Tensor,
    scaling: float,
    ref_norm: float,
    target_dtype: torch.dtype,
) -> tuple[float | None, bool, bool]:
    """Measure relative Frobenius error of casting (A, B) to target_dtype."""
    a_cast = fa.to(target_dtype)
    b_cast = fb.to(target_dtype)
    if not (torch.isfinite(a_cast).all() and torch.isfinite(b_cast).all()):
        return None, True, False

    a_back = a_cast.to(torch.float32)
    b_back = b_cast.to(torch.float32)

    cast_norm = float(
        torch.linalg.vector_norm(_core_singular_values(a_back, b_back, scaling)).item()
    )
    if not math.isfinite(cast_norm):
        return None, True, False

    if ref_norm > 0.0 and cast_norm == 0.0:
        return 1.0, False, True

    # Check if the scaled factors overflow when merged in target_dtype
    b_scaled_cast = (fb * float(scaling)).to(target_dtype)
    if not torch.isfinite(b_scaled_cast).all():
        return None, True, False

    diff = compute_low_rank_diff(fa, fb, scaling, a_back, b_back, scaling)
    if not math.isfinite(diff.delta_frobenius_norm):
        return None, True, False

    if _merged_delta_overflows(a_back, b_back, scaling, target_dtype):
        return None, True, False

    rel_err = diff.delta_frobenius_norm / ref_norm if ref_norm > 0.0 else 0.0
    return rel_err, False, False


def check_merge_precision(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float = 1.0,
) -> PrecisionCheckResult:
    """Audit float16 and bfloat16 numerical stability for a LoRA layer."""
    fa, fb = _flatten_lora_pair(lora_a, lora_b)
    if not (torch.isfinite(fa).all() and torch.isfinite(fb).all()):
        return PrecisionCheckResult(
            fp16_rel_error=None,
            bf16_rel_error=None,
            fp16_overflow=True,
            fp16_underflow=False,
            bf16_overflow=True,
            bf16_underflow=False,
        )

    ref_norm = float(torch.linalg.vector_norm(_core_singular_values(fa, fb, scaling)).item())
    fp16_err, fp16_ovf, fp16_unf = _check_dtype_fidelity(fa, fb, scaling, ref_norm, torch.float16)
    bf16_err, bf16_ovf, bf16_unf = _check_dtype_fidelity(fa, fb, scaling, ref_norm, torch.bfloat16)

    return PrecisionCheckResult(
        fp16_rel_error=fp16_err,
        bf16_rel_error=bf16_err,
        fp16_overflow=fp16_ovf,
        fp16_underflow=fp16_unf,
        bf16_overflow=bf16_ovf,
        bf16_underflow=bf16_unf,
    )
