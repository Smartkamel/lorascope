"""Mathematical correctness tests for exact low-rank SVD, diffing, and precision checks."""

from __future__ import annotations

import math

import pytest
import torch
from safetensors.torch import load_file

from lorascope.demo import create_demo_adapter
from lorascope.math_ops import (
    check_merge_precision,
    compute_low_rank_diff,
    compute_low_rank_spectrum,
)


@pytest.mark.parametrize(
    ("d_out", "d_in", "r", "scaling", "dtype"),
    [
        (64, 48, 8, 2.0, torch.float32),
        (128, 96, 16, 0.5, torch.bfloat16),
        (32, 64, 4, 1.5, torch.float16),
    ],
)
def test_qr_spectrum_matches_dense_svd(
    d_out: int, d_in: int, r: int, scaling: float, dtype: torch.dtype
) -> None:
    gen = torch.Generator().manual_seed(123)
    a = torch.randn((r, d_in), generator=gen, dtype=torch.float32).to(dtype)
    b = torch.randn((d_out, r), generator=gen, dtype=torch.float32).to(dtype)

    spec = compute_low_rank_spectrum(a, b, scaling=scaling)
    dense = scaling * (b.float() @ a.float())
    dense_sv = torch.linalg.svdvals(dense)[:r]

    assert len(spec.singular_values) == r
    assert torch.allclose(torch.tensor(spec.singular_values), dense_sv, atol=1e-4, rtol=1e-4)
    assert math.isclose(
        spec.frobenius_norm, float(torch.linalg.matrix_norm(dense, ord="fro")), rel_tol=1e-4
    )
    assert math.isclose(spec.spectral_norm, float(dense_sv[0]), rel_tol=1e-4)


def test_conv2d_4d_lora_spectrum_matches_dense() -> None:
    gen = torch.Generator().manual_seed(7)
    a = torch.randn((4, 16, 3, 3), generator=gen)
    b = torch.randn((32, 4, 1, 1), generator=gen)

    spec = compute_low_rank_spectrum(a, b, scaling=0.25)
    dense = 0.25 * (b.reshape(32, 4) @ a.reshape(4, 16 * 9))
    dense_frob = float(torch.linalg.matrix_norm(dense, ord="fro"))
    assert math.isclose(spec.frobenius_norm, dense_frob, rel_tol=1e-4)


def test_rank_one_effective_rank_and_energy() -> None:
    gen = torch.Generator().manual_seed(99)
    a = torch.zeros((8, 40))
    b = torch.zeros((50, 8))
    a[0] = torch.randn(40, generator=gen)
    b[:, 0] = torch.randn(50, generator=gen)

    spec = compute_low_rank_spectrum(a, b, scaling=1.0)
    assert math.isclose(spec.effective_rank, 1.0, abs_tol=1e-4)
    assert spec.rank_90 == 1
    assert spec.rank_95 == 1
    assert spec.rank_99 == 1


def test_zero_adapter_spectrum() -> None:
    a = torch.randn((8, 32))
    b = torch.zeros((48, 8))
    spec = compute_low_rank_spectrum(a, b, scaling=2.0)
    assert spec.frobenius_norm == 0.0
    assert spec.effective_rank == 0.0
    assert spec.rank_95 == 0


def test_diff_matches_dense_across_different_ranks() -> None:
    gen = torch.Generator().manual_seed(55)
    a1 = torch.randn((8, 64), generator=gen)
    b1 = torch.randn((48, 8), generator=gen)
    a2 = torch.randn((16, 64), generator=gen)
    b2 = torch.randn((48, 16), generator=gen)

    diff = compute_low_rank_diff(a1, b1, 1.5, a2, b2, 0.75)

    d1 = 1.5 * (b1 @ a1)
    d2 = 0.75 * (b2 @ a2)
    expected_diff_norm = float(torch.linalg.matrix_norm(d2 - d1, ord="fro"))
    expected_n1 = float(torch.linalg.matrix_norm(d1, ord="fro"))
    expected_n2 = float(torch.linalg.matrix_norm(d2, ord="fro"))
    expected_cos = float(torch.sum(d1 * d2) / (expected_n1 * expected_n2))

    assert math.isclose(diff.delta_frobenius_norm, expected_diff_norm, rel_tol=1e-4)
    assert math.isclose(diff.relative_change, expected_diff_norm / expected_n1, rel_tol=1e-4)
    assert diff.cosine_similarity is not None
    assert math.isclose(diff.cosine_similarity, expected_cos, abs_tol=1e-5)


def test_diff_identical_and_negated_adapters() -> None:
    gen = torch.Generator().manual_seed(11)
    a = torch.randn((8, 32), generator=gen)
    b = torch.randn((32, 8), generator=gen)

    same = compute_low_rank_diff(a, b, 1.0, a.clone(), b.clone(), 1.0)
    assert same.delta_frobenius_norm < 1e-4
    assert same.cosine_similarity is not None
    assert math.isclose(same.cosine_similarity, 1.0, abs_tol=1e-5)

    neg = compute_low_rank_diff(a, b, 1.0, a.clone(), -b.clone(), 1.0)
    assert neg.cosine_similarity is not None
    assert math.isclose(neg.cosine_similarity, -1.0, abs_tol=1e-5)


def test_precision_audit_flags_overflow_and_underflow() -> None:
    gen = torch.Generator().manual_seed(3)
    a_ok = torch.randn((4, 32), generator=gen) * 0.1
    b_ok = torch.randn((32, 4), generator=gen) * 0.1
    res_ok = check_merge_precision(a_ok, b_ok, scaling=1.0)
    assert not res_ok.fp16_overflow
    assert not res_ok.fp16_underflow
    assert res_ok.fp16_rel_error is not None and res_ok.fp16_rel_error < 0.01

    a_big = torch.randn((4, 32), generator=gen) * 1e3
    b_big = torch.randn((32, 4), generator=gen) * 1e3
    res_ovf = check_merge_precision(a_big, b_big, scaling=2.0)
    assert res_ovf.fp16_overflow

    a_tiny = torch.ones((4, 16)) * 1e-10
    b_tiny = torch.ones((16, 4)) * 1e-10
    res_unf = check_merge_precision(a_tiny, b_tiny, scaling=1.0)
    assert res_unf.fp16_underflow


def test_large_singular_value_alone_is_not_an_overflow() -> None:
    # Every merged entry is 20, yet the only singular value is 20 * 4096 = 81920 > 65504
    a = torch.ones((1, 4096))
    b = torch.full((4096, 1), 20.0)
    assert compute_low_rank_spectrum(a, b).spectral_norm > torch.finfo(torch.float16).max
    assert not check_merge_precision(a, b).fp16_overflow


def test_overflow_flag_matches_the_dense_merge() -> None:
    gen = torch.Generator().manual_seed(5)
    seen = set()
    for scale in (20.0, 60.0, 90.0, 110.0, 130.0, 200.0):
        a = torch.randn((4, 48), generator=gen) * scale
        b = torch.randn((40, 4), generator=gen) * scale
        a16, b16 = a.half().double(), b.half().double()
        dense = not torch.isfinite((2.0 * b16 @ a16).half()).all()
        assert check_merge_precision(a, b, scaling=2.0).fp16_overflow == bool(dense)
        seen.add(bool(dense))
    assert seen == {True, False}


def test_demo_overflow_layer_really_overflows(tmp_path) -> None:
    tensors = load_file(str(create_demo_adapter(tmp_path) / "adapter_model.safetensors"))
    prefix = "base_model.model.model.layers.2.mlp.down_proj.lora_"
    delta = 2.0 * tensors[f"{prefix}B.weight"] @ tensors[f"{prefix}A.weight"]
    assert not torch.isfinite(delta.half()).all()
