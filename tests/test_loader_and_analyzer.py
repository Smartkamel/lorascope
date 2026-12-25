"""Tests for adapter loading (PEFT, multi-adapter, Diffusers/Kohya, .bin) and diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from lorascope import diff_adapters, inspect_adapter, load_adapter


def _write_peft_dir(
    path: Path,
    tensors: dict[str, torch.Tensor],
    config: dict | None = None,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "adapter_model.safetensors"))
    if config is not None:
        (path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


def test_rslora_and_alpha_pattern_scaling(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(1)
    tensors = {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(
            (16, 32), generator=gen
        ),
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(
            (32, 16), generator=gen
        ),
        "base_model.model.layers.0.self_attn.v_proj.lora_A.weight": torch.randn(
            (16, 32), generator=gen
        ),
        "base_model.model.layers.0.self_attn.v_proj.lora_B.weight": torch.randn(
            (32, 16), generator=gen
        ),
    }
    cfg = {
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 32,
        "use_rslora": True,
        "alpha_pattern": {"v_proj": 8},
    }
    adp_dir = _write_peft_dir(tmp_path / "rslora", tensors, cfg)
    loaded = load_adapter(adp_dir)
    assert loaded.selected_adapter == "default"
    assert loaded.adapter_names == ["default"]
    by_mod = {layer.module_type: layer for layer in loaded.layers}

    assert math.isclose(by_mod["q_proj"].scaling, 32 / math.sqrt(16))
    assert math.isclose(by_mod["v_proj"].scaling, 8 / math.sqrt(16))


def test_multi_adapter_selection(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(2)
    tensors = {
        "base_model.model.layers.0.q_proj.lora_A.default.weight": torch.randn(
            (4, 16), generator=gen
        ),
        "base_model.model.layers.0.q_proj.lora_B.default.weight": torch.randn(
            (16, 4), generator=gen
        ),
        "base_model.model.layers.0.q_proj.lora_A.sql.weight": torch.randn((8, 16), generator=gen),
        "base_model.model.layers.0.q_proj.lora_B.sql.weight": torch.randn((16, 8), generator=gen),
    }
    adp_dir = _write_peft_dir(tmp_path / "multi", tensors)

    rep_default = inspect_adapter(adp_dir)
    assert rep_default.selected_adapter == "default"
    assert rep_default.layers[0].rank == 4

    rep_sql = inspect_adapter(adp_dir, adapter_name="sql")
    assert rep_sql.selected_adapter == "sql"
    assert rep_sql.layers[0].rank == 8

    with pytest.raises(ValueError, match="not found"):
        inspect_adapter(adp_dir, adapter_name="missing")


def test_kohya_diffusers_single_safetensors_format(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(3)
    file_path = tmp_path / "flux_style.safetensors"
    save_file(
        {
            "transformer.blocks.0.attn.to_q.lora_down.weight": torch.randn((8, 32), generator=gen)
            * 0.1,
            "transformer.blocks.0.attn.to_q.lora_up.weight": torch.randn((32, 8), generator=gen)
            * 0.1,
            "transformer.blocks.0.attn.to_q.alpha": torch.tensor(16.0),
        },
        str(file_path),
    )

    rep = inspect_adapter(file_path)
    assert rep.format_name == "diffusers/kohya"
    assert rep.layer_count == 1
    assert math.isclose(rep.layers[0].scaling, 2.0)
    assert rep.status == "HEALTHY"


def test_pytorch_bin_format_and_health_anomalies(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(4)
    a_nan = torch.randn((4, 16), generator=gen)
    a_nan[0, 0] = float("nan")
    state = {
        "model.layers.0.q_proj.lora_A.weight": a_nan,
        "model.layers.0.q_proj.lora_B.weight": torch.randn((16, 4), generator=gen),
        "model.layers.0.k_proj.lora_A.weight": torch.randn((4, 16), generator=gen),
        # k_proj is missing lora_B (ORPHAN_WEIGHT)
        "model.layers.0.v_proj.lora_A.weight": torch.randn((4, 16), generator=gen),
        "model.layers.0.v_proj.lora_B.weight": torch.zeros((16, 4)),
        "model.layers.0.o_proj.lora_A.weight": torch.randn((4, 16), generator=gen),
        "model.layers.0.o_proj.lora_B.weight": torch.randn((16, 6), generator=gen),
    }
    bin_path = tmp_path / "adapter_model.bin"
    torch.save(state, bin_path)

    rep = inspect_adapter(bin_path)
    codes = {i.code for i in rep.issues}
    assert rep.status == "ERROR"
    assert {"NAN_OR_INF", "ORPHAN_WEIGHT", "UNTRAINED_ZERO", "SHAPE_MISMATCH"}.issubset(codes)


def test_diff_adapters_common_and_unmatched_layers(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(5)
    a1 = torch.randn((8, 32), generator=gen) * 0.1
    b1 = torch.randn((32, 8), generator=gen) * 0.1

    dir_a = _write_peft_dir(
        tmp_path / "ckpt_a",
        {
            "model.layers.0.q_proj.lora_A.weight": a1.clone(),
            "model.layers.0.q_proj.lora_B.weight": b1.clone(),
            "model.layers.0.k_proj.lora_A.weight": a1.clone(),
            "model.layers.0.k_proj.lora_B.weight": b1.clone(),
        },
        {"r": 8, "lora_alpha": 16},
    )
    dir_b = _write_peft_dir(
        tmp_path / "ckpt_b",
        {
            "model.layers.0.q_proj.lora_A.weight": a1 + 0.01,
            "model.layers.0.q_proj.lora_B.weight": b1.clone(),
            "model.layers.0.v_proj.lora_A.weight": a1.clone(),
            "model.layers.0.v_proj.lora_B.weight": b1.clone(),
        },
        {"r": 8, "lora_alpha": 16},
    )

    rep = diff_adapters(dir_a, dir_b)
    assert rep.common_layers == 1
    assert rep.only_in_a == 1
    assert rep.only_in_b == 1
    assert rep.incompatible_layers == 0
    assert rep.mean_cosine_similarity is not None and 0.9 < rep.mean_cosine_similarity <= 1.0
