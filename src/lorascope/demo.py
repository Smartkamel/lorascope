"""Synthetic LoRA adapter generator for instant local demos and benchmarking."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def create_demo_adapter(output_dir: str | Path, *, seed: int = 42) -> Path:
    """Write a realistic synthetic PEFT LoRA adapter showcasing healthy and anomalous layers."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    gen = torch.Generator().manual_seed(seed)
    rank = 16
    alpha = 32
    d_in, d_out = 256, 256

    tensors: dict[str, torch.Tensor] = {}
    module_specs = [
        ("model.layers.0.self_attn.q_proj", "healthy"),
        ("model.layers.0.self_attn.k_proj", "healthy"),
        ("model.layers.0.self_attn.v_proj", "healthy"),
        ("model.layers.0.self_attn.o_proj", "healthy"),
        ("model.layers.1.self_attn.q_proj", "healthy"),
        ("model.layers.1.self_attn.v_proj", "collapsed"),
        ("model.layers.1.mlp.up_proj", "healthy"),
        ("model.layers.1.mlp.down_proj", "untrained"),
        ("model.layers.2.self_attn.q_proj", "healthy"),
        ("model.layers.2.mlp.down_proj", "fp16_overflow"),
    ]

    for prefix, mode in module_specs:
        full = f"base_model.model.{prefix}"
        if mode == "healthy":
            a = torch.randn((rank, d_in), generator=gen, dtype=torch.float32) * 0.08
            b = torch.randn((d_out, rank), generator=gen, dtype=torch.float32) * 0.08
        elif mode == "collapsed":
            # Effectively rank-1 update hidden inside a rank-16 adapter
            u = torch.randn((d_out, 1), generator=gen, dtype=torch.float32) * 0.6
            v = torch.randn((1, d_in), generator=gen, dtype=torch.float32) * 0.6
            a = torch.zeros((rank, d_in), dtype=torch.float32)
            b = torch.zeros((d_out, rank), dtype=torch.float32)
            a[0:1, :] = v
            b[:, 0:1] = u
            a += torch.randn((rank, d_in), generator=gen, dtype=torch.float32) * 1e-4
            b += torch.randn((d_out, rank), generator=gen, dtype=torch.float32) * 1e-4
        elif mode == "untrained":
            a = torch.randn((rank, d_in), generator=gen, dtype=torch.float32) * 0.05
            b = torch.zeros((d_out, rank), dtype=torch.float32)
        elif mode == "fp16_overflow":
            a = torch.randn((rank, d_in), generator=gen, dtype=torch.float32) * 15.0
            b = torch.randn((d_out, rank), generator=gen, dtype=torch.float32) * 15.0
        else:
            raise ValueError(f"Unknown demo mode: {mode}")

        tensors[f"{full}.lora_A.weight"] = a
        tensors[f"{full}.lora_B.weight"] = b

    config = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "use_rslora": False,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
        "base_model_name_or_path": "synthetic/demo-llm",
    }
    with (out / "adapter_config.json").open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)
    save_file(tensors, str(out / "adapter_model.safetensors"))
    return out
