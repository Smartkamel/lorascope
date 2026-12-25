"""Load LoRA / PEFT adapters from local directories, safetensors files, or the Hugging Face Hub."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as load_safetensors

# PEFT style:
#   base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
#   base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight
#   base_model.model.model.layers.0.self_attn.q_proj.lora_embedding_A.weight
_PEFT_RE = re.compile(
    r"^(?P<prefix>.+?)\.(?P<kind>lora_A|lora_B|lora_embedding_A|lora_embedding_B|lora_magnitude_vector)"
    r"(?:\.(?P<adapter>(?!weight$)[^.]+))?(?:\.weight)?$"
)

# Diffusers / Kohya style:
#   transformer.blocks.0.attn.to_q.lora_down.weight
#   lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight
#   lora_unet_down_blocks_0_attentions_0_proj_in.alpha
_KOHYA_RE = re.compile(
    r"^(?P<prefix>.+?)\.(?P<kind>lora_down|lora_up|lora\.down|lora\.up|alpha)(?:\.weight)?$"
)

_WEIGHT_FILENAMES = (
    "adapter_model.safetensors",
    "pytorch_lora_weights.safetensors",
    "adapter_model.bin",
    "pytorch_lora_weights.bin",
)


@dataclass
class AdapterConfig:
    """Subset of adapter_config.json relevant for scaling and diagnostics."""

    peft_type: str = "LORA"
    r: int | None = None
    lora_alpha: float | None = None
    use_rslora: bool = False
    use_dora: bool = False
    rank_pattern: dict[str, int] = field(default_factory=dict)
    alpha_pattern: dict[str, float] = field(default_factory=dict)
    base_model_name: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdapterConfig:
        return cls(
            peft_type=str(data.get("peft_type", "LORA")),
            r=int(data["r"]) if data.get("r") is not None else None,
            lora_alpha=float(data["lora_alpha"]) if data.get("lora_alpha") is not None else None,
            use_rslora=bool(data.get("use_rslora", False)),
            use_dora=bool(data.get("use_dora", False)),
            rank_pattern={str(k): int(v) for k, v in (data.get("rank_pattern") or {}).items()},
            alpha_pattern={str(k): float(v) for k, v in (data.get("alpha_pattern") or {}).items()},
            base_model_name=data.get("base_model_name_or_path"),
            raw=dict(data),
        )


@dataclass
class LoraLayerWeights:
    """Paired low-rank weights for a single target module."""

    name: str
    lora_a: torch.Tensor | None = None
    lora_b: torch.Tensor | None = None
    magnitude: torch.Tensor | None = None
    alpha_tensor: float | None = None
    is_embedding: bool = False
    adapter_name: str = "default"
    scaling: float = 1.0
    configured_alpha: float | None = None

    @property
    def module_type(self) -> str:
        """Return the leaf module name (e.g. q_proj, down_proj, to_k)."""
        parts = self.name.split(".")
        return parts[-1] if parts else self.name

    @property
    def layer_index(self) -> int | None:
        """Extract the first numeric layer/block index if present in the module path."""
        for token in self.name.split("."):
            if token.isdigit():
                return int(token)
        match = re.search(r"(?:layers|blocks|h)_(\d+)_", self.name)
        if match:
            return int(match.group(1))
        return None


@dataclass
class LoadedAdapter:
    """Normalized representation of a loaded LoRA adapter."""

    source: str
    weights_path: str
    disk_bytes: int
    config: AdapterConfig
    layers: list[LoraLayerWeights]
    adapter_names: list[str]
    selected_adapter: str
    unmatched_keys: list[str]
    format_name: str


def _resolve_pattern(module_name: str, pattern_map: dict[str, Any]) -> Any | None:
    """Match PEFT rank_pattern / alpha_pattern keys against a full module name."""
    if not pattern_map:
        return None
    if module_name in pattern_map:
        return pattern_map[module_name]
    for pattern, value in pattern_map.items():
        if module_name.endswith(f".{pattern}") or module_name == pattern:
            return value
        try:
            if re.search(pattern, module_name):
                return value
        except re.error:
            continue
    return None


def _compute_scaling(
    module_name: str,
    rank: int,
    config: AdapterConfig,
    alpha_tensor: float | None,
) -> tuple[float, float | None]:
    """Compute effective LoRA scaling factor for a layer."""
    if rank <= 0:
        return 1.0, alpha_tensor

    alpha: float | None = alpha_tensor
    if alpha is None:
        matched_alpha = _resolve_pattern(module_name, config.alpha_pattern)
        if matched_alpha is not None:
            alpha = float(matched_alpha)
        elif config.lora_alpha is not None:
            alpha = float(config.lora_alpha)

    if alpha is None:
        return 1.0, None

    if config.use_rslora:
        return alpha / math.sqrt(rank), alpha
    return alpha / float(rank), alpha


def _resolve_local_files(source: str) -> tuple[Path, Path | None]:
    """Resolve a local path (file or directory) or optional Hugging Face Hub repo ID."""
    path = Path(source)
    if path.exists():
        if path.is_file():
            cfg = path.parent / "adapter_config.json"
            return path, cfg if cfg.is_file() else None

        cfg = path / "adapter_config.json"
        for filename in _WEIGHT_FILENAMES:
            candidate = path / filename
            if candidate.is_file():
                return candidate, cfg if cfg.is_file() else None

        safetensors_files = sorted(path.glob("*.safetensors"))
        if len(safetensors_files) == 1:
            return safetensors_files[0], cfg if cfg.is_file() else None
        if len(safetensors_files) > 1:
            names = ", ".join(f.name for f in safetensors_files[:5])
            raise FileNotFoundError(
                f"Multiple .safetensors files found in {path} ({names}). "
                "Pass the exact file path to inspect."
            )
        raise FileNotFoundError(
            f"No LoRA weight file found in {path}. Expected one of: {', '.join(_WEIGHT_FILENAMES)}"
        )

    # Not a local path: check if it looks like a Hugging Face Hub repo ID (owner/repo)
    if "/" in source and not source.startswith((".", "/", "\\")) and ":" not in source:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise FileNotFoundError(
                f"Path '{source}' does not exist locally. To load adapters directly from "
                "Hugging Face Hub, install with: pip install 'lorascope[hub]'"
            ) from exc

        cfg_path: Path | None = None
        try:
            cfg_path = Path(hf_hub_download(repo_id=source, filename="adapter_config.json"))
        except Exception:
            cfg_path = None

        last_err: Exception | None = None
        for filename in _WEIGHT_FILENAMES:
            try:
                weights_path = Path(hf_hub_download(repo_id=source, filename=filename))
                return weights_path, cfg_path
            except Exception as err:
                last_err = err
        raise FileNotFoundError(
            f"Could not download a LoRA weight file from Hugging Face Hub repo '{source}'."
        ) from last_err

    raise FileNotFoundError(f"Adapter path not found: {source}")


def _load_state_dict(weights_path: Path) -> dict[str, torch.Tensor]:
    """Load tensors on CPU safely from .safetensors or PyTorch .bin/.pt files."""
    if weights_path.suffix == ".safetensors":
        return load_safetensors(str(weights_path), device="cpu")
    obj = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise ValueError(
            f"Expected a state_dict mapping in {weights_path}, got {type(obj).__name__}"
        )
    return {k: v for k, v in obj.items() if isinstance(v, torch.Tensor)}


def load_adapter(source: str | Path, adapter_name: str | None = None) -> LoadedAdapter:
    """Load and pair LoRA matrices from a directory, file, or Hugging Face Hub repo ID."""
    source_str = str(source)
    weights_path, config_path = _resolve_local_files(source_str)
    disk_bytes = weights_path.stat().st_size

    config = AdapterConfig()
    if config_path is not None:
        with config_path.open("r", encoding="utf-8") as fh:
            config = AdapterConfig.from_dict(json.load(fh))

    state_dict = _load_state_dict(weights_path)

    # Group by (adapter_name, module_prefix)
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    unmatched: list[str] = []
    formats_seen: set[str] = set()

    for key, tensor in state_dict.items():
        m_peft = _PEFT_RE.match(key)
        if m_peft:
            formats_seen.add("peft")
            prefix = m_peft.group("prefix")
            kind = m_peft.group("kind")
            adp = m_peft.group("adapter") or "default"
            entry = grouped.setdefault((adp, prefix), {"is_embedding": False})
            if kind in ("lora_A", "lora_embedding_A"):
                entry["a"] = tensor
                if kind == "lora_embedding_A":
                    entry["is_embedding"] = True
            elif kind in ("lora_B", "lora_embedding_B"):
                entry["b"] = tensor
                if kind == "lora_embedding_B":
                    entry["is_embedding"] = True
            elif kind == "lora_magnitude_vector":
                entry["magnitude"] = tensor
            continue

        m_kohya = _KOHYA_RE.match(key)
        if m_kohya:
            formats_seen.add("diffusers/kohya")
            prefix = m_kohya.group("prefix")
            kind = m_kohya.group("kind")
            entry = grouped.setdefault(("default", prefix), {"is_embedding": False})
            if kind in ("lora_down", "lora.down"):
                entry["a"] = tensor
            elif kind in ("lora_up", "lora.up"):
                entry["b"] = tensor
            elif kind == "alpha":
                entry["alpha_tensor"] = float(tensor.detach().float().item())
            continue

        unmatched.append(key)

    available_adapters = sorted({adp for adp, _ in grouped.keys()})
    if not available_adapters:
        available_adapters = ["default"]

    if adapter_name is not None:
        if adapter_name not in available_adapters:
            avail = ", ".join(available_adapters)
            raise ValueError(f"Adapter '{adapter_name}' not found. Available adapters: {avail}")
        selected = adapter_name
    else:
        selected = "default" if "default" in available_adapters else available_adapters[0]

    layers: list[LoraLayerWeights] = []
    for (adp, prefix), entry in sorted(grouped.items(), key=lambda item: item[0][1]):
        if adp != selected:
            continue
        lora_a: torch.Tensor | None = entry.get("a")
        lora_b: torch.Tensor | None = entry.get("b")
        is_emb = bool(entry.get("is_embedding", False))

        # Infer rank for scaling calculation
        rank = 0
        if lora_a is not None and lora_a.ndim >= 2:
            rank = int(lora_a.shape[0])
        elif lora_b is not None and lora_b.ndim >= 2:
            rank = int(lora_b.shape[1])
        elif config.r is not None:
            rank = config.r

        scaling, configured_alpha = _compute_scaling(
            module_name=prefix,
            rank=rank,
            config=config,
            alpha_tensor=entry.get("alpha_tensor"),
        )
        layers.append(
            LoraLayerWeights(
                name=prefix,
                lora_a=lora_a,
                lora_b=lora_b,
                magnitude=entry.get("magnitude"),
                alpha_tensor=entry.get("alpha_tensor"),
                is_embedding=is_emb,
                adapter_name=adp,
                scaling=scaling,
                configured_alpha=configured_alpha,
            )
        )

    format_name = "+".join(sorted(formats_seen)) if formats_seen else "unknown"
    return LoadedAdapter(
        source=source_str,
        weights_path=str(weights_path),
        disk_bytes=disk_bytes,
        config=config,
        layers=layers,
        adapter_names=available_adapters,
        selected_adapter=selected,
        unmatched_keys=sorted(unmatched),
        format_name=format_name,
    )
