"""lorascope: fast CPU-only diagnostics and exact low-rank SVD analysis for LoRA adapters."""

from .analyzer import (
    AdapterReport,
    DiffReport,
    Issue,
    LayerDiff,
    LayerMetrics,
    ModuleGroupSummary,
    diff_adapters,
    inspect_adapter,
)
from .formatters import (
    format_diff_terminal,
    format_inspect_terminal,
    format_rank_terminal,
    render_html_report,
)
from .loader import AdapterConfig, LoadedAdapter, LoraLayerWeights, load_adapter

__version__ = "0.1.2"

__all__ = [
    "__version__",
    "AdapterConfig",
    "AdapterReport",
    "DiffReport",
    "Issue",
    "LayerDiff",
    "LayerMetrics",
    "LoadedAdapter",
    "LoraLayerWeights",
    "ModuleGroupSummary",
    "diff_adapters",
    "format_diff_terminal",
    "format_inspect_terminal",
    "format_rank_terminal",
    "inspect_adapter",
    "load_adapter",
    "render_html_report",
]
