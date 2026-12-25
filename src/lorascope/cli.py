"""Command-line interface for lorascope."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from . import __version__
from .analyzer import diff_adapters, inspect_adapter
from .demo import create_demo_adapter
from .formatters import (
    format_diff_terminal,
    format_inspect_terminal,
    format_rank_terminal,
    render_html_report,
    to_json,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lorascope",
        description=(
            "Fast CPU-only diagnostics, exact low-rank SVD analysis, and diffing for LoRA adapters."
        ),
    )
    parser.add_argument("--version", action="version", version=f"lorascope {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser(
        "inspect", help="Inspect a LoRA adapter directory, file, or HF repo ID."
    )
    p_inspect.add_argument(
        "source", help="Local directory, .safetensors/.bin file, or Hugging Face repo ID."
    )
    p_inspect.add_argument(
        "--adapter", default=None, help="Adapter name to inspect in multi-adapter files."
    )
    p_inspect.add_argument(
        "--top", type=int, default=12, help="Number of layers to display (default: 12)."
    )
    p_inspect.add_argument("--all", dest="all_layers", action="store_true", help="Show all layers.")
    p_inspect.add_argument(
        "--collapse-threshold",
        type=float,
        default=0.25,
        help="Flag RANK_COLLAPSE when effective_rank / r is below this threshold (default: 0.25).",
    )
    p_inspect.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")
    p_inspect.add_argument(
        "--html", dest="html_out", default=None, help="Write self-contained HTML report to path."
    )
    p_inspect.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit with code 1 if any error-severity finding is detected.",
    )
    p_inspect.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")

    p_rank = sub.add_parser(
        "rank", help="Analyze rank utilization and suggest safe rank reductions."
    )
    p_rank.add_argument(
        "source", help="Local directory, .safetensors/.bin file, or Hugging Face repo ID."
    )
    p_rank.add_argument("--adapter", default=None, help="Adapter name in multi-adapter files.")
    p_rank.add_argument(
        "--energy",
        type=float,
        default=0.95,
        choices=[0.90, 0.95, 0.99],
        help="Cumulative squared singular value energy threshold (default: 0.95).",
    )
    p_rank.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")
    p_rank.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")

    p_diff = sub.add_parser("diff", help="Compare two LoRA checkpoints layer-by-layer.")
    p_diff.add_argument("source_a", help="First LoRA checkpoint (baseline).")
    p_diff.add_argument("source_b", help="Second LoRA checkpoint (updated).")
    p_diff.add_argument("--adapter-a", default=None, help="Adapter name in checkpoint A.")
    p_diff.add_argument("--adapter-b", default=None, help="Adapter name in checkpoint B.")
    p_diff.add_argument(
        "--top", type=int, default=15, help="Number of layers to display (default: 15)."
    )
    p_diff.add_argument("--all", dest="all_layers", action="store_true", help="Show all layers.")
    p_diff.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")
    p_diff.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")

    p_demo = sub.add_parser("demo", help="Run lorascope on a generated synthetic LoRA adapter.")
    p_demo.add_argument(
        "--html", dest="html_out", default=None, help="Write demo HTML report to path."
    )
    p_demo.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")
    p_demo.add_argument("--no-color", action="store_true", help="Disable ANSI color output.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    color = False if getattr(args, "no_color", False) else None

    try:
        if args.command == "inspect":
            report = inspect_adapter(
                args.source,
                adapter_name=args.adapter,
                collapse_threshold=args.collapse_threshold,
            )
            if args.html_out:
                out_path = Path(args.html_out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(render_html_report(report), encoding="utf-8")
            if args.as_json:
                print(to_json(report))
            else:
                print(
                    format_inspect_terminal(
                        report, top=args.top, all_layers=args.all_layers, color=color
                    )
                )
            if args.fail_on_error and report.status == "ERROR":
                return 1
            return 0

        if args.command == "rank":
            report = inspect_adapter(args.source, adapter_name=args.adapter)
            if args.as_json:
                print(to_json(report))
            else:
                print(format_rank_terminal(report, energy=args.energy, color=color))
            return 0

        if args.command == "diff":
            diff_rep = diff_adapters(
                args.source_a,
                args.source_b,
                adapter_name_a=args.adapter_a,
                adapter_name_b=args.adapter_b,
            )
            if args.as_json:
                print(to_json(diff_rep))
            else:
                print(
                    format_diff_terminal(
                        diff_rep, top=args.top, all_layers=args.all_layers, color=color
                    )
                )
            return 0

        if args.command == "demo":
            with tempfile.TemporaryDirectory(prefix="lorascope_demo_") as tmp:
                demo_dir = create_demo_adapter(tmp)
                report = inspect_adapter(demo_dir)
                report.source = "synthetic/demo-lora-adapter"
                if args.html_out:
                    out_path = Path(args.html_out)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(render_html_report(report), encoding="utf-8")
                if args.as_json:
                    print(to_json(report))
                else:
                    print(format_inspect_terminal(report, all_layers=True, color=color))
            return 0

    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
