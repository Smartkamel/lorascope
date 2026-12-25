"""CLI, JSON serialization, and HTML report tests."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from lorascope.cli import main
from lorascope.demo import create_demo_adapter


def test_demo_cli_terminal_json_and_html(tmp_path: Path, capsys) -> None:
    html_file = tmp_path / "demo_report.html"
    rc = main(["demo", "--no-color", "--html", str(html_file)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "lorascope inspect" in out
    assert "RANK_COLLAPSE" in out
    assert "UNTRAINED_ZERO" in out
    assert "FP16_OVERFLOW" in out

    html_text = html_file.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "<svg" in html_text
    assert "layerTable" in html_text

    rc_json = main(["demo", "--json"])
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["layer_count"] == 10
    assert parsed["status"] == "ERROR"


def test_inspect_fail_on_error_exit_codes(tmp_path: Path, capsys) -> None:
    demo_dir = create_demo_adapter(tmp_path / "broken")
    assert main(["inspect", str(demo_dir), "--fail-on-error", "--no-color"]) == 1
    _ = capsys.readouterr()

    # Healthy adapter returns 0
    gen = torch.Generator().manual_seed(77)
    healthy = tmp_path / "healthy"
    healthy.mkdir()
    save_file(
        {
            "model.layers.0.q_proj.lora_A.weight": torch.randn((8, 64), generator=gen) * 0.1,
            "model.layers.0.q_proj.lora_B.weight": torch.randn((64, 8), generator=gen) * 0.1,
        },
        str(healthy / "adapter_model.safetensors"),
    )
    assert main(["inspect", str(healthy), "--fail-on-error", "--no-color"]) == 0
    assert "HEALTHY" in capsys.readouterr().out


def test_rank_and_diff_cli_commands(tmp_path: Path, capsys) -> None:
    dir_a = create_demo_adapter(tmp_path / "a", seed=1)
    dir_b = create_demo_adapter(tmp_path / "b", seed=2)

    assert main(["rank", str(dir_a), "--energy", "0.95", "--no-color"]) == 0
    assert "lorascope rank" in capsys.readouterr().out

    assert main(["diff", str(dir_a), str(dir_b), "--json"]) == 0
    diff_data = json.loads(capsys.readouterr().out)
    assert diff_data["common_layers"] == 10


def test_missing_path_returns_exit_code_2(capsys) -> None:
    rc = main(["inspect", "definitely_not_a_real_path_12345"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err
