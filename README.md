# lorascope

[![CI](https://github.com/Smartkamel/lorascope/actions/workflows/ci.yml/badge.svg)](https://github.com/Smartkamel/lorascope/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/lorascope.svg)](https://pypi.org/project/lorascope/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Fast CPU-only diagnostics, exact low-rank SVD analysis, and checkpoint diffing for LoRA and PEFT adapters without loading the base model.

Project page and sample report: [monoguild.com/work/lorascope](https://monoguild.com/work/lorascope/)

![lorascope HTML diagnostic report](assets/report-preview.png)

## Why lorascope?

When fine-tuning LLMs or diffusion models with LoRA, common silent failures are hard to spot from loss curves alone:

- Over-allocated rank where a `r=64` adapter actually uses effective rank 2 or 3 (`RANK_COLLAPSE`).
- Target modules whose `lora_B` weights stayed identically zero (`UNTRAINED_ZERO`).
- Hidden `NaN`/`Inf` values or weights that overflow/underflow when merged in `float16` (`FP16_OVERFLOW`, `FP16_UNDERFLOW`).
- Checkpoint drift between epochs or experiments, including checkpoints trained with different ranks.

`lorascope` inspects raw `.safetensors` or `.bin` adapter weights directly on CPU in milliseconds.

## Exact low-rank math (no dense matrix materialization)

Materializing `B @ A` for a 7B/70B layer (`8192 x 28672`) takes ~900 MB per layer and makes full SVD impractical on CPU. Instead, `lorascope` computes reduced QR decompositions `B = Q_B R_B` and `A^T = Q_A R_A` in `float32`, then runs SVD only on the tiny `(r, r)` core matrix `s * R_B @ R_A^T`.

- Singular values, Frobenius norm, spectral norm, spectral effective rank (Roy & Vetterli), and 90%/95%/99% energy ranks are mathematically exact up to `float32` precision.
- Checkpoint diffs (`s2 * B2 @ A2 - s1 * B1 @ A1`) use concatenated low-rank QR factors so there is no catastrophic cancellation when checkpoints are close, and `diff` works even when `r1 != r2`.

## Supported formats

- Hugging Face PEFT directories (`adapter_model.safetensors` / `adapter_model.bin` + `adapter_config.json`), including `use_rslora`, `rank_pattern`, `alpha_pattern`, Conv2d LoRA weights, DoRA magnitude vectors, and multi-adapter checkpoints (`--adapter <name>`).
- Single `.safetensors` files in Diffusers / Kohya format (`lora_down` / `lora_up` / `alpha`).
- Direct Hugging Face Hub repo IDs (with `pip install "lorascope[hub]"`).

## Installation

```bash
pip install lorascope
```

For direct Hugging Face Hub repo inspection:

```bash
pip install "lorascope[hub]"
```

## Quick start

Run the built-in synthetic demo immediately with zero downloads:

```bash
lorascope demo
```

Example output:

```text
lorascope inspect  synthetic/demo-lora-adapter
Status: ERROR | Format: peft | Layers: 10 | Params: 81.9K (322.5 KB)
adapter=default | dtypes=float32(10) | r=16 | alpha=32
Mean effective rank: 12.69 (79.3% utilization) | Max rank@95% energy: 15

Module Summary
Module     Count  Params  EffRank  Utilization         Mean ||dW||  Zero/LowR
---------  -----  ------  -------  ------------------  -----------  ---------
down_proj      2   16.4K     7.87  49.2% [#####.....]  3728479.750        1/0
k_proj         1    8.2K    15.71  98.2% [##########]       13.321        0/0
o_proj         1    8.2K    15.76  98.5% [##########]       13.387        0/0
q_proj         3   24.6K    15.74  98.4% [##########]       13.293        0/0
up_proj        1    8.2K    15.70  98.1% [##########]       12.896        0/0
v_proj         2   16.4K     8.36  52.2% [#####.....]      100.751        0/1

Layers (10 of 10)
Layer                             EffR/r  r@95%     ||dW||_F  fp16 err  Flags
-------------------------------  -------  -----  -----------  --------  --------------
model.layers.2.mlp.down_proj     15.7/16     15  7456959.500       OVF  FP16_OVERFLOW
model.layers.1.self_attn.v_proj   1.0/16      1      188.403     0.03%  RANK_COLLAPSE
model.layers.1.mlp.down_proj      0.0/16      0        0.000     0.00%  UNTRAINED_ZERO
model.layers.0.self_attn.o_proj  15.8/16     15       13.387     0.03%  OK
model.layers.2.self_attn.q_proj  15.8/16     15       13.364     0.03%  OK
model.layers.1.self_attn.q_proj  15.8/16     15       13.332     0.03%  OK
model.layers.0.self_attn.k_proj  15.7/16     15       13.321     0.03%  OK
model.layers.0.self_attn.q_proj  15.7/16     15       13.183     0.03%  OK
model.layers.0.self_attn.v_proj  15.7/16     15       13.100     0.03%  OK
model.layers.1.mlp.up_proj       15.7/16     15       12.896     0.03%  OK

Findings (3)
  [WARN:UNTRAINED_ZERO] model.layers.1.mlp.down_proj: Effective delta matrix is identically zero (adapter may be untrained).
  [WARN:RANK_COLLAPSE] model.layers.1.self_attn.v_proj: Low rank utilization: effective rank 1.00 / 16 (6.3%, 95% energy in 1 dims).
  [ERROR:FP16_OVERFLOW] model.layers.2.mlp.down_proj: Casting adapter weights or scaled delta to float16 produces Inf/NaN.
```

## Public Hugging Face Hub snapshot

Running `lorascope inspect <repo-id>` directly on 5 popular public PEFT adapters on CPU (no base model loaded):

| Adapter | Layers | Configured `r` | Mean EffRank (Util) | Mean `r@95%` | Findings |
| --- | ---: | ---: | ---: | ---: | --- |
| `AtomicChat/Qwen4-35B-A3B-Pi-LoRA` | 2 | 8 | 7.67 (95.9%) | 8.00 | Healthy |
| `McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised` | 224 | 16 | 10.19 (63.7%) | 7.46 | 3 `RANK_COLLAPSE` |
| `AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA` | 96 | 16 | 12.67 (79.2%) | 10.78 | Healthy |
| `qylu4156/strongreject-15k-v1` | 126 | 8 | 5.97 (74.6%) | 4.83 | 1 `RANK_COLLAPSE` (`layers.17.q_proj` 1.99/8) |
| `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` | 310 | 8 | 5.21 (65.1%) | 4.10 | Healthy |

## CLI usage

```bash
# Inspect a local PEFT directory, .safetensors file, or HF repo ID
lorascope inspect ./path/to/adapter

# Export a self-contained interactive HTML report (filterable table + SVG singular value spectra)
lorascope inspect ./path/to/adapter --html report.html

# Fail CI if NaN/Inf, shape mismatch, orphan weights, or fp16 overflow are detected
lorascope inspect ./path/to/adapter --fail-on-error --json

# Check rank utilization and safe rank reduction suggestions
lorascope rank ./path/to/adapter --energy 0.95

# Compare two checkpoints (even across different ranks)
lorascope diff ./checkpoint-100 ./checkpoint-500
```

## Python API

```python
from lorascope import diff_adapters, inspect_adapter, render_html_report

report = inspect_adapter("./my-lora-adapter")
print(report.status, report.mean_effective_rank, report.recommended_rank_95)

for issue in report.issues:
    print(issue.severity, issue.code, issue.layer, issue.message)

html = render_html_report(report)
diff = diff_adapters("./ckpt-epoch1", "./ckpt-epoch3")
print("Mean cosine similarity:", diff.mean_cosine_similarity)
```

## Development

```bash
pip install -e ".[dev]"
ruff check src tests
ruff format --check src tests
pytest -v
```

## License

MIT
