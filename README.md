# lorascope

[![CI](https://github.com/Smartkamel/lorascope/actions/workflows/ci.yml/badge.svg)](https://github.com/Smartkamel/lorascope/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/lorascope.svg)](https://pypi.org/project/lorascope/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Fast CPU-only diagnostics, exact low-rank SVD analysis, and checkpoint diffing for LoRA and PEFT adapters without loading the base model.

Project page and sample report: [monoguild.com/work/lorascope](https://monoguild.com/work/lorascope/)

Live browser inspector (100% client side, drop any `.safetensors` file with zero uploads): [huggingface.co/spaces/smartkamel/lorascope](https://huggingface.co/spaces/smartkamel/lorascope)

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

## Public Hugging Face Hub benchmark (30 adapters, 2,940 layers)

Running `lorascope inspect <repo-id>` on CPU across 30 public Hugging Face PEFT adapters (zero base models loaded, reproduced by `scripts/benchmark_hf_top15.py` with `LORASCOPE_TARGET_COUNT=30`, full MIT dataset on Hugging Face at [smartkamel/lora-svd-benchmark](https://huggingface.co/datasets/smartkamel/lora-svd-benchmark)):

![30 adapter Hugging Face LoRA rank utilization benchmark](assets/hf30-svd-study.png)

Twelve of the 30 public adapters (40%) triggered structural warnings despite looking normal by file size and config alone, while mean rank utilization across active adapters averaged 64.8% (median 68.1%). Every layer in `artek0chumak/bloom-560m-safe-peft` collapsed to effective rank 1.0 out of 8 (12.5% utilization), `UnderTides/Qwen4-35B-A3B-Heretic-LoRA` contained 31 identically zero layers out of 80, `gassser/ago-gpt-oss-20b-stem-v2` hid 12 collapsed layers inside a 56.9% average score, `icml2026-7516/ThinkSafe-Qwen3-0.6B` configured at `r=32` had 10 collapsed layers and 36.4% average utilization, final block query projection collapse recurred across Llama 3 8B, Gemma 2B, and XLM RoBERTa, the SigLIP vision adapter hid an identically zero pooling head projection (`head.attention.out_proj`) alongside a collapsed MLP head (`1.75/16`), and `ybelkada/opt-350m-lora` (12.7k downloads) shipped with all 48 layers identically zero.

| Adapter | Base Model | Layers | Rank `r` | Mean EffRank (Util) | Mean `r@95%` | Findings |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `blaschkelabs/DeepSeek-V4.1-Flash-1214-Abliterated-LoRA` | `DeepSeek-V4.1-Flash-1214` | 80 | 2 | 2.00 (99.9%) | 2.00 | Healthy |
| `AtomicChat/Qwen4-35B-A3B-Pi-LoRA` | `Qwen4-35B-A3B` | 2 | 8 | 7.67 (95.9%) | 8.00 | Healthy |
| `giorgettino/Specialist-ai` | `Qwen3.5-2B` | 24 | 8 | 6.86 (85.8%) | 6.38 | Healthy |
| `vllm/self_cognition_Alice` | `Qwen3-0.6B` | 196 | 8 | 6.86 (85.7%) | 6.24 | Healthy |
| `EthanChen72/human-choice-qwen2.5-0.5b-lora` | `Qwen2.5-0.5B` | 168 | 16 | 13.51 (84.4%) | 11.78 | Healthy |
| `AryanSudhirDev/Reforge-1.5B` | `Qwen2.5-Coder-1.5B-Instruct` | 112 | 8 | 6.49 (81.1%) | 5.68 | Healthy |
| `oxbyte8/SparkBotLLM-1.7B` | `LFM3-1.7B` | 153 | 8 | 6.46 (80.7%) | 5.92 | Healthy |
| `dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA` | `Qwen4-35B-A3B` | 250 | 32 | 25.67 (80.2%) | 22.29 | Healthy |
| `AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA` | `Inkling-2-Mini` | 96 | 16 | 12.67 (79.2%) | 10.78 | Healthy |
| `jackttv/card-scanner-siglip-lora` | SigLIP (unset in cfg) | 165 | 16 | 12.24 (76.5%) | 10.12 | 1 `UNTRAINED_ZERO`, 1 `RANK_COLLAPSE` |
| `qylu4156/strongreject-15k-v1` | `gemma-2b` | 126 | 8 | 5.97 (74.6%) | 4.83 | 1 `RANK_COLLAPSE` (`layers.17.q_proj` 1.99/8) |
| `RheinIndustries/Qwen4-35B-A3B-LangLock-LoRA` | `Qwen4-35B-A3B` | 184 | 8/16 (rsLoRA) | 7.69 (73.4%) | 6.33 | Healthy |
| `MatinAminsabouri/whisper-small-fa-lora` | `whisper-small` | 72 | 16 | 11.02 (68.9%) | 7.89 | 1 `RANK_COLLAPSE` (`decoder.2.v_proj` 2.59/16) |
| `phh/Qwen3-0.6B-TLDR-Lora` | `Qwen3-0.6B` | 56 | 8 | 5.47 (68.4%) | 4.04 | Healthy |
| `Kawon/llama3.1-food-finetune_v14_r8` | `Llama-3.1-8B-Instruct` | 96 | 8 | 5.45 (68.1%) | 3.94 | Healthy |
| `MobiusGaian/openai-community-gpt2-1ba50f30_FT_adapter` | `gpt2` | 36 | 8 | 5.29 (66.1%) | 3.86 | Healthy |
| `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` | `Qwen4-35B-A3B` | 310 | 8 | 5.21 (65.1%) | 4.10 | Healthy |
| `MobiusGaian/openai-community-gpt2-1968c503_FT_adapter` | `gpt2` | 36 | 8 | 5.19 (64.9%) | 3.64 | Healthy |
| `McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised` | `Meta-Llama-3-8B-Instruct` | 224 | 16 | 10.19 (63.7%) | 7.46 | 3 `RANK_COLLAPSE` (`layers.28/30/31.q_proj`) |
| `gassser/ago-gpt-oss-20b-stem-v2` | `gpt-oss-20b` | 96 | 8 | 4.55 (56.9%) | 3.22 | 12 `RANK_COLLAPSE` |
| `augustocsc/gpt2_base_infix_682k` | `gpt2` | 12 | 8 | 4.45 (55.6%) | 2.83 | Healthy |
| `nchapman/Qwen3.5-2B-Heretic-LoRA` | `Qwen3.5-2B` | 30 | 4 | 2.12 (52.9%) | 2.00 | Healthy |
| `nchapman/Qwen3.8-27B-Heretic-LoRA` | `Qwen3.8-27B` | 100 | 4 | 2.05 (51.2%) | 2.00 | Healthy |
| `SriSanthM/Qwen-1.5B-Tweet-Generations` | `Qwen2.5-1.5B-Instruct` | 56 | 16 | 8.09 (50.6%) | 4.32 | 2 `RANK_COLLAPSE` |
| `oliverwang15/FinGPT_v31_ChatGLM2_Sentiment_Instruction_LoRA_FT` | `chatglm2-6b` | 28 | 8 | 3.36 (42.1%) | 1.79 | 1 `RANK_COLLAPSE` |
| `icml2026-7516/ThinkSafe-Qwen3-0.6B` | `Qwen3-0.6B` | 56 | 32 | 11.65 (36.4%) | 3.91 | 10 `RANK_COLLAPSE` |
| `dominguesm/xlm-roberta-base-lora-language-detection` | `xlm-roberta-base` | 24 | 8 | 2.88 (36.0%) | 1.29 | 1 `RANK_COLLAPSE` (`layer.11.query` 1.21/8) |
| `UnderTides/Qwen4-35B-A3B-Heretic-LoRA` | `Qwen4-35B-A3B` | 80 | 3 | 0.68 (22.8%) | 0.61 | 31 `UNTRAINED_ZERO` |
| `artek0chumak/bloom-560m-safe-peft` | `bloom-560m` | 24 | 8 | 1.00 (12.5%) | 1.00 | 24 `RANK_COLLAPSE` (all layers rank 1.0) |
| `ybelkada/opt-350m-lora` | `opt-350m` | 48 | 16 | 0.00 (0.0%) | 0.00 | 48 `UNTRAINED_ZERO` (all layers zero) |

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

## GitHub Action

Run `lorascope` directly in GitHub Actions to catch broken LoRA checkpoints before publishing or merging:

```yaml
- uses: Smartkamel/lorascope@v0.1.3
  with:
    source: ./path/to/adapter
    fail-on-error: "true"
    html-out: ./lorascope-report.html
```

Set `install-hub: "true"` if `source` is a Hugging Face Hub repo ID.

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
