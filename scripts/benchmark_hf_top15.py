"""Run exact CPU SVD diagnostics with lorascope across 15 public Hugging Face LoRA adapters."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

from lorascope import inspect_adapter

TARGET_COUNT = int(os.environ.get("LORASCOPE_TARGET_COUNT", "15"))
MAX_UNCACHED_BYTES = int(float(os.environ.get("LORASCOPE_MAX_MB", "35")) * 1024 * 1024)
MAX_PER_OWNER = int(os.environ.get("LORASCOPE_MAX_PER_OWNER", "2"))
OUT_JSON = Path(os.environ.get("LORASCOPE_STUDY_OUT", "hf15-results.json"))
HF_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "hub"

# Exclude CI / synthetic / random test fixtures so every adapter is a real-world public checkpoint
EXCLUDE_SUBSTRINGS = (
    "internal-testing",
    "tiny-random",
    "-random",
    "tiny-opt",
    "dummy",
    "test-lora",
    "testing/",
)


def is_test_fixture(repo_id: str) -> bool:
    low = repo_id.lower()
    return any(tok in low for tok in EXCLUDE_SUBSTRINGS)


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "lorascope-study/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_cached_snapshot(repo_id: str) -> Path | None:
    folder = HF_CACHE_DIR / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    if not folder.exists():
        return None
    for snap in folder.iterdir():
        if (snap / "adapter_config.json").exists() and (
            (snap / "adapter_model.safetensors").exists() or (snap / "adapter_model.bin").exists()
        ):
            return snap
    return None


def find_candidate_adapters(limit: int = 600) -> list[dict]:
    url = (
        f"https://huggingface.co/api/models?filter=peft&sort=downloads&direction=-1"
        f"&limit={limit}&full=true"
    )
    models = fetch_json(url)
    candidates: list[dict] = []
    seen: set[str] = set()

    for m in models:
        if m.get("gated") or m.get("private"):
            continue
        repo_id = m.get("id")
        if not repo_id or repo_id in seen or is_test_fixture(repo_id):
            continue
        siblings = m.get("siblings") or []
        names = {s.get("rfilename") for s in siblings}
        if "adapter_config.json" not in names:
            continue
        if "adapter_model.safetensors" not in names and "adapter_model.bin" not in names:
            continue
        seen.add(repo_id)
        candidates.append(
            {
                "repo_id": repo_id,
                "downloads": int(m.get("downloads") or 0),
                "likes": int(m.get("likes") or 0),
            }
        )
    return candidates


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    seen_done: set[str] = set()
    owner_counts: dict[str, int] = {}

    if OUT_JSON.exists():
        try:
            existing = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                for row in existing:
                    rid = row.get("repo_id")
                    if rid and rid not in seen_done and not is_test_fixture(rid):
                        results.append(row)
                        seen_done.add(rid)
                        owner = rid.split("/")[0].lower()
                        owner_counts[owner] = owner_counts.get(owner, 0) + 1
                OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
                print(
                    f"Resumed {len(results)} real-world results from {OUT_JSON}",
                    flush=True,
                )
        except Exception:
            pass

    if len(results) >= TARGET_COUNT:
        print(f"Already have {len(results)} results.", flush=True)
        return

    candidates = find_candidate_adapters()
    print(f"Found {len(candidates)} real public PEFT candidates on HF Hub", flush=True)

    for cand in candidates:
        if len(results) >= TARGET_COUNT:
            break
        repo_id = cand["repo_id"]
        if repo_id in seen_done:
            continue
        owner = repo_id.split("/")[0].lower()
        if owner_counts.get(owner, 0) >= MAX_PER_OWNER:
            continue

        snap = get_cached_snapshot(repo_id)
        if snap is None:
            try:
                cfg_url = f"https://huggingface.co/{repo_id}/raw/main/adapter_config.json"
                cfg_data = fetch_json(cfg_url)
                if cfg_data.get("peft_type", "LORA").upper() != "LORA":
                    continue
                if cfg_data.get("target_parameters"):
                    continue
                tree = fetch_json(f"https://huggingface.co/api/models/{repo_id}/tree/main")
                wt = next(
                    (
                        x
                        for x in tree
                        if x.get("path") in ("adapter_model.safetensors", "adapter_model.bin")
                    ),
                    None,
                )
                size = int((wt or {}).get("size") or 0)
                if size <= 0 or size > MAX_UNCACHED_BYTES:
                    continue
                size_mb = size / (1024 * 1024)
                print(
                    f"  Downloading {repo_id} ({size_mb:.1f} MB, dl={cand['downloads']})...",
                    flush=True,
                )
            except Exception:
                continue
        else:
            try:
                cfg_data = json.loads((snap / "adapter_config.json").read_text(encoding="utf-8"))
                is_non_lora = cfg_data.get("peft_type", "LORA").upper() != "LORA"
                if is_non_lora or cfg_data.get("target_parameters"):
                    continue
            except Exception:
                continue
            print(f"  Inspecting local cache {repo_id} (dl={cand['downloads']})...", flush=True)

        t0 = time.perf_counter()
        try:
            rep = inspect_adapter(str(snap) if snap is not None else repo_id)
        except Exception as exc:
            print(f"  SKIP {repo_id}: {exc}", flush=True)
            continue
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        if rep.layer_count <= 0:
            continue

        cfg_r = int(rep.config.r or 0)
        if cfg_r <= 0:
            ranks = sorted(layer.rank for layer in rep.layers if layer.rank > 0)
            cfg_r = ranks[len(ranks) // 2] if ranks else 0
        if cfg_r <= 0:
            continue

        issue_counts: dict[str, int] = {}
        for iss in rep.issues:
            issue_counts[iss.code] = issue_counts.get(iss.code, 0) + 1

        max_fp16_err = max(
            (layer.fp16_rel_error for layer in rep.layers if layer.fp16_rel_error is not None),
            default=0.0,
        )
        mean_r95 = sum(layer.rank_95 for layer in rep.layers) / len(rep.layers)
        min_util = min((layer.rank_utilization for layer in rep.layers), default=0.0)
        max_util = max((layer.rank_utilization for layer in rep.layers), default=0.0)
        collapsed_layers = issue_counts.get("RANK_COLLAPSE", 0)
        zero_layers = issue_counts.get("UNTRAINED_ZERO", 0)
        unique_ranks = sorted({layer.rank for layer in rep.layers if layer.rank > 0})

        row = {
            "repo_id": repo_id,
            "downloads": cand["downloads"],
            "likes": cand["likes"],
            "base_model": rep.config.base_model_name or "unknown",
            "layers": rep.layer_count,
            "params": rep.total_params,
            "disk_mb": round(rep.disk_bytes / (1024 * 1024), 2),
            "configured_r": cfg_r,
            "layer_ranks": unique_ranks,
            "lora_alpha": rep.config.lora_alpha,
            "use_rslora": bool(rep.config.use_rslora),
            "mean_effective_rank": round(rep.mean_effective_rank, 2),
            "mean_utilization_pct": round(rep.mean_utilization * 100, 1),
            "min_utilization_pct": round(min_util * 100, 1),
            "max_utilization_pct": round(max_util * 100, 1),
            "mean_rank_95": round(mean_r95, 2),
            "recommended_rank_95": rep.recommended_rank_95,
            "collapsed_layers": collapsed_layers,
            "zero_layers": zero_layers,
            "status": rep.status,
            "issues": issue_counts,
            "max_fp16_err": round(float(max_fp16_err), 6),
            "elapsed_ms": elapsed_ms,
        }
        results.append(row)
        seen_done.add(repo_id)
        owner_counts[owner] = owner_counts.get(owner, 0) + 1
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
        eff = row["mean_effective_rank"]
        util = row["mean_utilization_pct"]
        print(
            f"[{len(results):2d}/{TARGET_COUNT}] {repo_id} | dl={cand['downloads']} | "
            f"r={cfg_r} (ranks={unique_ranks}) eff={eff} ({util}%) | "
            f"r95={row['mean_rank_95']} | issues={issue_counts} | {elapsed_ms}ms",
            flush=True,
        )

    print(f"\nSaved {len(results)} real-world adapter diagnostics to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
