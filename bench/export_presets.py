"""Export model specs for the browser calculator (one JSON file, no network at run time).

Usage: PYTHONPATH=src python3 bench/export_presets.py out.json
"""

import json
import sys
from dataclasses import asdict

from gpu_fit.gpus import GPUS
from gpu_fit.model import load_model

PRESETS = [
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-8B-FP8",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3-32B-FP8",
    "Qwen/Qwen3-32B-AWQ",
    "Qwen/QwQ-32B",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen3-30B-A3B-FP8",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "Qwen/Qwen3-235B-A22B",
    "Qwen/Qwen2.5-72B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen3.8-27B-FP8",
    "Qwen/Qwen3.6-35B-A3B-FP8",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/DeepSeek-R1-0528",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "mistralai/Devstral-Small-2507",
    "mistralai/Mistral-Nemo-Instruct-2407",
    "microsoft/phi-4",
    "microsoft/Phi-4-mini-instruct",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    # Gated upstream: config and file sizes read from a public copy, shown under the upstream name.
    ("meta-llama/Llama-3.2-3B-Instruct", "unsloth/Llama-3.2-3B-Instruct"),
    ("meta-llama/Llama-3.1-8B-Instruct", "unsloth/Llama-3.1-8B-Instruct"),
    ("meta-llama/Llama-3.3-70B-Instruct", "unsloth/Llama-3.3-70B-Instruct"),
    ("google/gemma-3-4b-it", "unsloth/gemma-3-4b-it"),
    ("google/gemma-3-12b-it", "unsloth/gemma-3-12b-it"),
    ("google/gemma-3-27b-it", "unsloth/gemma-3-27b-it"),
]


def main() -> None:
    models = []
    for entry in PRESETS:
        mid, source = entry if isinstance(entry, tuple) else (entry, entry)
        try:
            spec = load_model(source)
        except SystemExit as e:
            print(f"skip {mid}: {e}", file=sys.stderr)
            continue
        d = asdict(spec)
        d.pop("notes", None)
        d["name"] = mid
        if source != mid:
            d["source"] = source  # where the config and file sizes were read from
        models.append(d)
        print(f"ok   {mid}: {spec.weight_bytes / 1024**3:.1f} GiB", file=sys.stderr)
    gpus = [{"name": g.name, "memory_mib": g.memory_mib, "bandwidth_gbs": g.bandwidth_gbs}
            for g in GPUS.values()]
    json.dump({"models": models, "gpus": gpus}, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
