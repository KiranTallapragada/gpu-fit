"""gpu-fit: will this model fit on this GPU, at this context, for this many users (vLLM)?"""

import argparse
import json
import sys
from dataclasses import asdict

import math

from . import __version__
from .calc import (EXTENSIBLE_DEFAULT_UTIL, VLLM_DEFAULT_MAX_NUM_SEQS, VLLM_DEFAULT_UTIL,
                   default_max_num_batched_tokens, estimate, estimate_speed, sizing_for)

DEFAULT_VLLM_VERSION = "0.34"
from .check import run_check
from .gpus import GPUS, get_gpu
from .model import load_model
from .probe import run_probe

TP_SIZES = (1, 2, 4, 8)
# vLLM's own CUDA context is already allocated when it checks free memory at startup.
STARTUP_MARGIN_GIB = 0.5


def resolve_util(gpu_mem: float, args) -> float:
    """gpu_memory_utilization to use. With --reserve-gib, an estimate of the highest value that
    leaves room for other processes holding that much memory on each GPU. (With estimate-based
    sizing, vLLM <= 0.33, vLLM refuses to start if free memory < total x utilization; the 0.5 GiB
    startup margin is an estimate.)"""
    if sizing_for(args.vllm_version) == "extensible":
        # vLLM measures free memory after warmup, so other processes need no utilization cap
        # unless they allocate after vLLM starts (then pass --util explicitly).
        return args.util if args.util is not None else EXTENSIBLE_DEFAULT_UTIL
    util = args.util if args.util is not None else VLLM_DEFAULT_UTIL
    if args.reserve_gib:
        room = gpu_mem - args.reserve_gib - STARTUP_MARGIN_GIB
        cap = math.floor(room / gpu_mem * 100) / 100 if room > 0 else 0.0
        util = min(util, cap) if args.util is not None else cap
    return util


def parse_tokens(text: str) -> int:
    t = text.strip().lower()
    mult = 1
    if t.endswith("k"):
        mult, t = 1024, t[:-1]
    elif t.endswith("m"):
        mult, t = 1024 * 1024, t[:-1]
    return int(float(t) * mult)


def _fmt_tokens(n: int) -> str:
    return f"{n:,}"


def _command(model: str, fit, args, util: float) -> str:
    parts = [f"vllm serve {model}", f"--max-model-len {fit.context}"]
    if fit.tp > 1:
        parts.append(f"--tensor-parallel-size {fit.tp}")
    if args.kv_cache_dtype == "fp8":
        parts.append("--kv-cache-dtype fp8")
    parts.append(f"--max-num-seqs {fit.max_num_seqs}")
    if args.max_num_batched_tokens:
        parts.append(f"--max-num-batched-tokens {args.max_num_batched_tokens}")
    if fit.sizing == "estimate" or args.util is not None:
        # Estimate path: always explicit, because vLLM 0.34+ uses 1.0 when the flag is unset.
        parts.append(f"--gpu-memory-utilization {util}")
    return " \\\n  ".join(parts)


def _batched(args, gpu_mem: float, gpu_name: str) -> int:
    return args.max_num_batched_tokens or default_max_num_batched_tokens(gpu_mem, gpu_name)


def _seqs(args) -> int:
    if args.max_num_seqs:
        return args.max_num_seqs
    return args.concurrency or VLLM_DEFAULT_MAX_NUM_SEQS


def _caveats(spec, gpu_name, args, fit) -> list:
    """Measured caveats that the arithmetic alone cannot show."""
    out = []
    if args.kv_cache_dtype == "fp8" and "L40S" in (gpu_name or ""):
        out.append("in our runs the FP8 KV cache failed to start on an L40S (vLLM 0.31 and 0.34);"
                   " it worked on L4 and A10G. Check it on your setup")
    if fit.sizing == "extensible" and spec.multimodal:
        out.append("vision models on vLLM 0.34 are calibrated on one measured run (Qwen2.5-VL-7B);"
                   " treat this estimate as provisional")
    return out


def report_one(spec, gpu_name, gpu_mem, args, bandwidth_gbs=0) -> int:
    kv_bytes = 1 if args.kv_cache_dtype == "fp8" else 2
    util = resolve_util(gpu_mem, args)
    if util <= 0:
        msg = (f"--reserve-gib {args.reserve_gib} leaves no room for vLLM on a {gpu_mem:.1f} GiB GPU")
        print(json.dumps({"model": spec.name, "gpu": gpu_name, "fits": False, "error": msg})
              if args.json else f"\n✗ {msg}.\n")
        return 1
    fit = estimate(spec, gpu_mem, args.context, args.tp, kv_bytes, util, args.overhead_gib,
                   _seqs(args), sizing_for(args.vllm_version), args.reserve_gib or 0,
                   _batched(args, gpu_mem, gpu_name))
    need = args.concurrency or 1
    ok = fit.kv_pool_gib > 0 and fit.concurrent >= need and fit.slots_ok

    if args.json:
        sp = estimate_speed(spec, bandwidth_gbs, args.context, args.tp, kv_bytes,
                            max(1, min(need, int(fit.concurrent))) if fit.concurrent >= 1 else 1)
        print(json.dumps({"model": spec.name, "gpu": gpu_name, "fits": ok,
                          "gpu_memory_utilization": util, "reserve_gib": args.reserve_gib or 0,
                          "vllm_version": args.vllm_version, **asdict(fit),
                          "speed": asdict(sp) if sp else None}, indent=2))
        return 0 if ok else 1

    print(f"\n{spec.name}  on  {args.tp}× {gpu_name} ({gpu_mem:.1f} GiB each)")
    print(f"context {_fmt_tokens(args.context)} · KV cache {args.kv_cache_dtype}"
          f" · vLLM {args.vllm_version} ({fit.sizing} sizing) · gpu_memory_utilization {util}"
          + (f" (other processes hold {args.reserve_gib:g} GiB per GPU)" if args.reserve_gib else "")
          + "\n")
    rows = [
        ("vLLM budget per GPU", f"{fit.budget_gib:6.1f} GiB"),
        ("  weights", f"{fit.weights_gib:6.1f} GiB"),
        ("  runtime overhead", f"{fit.overhead_gib:6.1f} GiB"),
        ("  left for KV cache", f"{fit.kv_pool_gib:6.1f} GiB"),
        *([("Kept free by vLLM (margin)", f"{fit.margin_gib:6.1f} GiB")] if fit.sizing == "extensible" else []),
        ("KV cache capacity", f"{_fmt_tokens(fit.kv_tokens)} tokens"),
        ("Requests at full context", f"{fit.concurrent:.1f}"),
        ("Longest single request", f"{_fmt_tokens(fit.max_context_one_request)} tokens"),
        ("--max-num-seqs", f"{fit.max_num_seqs}"),
    ]
    if fit.hybrid_slots:
        rows.append(("Hybrid state slots (max seqs)", f"{fit.hybrid_slots}"))
    users = max(1, min(need, int(fit.concurrent))) if fit.concurrent >= 1 else 1
    speed = estimate_speed(spec, bandwidth_gbs, args.context, args.tp, kv_bytes, users)
    if speed and fit.kv_pool_gib > 0:
        rows.append(("Speed, one user (est.)", f"~{speed.single_tok_s:,.0f} tokens/s"))
        if speed.batch > 1:
            rows.append((f"Speed, {speed.batch} users (est.)",
                         f"~{speed.total_tok_s:,.0f} tokens/s total, ~{speed.per_user_tok_s:,.0f} each"))
    for label, value in rows:
        print(f"  {label:<30} {value}")
    for note in spec.notes:
        print(f"  note: {note}")
    for note in _caveats(spec, gpu_name, args, fit):
        print(f"  note: {note}")
    if spec.max_context and args.context > spec.max_context:
        print(f"  note: {spec.name} natively supports {spec.max_context:,} tokens; longer contexts"
              " need RoPE scaling (e.g. YaRN) set in vLLM")
    if speed and fit.kv_pool_gib > 0:
        print("  note: speed is a decode estimate from memory bandwidth; prompt processing not included")

    if fit.kv_pool_gib > 0 and not fit.slots_ok:
        print(f"\n✗ vLLM will refuse to start: --max-num-seqs {fit.max_num_seqs} is more than the"
              f" {fit.hybrid_slots} recurrent-state slots this hybrid model gets."
              f" Use --max-num-seqs {fit.hybrid_slots} or lower.")
    elif fit.kv_pool_gib <= 0:
        print("\n✗ Does not fit: the weights alone exceed the budget. Try --tp, a bigger GPU or a quantised model.")
    elif fit.concurrent < 1:
        tips = ("more GPUs" if args.kv_cache_dtype == "fp8" else "--kv-cache-dtype fp8 or more GPUs")
        print(f"\n✗ vLLM won't start with --max-model-len {fit.context}: one request at that length needs"
              f" more KV cache than fits (about {_fmt_tokens(fit.max_context_one_request)} tokens)."
              f" Use --max-model-len {fit.max_context_one_request} or less, {tips}.")
    elif not ok:
        tips = ("a shorter context or more GPUs" if args.kv_cache_dtype == "fp8"
                else "--kv-cache-dtype fp8, a shorter context or more GPUs")
        print(f"\n✗ Fits, but only {fit.concurrent:.1f} requests at {_fmt_tokens(args.context)} tokens"
              f" (you asked for {need}). Try {tips}.")
    else:
        if args.reserve_gib and fit.sizing == "extensible":
            print("\n  note: start the other processes first; vLLM sizes the KV cache from the memory"
                  " free after its warmup. If they grow after vLLM starts, pass --util to cap vLLM.")
        elif args.reserve_gib:
            print(f"\n  note: start the other processes first; vLLM requests {util * gpu_mem:.1f} GiB"
                  " per GPU (an estimate that keeps a 0.5 GiB margin). If they grow after vLLM"
                  " starts, raise --reserve-gib.")
        print(f"\n✓ Fits. Suggested command:\n\n  {_command(spec.name, fit, args, util)}")
    print()
    return 0 if ok else 1


def report_scan(spec, args) -> int:
    kv_bytes = 1 if args.kv_cache_dtype == "fp8" else 2
    need = args.concurrency or 1
    results = []
    utils = {}
    for gpu in GPUS.values():
        util = resolve_util(gpu.memory_gib, args)
        utils[gpu.name] = util
        for tp in TP_SIZES:
            if util <= 0:
                continue
            fit = estimate(spec, gpu.memory_gib, args.context, tp, kv_bytes, util,
                           args.overhead_gib, _seqs(args), sizing_for(args.vllm_version),
                           args.reserve_gib or 0, _batched(args, gpu.memory_gib, gpu.name))
            if fit.kv_pool_gib > 0 and fit.concurrent >= need and fit.slots_ok:
                results.append((gpu, fit))
                break
        else:
            results.append((gpu, None))

    if args.json:
        print(json.dumps([{"gpu": g.name, "fits": f is not None,
                           "gpu_memory_utilization": utils[g.name],
                           "reserve_gib": args.reserve_gib or 0, **(asdict(f) if f else {})}
                          for g, f in results], indent=2))
        return 0

    print(f"\n{spec.name} · context {_fmt_tokens(args.context)} · {need} request(s) at once"
          f" · KV {args.kv_cache_dtype}"
          + (f" · {args.reserve_gib:g} GiB per GPU held by other processes" if args.reserve_gib else "")
          + "\n")
    print(f"  {'GPU':<13}{'smallest setup':<16}{'requests at full ctx':>22}{'KV tokens':>14}")
    for gpu, fit in results:
        if fit is None:
            print(f"  {gpu.name:<13}" + ("no room after the reserve" if utils[gpu.name] <= 0
                                            else "does not fit on 8 or fewer"))
        else:
            print(f"  {gpu.name:<13}{f'{fit.tp}× {gpu.name}':<16}{fit.concurrent:>22.1f}{_fmt_tokens(fit.kv_tokens):>14}")
    print("\nDetail for one option: gpu-fit MODEL --gpu <name> --tp <n> ...\n")
    return 0


SUBCOMMANDS = ("plan", "check", "probe")


def add_plan_args(p: argparse.ArgumentParser) -> None:
    """The arguments of `gpu-fit plan` (and of the bare `gpu-fit MODEL` alias)."""
    p.add_argument("model", help="Hugging Face id (org/name) or a local model folder")
    p.add_argument("--gpu", help="GPU name, e.g. L40S, H100, A100-80. Omit to compare all.")
    p.add_argument("--gpu-mem-gib", type=float, help="Custom GPU memory instead of --gpu")
    p.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs (default 1)")
    p.add_argument("--context", type=parse_tokens, default=parse_tokens("32k"),
                   help="tokens per request, e.g. 32k, 128k (default 32k)")
    p.add_argument("--concurrency", type=int, help="requests at full context you need at once")
    p.add_argument("--max-num-seqs", type=int,
                   help="vLLM request slots (default: --concurrency, else vLLM's 256)")
    p.add_argument("--max-num-batched-tokens", type=int,
                   help="vLLM's tokens per scheduler step (default: vLLM's, by GPU memory). Only"
                        " sliding-window models depend on it")
    p.add_argument("--kv-cache-dtype", choices=["auto", "fp8"], default="auto")
    p.add_argument("--vllm-version", default=DEFAULT_VLLM_VERSION,
                   help=f"vLLM version to size for (default {DEFAULT_VLLM_VERSION}). 0.34+ sizes the KV"
                        " cache from memory free after warmup; 0.33 and earlier use"
                        " gpu_memory_utilization x memory")
    p.add_argument("--util", type=float,
                   help=f"gpu_memory_utilization (default: {EXTENSIBLE_DEFAULT_UTIL} on vLLM 0.34+,"
                        f" {VLLM_DEFAULT_UTIL} on 0.33 and earlier)")
    p.add_argument("--reserve-gib", type=float, default=0,
                   help="GiB per GPU already used by other processes (OCR, embeddings, a second"
                        " model); shows what still fits beside them, and on vLLM 0.33 and earlier the"
                        " highest --gpu-memory-utilization that leaves room")
    p.add_argument("--overhead-gib", type=float, help="runtime overhead per GPU (default: measured, by model type)")
    p.add_argument("--bandwidth-gbs", type=float, help="GPU memory bandwidth in GB/s (default: from catalog)")
    p.add_argument("--json", action="store_true", help="machine-readable output")


def run_plan(args, parser: argparse.ArgumentParser) -> int:
    """`gpu-fit plan`: size a model against a GPU (or compare all GPUs). vLLM is not contacted."""
    if args.context <= 0:
        parser.error("--context must be greater than 0")
    if args.reserve_gib is None or not math.isfinite(args.reserve_gib) or args.reserve_gib < 0:
        parser.error("--reserve-gib must be a number >= 0")
    if args.util is not None and (not math.isfinite(args.util) or not 0 < args.util <= 1):
        parser.error("--util must be greater than 0 and at most 1")
    if args.max_num_batched_tokens is not None:
        if args.max_num_batched_tokens <= 0:
            parser.error("--max-num-batched-tokens must be greater than 0")
        if args.max_num_batched_tokens < _seqs(args):
            parser.error(f"--max-num-batched-tokens must be at least --max-num-seqs ({_seqs(args)});"
                         " vLLM refuses to start otherwise")

    spec = load_model(args.model)
    if args.gpu_mem_gib:
        return report_one(spec, "custom", args.gpu_mem_gib, args, args.bandwidth_gbs or 0)
    if args.gpu:
        gpu = get_gpu(args.gpu)
        return report_one(spec, gpu.name, gpu.memory_gib, args, args.bandwidth_gbs or gpu.bandwidth_gbs)
    return report_scan(spec, args)


def _add_server_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--url", required=True,
                   help="base URL of the running vLLM server, e.g. http://localhost:8000")
    p.add_argument("--model", help="model id (default: the server's first model at /v1/models)")
    p.add_argument("--api-key", help="bearer token, if the server requires one")
    p.add_argument("--timeout", type=float, default=15.0, help="per-request timeout in seconds (default 15)")
    p.add_argument("--json", action="store_true", help="machine-readable output")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpu-fit", description=__doc__)
    p.add_argument("--version", action="version", version=f"gpu-fit {__version__}")
    sub = p.add_subparsers(dest="command", metavar="{plan,check,probe}")

    plan = sub.add_parser("plan", help="size a model against a GPU (no server needed) [default]",
                          description=__doc__)
    # `--version` also lives on plan so the bare `gpu-fit MODEL --version` alias (and the
    # `--ver` abbreviation) keep working, matching the pre-subcommand CLI.
    plan.add_argument("--version", action="version", version=f"gpu-fit {__version__}")
    add_plan_args(plan)
    plan.set_defaults(_run=run_plan)

    check = sub.add_parser("check", help="compare a running vLLM server with the plan (layers 1-6)")
    _add_server_args(check)
    check.add_argument("--gpu", help="GPU the server runs on (L40S, H100, …) — needed to build the plan")
    check.add_argument("--gpu-mem-gib", type=float, help="GPU memory in GiB instead of --gpu")
    check.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs the server uses (default 1)")
    check.add_argument("--context", type=parse_tokens, default=parse_tokens("32k"),
                       help="context to plan for when the server doesn't report max_model_len (default 32k)")
    check.add_argument("--vllm-version", default=DEFAULT_VLLM_VERSION,
                       help=f"vLLM sizing version for the plan (default {DEFAULT_VLLM_VERSION})")
    check.set_defaults(_run=run_check)

    probe = sub.add_parser("probe", help="measure a running server's tokens/sec vs a baseline (layer 8)")
    _add_server_args(probe)
    probe.add_argument("--baseline", type=float,
                       help="tokens/sec when the GPU was healthy; probe fails below half of it")
    probe.add_argument("--min-tps", type=float, help="fail below this tokens/sec (overrides --baseline)")
    probe.add_argument("--max-tokens", type=int, default=128,
                       help="tokens to generate for the measurement (default 128)")
    probe.set_defaults(_run=run_probe)

    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Back-compat: the bare `gpu-fit MODEL ...` form still works — it routes to `plan`.
    # Only prepend `plan` when the first token is a model, not a subcommand or a top-level flag.
    if argv and argv[0] not in SUBCOMMANDS and argv[0] not in ("-h", "--help", "--version"):
        argv = ["plan", *argv]
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "_run", None):
        parser.print_help()
        return 2
    sub = parser._subparsers._group_actions[0].choices[args.command]  # the subparser, for .error()
    return args._run(args, sub)


if __name__ == "__main__":
    sys.exit(main())
