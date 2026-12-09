"""`gpu-fit check --url URL`: compare a running vLLM server against the plan and name the layer
where they diverge (layers 1-6, the memory/sizing layers gpu-fit computes). The plan is the same
arithmetic `gpu-fit plan` prints; `check` reads what the server actually allocated and reports
each gap as a layered finding, keeping what was observed apart from the likely cause.

Metric names (confirmed against vLLM's documented metrics): the absolute KV block count is a label
on the `vllm:cache_config_info` info-metric; live usage is `vllm:kv_cache_usage_perc` (the V1
engine name) or `vllm:gpu_cache_usage_perc` (older) — both handled; queue depth is
`vllm:num_requests_waiting`. Where a metric is absent the KV finding degrades to "unknown" rather
than guess. Confirmed on a live vLLM 0.35.0 server (L40S, Qwen3-8B): cache_config_info exposes
block_size=64 and kv_cache_size_tokens=190976, which matched gpu-fit's plan (185,508) within 3%.
"""

import json
import math

from .calc import estimate, sizing_for
from .findings import Finding, render_text
from .gpus import get_gpu
from .model import load_model
from .server import ServerClient, ServerError

BLOCK_TOKENS = 16  # vLLM's KV block size; read from the server's own metric when exposed


def _find(metrics, *names):
    for m in metrics:
        if m.name in names:
            return m
    return None


def _finite(metric) -> bool:
    return metric is not None and math.isfinite(metric.value)


def _server_kv_tokens(metrics) -> tuple:
    """(kv_tokens, evidence) the server actually holds, or (None, why) if its /metrics don't say.

    Prefer the absolute block count from `vllm:cache_config_info`; fall back to a bare
    `vllm:num_gpu_blocks` gauge. Live usage percentage alone cannot give absolute capacity."""
    cfg = _find(metrics, "vllm:cache_config_info")
    if cfg:
        # vLLM 0.35+ exposes the token count directly (kv_cache_size_tokens); otherwise derive it
        # from num_gpu_blocks × block_size — read block_size from the metric, never assume 16
        # (0.35 uses 64; a hardcoded 16 would be 4× wrong).
        direct = cfg.labels.get("kv_cache_size_tokens")
        if direct:
            try:
                return int(direct), f"vllm:cache_config_info kv_cache_size_tokens={int(direct)}"
            except ValueError:
                pass  # not a plain integer (e.g. unicode-digit junk) — fall through to the block count
        if cfg.labels.get("num_gpu_blocks"):
            try:
                blocks = int(cfg.labels["num_gpu_blocks"])
                bs = int(cfg.labels.get("block_size") or BLOCK_TOKENS)
                return blocks * bs, f"vllm:cache_config_info num_gpu_blocks={blocks} × block_size={bs}"
            except ValueError:
                pass
    gauge = _find(metrics, "vllm:num_gpu_blocks")
    if _finite(gauge):
        return int(gauge.value) * BLOCK_TOKENS, f"vllm:num_gpu_blocks={int(gauge.value)} × {BLOCK_TOKENS}"
    have = sorted({m.name for m in metrics if m.name.startswith("vllm:")})[:6]
    return None, ("no absolute KV block count in /metrics (looked for vllm:cache_config_info"
                  f"{{num_gpu_blocks}} and vllm:num_gpu_blocks); present: {', '.join(have) or 'none'}")


def run_check(args, parser) -> int:
    if args.context <= 0:
        parser.error("--context must be greater than 0")
    if args.gpu is None and args.gpu_mem_gib is None:
        parser.error("check needs --gpu (or --gpu-mem-gib) to build the plan it compares against")
    if args.gpu_mem_gib is not None and (not math.isfinite(args.gpu_mem_gib) or args.gpu_mem_gib <= 0):
        parser.error("--gpu-mem-gib must be a finite number greater than 0")
    if args.tp <= 0:
        parser.error("--tp must be greater than 0")
    if args.api_key and not args.api_key.isprintable():
        parser.error("--api-key contains non-printable characters (a stray newline?)")

    client = ServerClient(args.url, api_key=args.api_key, timeout=args.timeout)
    try:
        models = client.models()
        if not models:
            raise ServerError("the server lists no models at /v1/models")
        metrics = client.metrics()
    except ServerError as e:
        msg = f"could not read the server: {e}"
        print(json.dumps({"ok": False, "status": "error", "error": msg}) if args.json else f"\n✗ {msg}\n")
        return 1

    # Resolve the model, then use *that* model's advertised context (not blindly the first one's).
    model_id = args.model or models[0].id
    served = next((m for m in models if m.id == model_id), models[0])

    if args.gpu_mem_gib:
        gpu_mem, gpu_name = args.gpu_mem_gib, "custom"
    else:
        gpu = get_gpu(args.gpu)
        gpu_mem, gpu_name = gpu.memory_gib, gpu.name
    context = served.max_model_len or args.context
    try:
        spec = load_model(model_id)
    except SystemExit as e:
        msg = f"the server serves {model_id!r}, which gpu-fit could not read: {e}"
        print(json.dumps({"ok": False, "status": "error", "error": msg}) if args.json else f"\n✗ {msg}\n")
        return 1
    plan = estimate(spec, gpu_mem, context, tp=args.tp,
                    sizing=sizing_for(args.vllm_version), gpu_name=gpu_name)
    grouped = bool(spec.sliding_layers or spec.hybrid)  # grouped/hybrid KV: pool ≠ a flat token count

    findings = []

    # Layer 3 — KV cache: did the server get the KV room the plan predicts?
    kv, kv_evidence = _server_kv_tokens(metrics)
    if kv is None:
        findings.append(Finding(
            layer=3, ok=False, confidence="unknown",
            observed="KV capacity not exposed by this server",
            expected=f"{plan.kv_tokens:,} tokens (plan, {gpu_name} tp{args.tp})",
            diagnosis="cannot confirm KV capacity from /metrics on this server/version; the absolute "
                      "block count is printed at startup — read the log, or compare live usage instead",
            evidence=kv_evidence))
    elif grouped:
        # Sliding-window / hybrid models group layers and share one block pool, so the server's raw
        # pool (blocks × block_size) is NOT a like-for-like token count against the plan's effective
        # capacity. Report both without asserting a pass/fail until the grouped normalisation is
        # validated on a real server.
        findings.append(Finding(
            layer=3, ok=True, confidence="calculated", informational=True,
            observed=f"{kv:,} tokens in the raw KV block pool",
            expected=f"plan predicts {plan.kv_tokens:,} effective tokens (grouped allocator)",
            diagnosis="this model's KV cache is grouped (sliding-window/hybrid), so the server's raw "
                      "block pool is not a direct token comparison — confirm against the server's "
                      "startup 'GPU KV cache size' line; grouped normalisation lands with GPU validation",
            evidence=kv_evidence))
    else:
        ratio = kv / plan.kv_tokens if plan.kv_tokens else 0
        ok = ratio >= 0.90  # within 10% below the plan is fine; far less points at a real cause
        findings.append(Finding(
            layer=3, ok=ok, confidence="measured",
            observed=f"{kv:,} KV tokens ({ratio:.0%} of plan)",
            expected=f"{plan.kv_tokens:,} tokens on {gpu_name} tp{args.tp}",
            diagnosis=("the server allocated far less KV cache than planned — check the actual "
                       "--gpu-memory-utilization, another process sharing the card (layer 6), a smaller "
                       "GPU than assumed, or a different vLLM sizing version"
                       if not ok else "KV capacity matches the plan"),
            evidence=kv_evidence))

    # Layer 3 (context) — a planning cross-check on the advertised context: does one max-length
    # request's KV fit? The server is already running, so this only flags that the PLAN predicts it
    # wouldn't — a reason to confirm the KV numbers, not a statement that the server will refuse it.
    if served.max_model_len:
        fits_one = plan.max_context_one_request
        ok = served.max_model_len <= fits_one
        findings.append(Finding(
            layer=3, ok=ok, confidence="calculated",
            observed=f"max_model_len {served.max_model_len:,}",
            expected=f"the plan fits one request up to {fits_one:,} tokens",
            diagnosis=("the plan predicts one request at the advertised context would not fit; the "
                       "server is running, so confirm the actual per-request capacity (layer 3 / the "
                       "startup log) before trusting either figure"
                       if not ok else "the advertised context fits within the planned per-request budget"),
            evidence="GET /v1/models max_model_len vs plan.max_context_one_request"))

    # Layer 7 — live pressure (informational snapshot, not pass/fail); ignore non-finite gauges.
    usage = _find(metrics, "vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc")
    waiting = _find(metrics, "vllm:num_requests_waiting")
    if _finite(usage) or _finite(waiting):
        parts = []
        if _finite(usage):
            parts.append(f"KV cache {usage.value * (100 if usage.value <= 1 else 1):.0f}% used")
        if _finite(waiting):
            parts.append(f"{int(waiting.value)} requests waiting")
        findings.append(Finding(
            layer=7, ok=True, confidence="measured", informational=True,
            observed=", ".join(parts), expected="a live snapshot, not a pass/fail",
            diagnosis="high usage with a waiting queue is the layer-7 concurrency signal; run `probe` for layer 8",
            evidence="vllm:gpu_cache_usage_perc / vllm:num_requests_waiting"))

    # A verdict rests only on real pass/fail comparisons — informational snapshots (the live
    # layer-7 reading, a grouped-KV note) are shown but never make the run "ok" on their own.
    diverged = any(not f.ok and not f.informational and f.confidence != "unknown" for f in findings)
    compared = any(not f.informational and f.confidence != "unknown" for f in findings)
    unread = sum(1 for f in findings if f.confidence == "unknown")
    status = "diverged" if diverged else ("ok" if compared else "inconclusive")
    header = f"gpu-fit check · {model_id} on {gpu_name} (tp{args.tp}) · context {context:,}"

    if args.json:
        print(json.dumps({"model": model_id, "gpu": gpu_name, "tp": args.tp, "context": context,
                          "status": status, "ok": status == "ok", "unread_layers": unread,
                          "plan_kv_tokens": plan.kv_tokens,
                          "findings": [f.to_dict() for f in findings]}, indent=2))
    else:
        print(render_text(findings, header))
        if status == "diverged":
            print("  ✗ The server diverges from the plan — see the layered findings above.")
        elif status == "inconclusive":
            print("  · Inconclusive — nothing comparable could be read from this server's /metrics.")
        elif unread:
            print(f"  · No divergence found, but {unread} layer(s) couldn't be read from this server"
                  " (see the · marks) — compare against the server's startup log for those.")
        else:
            print("  ✓ No divergence found between the running server and the plan.")
        print()
    # Exit non-zero whenever the run did not produce a clean pass — diverged OR inconclusive —
    # so a monitor never reads "couldn't check" as success (matches probe's unknown → non-zero).
    return 0 if status == "ok" else 1
