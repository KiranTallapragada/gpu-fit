"""`gpu-fit probe --url URL`: layer 8 (health). Send one short, fixed prompt to a running
server and measure tokens/sec. A model that has quietly lost its GPU and fallen back to the CPU
still answers every request — just many times slower — so speed, against a known-healthy
baseline, is the only signal that catches it. Folds gpu-guard's check into gpu-fit.
"""

import json

from .findings import Finding, render_text
from .server import ServerClient, ServerError

# A prompt that reliably produces many tokens, so the measurement is of sustained decode speed.
PROBE_PROMPT = "Count upwards from one, separating the numbers with commas, and do not stop early."
MIN_TOKENS_TO_JUDGE = 16
# A CPU fallback is typically 10x slower or worse, so half the healthy baseline is a wide,
# false-positive-resistant line (gpu-guard uses the same median/2 rule).
SLOW_FRACTION = 0.5


def run_probe(args, parser) -> int:
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be greater than 0")
    if args.baseline is not None and args.baseline <= 0:
        parser.error("--baseline must be greater than 0 (tokens/sec when the GPU was healthy)")
    if args.min_tps is not None and args.min_tps <= 0:
        parser.error("--min-tps must be greater than 0")
    if args.api_key and not args.api_key.isprintable():
        parser.error("--api-key contains non-printable characters (a stray newline?)")

    client = ServerClient(args.url, api_key=args.api_key, timeout=args.timeout)
    try:
        model = args.model
        if not model:
            models = client.models()
            if not models:
                raise ServerError("the server lists no models at /v1/models")
            model = models[0].id
        tokens, seconds = client.timed_completion(model, PROBE_PROMPT, args.max_tokens)
    except ServerError as e:
        msg = f"probe request failed: {e}"
        print(json.dumps({"model": args.model or None, "ok": False, "error": msg})
              if args.json else f"\n✗ {msg}\n")
        return 1

    tps = tokens / seconds if seconds > 0 else 0.0
    # Threshold: an explicit --min-tps wins; otherwise half the baseline, if one was given.
    floor = args.min_tps if args.min_tps is not None else (
        args.baseline * SLOW_FRACTION if args.baseline is not None else None)

    if tokens < MIN_TOKENS_TO_JUDGE:
        finding = Finding(
            layer=8, ok=False, confidence="unknown",
            observed=f"only {tokens} tokens in {seconds:.1f}s",
            expected=f"at least {MIN_TOKENS_TO_JUDGE} tokens to judge speed",
            diagnosis="too few tokens to measure decode speed; raise --max-tokens or check the model stopped early",
            evidence=f"POST /v1/chat/completions, usage.completion_tokens={tokens}")
    elif floor is None:
        finding = Finding(
            layer=8, ok=True, confidence="measured",
            observed=f"{tps:,.1f} tokens/s ({tokens} tokens in {seconds:.1f}s)",
            expected="no baseline given",
            diagnosis="record this as --baseline while the GPU is healthy, then probe against it to catch a silent slowdown",
            evidence=f"POST /v1/chat/completions, {tokens} tokens / {seconds:.2f}s")
    else:
        ok = tps >= floor
        finding = Finding(
            layer=8, ok=ok, confidence="measured",
            observed=f"{tps:,.1f} tokens/s ({tokens} tokens in {seconds:.1f}s)",
            expected=f"at least {floor:,.1f} tokens/s"
                     + (f" (half the {args.baseline:,.1f} baseline)" if args.min_tps is None else ""),
            diagnosis=("decode speed is well below the healthy baseline — likely a CPU fallback or a degraded GPU"
                       if not ok else "decode speed is within range of the baseline"),
            evidence=f"POST /v1/chat/completions, {tokens} tokens / {seconds:.2f}s")

    if args.json:
        print(json.dumps({"model": model, "tokens": tokens, "seconds": round(seconds, 3),
                          "tokens_per_second": round(tps, 2), "ok": finding.ok,
                          "finding": finding.to_dict()}, indent=2))
    else:
        print(render_text([finding], f"gpu-fit probe · {model} · layer 8 (health)"))
        if finding.ok:
            print("  ✓ Healthy.")
            if floor is None:
                print("  → " + finding.diagnosis)
        else:
            print("  ✗ Investigate: " + finding.diagnosis)
        print()
    return 0 if finding.ok else 1
