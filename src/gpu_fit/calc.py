"""The vLLM memory model.

Two sizing paths, matching vLLM:

- estimate (vLLM <= 0.33, and 0.34+ with --no-enable-extensible-kv-cache, --kv-cache-memory or
  --num-gpu-blocks-override): vLLM takes `gpu_memory_utilization` (default 0.92) of the card,
  loads the weights, profiles a forward pass (activations, CUDA graphs, non-torch
  allocations), and gives everything left to the KV cache.
- extensible (vLLM >= 0.34 on CUDA/ROCm, the default): vLLM sizes the KV cache from the memory
  actually free after CUDA-graph capture and warmup. It keeps the measured transient peak free
  plus a margin of max(1 GiB, 0.75 x transient), and gpu_memory_utilization defaults to 1.0
  (vllm/v1/worker/extensible_kv_cache.py, measure_kv_cache_bytes).

Weights and KV per token come from the model config. Runtime overhead and the hybrid
padding factor are calibrated against real vLLM runs (bench/results/). More measurements
make them better: see CONTRIBUTING.md.
"""

from dataclasses import dataclass
from typing import Optional

from .model import ModelSpec

GIB = 1024**3
# vLLM's default gpu_memory_utilization (0.92 since at least v0.29; v0.34 sizes the KV cache
# from measured memory instead and uses 1.0 unless you set it).
VLLM_DEFAULT_UTIL = 0.92

# Activations + CUDA graphs + non-torch memory per GPU, at --max-num-seqs 32 and vLLM's 0.92 default.
# Dense text models: grows with model width and is the same on Ampere (A10G) and Ada (L4, L40S):
# measured 1.36 GiB (hidden 2560), 1.81-1.99 (4096), 2.29 (5120) -> about 0.44 + 0.37 GiB per 1,024 of
# hidden size, plus 0.06 GiB so estimates stay at or below measured (bench/results/*.tsv). Other model types keep the L40S-measured constants until measured.
OVERHEAD_DENSE_BASE_GIB = 0.50  # 0.44 fits; +0.06 keeps estimates at or below measured
OVERHEAD_DENSE_PER_1K_HIDDEN_GIB = 0.37
OVERHEAD_TEXT_GIB = 2.15         # MoE, hybrid and latent-KV text models
OVERHEAD_MULTIMODAL_GIB = 2.9    # vLLM also profiles the vision encoder
# vLLM >= 0.34 keeps the vision encoder's profiling peak free for serving: Qwen2.5-VL-7B on an L40S
# kept 4.2 GiB of transient memory. One run only, so this is set to stay at or below what it
# reported (bench/results/l40s-vllm0.34.0.tsv); provisional until more vision models are measured.
OVERHEAD_MULTIMODAL_EXTENSIBLE_GIB = 6.1
# CUDA-graph capture grows with --max-num-seqs: 256 slots cost ~0.85 GiB more than 32.
OVERHEAD_PER_SEQ_GIB = 0.0038
# vLLM >= 0.34: 256 slots cost about 0.55 GiB more than 32 (Qwen3-8B and 14B on an L40S).
OVERHEAD_PER_SEQ_EXTENSIBLE_GIB = 0.0024
BASE_SEQS = 32
# Hybrid models: vLLM pads attention pages to hold recurrent state, so it reports fewer
# KV tokens than attention-only maths. Measured 0.87 and 0.81 on two Qwen hybrids.
HYBRID_EFFICIENCY = 0.84
VLLM_DEFAULT_MAX_NUM_SEQS = 256

# Extensible KV cache (vLLM >= 0.34). Margin constants are vLLM's own (CUDA values).
EXTENSIBLE_MIN_VERSION = (0, 34)
EXTENSIBLE_DEFAULT_UTIL = 1.0
MARGIN_FLOOR_GIB = 1.0
MARGIN_FRACTION = 0.75
# Memory already in use when vLLM first reads free memory (CUDA context, cuBLAS workspace).
# Fitted to vLLM 0.34.0 on an L40S (bench/results/l40s-vllm0.34.0.tsv): with 0.70, the four dense
# models land 0.0-0.7% below what vLLM reported (0.45 left them 0.3-1.2% above).
CUDA_CONTEXT_GIB = 0.70
# Share of the runtime overhead that is the transient activation peak (freed after warmup but
# kept free for serving); the rest (CUDA graphs, non-torch) stays allocated. For the dense models
# measured, vLLM's 1 GiB margin floor applies and this share cancels out of the KV estimate, so
# it only matters for models with a large transient peak. Measured 0.51-0.63 on dense Qwen3.
TRANSIENT_SHARE = 0.55


# Sliding-window models (vllm/v1/core/kv_cache_planning.py, kv_cache_interface.py, both 0.31 and
# 0.34): layers are grouped so every group has the same number of layers (the smaller type's
# count, padded), all groups share one pool of 16-token blocks, and a sliding layer holds
# window - 1 + in-flight tokens per request, plus one block. In-flight tokens are
# max_num_batched_tokens per concurrent batch; async scheduling (on by default) runs two.
BLOCK_TOKENS = 16
ASYNC_BATCHES = 2


def default_max_num_batched_tokens(gpu_mem_gib: float, gpu_name: str = "") -> int:
    """vLLM's `vllm serve` default (vllm/engine/arg_utils.py), chosen by the card's memory."""
    if gpu_mem_gib >= 160:
        return 16384
    if gpu_mem_gib >= 70 and "a100" not in gpu_name.lower():
        return 8192
    return 2048


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def sliding_groups(full_layers: int, sliding_layers: int) -> tuple:
    """(layers per group, full-attention groups, sliding groups), as vLLM groups them."""
    counts = [n for n in (full_layers, sliding_layers) if n]
    size = min(counts)
    if max(counts) < size * 1.5:
        size = max(counts)
    return size, _cdiv(full_layers, size), _cdiv(sliding_layers, size)


def parse_version(text: str) -> tuple:
    parts = [int(p) for p in text.strip().lstrip("v").split(".")[:2] if p.isdigit()]
    return tuple(parts + [0] * (2 - len(parts)))


def sizing_for(version: str) -> str:
    return "extensible" if parse_version(version) >= EXTENSIBLE_MIN_VERSION else "estimate"


def default_overhead(spec: ModelSpec, max_num_seqs: int, sizing: str = "estimate") -> float:
    if spec.multimodal:
        base = OVERHEAD_MULTIMODAL_EXTENSIBLE_GIB if sizing == "extensible" else OVERHEAD_MULTIMODAL_GIB
    elif spec.hidden_size and not (spec.moe_experts or spec.hybrid or spec.mla_dim):
        base = OVERHEAD_DENSE_BASE_GIB + OVERHEAD_DENSE_PER_1K_HIDDEN_GIB * spec.hidden_size / 1024
    else:
        base = OVERHEAD_TEXT_GIB
    per_seq = OVERHEAD_PER_SEQ_EXTENSIBLE_GIB if sizing == "extensible" else OVERHEAD_PER_SEQ_GIB
    return base + per_seq * (max_num_seqs - BASE_SEQS)


@dataclass
class Fit:
    gpu_mem_gib: float
    tp: int
    budget_gib: float
    weights_gib: float
    overhead_gib: float
    kv_pool_gib: float
    kv_tokens: int
    context: int
    concurrent: float  # full-length requests that fit at once
    max_context_one_request: int
    max_num_seqs: int = VLLM_DEFAULT_MAX_NUM_SEQS
    hybrid_slots: int = 0  # hybrid models: recurrent-state slots vLLM can hold (0 = n/a)
    sizing: str = "estimate"  # "estimate" (vLLM <= 0.33) or "extensible" (vLLM >= 0.34)
    margin_gib: float = 0.0   # extensible: headroom vLLM keeps free beyond the transient peak

    @property
    def slots_ok(self) -> bool:
        """vLLM refuses to start a hybrid model when --max-num-seqs exceeds its state slots."""
        return not self.hybrid_slots or self.max_num_seqs <= self.hybrid_slots

    @property
    def fits(self) -> bool:
        return self.kv_pool_gib > 0 and self.concurrent >= 1 and self.slots_ok


def estimate(
    spec: ModelSpec,
    gpu_mem_gib: float,
    context: int,
    tp: int = 1,
    kv_dtype_bytes: int = 2,
    utilization: Optional[float] = None,  # None: vLLM's default for the sizing path
    overhead_gib: Optional[float] = None,
    max_num_seqs: int = VLLM_DEFAULT_MAX_NUM_SEQS,
    sizing: str = "estimate",
    reserve_gib: float = 0.0,
    max_num_batched_tokens: Optional[int] = None,  # None: vLLM's default for this card
    gpu_name: str = "",  # lets the default batched-token rule apply vLLM's A100 special case
) -> Fit:
    if utilization is None:
        utilization = EXTENSIBLE_DEFAULT_UTIL if sizing == "extensible" else VLLM_DEFAULT_UTIL
    overhead = default_overhead(spec, max_num_seqs, sizing) if overhead_gib is None else overhead_gib
    weights = spec.weight_bytes / GIB / tp
    margin = 0.0
    if sizing == "extensible":
        # vLLM: kv = min(requested - used, free_at_start - used - margin) - transient, where
        # used = weights + persistent overhead and requested = total x gpu_memory_utilization.
        transient = overhead * TRANSIENT_SHARE
        used = weights + overhead - transient
        margin = max(MARGIN_FLOOR_GIB, MARGIN_FRACTION * transient)
        free_at_start = gpu_mem_gib - CUDA_CONTEXT_GIB - reserve_gib
        kv_pool = min(gpu_mem_gib * utilization - used, free_at_start - used - margin) - transient
        # Memory vLLM may use per GPU, independent of whether the weights fit.
        budget = min(gpu_mem_gib * utilization, free_at_start - margin)
    else:
        budget = gpu_mem_gib * utilization
        kv_pool = budget - weights - overhead

    full_tok, swa_tok = spec.kv_bytes_per_token(kv_dtype_bytes, tp)
    usable = max(kv_pool, 0) * GIB * (HYBRID_EFFICIENCY if spec.hybrid else 1.0)
    per_token = full_tok or swa_tok  # vLLM reports capacity in full-attention tokens

    window = spec.sliding_window or context
    state = spec.linear_state_bytes(tp)  # fixed per request, independent of length
    per_request = context * full_tok + min(context, window) * swa_tok + state
    concurrent = usable / per_request if per_request else float("inf")

    if full_tok:
        max_one = int((usable - min(context, window) * swa_tok - state) / full_tok)
    else:
        max_one = spec.max_context or context
    if spec.max_context:
        max_one = min(max_one, spec.max_context)

    kv_tokens = int(usable / per_token) if per_token else 0

    if spec.sliding_layers and not (spec.hybrid or spec.mla_dim):
        # vLLM's block allocator: reported tokens = requests at full context x context.
        batched = max_num_batched_tokens or default_max_num_batched_tokens(gpu_mem_gib, gpu_name)
        layer_tok = (full_tok or swa_tok) / (spec.full_attn_layers or spec.sliding_layers)
        size, full_groups, swa_groups = sliding_groups(spec.full_attn_layers, spec.sliding_layers)
        blocks = int(usable // (size * BLOCK_TOKENS * layer_tok))
        held = window - 1 + ASYNC_BATCHES * batched  # tokens a sliding layer keeps per request

        def blocks_for(n: int) -> int:
            return (full_groups * _cdiv(n, BLOCK_TOKENS)
                    + swa_groups * (_cdiv(min(held, n), BLOCK_TOKENS) + 1))

        concurrent = blocks / blocks_for(context)
        kv_tokens = int(concurrent * context)
        if full_groups:
            # Longest request: above the held span, sliding groups stop growing.
            cap = swa_groups * (_cdiv(held, BLOCK_TOKENS) + 1)
            max_one = (blocks - cap) // full_groups * BLOCK_TOKENS
            if max_one < held:
                max_one = (blocks - swa_groups) // (full_groups + swa_groups) * BLOCK_TOKENS
        elif blocks >= swa_groups * (_cdiv(held, BLOCK_TOKENS) + 1):
            max_one = spec.max_context or context  # every layer plateaus: no length limit
        else:
            max_one = (blocks // swa_groups - 1) * BLOCK_TOKENS
        if spec.max_context:
            max_one = min(max_one, spec.max_context)

    block = spec.hybrid_block_tokens(kv_dtype_bytes, tp)
    return Fit(
        gpu_mem_gib=gpu_mem_gib, tp=tp, budget_gib=budget, weights_gib=weights,
        overhead_gib=overhead, kv_pool_gib=kv_pool, kv_tokens=kv_tokens,
        context=context, concurrent=concurrent, max_context_one_request=max(max_one, 0),
        max_num_seqs=max_num_seqs, hybrid_slots=kv_tokens // block if block else 0,
        sizing=sizing, margin_gib=margin,
    )


# Decode speed. Generating a token is memory-bound: every step reads the weights it needs plus
# each active request's KV cache. vLLM typically reaches ~75% of the card's bandwidth on decode;
# tensor parallel loses a little more to GPU-to-GPU communication. A planning estimate, not a
# benchmark: prefill (reading the prompt) and scheduling are not modelled.
BANDWIDTH_EFFICIENCY = 0.75
TP_COMM_EFFICIENCY = 0.85
# Fixed cost per layer per decode step (kernel launches, expert routing, all-reduce). It is what
# caps small-active MoE models well below their bandwidth limit.
LAYER_OVERHEAD_S = 15e-6
MOE_LAYER_OVERHEAD_S = 60e-6
TP_LAYER_OVERHEAD_S = 20e-6


@dataclass
class Speed:
    single_tok_s: float      # one request alone, at the given context
    batch: int               # requests decoding together
    total_tok_s: float       # all requests together
    per_user_tok_s: float    # each request when `batch` run at once


def weight_bytes_read(spec: ModelSpec, batch: int) -> float:
    """Bytes of weights one decode step reads. MoE models only touch the experts in use."""
    if not spec.moe_experts:
        return spec.weight_bytes
    p = spec.moe_topk / spec.moe_experts
    touched = 1 - (1 - p) ** max(batch, 1)  # share of experts hit by at least one request
    return spec.weight_bytes * ((1 - spec.expert_share) + spec.expert_share * touched)


def estimate_speed(spec: ModelSpec, bandwidth_gbs: float, context: int, tp: int = 1,
                   kv_dtype_bytes: int = 2, users: int = 1) -> Optional[Speed]:
    if not bandwidth_gbs:
        return None
    full, swa = spec.kv_bytes_per_token(kv_dtype_bytes, tp)
    window = spec.sliding_window or context
    kv_per_request = context * full + min(context, window) * swa + spec.linear_state_bytes(tp)
    bw = bandwidth_gbs * 1e9 * BANDWIDTH_EFFICIENCY * (TP_COMM_EFFICIENCY if tp > 1 else 1.0)

    layers = spec.full_attn_layers + spec.sliding_layers + spec.linear_attn_layers
    fixed = layers * ((MOE_LAYER_OVERHEAD_S if spec.moe_experts else LAYER_OVERHEAD_S)
                      + (TP_LAYER_OVERHEAD_S if tp > 1 else 0.0))

    def step_seconds(batch: int) -> float:
        return (weight_bytes_read(spec, batch) / tp + batch * kv_per_request) / bw + fixed

    batch = max(users, 1)
    single = 1 / step_seconds(1)
    total = batch / step_seconds(batch)
    return Speed(single_tok_s=single, batch=batch, total_tok_s=total, per_user_tok_s=total / batch)
