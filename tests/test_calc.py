import unittest

from gpu_fit.calc import (GIB, default_max_num_batched_tokens, estimate, estimate_speed,
                          sliding_groups, weight_bytes_read)
from gpu_fit.cli import parse_tokens
from gpu_fit.model import spec_from_config, weight_bytes_from_counts

DENSE = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
         "hidden_size": 4096, "max_position_embeddings": 131072}
HYBRID = {"text_config": {
    "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
    "head_dim": 256, "hidden_size": 5120, "full_attention_interval": 4,
    "linear_num_key_heads": 16, "linear_num_value_heads": 48,
    "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4}}
MLA = {"num_hidden_layers": 61, "num_attention_heads": 128, "num_key_value_heads": 128,
       "hidden_size": 7168, "kv_lora_rank": 512, "qk_rope_head_dim": 64}
SWA = {"num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 4,
       "head_dim": 128, "hidden_size": 1024, "sliding_window": 1024,
       "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]}
# Gemma 3 states its local/global mix as a pattern: every 6th layer is global.
LLAMA4 = {"text_config": {
    "num_hidden_layers": 48, "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 128,
    "hidden_size": 5120, "attention_chunk_size": 8192, "max_position_embeddings": 10485760,
    "num_local_experts": 16, "num_experts_per_tok": 1, "intermediate_size": 8192}, "vision_config": {}}
GEMMA3 = {"text_config": {
    "num_hidden_layers": 62, "num_attention_heads": 32, "num_key_value_heads": 16,
    "head_dim": 128, "hidden_size": 5376, "sliding_window": 1024,
    "sliding_window_pattern": 6, "max_position_embeddings": 131072}, "vision_config": {}}


class TestModelSpec(unittest.TestCase):
    def test_dense_kv_per_token(self):
        s = spec_from_config("dense", DENSE, 0)
        # 2 (K,V) × 32 layers × 8 heads × 128 dim × 2 bytes
        self.assertEqual(s.kv_bytes_per_token(2), (131072, 0))
        self.assertEqual(s.kv_bytes_per_token(1), (65536, 0))

    def test_hybrid_counts_only_full_attention_layers(self):
        s = spec_from_config("hybrid", HYBRID, 0)
        self.assertEqual((s.full_attn_layers, s.linear_attn_layers), (16, 48))
        self.assertEqual(s.kv_bytes_per_token(2)[0], 2 * 16 * 4 * 256 * 2)
        conv = (2 * 16 * 128 + 48 * 128) * 3
        self.assertEqual(s.linear_state_elems, conv + 48 * 128 * 128)

    def test_mla_is_compact_and_replicated_across_tp(self):
        s = spec_from_config("mla", MLA, 0)
        self.assertEqual(s.kv_bytes_per_token(2)[0], 61 * 576 * 2)
        self.assertEqual(s.kv_bytes_per_token(2, tp=8), s.kv_bytes_per_token(2, tp=1))

    def test_kv_heads_split_then_replicate_beyond_head_count(self):
        s = spec_from_config("dense", DENSE, 0)
        self.assertEqual(s.kv_bytes_per_token(2, tp=2)[0], 131072 // 2)
        self.assertEqual(s.kv_bytes_per_token(2, tp=16)[0], 131072 // 8)  # one head each

    def test_sliding_window_layers(self):
        s = spec_from_config("swa", SWA, 0)
        self.assertEqual((s.full_attn_layers, s.sliding_layers, s.sliding_window), (1, 3, 1024))

    def test_chunked_local_attention_sized_as_full_like_vllm_default(self):
        s = spec_from_config("llama4", LLAMA4, 0)
        # vLLM promotes chunked layers to full attention while its hybrid allocator is off (default)
        self.assertEqual((s.full_attn_layers, s.sliding_layers, s.sliding_window), (48, 0, None))
        self.assertEqual(s.kv_bytes_per_token(2)[0], 2 * 48 * 8 * 128 * 2)
        self.assertTrue(any("VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE" in n for n in s.notes))
        self.assertFalse(any("chunked" in n for n in spec_from_config("dense", DENSE, 0).notes))
        # the note applies only to all-attention models; sliding-window models keep their own sizing
        swa = spec_from_config("swa+chunk", {**SWA, "attention_chunk_size": 8192}, 0)
        self.assertEqual((swa.full_attn_layers, swa.sliding_layers), (1, 3))
        self.assertFalse(any("chunked" in n for n in swa.notes))

    def test_sliding_window_pattern(self):
        s = spec_from_config("gemma3", GEMMA3, 0)
        # layers 6, 12, ... 60 are global: 10 full-attention, 52 sliding
        self.assertEqual((s.full_attn_layers, s.sliding_layers, s.sliding_window), (10, 52, 1024))
        self.assertTrue(s.multimodal)
        self.assertTrue(any("not yet measured" in n for n in s.notes))

    def test_layer_types_win_over_pattern(self):
        cfg = {**SWA, "sliding_window_pattern": 2}
        s = spec_from_config("swa", cfg, 0)
        self.assertEqual((s.full_attn_layers, s.sliding_layers), (1, 3))

    def test_weight_bytes_by_dtype(self):
        self.assertEqual(weight_bytes_from_counts({"BF16": 10, "F8_E4M3": 100, "F32": 1}), 124)

    def test_incomplete_config_fails_cleanly(self):
        # No heads, no head_dim, no hidden_size: a clean SystemExit, not a raw KeyError/TypeError.
        with self.assertRaises(SystemExit):
            spec_from_config("broken", {"num_hidden_layers": 4}, 0)


class TestEstimate(unittest.TestCase):
    def test_budget_arithmetic(self):
        s = spec_from_config("dense", DENSE, 16 * GIB)
        f = estimate(s, gpu_mem_gib=80, context=8192, overhead_gib=2.0)
        self.assertAlmostEqual(f.kv_pool_gib, 80 * 0.92 - 16 - 2.0)  # vLLM default 0.92
        self.assertEqual(f.kv_tokens, int(f.kv_pool_gib * GIB / 131072))
        self.assertAlmostEqual(f.concurrent, f.kv_tokens / 8192, places=2)

    def test_fp8_kv_doubles_capacity(self):
        s = spec_from_config("dense", DENSE, 16 * GIB)
        a = estimate(s, 80, 8192, kv_dtype_bytes=2)
        b = estimate(s, 80, 8192, kv_dtype_bytes=1)
        self.assertAlmostEqual(b.kv_tokens, a.kv_tokens * 2, delta=2)  # integer rounding

    def test_does_not_fit_when_weights_exceed_budget(self):
        s = spec_from_config("dense", DENSE, 60 * GIB)
        self.assertFalse(estimate(s, 48, 8192).fits)
        self.assertTrue(estimate(s, 48, 8192, tp=2).fits)

    def test_hybrid_state_reduces_concurrency(self):
        s = spec_from_config("hybrid", HYBRID, 28 * GIB)
        f = estimate(s, 45, 65536)
        no_state = f.kv_pool_gib * GIB / (65536 * s.kv_bytes_per_token(2)[0])
        self.assertLess(f.concurrent, no_state)

    def test_single_request_capped_by_model_max(self):
        s = spec_from_config("dense", DENSE, 1 * GIB)
        self.assertEqual(estimate(s, 192, 8192).max_context_one_request, 131072)

    def test_hybrid_block_matches_vllm_state_padding(self):
        s = spec_from_config("hybrid", HYBRID, 28 * GIB)
        # fp32 recurrent matrix + bf16 conv state per layer, over 4096 attention bytes/token
        conv = (2 * 16 * 128 + 48 * 128) * 3
        state = 48 * 128 * 128 * 4 + conv * 2
        self.assertEqual(s.hybrid_block_tokens(2), -(-(-(-state // 4096)) // 16) * 16)
        self.assertEqual(s.hybrid_block_tokens(2), 784)

    def test_hybrid_slots_block_too_many_seqs(self):
        s = spec_from_config("hybrid", HYBRID, 28 * GIB)
        f = estimate(s, 45, 32768, max_num_seqs=256)
        self.assertGreater(f.hybrid_slots, 0)
        self.assertFalse(f.slots_ok)
        self.assertFalse(f.fits)
        self.assertTrue(estimate(s, 45, 32768, max_num_seqs=32).slots_ok)

    def test_dense_models_have_no_slot_limit(self):
        s = spec_from_config("dense", DENSE, 16 * GIB)
        self.assertEqual(estimate(s, 80, 8192).hybrid_slots, 0)

    def test_overhead_by_model_type_and_slots(self):
        text = spec_from_config("dense", DENSE, 16 * GIB)
        vision = spec_from_config("vl", {**DENSE, "vision_config": {}}, 16 * GIB)
        a = estimate(text, 80, 8192, max_num_seqs=32).overhead_gib
        b = estimate(vision, 80, 8192, max_num_seqs=32).overhead_gib
        c = estimate(text, 80, 8192, max_num_seqs=256).overhead_gib
        self.assertLess(a, b)
        self.assertLess(a, c)

    def test_speed_dense_is_bandwidth_bound(self):
        s = spec_from_config("dense", DENSE, 16 * 10**9)
        fast = estimate_speed(s, 3350, 4096).single_tok_s
        slow = estimate_speed(s, 864, 4096).single_tok_s
        self.assertGreater(fast, 3 * slow)            # ~3.9x the bandwidth, minus fixed overhead
        self.assertLess(fast, 3350e9 / (16 * 10**9))   # never above the raw bandwidth limit

    def test_speed_batch_raises_total_lowers_per_user(self):
        s = spec_from_config("dense", DENSE, 16 * 10**9)
        one = estimate_speed(s, 864, 8192, users=1)
        eight = estimate_speed(s, 864, 8192, users=8)
        self.assertGreater(eight.total_tok_s, one.total_tok_s)
        self.assertLess(eight.per_user_tok_s, one.per_user_tok_s)

    def test_moe_reads_only_active_experts(self):
        moe = {**DENSE, "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 768,
               "vocab_size": 151936}
        s = spec_from_config("moe", moe, 60 * GIB)
        self.assertEqual((s.moe_experts, s.moe_topk), (128, 8))
        self.assertGreater(s.expert_share, 0.5)
        self.assertLess(weight_bytes_read(s, 1), 0.4 * s.weight_bytes)
        self.assertGreater(weight_bytes_read(s, 64), weight_bytes_read(s, 1))  # bigger batch, more experts

    def test_no_speed_without_bandwidth(self):
        self.assertIsNone(estimate_speed(spec_from_config("dense", DENSE, GIB), 0, 4096))

    def test_parse_tokens(self):
        self.assertEqual(parse_tokens("128k"), 131072)
        self.assertEqual(parse_tokens("32000"), 32000)


if __name__ == "__main__":
    unittest.main()


class TestReserve(unittest.TestCase):
    def _args(self, reserve=0.0, util=None, version="0.33"):
        import argparse
        return argparse.Namespace(reserve_gib=reserve, util=util, vllm_version=version)

    def test_extensible_default_util_is_one_and_reserve_does_not_cap_it(self):
        from gpu_fit.cli import resolve_util
        self.assertEqual(resolve_util(44.99, self._args(version="0.34")), 1.0)
        self.assertEqual(resolve_util(44.99, self._args(12, version="0.34")), 1.0)
        self.assertEqual(resolve_util(44.99, self._args(12, 0.6, version="0.34")), 0.6)

    def test_default_is_vllm_default(self):
        from gpu_fit.cli import resolve_util
        self.assertEqual(resolve_util(44.99, self._args()), 0.92)

    def test_reserve_sets_highest_accepted_util(self):
        from gpu_fit.cli import resolve_util
        # 44.99 GiB GPU, 12 GiB held by others, 0.5 GiB startup margin -> floor(32.49/44.99) = 0.72
        self.assertEqual(resolve_util(44.99, self._args(12)), 0.72)

    def test_reserve_never_raises_an_explicit_util(self):
        from gpu_fit.cli import resolve_util
        self.assertEqual(resolve_util(44.99, self._args(12, 0.5)), 0.5)
        self.assertEqual(resolve_util(44.99, self._args(12, 0.9)), 0.72)

    def test_reserve_bigger_than_gpu_leaves_nothing(self):
        from gpu_fit.cli import resolve_util
        self.assertEqual(resolve_util(44.99, self._args(50)), 0.0)

    def test_budget_never_exceeds_free_memory(self):
        from gpu_fit.cli import STARTUP_MARGIN_GIB, resolve_util
        for mem in (22.0, 44.99, 79.1, 139.8):
            for reserve in (0.5, 3, 10, 20):
                u = resolve_util(mem, self._args(reserve))
                if u > 0:
                    self.assertLessEqual(u * mem, mem - reserve - STARTUP_MARGIN_GIB + 1e-9)


class TestCliValidationAndCommand(unittest.TestCase):
    def _run(self, *argv):
        import contextlib
        import io
        from unittest import mock
        from gpu_fit import cli
        spec = spec_from_config("Org/Dense", DENSE, 16 * GIB)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "load_model", return_value=spec), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_command_always_states_utilization_on_estimate_path(self):
        code, out, _ = self._run("Org/Dense", "--gpu", "H100", "--context", "8k", "--vllm-version", "0.33")
        self.assertEqual(code, 0)
        self.assertIn("--gpu-memory-utilization 0.92", out)

    def test_extensible_command_omits_utilization_unless_set(self):
        code, out, _ = self._run("Org/Dense", "--gpu", "H100", "--context", "8k")
        self.assertEqual(code, 0)
        self.assertNotIn("--gpu-memory-utilization", out)
        self.assertIn("extensible sizing", out)
        code, out, _ = self._run("Org/Dense", "--gpu", "H100", "--context", "8k", "--util", "0.8")
        self.assertIn("--gpu-memory-utilization 0.8", out)

    def test_invalid_reserve_and_util_are_usage_errors(self):
        for argv in (["--reserve-gib", "-1"], ["--reserve-gib", "nan"], ["--reserve-gib", "inf"],
                     ["--util", "0"], ["--util", "1.5"], ["--util", "nan"]):
            code, _, err = self._run("Org/Dense", "--gpu", "H100", *argv)
            self.assertEqual(code, 2, argv)

    def test_zero_context_is_a_usage_error(self):
        code, _, err = self._run("Org/Dense", "--gpu", "H100", "--context", "0")
        self.assertEqual(code, 2)
        self.assertIn("--context", err)

    def test_scan_json_has_util_and_reserve_per_gpu(self):
        import json
        code, out, _ = self._run("Org/Dense", "--reserve-gib", "10", "--json", "--vllm-version", "0.33")
        rows = json.loads(out)
        self.assertEqual(code, 0)
        self.assertTrue(all("gpu_memory_utilization" in r and r["reserve_gib"] == 10 for r in rows))
        l4 = [r for r in rows if r["gpu"] == "L4"][0]
        self.assertLess(l4["gpu_memory_utilization"], 0.92)
        # 0.34+: vLLM measures free memory itself; the reserve shrinks the KV pool instead.
        code, out, _ = self._run("Org/Dense", "--reserve-gib", "10", "--json")
        h100 = [r for r in json.loads(out) if r["gpu"] == "H100"][0]
        self.assertEqual(h100["gpu_memory_utilization"], 1.0)
        self.assertEqual(h100["sizing"], "extensible")

    def test_less_than_one_request_says_vllm_will_not_start(self):
        # 16 GiB of weights on a 22 GiB card at 128K context: under one request fits.
        code, out, _ = self._run("Org/Dense", "--gpu-mem-gib", "22", "--context", "128k")
        self.assertEqual(code, 1)
        self.assertIn("won't start with --max-model-len 131072", out)


class TestJsonContract(unittest.TestCase):
    """The --json fields documented as stable in 1.x."""

    def test_single_gpu_json_fields(self):
        import contextlib, io, json
        from unittest import mock
        from gpu_fit import cli
        from gpu_fit.model import spec_from_config
        spec = spec_from_config("dense", DENSE, 16 * GIB)
        buf = io.StringIO()
        with mock.patch.object(cli, "load_model", return_value=spec), contextlib.redirect_stdout(buf):
            cli.main(["dense", "--gpu-mem-gib", "80", "--json"])
        d = json.loads(buf.getvalue())
        for key in ("model", "gpu", "fits", "gpu_memory_utilization", "reserve_gib", "budget_gib",
                    "weights_gib", "overhead_gib", "kv_pool_gib", "kv_tokens", "concurrent",
                    "max_num_seqs", "speed"):
            self.assertIn(key, d)


class TestOverheadModel(unittest.TestCase):
    def test_dense_overhead_scales_with_hidden_size(self):
        from gpu_fit.calc import default_overhead
        small = spec_from_config("small", {**DENSE, "hidden_size": 2560}, 0)
        large = spec_from_config("large", {**DENSE, "hidden_size": 5120}, 0)
        self.assertAlmostEqual(default_overhead(small, 32), 0.50 + 0.37 * 2.5)
        self.assertAlmostEqual(default_overhead(large, 32), 0.50 + 0.37 * 5.0)

    def test_other_model_types_keep_measured_constants(self):
        from gpu_fit.calc import OVERHEAD_MULTIMODAL_GIB, OVERHEAD_TEXT_GIB, default_overhead
        self.assertEqual(default_overhead(spec_from_config("mla", MLA, 0), 32), OVERHEAD_TEXT_GIB)
        self.assertEqual(default_overhead(spec_from_config("hybrid", HYBRID, 0), 32), OVERHEAD_TEXT_GIB)
        mm = spec_from_config("mm", {**DENSE, "vision_config": {}}, 0)
        self.assertEqual(default_overhead(mm, 32), OVERHEAD_MULTIMODAL_GIB)


class TestMoEDetection(unittest.TestCase):
    def test_ernie_style_moe_keeps_the_moe_overhead(self):
        from gpu_fit.calc import OVERHEAD_TEXT_GIB, default_overhead
        ernie = {**DENSE, "hidden_size": 2560, "moe_num_experts": 64, "moe_k": 6,
                 "moe_intermediate_size": 1536, "intermediate_size": 12288}
        s = spec_from_config("ernie", ernie, 0)
        self.assertEqual((s.moe_experts, s.moe_topk), (64, 6))
        self.assertEqual(default_overhead(s, 32), OVERHEAD_TEXT_GIB)

    def test_moe_without_routing_info_is_still_moe(self):
        s = spec_from_config("moe", {**DENSE, "num_experts": 8}, 0)
        self.assertEqual((s.moe_experts, s.moe_topk, s.expert_share), (8, 0, 0.0))


# Frozen Qwen3-4B text config (from its config.json) so the accuracy check runs offline.
QWEN3_4B = {"hidden_size": 2560, "num_hidden_layers": 36, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 40960}


class TestMeasuredAccuracy(unittest.TestCase):
    """Replays the A10G and L4 benchmark rows for Qwen3-4B (bench/results)."""

    def test_qwen3_4b_kv_tokens_within_one_percent(self):
        import csv, glob, os
        root = os.path.join(os.path.dirname(__file__), "..", "bench", "results")
        rows = [r for f in glob.glob(os.path.join(root, "*-vllm0.31.0.tsv"))
                for r in csv.DictReader(open(f), delimiter="\t")
                if r["model"] == "Qwen/Qwen3-4B" and r["kv_dtype"] == "auto" and r["status"] == "ok"]
        self.assertGreaterEqual(len(rows), 2)
        for r in rows:
            spec = spec_from_config("Qwen/Qwen3-4B", QWEN3_4B, int(float(r["weights_gib"]) * GIB))
            fit = estimate(spec, int(r["gpu_mem_mib"]) / 1024, int(r["context"]), max_num_seqs=32)
            err = (fit.kv_tokens - int(r["kv_tokens"])) / int(r["kv_tokens"])
            self.assertLess(abs(err), 0.01, f"{r['gpu']}: {err:+.2%}")


QWEN3_8B = {"hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 40960}
QWEN3_14B = {"hidden_size": 5120, "num_hidden_layers": 40, "num_attention_heads": 40,
             "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 40960}


class TestMeasuredAccuracy034(unittest.TestCase):
    """Replays the vLLM 0.34 L40S rows for dense Qwen3 (bench/results/l40s-vllm0.34.0.tsv).

    gpu-fit's rule: never more optimistic than vLLM (at most 0.15% above), and within 3% below.
    """

    def test_dense_kv_tokens_at_or_below_measured(self):
        import csv, os
        path = os.path.join(os.path.dirname(__file__), "..", "bench", "results", "l40s-vllm0.34.0.tsv")
        configs = {"Qwen/Qwen3-4B": QWEN3_4B, "Qwen/Qwen3-8B": QWEN3_8B, "Qwen/Qwen3-14B": QWEN3_14B}
        rows = [r for r in csv.DictReader(open(path), delimiter="\t")
                if r["model"] in configs and r["kv_dtype"] == "auto" and r["status"] == "ok"]
        self.assertGreaterEqual(len(rows), 5)
        for r in rows:
            spec = spec_from_config(r["model"], configs[r["model"]], int(float(r["weights_gib"]) * GIB))
            fit = estimate(spec, int(r["gpu_mem_mib"]) / 1024, int(r["context"]), utilization=1.0,
                           max_num_seqs=int(r["max_num_seqs"]), sizing="extensible")
            err = (fit.kv_tokens - int(r["kv_tokens"])) / int(r["kv_tokens"])
            label = f"{r['model']} seqs={r['max_num_seqs']}: {err:+.2%}"
            self.assertLessEqual(err, 0.0015, label)
            self.assertGreater(err, -0.03, label)

    def test_extensible_overheads_differ_from_estimate_path(self):
        from gpu_fit import calc
        mm = spec_from_config("mm", {**DENSE, "vision_config": {}}, 0)
        self.assertEqual(calc.default_overhead(mm, 32, "extensible"), calc.OVERHEAD_MULTIMODAL_EXTENSIBLE_GIB)
        self.assertEqual(calc.default_overhead(mm, 32), calc.OVERHEAD_MULTIMODAL_GIB)
        dense = spec_from_config("d", QWEN3_8B, 0)
        extra_ext = calc.default_overhead(dense, 256, "extensible") - calc.default_overhead(dense, 32, "extensible")
        extra_est = calc.default_overhead(dense, 256) - calc.default_overhead(dense, 32)
        self.assertAlmostEqual(extra_ext, 224 * calc.OVERHEAD_PER_SEQ_EXTENSIBLE_GIB)
        self.assertLess(extra_ext, extra_est)


class TestCaveats(unittest.TestCase):
    def _args(self, kv="auto"):
        import argparse
        return argparse.Namespace(kv_cache_dtype=kv)

    def test_fp8_on_l40s_and_vision_on_034_are_flagged(self):
        from gpu_fit.cli import _caveats
        dense = spec_from_config("d", QWEN3_8B, 15 * GIB)
        mm = spec_from_config("mm", {**DENSE, "vision_config": {}}, 15 * GIB)
        f_ext = estimate(dense, 44.99, 32768, utilization=1.0, sizing="extensible")
        self.assertTrue(any("FP8" in n for n in _caveats(dense, "L40S", self._args("fp8"), f_ext)))
        self.assertFalse(_caveats(dense, "L4", self._args("fp8"), f_ext))
        f_mm = estimate(mm, 44.99, 32768, utilization=1.0, sizing="extensible")
        self.assertTrue(any("provisional" in n for n in _caveats(mm, "L40S", self._args(), f_mm)))
        self.assertFalse(_caveats(mm, "L40S", self._args(), estimate(mm, 44.99, 32768)))


class TestExtensibleSizing(unittest.TestCase):
    """vLLM >= 0.34: kv = min(total*util - used, free - used - margin) - transient."""

    def setUp(self):
        from gpu_fit import calc
        self.calc = calc
        self.spec = spec_from_config("dense", DENSE, 16 * GIB)

    def test_formula_at_default_util(self):
        c = self.calc
        f = estimate(self.spec, gpu_mem_gib=80, context=8192, overhead_gib=2.0,
                     utilization=1.0, sizing="extensible")
        t = 2.0 * c.TRANSIENT_SHARE
        used = 16 + 2.0 - t
        margin = max(c.MARGIN_FLOOR_GIB, c.MARGIN_FRACTION * t)
        self.assertAlmostEqual(f.kv_pool_gib, 80 - c.CUDA_CONTEXT_GIB - used - margin - t)
        self.assertAlmostEqual(f.margin_gib, margin)
        self.assertEqual(f.sizing, "extensible")

    def test_budget_never_exceeds_the_gpu_when_weights_do_not_fit(self):
        big = spec_from_config("big", DENSE, 150 * GIB)
        f = estimate(big, gpu_mem_gib=79.6, context=8192, sizing="extensible")
        self.assertLess(f.budget_gib, 79.6)
        self.assertLess(f.kv_pool_gib, 0)
        self.assertFalse(f.fits)

    def test_default_utilization_follows_sizing(self):
        f_ext = estimate(self.spec, gpu_mem_gib=80, context=8192, sizing="extensible")
        f_ext1 = estimate(self.spec, gpu_mem_gib=80, context=8192, sizing="extensible", utilization=1.0)
        self.assertEqual(f_ext.kv_tokens, f_ext1.kv_tokens)
        f_est = estimate(self.spec, gpu_mem_gib=80, context=8192)
        self.assertAlmostEqual(f_est.budget_gib, 80 * 0.92)

    def test_bigger_pool_than_estimate_path(self):
        old = estimate(self.spec, 80, 8192, overhead_gib=2.0)
        new = estimate(self.spec, 80, 8192, overhead_gib=2.0, utilization=1.0, sizing="extensible")
        self.assertGreater(new.kv_pool_gib, old.kv_pool_gib)

    def test_explicit_util_caps_the_instance(self):
        c = self.calc
        f = estimate(self.spec, 80, 8192, overhead_gib=2.0, utilization=0.5, sizing="extensible")
        t = 2.0 * c.TRANSIENT_SHARE
        self.assertAlmostEqual(f.kv_pool_gib, 80 * 0.5 - (16 + 2.0 - t) - t)

    def test_margin_floor_and_fraction(self):
        c = self.calc
        small = estimate(self.spec, 80, 8192, overhead_gib=0.4, utilization=1.0, sizing="extensible")
        big = estimate(self.spec, 80, 8192, overhead_gib=8.0, utilization=1.0, sizing="extensible")
        self.assertAlmostEqual(small.margin_gib, c.MARGIN_FLOOR_GIB)
        self.assertAlmostEqual(big.margin_gib, c.MARGIN_FRACTION * 8.0 * c.TRANSIENT_SHARE)

    def test_reserve_reduces_free_memory(self):
        a = estimate(self.spec, 80, 8192, overhead_gib=2.0, utilization=1.0, sizing="extensible")
        b = estimate(self.spec, 80, 8192, overhead_gib=2.0, utilization=1.0, sizing="extensible",
                     reserve_gib=6)
        self.assertAlmostEqual(a.kv_pool_gib - b.kv_pool_gib, 6)

    def test_version_mapping(self):
        c = self.calc
        self.assertEqual(c.sizing_for("0.33.2"), "estimate")
        self.assertEqual(c.sizing_for("0.34"), "extensible")
        self.assertEqual(c.sizing_for("v0.35.1"), "extensible")
        self.assertEqual(c.sizing_for("1.0"), "extensible")


class TestSlidingWindowAllocator(unittest.TestCase):
    """vLLM's block allocator for sliding-window models, worked by hand from its source."""

    def fit(self, cfg, blocks, block_bytes, **kw):
        spec = spec_from_config("m", cfg, 0)
        mem = (blocks * block_bytes + 0.5) / GIB  # exactly `blocks` blocks after the weights (0)
        return estimate(spec, mem, 32768, utilization=1.0, overhead_gib=0, **kw)

    def test_vllm_groups_layers_by_the_smaller_type_and_pads(self):
        self.assertEqual(sliding_groups(10, 52), (10, 1, 6))   # Gemma 3 27B: 8 padding layers
        self.assertEqual(sliding_groups(12, 12), (12, 1, 1))   # gpt-oss-20b
        self.assertEqual(sliding_groups(13, 12), (13, 1, 1))   # within 1.5x: pad to the larger
        self.assertEqual(sliding_groups(0, 40), (40, 0, 1))    # every layer sliding

    def test_batched_token_defaults_follow_vllm_serve(self):
        self.assertEqual(default_max_num_batched_tokens(45), 2048)
        self.assertEqual(default_max_num_batched_tokens(79.6, "H100"), 8192)
        self.assertEqual(default_max_num_batched_tokens(79.6, "A100-80"), 2048)
        self.assertEqual(default_max_num_batched_tokens(178), 16384)

    def test_gemma3_capacity_matches_vllm_block_maths(self):
        # One block = 10 layers x 16 tokens x (2 x 16 heads x 128 x 2 bytes) = 1,310,720 bytes.
        f = self.fit(GEMMA3, 10000, 1310720)
        # Full group: 32768/16 = 2048 blocks. Six sliding groups hold
        # 1023 + 2 x 2048 = 5119 tokens: 320 blocks + 1 = 321 each.
        per_request = 2048 + 6 * 321
        self.assertAlmostEqual(f.concurrent, 10000 / per_request)
        self.assertEqual(f.kv_tokens, int(10000 / per_request * 32768))
        self.assertEqual(f.max_context_one_request, (10000 - 6 * 321) * 16)

    def test_more_tokens_in_flight_hold_more_sliding_memory(self):
        small = self.fit(GEMMA3, 10000, 1310720, max_num_batched_tokens=2048)
        large = self.fit(GEMMA3, 10000, 1310720, max_num_batched_tokens=8192)
        self.assertLess(large.concurrent, small.concurrent)

    def test_gpu_name_applies_vllms_a100_batched_rule(self):
        # On an 80 GiB card estimate() defaults to 8192 batched tokens; an A100 name makes it use
        # vLLM's 2048. More in-flight tokens hold more sliding memory, so concurrency is lower.
        spec = spec_from_config("gemma3", GEMMA3, 0)
        generic = estimate(spec, 80, 32768, utilization=1.0, overhead_gib=0, sizing="extensible")
        a100 = estimate(spec, 80, 32768, utilization=1.0, overhead_gib=0, sizing="extensible", gpu_name="A100-80")
        self.assertLess(generic.concurrent, a100.concurrent)

    def test_short_requests_need_no_window_correction(self):
        # Below the held span every group grows together: (2 + 1 blocks per group) for 20 blocks.
        f = self.fit(SWA, 20, 16 * 2048)  # SWA: 3 sliding + 1 full -> one group of 3 each
        self.assertEqual(sliding_groups(1, 3), (1, 1, 3))
        self.assertEqual(f.max_context_one_request, (20 - 3) // 4 * 16)

    def test_sliding_only_longest_request(self):
        cfg = {**SWA, "layer_types": ["sliding_attention"] * 4}  # one group of 4 sliding layers
        block = 4 * 16 * 2048
        short = self.fit(cfg, 20, block)   # below the plateau: 20 blocks - 1 spare = 19 x 16
        self.assertEqual(short.max_context_one_request, 19 * 16)
        roomy = self.fit(cfg, 400, block)  # plateau of 321 blocks fits: no length limit
        self.assertEqual(roomy.max_context_one_request, 32768)

