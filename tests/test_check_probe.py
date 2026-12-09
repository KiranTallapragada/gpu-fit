"""gpu-fit 2.0: check and probe, tested offline against recorded server responses.

No network and no real vLLM: a fake client returns canned /v1/models, /metrics and completion
results, so the finding logic, layer labels and exit codes are checked here. The exact vLLM 0.34
metric names and the measured thresholds are confirmed against a real server before release.
"""
import argparse
import contextlib
import io
import json
import unittest
from unittest import mock

from gpu_fit.calc import GIB
from gpu_fit.check import run_check
from gpu_fit.model import spec_from_config
from gpu_fit.probe import run_probe
from gpu_fit.server import Metric, ModelInfo, parse_prometheus

QWEN3_8B = {"hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 40960}
SLIDING = {"text_config": {"num_hidden_layers": 48, "num_attention_heads": 32,
           "num_key_value_heads": 16, "head_dim": 128, "hidden_size": 5376, "sliding_window": 1024,
           "sliding_window_pattern": 6, "max_position_embeddings": 131072}, "vision_config": {}}


class FakeClient:
    def __init__(self, models=None, metrics=None, completion=None, error=None):
        self._models, self._metrics = models or [], metrics or []
        self._completion, self._error = completion, error

    def models(self):
        if self._error:
            raise self._error
        return self._models

    def metrics(self):
        return self._metrics

    def timed_completion(self, model, prompt, max_tokens):
        if self._error:
            raise self._error
        return self._completion


def _args(**kw):
    base = dict(url="http://x", model=None, api_key=None, timeout=15.0, json=False)
    base.update(kw)
    return argparse.Namespace(**base)


def _run(fn, module, fake, args, model_config=QWEN3_8B, model_name="Qwen/Qwen3-8B"):
    parser = argparse.ArgumentParser()
    spec = spec_from_config(model_name, model_config, 16 * GIB)
    with mock.patch(f"gpu_fit.{module}.ServerClient", lambda *a, **k: fake), \
            mock.patch("gpu_fit.check.load_model", return_value=spec), \
            contextlib.redirect_stdout(io.StringIO()) as out:
        code = fn(args, parser)
    return code, out.getvalue()


class TestMetricsParser(unittest.TestCase):
    def test_parses_samples_labels_and_skips_comments(self):
        text = ("# HELP vllm:num_requests_waiting x\n"
                "# TYPE vllm:num_requests_waiting gauge\n"
                'vllm:cache_config_info{block_size="16",num_gpu_blocks="20000"} 1.0\n'
                "vllm:num_requests_waiting 3.0\n"
                "\n")
        ms = parse_prometheus(text)
        cfg = [m for m in ms if m.name == "vllm:cache_config_info"][0]
        self.assertEqual(cfg.labels["num_gpu_blocks"], "20000")
        self.assertEqual([m.value for m in ms if m.name == "vllm:num_requests_waiting"], [3.0])


class TestProbe(unittest.TestCase):
    def test_healthy_passes_against_baseline(self):
        fake = FakeClient(models=[ModelInfo("Qwen/Qwen3-8B")], completion=(128, 2.0))  # 64 tok/s
        code, out = _run(run_probe, "probe", fake, _args(baseline=100.0, min_tps=None, max_tokens=128))
        self.assertEqual(code, 0)
        self.assertIn("Healthy", out)
        self.assertIn("Layer 8", out)

    def test_cpu_fallback_fails(self):
        fake = FakeClient(models=[ModelInfo("Qwen/Qwen3-8B")], completion=(128, 20.0))  # 6.4 tok/s
        code, out = _run(run_probe, "probe", fake, _args(baseline=100.0, min_tps=None, max_tokens=128))
        self.assertEqual(code, 1)
        self.assertIn("CPU fallback", out)

    def test_too_few_tokens_is_unknown(self):
        fake = FakeClient(models=[ModelInfo("m")], completion=(4, 1.0))
        code, out = _run(run_probe, "probe", fake, _args(baseline=100.0, min_tps=None, max_tokens=128))
        self.assertEqual(code, 1)
        self.assertIn("too few tokens", out)

    def test_no_baseline_reports_and_suggests_recording_one(self):
        fake = FakeClient(models=[ModelInfo("m")], completion=(128, 2.0))
        code, out = _run(run_probe, "probe", fake, _args(baseline=None, min_tps=None, max_tokens=128))
        self.assertEqual(code, 0)
        self.assertIn("--baseline", out)

    def test_min_tps_overrides_baseline(self):
        fake = FakeClient(models=[ModelInfo("m")], completion=(128, 2.0))  # 64 tok/s
        code, _ = _run(run_probe, "probe", fake, _args(baseline=10.0, min_tps=100.0, max_tokens=128))
        self.assertEqual(code, 1)  # 64 < 100 even though above the baseline

    def test_json_output(self):
        fake = FakeClient(models=[ModelInfo("m")], completion=(128, 2.0))
        code, out = _run(run_probe, "probe", fake, _args(baseline=100.0, min_tps=None, max_tokens=128, json=True))
        d = json.loads(out)
        self.assertEqual((d["tokens"], round(d["tokens_per_second"]), d["ok"]), (128, 64, True))
        self.assertEqual(d["finding"]["layer"], 8)

    def test_server_error_is_reported(self):
        from gpu_fit.server import ServerError
        fake = FakeClient(error=ServerError("connection refused"))
        code, out = _run(run_probe, "probe", fake, _args(baseline=100.0, min_tps=None, max_tokens=128))
        self.assertEqual(code, 1)
        self.assertIn("probe request failed", out)


def _check_args(**kw):
    base = dict(gpu="L40S", gpu_mem_gib=None, tp=1, context=32768, vllm_version="0.34")
    base.update(kw)
    return _args(**base)


class TestCheck(unittest.TestCase):
    def _metrics(self, blocks="20000", usage=True):
        ms = [Metric("vllm:cache_config_info", {"block_size": "16", "num_gpu_blocks": blocks}, 1.0)]
        if usage:
            ms += [Metric("vllm:gpu_cache_usage_perc", {}, 0.5), Metric("vllm:num_requests_waiting", {}, 2.0)]
        return ms

    def test_match_when_server_kv_meets_plan(self):
        fake = FakeClient(models=[ModelInfo("Qwen/Qwen3-8B", 32768)], metrics=self._metrics("900000"))
        code, out = _run(run_check, "check", fake, _check_args())
        self.assertEqual(code, 0)
        self.assertIn("Layer 3", out)
        self.assertIn("No divergence found", out)

    def test_sliding_window_kv_is_informational_not_a_false_pass(self):
        # A grouped (sliding-window) model: the server's raw block pool is not a like-for-like token
        # count, so even a tiny pool is reported as calculated/informational, never a strict pass/fail.
        fake = FakeClient(models=[ModelInfo("google/gemma-3-27b-it", 32768)], metrics=self._metrics("500"))
        code, out = _run(run_check, "check", fake, _check_args(),
                         model_config=SLIDING, model_name="google/gemma-3-27b-it")
        self.assertEqual(code, 0)
        self.assertIn("grouped", out)

    def test_far_less_kv_than_plan_fails_with_layer3_diagnosis(self):
        fake = FakeClient(models=[ModelInfo("Qwen/Qwen3-8B", 32768)], metrics=self._metrics("500"))
        code, out = _run(run_check, "check", fake, _check_args())
        self.assertEqual(code, 1)
        self.assertIn("less KV cache than planned", out)

    def test_kv_capacity_not_exposed_degrades_to_unknown(self):
        fake = FakeClient(models=[ModelInfo("Qwen/Qwen3-8B", 32768)],
                          metrics=[Metric("vllm:gpu_cache_usage_perc", {}, 0.5)])
        code, out = _run(run_check, "check", fake, _check_args())
        self.assertEqual(code, 0)  # nothing proven wrong, but a layer is unread
        self.assertIn("couldn't be read", out)

    def test_json_has_findings_and_layers(self):
        fake = FakeClient(models=[ModelInfo("Qwen/Qwen3-8B", 32768)], metrics=self._metrics("900000"))
        code, out = _run(run_check, "check", fake, _check_args(json=True))
        d = json.loads(out)
        self.assertTrue(d["ok"])
        self.assertIn(3, [f["layer"] for f in d["findings"]])
        self.assertTrue(all({"observed", "expected", "diagnosis", "evidence"} <= set(f) for f in d["findings"]))

    def test_reads_kv_cache_size_tokens_and_block_size_64(self):
        # Real vLLM 0.35 exposes kv_cache_size_tokens directly and block_size=64 (not 16).
        m = [Metric("vllm:cache_config_info",
                    {"block_size": "64", "num_gpu_blocks": "2984", "kv_cache_size_tokens": "190976"}, 1.0)]
        fake = FakeClient(models=[ModelInfo("Qwen/Qwen3-8B", 32768)], metrics=m)
        code, out = _run(run_check, "check", fake, _check_args(json=True))
        d = json.loads(out)
        l3 = [f for f in d["findings"] if f["layer"] == 3 and f["confidence"] == "measured"][0]
        self.assertIn("190,976", l3["observed"])
        self.assertIn("kv_cache_size_tokens=190976", l3["evidence"])

    def test_no_models_is_an_error(self):
        fake = FakeClient(models=[])
        code, out = _run(run_check, "check", fake, _check_args())
        self.assertEqual(code, 1)
        self.assertIn("no models", out)


class TestServerClientRobustness(unittest.TestCase):
    """The client must not crash (or leak a key) on a hostile or malformed server response."""

    def _client(self, payloads):
        from gpu_fit.server import ServerClient
        c = ServerClient("http://x")
        c._request = lambda path, body=None, timeout=None: payloads[path]
        return c

    def test_rejects_newline_api_key(self):
        from gpu_fit.server import ServerClient
        with self.assertRaises(ValueError):
            ServerClient("http://x", api_key="sk-abc\ndef")

    def test_models_survives_null_and_nonlist_entries(self):
        c = self._client({"/v1/models": ("application/json",
                          json.dumps({"data": [None, {"id": "m", "max_model_len": "32768"}]}).encode())})
        ms = c.models()
        self.assertEqual([m.id for m in ms], ["m"])
        self.assertEqual(ms[0].max_model_len, 32768)

    def test_completion_survives_list_usage(self):
        c = self._client({"/v1/chat/completions": ("application/json", json.dumps({"usage": [128]}).encode())})
        tokens, _secs = c.timed_completion("m", "hi", 8)
        self.assertEqual(tokens, 0)

    def test_nonobject_json_is_an_error(self):
        from gpu_fit.server import ServerError
        c = self._client({"/v1/models": ("application/json", b"[1,2,3]")})
        with self.assertRaises(ServerError):
            c.models()

    def test_metrics_accept_optional_timestamp(self):
        ms = parse_prometheus("vllm:num_gpu_blocks 12345 1733760000000\n")
        self.assertEqual([m.value for m in ms if m.name == "vllm:num_gpu_blocks"], [12345.0])


if __name__ == "__main__":
    unittest.main()
