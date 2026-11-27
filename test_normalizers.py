"""Tests for the llama.cpp / vLLM normalizers and the 2026-11-25 bug fixes."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import inferguard_cli as ig


def triage(raw):
    return ig.classify_inference_row(ig.normalize_inference_row(raw))


class TestVllmNormalizer(unittest.TestCase):
    def test_canonical_row_fills_aliases_but_guesses_nothing(self):
        # Row already in InferGuard's schema (has decode_tps): the gpu alias fills
        # hardware, but quantization/runtime are not guessed, so the key matches
        # what pre-normalizer baselines stored.
        row = {"model": "llama3-8b-fp16", "gpu": "a100", "prompt_tokens": 512,
               "completion_tokens": 128, "ttft_s": 0.12, "decode_tps": 80.0,
               "prefill_tps": 4000.0}
        c = triage(row)
        self.assertEqual(c["bucket"], "clean_full")
        self.assertEqual(c["key"], "a100|llama3-8b-fp16|default_quant|unknown_runtime|default_workload")

    def test_vendor_shaped_vllm_row(self):
        row = {"model_name": "llama3-8b-fp16", "gpu": "a100", "num_prompt_tokens": 512,
               "num_generation_tokens": 128, "time_to_first_token_ms": 120,
               "output_tokens_per_s": 80.0, "prompt_tps": 4000.0}
        c = triage(row)
        self.assertEqual(c["bucket"], "clean_full")
        self.assertEqual(c["key"], "a100|llama3-8b-fp16|fp16|vllm|default_workload")
        self.assertAlmostEqual(c["ttft_s"], 0.12)

    def test_unitless_ttft(self):
        self.assertAlmostEqual(ig.normalize_vllm_row({"ttft": 120.0})["ttft_s"], 0.12)
        self.assertAlmostEqual(ig.normalize_vllm_row({"ttft": 0.12})["ttft_s"], 0.12)

    def test_decode_and_prefill_derived_from_timings(self):
        n = ig.normalize_vllm_row({"prompt_tokens": 1000, "completion_tokens": 200,
                                   "decode_time_ms": 2500, "prefill_time_ms": 250})
        self.assertAlmostEqual(n["decode_tps"], 80.0)
        self.assertAlmostEqual(n["prefill_tps"], 4000.0)

    def test_ttft_ms_is_converted_even_when_small(self):
        # BUG: the >50 heuristic treats a 30 ms TTFT as 30 seconds.
        n = ig.normalize_vllm_row({"ttft_ms": 30.0, "decode_tps": 80.0})
        self.assertAlmostEqual(n["ttft_s"], 0.03)


class TestLlamaCppNormalizer(unittest.TestCase):
    def test_llama_bench_tg_row_gives_decode(self):
        row = {"model_filename": "llama-3-8b.Q4_K_M.gguf", "backends": "CUDA",
               "n_prompt": 0, "n_gen": 128, "avg_ts": 95.5}
        n = ig.normalize_inference_row(row)
        self.assertEqual(n["runtime"], "llama.cpp")
        self.assertEqual(n["decode_tps"], 95.5)
        self.assertEqual(n["quantization"], "q4_k_m")
        self.assertEqual(n["workload"], "pp0_tg128")
        self.assertEqual(ig.classify_inference_row(n)["bucket"], "salvaged_decode")

    def test_llama_bench_pp_row_prefill_reaches_stats(self):
        # BUG: a pp row (n_gen=0) has no decode_tps, so it is quarantined and
        # llama-bench prefill throughput never reaches the baseline.
        row = {"model_filename": "llama-3-8b.Q4_K_M.gguf", "backends": "CUDA",
               "n_prompt": 512, "n_gen": 0, "avg_ts": 2400.0}
        summary = ig.summarize_group_metrics([triage(row)])
        metrics = next(iter(summary.values()))["metrics"]
        self.assertIsNotNone(metrics["prefill_tps"])

    def test_llama_bench_json_array_file_is_parsed(self):
        # BUG: `llama-bench -o json` writes one JSON array; the line parser
        # turns it into malformed rows instead of records.
        rows = [{"model_filename": "m.Q4_K_M.gguf", "n_prompt": 0, "n_gen": 128, "avg_ts": 90.0},
                {"model_filename": "m.Q4_K_M.gguf", "n_prompt": 0, "n_gen": 128, "avg_ts": 92.0}]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bench.json"
            p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            parsed = ig.parse_records_file(p)
        self.assertEqual(len(parsed), 2)
        self.assertNotIn("_malformed_raw", parsed[0])

    def test_llama_bench_csv(self):
        csv_text = "model_filename,backends,n_prompt,n_gen,avg_ts\nm.Q8_0.gguf,CUDA,0,128,88.0\n"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bench.csv"
            p.write_text(csv_text, encoding="utf-8")
            rows = ig.parse_records_file(p)
        c = triage(rows[0])
        self.assertEqual(c["bucket"], "salvaged_decode")
        self.assertEqual(c["decode_tps"], 88.0)


class TestBugFixes(unittest.TestCase):
    """One test per bug fixed on 2026-11-25 (see CHANGELOG.md)."""

    def _row(self, decode):
        return json.dumps({"hardware": "rtx4090", "model": "llama3-8b", "quantization": "q4_k_m",
                           "runtime": "llama.cpp", "workload": "chat", "prompt_tokens": 256,
                           "prefill_tps": 2200.0, "ttft_s": 0.1, "decode_tps": decode})

    def test_pp_row_is_salvaged_prefill_not_quarantined(self):
        row = {"model_filename": "m.Q4_K_M.gguf", "n_prompt": 512, "n_gen": 0, "avg_ts": 2400.0}
        c = triage(row)
        self.assertEqual(c["bucket"], "salvaged_prefill")
        group = next(iter(ig.summarize_group_metrics([c]).values()))
        self.assertEqual(group["triage_counts"]["salvaged_prefill"], 1)
        self.assertIsNone(group["metrics"]["decode_tps"])
        self.assertIsNone(group["metrics"]["ttft_s"])

    def test_rows_without_decode_or_prefill_still_quarantined(self):
        self.assertEqual(triage({"runtime": "vllm", "prompt_tokens": 10})["bucket"], "quarantined")
        self.assertEqual(triage({"decode_tps": "junk", "prompt_tokens": 10, "prefill_tps": 100.0})["bucket"],
                         "quarantined")

    def test_tailer_crlf_and_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.jsonl"
            p.write_bytes(b'{"decode_tps": 90.0}\r\n{"decode_tps": 91.0}\r\n')
            t = ig.WatchLogTailer(p)
            self.assertEqual([r["decode_tps"] for r in t.read_new_records()], [90.0, 91.0])
            with p.open("ab") as fh:
                fh.write(b'{"decode_tps": 92.0}\r\n')
            self.assertEqual(t.read_new_records(), [{"decode_tps": 92.0}])
            self.assertEqual(t.read_new_records(), [])

    def test_tailer_rewrite_to_larger_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.jsonl"
            p.write_text('{"decode_tps": 90.0}\n', encoding="utf-8")
            t = ig.WatchLogTailer(p)
            t.read_new_records()
            p.write_text('{"decode_tps": 70.0}\n{"decode_tps": 71.0}\n', encoding="utf-8")
            self.assertEqual([r["decode_tps"] for r in t.read_new_records()], [70.0, 71.0])

    def _run_watch(self, decodes):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = tmp / "base.jsonl"
            base.write_text("\n".join(self._row(100.0 + (i % 2) * 0.4) for i in range(10)) + "\n",
                            encoding="utf-8")
            ig.main(["baseline-save", "--input", str(base), "--output", str(tmp / "b.json")])
            live = tmp / "live.jsonl"
            live.write_text("\n".join(self._row(d) for d in decodes) + "\n", encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = ig.main(["watch", "--baseline", str(tmp / "b.json"), "--input", str(live),
                              "--window-rows", "5", "--confirm-windows", "2", "--interval", "0",
                              "--max-polls", "1", "--exit-on-alert"])
            return rc, out.getvalue()

    def test_watch_windows_are_independent(self):
        # bad, good, bad: no two consecutive bad windows -> no alert. Under the old
        # cumulative scoring the first bad block kept every later window breached.
        rc, out = self._run_watch([70.0] * 5 + [99.0] * 5 + [70.0] * 5)
        self.assertEqual(rc, 0)
        self.assertEqual(out, "")

    def test_watch_sustained_dip_alerts(self):
        rc, out = self._run_watch([99.0] * 5 + [70.0] * 10)
        self.assertEqual(rc, 1)
        alert = json.loads(out)["confirmed_alerts"][0]
        self.assertEqual((alert["metric"], alert["streak"]), ("decode_tps", 2))

    def test_new_profiles_reported_not_silent(self):
        base = {"a|b|c|d|e": {"metrics": {}}}
        cur = ig.summarize_group_metrics([triage(json.loads(self._row(90.0)))])
        report = ig.evaluate_baseline_diff(base, cur)
        self.assertEqual(report["new_profiles"], ["rtx4090|llama3-8b|q4_k_m|llama.cpp|chat"])
        self.assertIn("Not gated", ig.format_pr_comment_multi(report))

    def test_v2_style_rows_keep_their_v2_key(self):
        # Pre-normalizer rows: no workload, no runtime/quantization; model name contains a quant tag.
        rows = [
            {"hardware": "rtx4090", "model": "llama3-8b-q4_k_m", "prompt_tokens": 128,
             "prefill_tps": 2400.0, "ttft_s": 0.08, "decode_tps": 95.0},
            {"hardware": "rtx4090", "model": "llama3-8b", "runtime": "llama.cpp", "prompt_tokens": 128,
             "prefill_tps": 2400.0, "ttft_s": 0.08, "decode_tps": 95.0},
        ]
        for row in rows:
            self.assertEqual(triage(row)["key"], ig.build_profile_key(row))


class TestRealDataGaps(unittest.TestCase):
    """Gaps found on real benchmark data + Gemini's fixture (2026-11-25)."""

    base = {"hardware": "rtx3090", "model": "qwen-27b", "runtime": "ollama", "workload": "chat-short"}

    def test_quant_column_reaches_profile_key(self):
        q4 = triage({**self.base, "quant": "Q4_K_M", "prompt_tokens": 154,
                     "prefill_tps": 174.5, "ttft_ms": 882.4, "decode_tps": 41.4})
        q8 = triage({**self.base, "quant": "Q8_0", "prompt_tokens": 154,
                     "prefill_tps": 174.5, "ttft_ms": 882.4, "decode_tps": 41.4})
        self.assertEqual(q4["key"], "rtx3090|qwen-27b|Q4_K_M|ollama|chat-short")
        self.assertNotEqual(q4["key"], q8["key"])

    def test_canonical_rows_still_do_not_guess_quant_from_model_name(self):
        row = {"hardware": "x", "model": "m-q4_k_m", "prompt_tokens": 10,
               "prefill_tps": 100.0, "ttft_s": 0.1, "decode_tps": 50.0}
        self.assertEqual(triage(row)["key"].split("|")[2], "default_quant")

    def test_decode_only_row_with_prompt_tokens_is_salvaged(self):
        # concurrent-decode benchmark: prompt tokens known, prefill/TTFT not recorded (blank CSV cells)
        c = triage({**self.base, "prompt_tokens": "1024", "prefill_tps": "", "ttft_ms": "",
                    "decode_tps": "40.97"})
        self.assertEqual((c["bucket"], c["reason"]), ("salvaged_decode", "missing_prefill_or_ttft"))
        self.assertEqual(c["decode_tps"], 40.97)

    def test_garbled_prefill_still_quarantined(self):
        c = triage({**self.base, "prompt_tokens": 100, "prefill_tps": "n/a", "ttft_s": 0.1,
                    "decode_tps": 50.0})
        self.assertEqual(c["bucket"], "quarantined")

    def test_nan_under_any_ttft_alias_quarantines(self):
        for alias in ("ttft_sec", "ttft_ms", "ttft"):
            c = triage({**self.base, "prompt_tokens": 10, "prefill_tps": 1000.0,
                        alias: float("nan"), "decode_tps": 50.0})
            self.assertEqual(c["bucket"], "quarantined", alias)

    def test_ttft_sec_alias(self):
        c = triage({**self.base, "prompt_tokens": 512, "prefill_tps": 3650.0, "ttft_sec": 0.14,
                    "decode_tps": 94.5})
        self.assertEqual(c["bucket"], "clean_full")
        self.assertEqual(c["ttft_s"], 0.14)

    def test_zero_prompt_row_with_zero_placeholders_is_salvaged(self):
        c = triage({**self.base, "prompt_tokens": 0, "prefill_tps": 0.0, "ttft_sec": 0.0,
                    "decode_tps": 86.0})
        self.assertEqual((c["bucket"], c["decode_tps"]), ("salvaged_decode", 86.0))


class TestBackCompat(unittest.TestCase):
    def test_already_normalized_rows_keep_their_key(self):
        row = {"hardware": "rtx4090", "model": "llama3-8b", "quantization": "q4_k_m",
               "runtime": "llama.cpp", "workload": "chat", "prompt_tokens": 128,
               "prefill_tps": 2400.0, "ttft_s": 0.08, "decode_tps": 95.0}
        self.assertEqual(triage(row)["key"], "rtx4090|llama3-8b|q4_k_m|llama.cpp|chat")

    def test_malformed_rows_stay_quarantined(self):
        self.assertEqual(triage({"_malformed_raw": "garbage"})["bucket"], "quarantined")


if __name__ == "__main__":
    unittest.main()
