import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import inferguard_cli as ig


class TestInferGuardUpgrade(unittest.TestCase):
    def test_subspace_isolation_salvaged_decode_excludes_ttft_and_prefill(self):
        rows = [
            {
                "hardware": "rtx4090",
                "model": "llama3-8b",
                "quantization": "q4_k_m",
                "runtime": "llama.cpp",
                "workload": "chat",
                "prompt_tokens": 128,
                "prefill_tps": 2400.0,
                "ttft_s": 0.08,
                "decode_tps": 95.0,
            },
            {
                "hardware": "rtx4090",
                "model": "llama3-8b",
                "quantization": "q4_k_m",
                "runtime": "llama.cpp",
                "workload": "chat",
                "prompt_tokens": 0,
                "prefill_tps": 2400.0,
                "ttft_s": 0.08,
                "decode_tps": 105.0,
            },
        ]
        classified = [ig.classify_inference_row(r) for r in rows]
        self.assertEqual(classified[0]["bucket"], "clean_full")
        self.assertEqual(classified[1]["bucket"], "salvaged_decode")

        summary = ig.summarize_group_metrics(classified)
        group = summary["rtx4090|llama3-8b|q4_k_m|llama.cpp|chat"]
        self.assertEqual(group["triage_counts"]["clean_full"], 1)
        self.assertEqual(group["triage_counts"]["salvaged_decode"], 1)
        self.assertEqual(group["metrics"]["decode_tps"]["count"], 2)
        self.assertEqual(group["metrics"]["decode_tps"]["median"], 100.0)
        self.assertEqual(group["metrics"]["ttft_s"]["count"], 1)
        self.assertEqual(group["metrics"]["prefill_tps"]["count"], 1)

    def test_cv_scaling_and_sample_floor(self):
        noisy_base = {"median": 100.0, "cv_pct": 12.0, "count": 6}
        res_noisy = ig.evaluate_metric_gate(noisy_base, {"median": 80.0, "count": 6}, "dip")
        self.assertFalse(res_noisy["breached"])
        self.assertTrue(res_noisy["cv_applied"])
        self.assertEqual(res_noisy["effective_tol_pct"], 30.0)

        small_sample_base = {"median": 100.0, "cv_pct": 25.0, "count": 3}
        res_small = ig.evaluate_metric_gate(
            small_sample_base, {"median": 85.0, "count": 3}, "dip"
        )
        self.assertFalse(res_small["cv_applied"])
        self.assertEqual(res_small["effective_tol_pct"], 10.0)
        self.assertTrue(res_small["breached"])

    def test_directional_dip_vs_surge_and_zero_median_guard(self):
        base = {"median": 100.0, "cv_pct": 2.0, "count": 10}
        self.assertFalse(
            ig.evaluate_metric_gate(base, {"median": 125.0, "count": 10}, "dip")["breached"]
        )
        self.assertTrue(
            ig.evaluate_metric_gate(
                {"median": 0.1, "cv_pct": 2.0, "count": 10},
                {"median": 0.125, "count": 10},
                "surge",
            )["breached"]
        )
        guarded = ig.evaluate_metric_gate(
            {"median": 0.0, "cv_pct": 5.0, "count": 10},
            {"median": 50.0, "count": 10},
            "dip",
        )
        self.assertEqual(guarded["status"], "guarded")
        self.assertFalse(guarded["breached"])

    def test_watch_window_tracker_and_tailer_rotation(self):
        tracker = ig.WatchWindowTracker(confirm_windows=2)
        breach_diff = {
            "has_regression": True,
            "profiles": {
                "g1": {
                    "breached": True,
                    "checks": {
                        "decode_tps": {
                            "breached": True,
                            "direction": "dip",
                            "delta_pct": -18.0,
                            "effective_tol_pct": 10.0,
                        }
                    },
                }
            },
        }
        self.assertEqual(tracker.record_window(breach_diff), [])
        confirmed = tracker.record_window(breach_diff)
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0]["streak"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "stream.jsonl"
            p.write_text('{"decode_tps": 90.0}\n', encoding="utf-8")
            tailer = ig.WatchLogTailer(p)
            self.assertEqual(len(tailer.read_new_records()), 1)

            p.write_text('{"decode_tps": 85.0}\n', encoding="utf-8")
            self.assertEqual(tailer.read_new_records(), [{"decode_tps": 85.0}])


class TestAdaptersAndClassification(unittest.TestCase):
    def test_llama_cpp_json_rows_full_and_tg_only(self):
        full_raw = {
            "backends": "CUDA0",
            "model_filename": "mistral-7b-instruct-v0.3.Q4_K_M.gguf",
            "n_prompt": 256,
            "n_gen": 64,
            "avg_ts": 112.5,
            "prefill_tps": 2850.0,
            "ttft_ms": 95.0,
        }
        norm_full = ig.normalize_inference_row(full_raw)
        self.assertEqual(norm_full["runtime"], "llama.cpp")
        self.assertEqual(norm_full["quantization"], "q4_k_m")
        self.assertEqual(norm_full["prompt_tokens"], 256)
        self.assertAlmostEqual(norm_full["ttft_s"], 0.095)
        self.assertEqual(norm_full["decode_tps"], 112.5)
        self.assertEqual(norm_full["prefill_tps"], 2850.0)
        self.assertEqual(ig.classify_inference_row(norm_full)["bucket"], "clean_full")

        tg_only_raw = {
            "backends": "CUDA0",
            "model_filename": "mistral-7b-instruct-v0.3.Q4_K_M.gguf",
            "n_prompt": 0,
            "n_gen": 128,
            "avg_ts": 118.0,
        }
        cls_tg = ig.classify_inference_row(ig.normalize_inference_row(tg_only_raw))
        self.assertEqual(cls_tg["bucket"], "salvaged_decode")
        self.assertEqual(cls_tg["decode_tps"], 118.0)

    def test_llama_cpp_csv_file_routing(self):
        csv_content = (
            "backends,model_filename,n_prompt,n_gen,avg_ts,prefill_tps,ttft_s\n"
            "Metal,qwen2.5-14b-q8_0.gguf,512,64,74.2,1900.0,0.27\n"
            "Metal,qwen2.5-14b-q8_0.gguf,0,128,79.5,,\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "llama_bench.csv"
            csv_path.write_text(csv_content, encoding="utf-8")
            reader = csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8")))
            classified = [
                ig.classify_inference_row(ig.normalize_inference_row(dict(row)))
                for row in reader
            ]

        self.assertEqual(len(classified), 2)
        self.assertEqual(classified[0]["bucket"], "clean_full")
        self.assertEqual(classified[1]["bucket"], "salvaged_decode")
        self.assertEqual(classified[1]["decode_tps"], 79.5)

    def test_vllm_jsonl_ttft_milliseconds_vs_seconds(self):
        jsonl_lines = [
            json.dumps(
                {
                    "runtime": "vllm",
                    "hardware": "h100-sxm5",
                    "model": "meta-llama/Llama-3.1-70B-Instruct",
                    "quantization": "fp8",
                    "workload": "rag_prod",
                    "prompt_tokens": 1024,
                    "prefill_tps": 6400.0,
                    "ttft_ms": 420.0,
                    "decode_tps": 84.0,
                }
            ),
            json.dumps(
                {
                    "runtime": "vllm",
                    "hardware": "h100-sxm5",
                    "model": "meta-llama/Llama-3.1-70B-Instruct",
                    "quantization": "fp8",
                    "workload": "rag_prod",
                    "prompt_tokens": 1024,
                    "prefill_tps": 6200.0,
                    "ttft_s": 0.45,
                    "decode_tps": 81.0,
                }
            ),
            json.dumps(
                {
                    "runtime": "vllm",
                    "hardware": "h100-sxm5",
                    "model": "meta-llama/Llama-3.1-70B-Instruct",
                    "quantization": "fp8",
                    "workload": "rag_prod",
                    "prompt_tokens": 0,
                    "decode_tps": 82.5,
                }
            ),
        ]

        classified = [
            ig.classify_inference_row(ig.normalize_inference_row(json.loads(line)))
            for line in jsonl_lines
        ]
        self.assertEqual(classified[0]["bucket"], "clean_full")
        self.assertAlmostEqual(classified[0]["ttft_s"], 0.42)
        self.assertEqual(classified[1]["bucket"], "clean_full")
        self.assertAlmostEqual(classified[1]["ttft_s"], 0.45)
        self.assertEqual(classified[2]["bucket"], "salvaged_decode")
        self.assertEqual(classified[2]["decode_tps"], 82.5)

    def test_malformed_and_out_of_bounds_lines_quarantined(self):
        raw_lines = [
            "{not valid json at all",
            json.dumps(
                {
                    "runtime": "vllm",
                    "hardware": "rtx4090",
                    "model": "llama3-8b",
                    "prompt_tokens": 100,
                    "prefill_tps": 1500.0,
                    "ttft_s": 0.12,
                    "decode_tps": 999999.0,
                }
            ),
            json.dumps(
                {
                    "runtime": "vllm",
                    "hardware": "rtx4090",
                    "model": "llama3-8b",
                    "prompt_tokens": 100,
                    "prefill_tps": 1500.0,
                    "ttft_s": 55.0,
                    "decode_tps": 90.0,
                }
            ),
        ]

        parsed = []
        for line in raw_lines:
            try:
                obj = json.loads(line)
                parsed.append(obj if isinstance(obj, dict) else {"_malformed_raw": line})
            except json.JSONDecodeError:
                parsed.append({"_malformed_raw": line})

        classified = [
            ig.classify_inference_row(ig.normalize_inference_row(item)) for item in parsed
        ]
        for entry in classified:
            self.assertEqual(entry["bucket"], "quarantined")

        summary = ig.summarize_group_metrics(classified)
        total_quarantined = sum(
            grp["triage_counts"]["quarantined"] for grp in summary.values()
        )
        self.assertEqual(total_quarantined, 3)


class TestCliEndToEnd(unittest.TestCase):
    def _make_row(self, decode_tps: float, ttft_s: float = 0.12, prefill_tps: float = 2200.0) -> str:
        return json.dumps(
            {
                "hardware": "rtx4090",
                "model": "qwen2.5-7b",
                "quantization": "q4_k_m",
                "runtime": "llama.cpp",
                "workload": "chat",
                "prompt_tokens": 256,
                "prefill_tps": prefill_tps,
                "ttft_s": ttft_s,
                "decode_tps": decode_tps,
            }
        )

    def test_end_to_end_baseline_save_and_gate_exit_codes(self):
        baseline_lines = [self._make_row(100.0 + (i % 2) * 0.5) for i in range(6)]
        passing_lines = [self._make_row(98.0) for _ in range(6)]
        failing_lines = [self._make_row(70.0) for _ in range(6)]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_jsonl = tmp_path / "baseline.jsonl"
            pass_jsonl = tmp_path / "passing.jsonl"
            fail_jsonl = tmp_path / "failing.jsonl"
            baseline_json = tmp_path / "main_baseline.json"
            comment_md = tmp_path / "pr_comment.md"

            base_jsonl.write_text("\n".join(baseline_lines) + "\n", encoding="utf-8")
            pass_jsonl.write_text("\n".join(passing_lines) + "\n", encoding="utf-8")
            fail_jsonl.write_text("\n".join(failing_lines) + "\n", encoding="utf-8")

            save_rc = ig.main(
                ["baseline-save", "--input", str(base_jsonl), "--output", str(baseline_json)]
            )
            self.assertEqual(save_rc, 0)
            self.assertTrue(baseline_json.exists())

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                pass_rc = ig.main(
                    [
                        "gate",
                        "--baseline",
                        str(baseline_json),
                        "--input",
                        str(pass_jsonl),
                        "--pr-comment-out",
                        str(comment_md),
                        "--fail-on-regression",
                    ]
                )
            self.assertEqual(pass_rc, 0)
            self.assertFalse(json.loads(stdout_buf.getvalue())["has_regression"])
            self.assertIn("PASSED", comment_md.read_text(encoding="utf-8"))

            fail_stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(fail_stdout_buf):
                fail_rc = ig.main(
                    [
                        "gate",
                        "--baseline",
                        str(baseline_json),
                        "--input",
                        str(fail_jsonl),
                        "--pr-comment-out",
                        str(comment_md),
                        "--fail-on-regression",
                    ]
                )
            self.assertEqual(fail_rc, 1)
            self.assertTrue(json.loads(fail_stdout_buf.getvalue())["has_regression"])
            self.assertIn("REGRESSION DETECTED", comment_md.read_text(encoding="utf-8"))


class TestWatchMultiWindow(unittest.TestCase):
    def _row_line(self, decode_tps: float) -> str:
        return json.dumps(
            {
                "hardware": "rtx4090",
                "model": "llama3-8b",
                "quantization": "q4_k_m",
                "runtime": "llama.cpp",
                "workload": "chat",
                "prompt_tokens": 256,
                "prefill_tps": 2200.0,
                "ttft_s": 0.10,
                "decode_tps": decode_tps,
            }
        )

    def _poll_window(
        self,
        tracker: ig.WatchWindowTracker,
        baseline_summary: dict,
        window_rows: list[dict],
    ) -> list[dict]:
        classified = [ig.classify_inference_row(r) for r in window_rows]
        current_summary = ig.summarize_group_metrics(classified)
        diff_report = ig.evaluate_baseline_diff(
            baseline_summary=baseline_summary,
            current_summary=current_summary,
            min_tol_pct=10.0,
            cv_multiplier=2.5,
            min_samples_for_cv=5,
        )
        return tracker.record_window(diff_report)

    def test_watch_tailer_and_tracker_transient_vs_sustained_dip(self):
        baseline_rows = [
            ig.classify_inference_row(json.loads(self._row_line(100.0 + (i % 2) * 0.4)))
            for i in range(6)
        ]
        baseline_summary = ig.summarize_group_metrics(baseline_rows)
        tracker = ig.WatchWindowTracker(confirm_windows=2)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "live_inference.jsonl"
            log_path.write_text("", encoding="utf-8")
            tailer = ig.WatchLogTailer(log_path)

            with log_path.open("a", encoding="utf-8") as fh:
                for _ in range(6):
                    fh.write(self._row_line(99.0) + "\n")
            self.assertEqual(self._poll_window(tracker, baseline_summary, tailer.read_new_records()), [])

            with log_path.open("a", encoding="utf-8") as fh:
                for _ in range(6):
                    fh.write(self._row_line(75.0) + "\n")
            self.assertEqual(self._poll_window(tracker, baseline_summary, tailer.read_new_records()), [])

            with log_path.open("a", encoding="utf-8") as fh:
                for _ in range(6):
                    fh.write(self._row_line(99.5) + "\n")
            self.assertEqual(self._poll_window(tracker, baseline_summary, tailer.read_new_records()), [])

            with log_path.open("a", encoding="utf-8") as fh:
                for _ in range(6):
                    fh.write(self._row_line(72.0) + "\n")
            self.assertEqual(self._poll_window(tracker, baseline_summary, tailer.read_new_records()), [])

            with log_path.open("a", encoding="utf-8") as fh:
                for _ in range(6):
                    fh.write(self._row_line(70.0) + "\n")
            alerts = self._poll_window(tracker, baseline_summary, tailer.read_new_records())

            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["metric"], "decode_tps")
            self.assertEqual(alerts[0]["direction"], "dip")
            self.assertEqual(alerts[0]["streak"], 2)
            self.assertLess(alerts[0]["delta_pct"], -10.0)


class TestWatchPartialLine(unittest.TestCase):
    def test_watch_tailer_partial_json_line_across_polls(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "streaming.jsonl"
            log_path.write_text("", encoding="utf-8")
            tailer = ig.WatchLogTailer(log_path)

            full_json = (
                '{"hardware":"rtx4090","model":"llama3-8b","quantization":"q4_k_m",'
                '"runtime":"llama.cpp","workload":"chat","prompt_tokens":128,'
                '"prefill_tps":2400.0,"ttft_s":0.09,"decode_tps":96.5}'
            )
            split_idx = len(full_json) // 2
            first_half = full_json[:split_idx]
            second_half = full_json[split_idx:] + "\n"

            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(first_half)

            self.assertEqual(tailer.read_new_records(), [])
            self.assertEqual(tailer._buffer, first_half)

            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(second_half)

            records = tailer.read_new_records()
            self.assertEqual(len(records), 1)
            self.assertNotIn("_malformed_raw", records[0])
            self.assertEqual(records[0]["decode_tps"], 96.5)
            self.assertEqual(records[0]["prompt_tokens"], 128)
            self.assertEqual(tailer._buffer, "")
            self.assertEqual(tailer.read_new_records(), [])


if __name__ == "__main__":
    unittest.main()
