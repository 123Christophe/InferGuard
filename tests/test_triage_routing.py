"""Triage routing on a 10-row fixture (from Gemini, 2026-11-25).

Converted from pytest to stdlib unittest (zero-dependency rule) and from the
non-existent `triage_records` to the real normalize -> classify -> summarize path.
Expected routing is Gemini's, except:
- req-007 (valid prefill, no decode): InferGuard routes it to salvaged_prefill
  by design, so its prefill measurement is kept.
- req-006 (decode_tps 4.2) and req-009 (decode_tps 480.0): quarantined under
  the original decode_tps sanity bounds (10.0-420.0). Widened on 2026-11-26 to
  (0.1-25000.0) after a real crowd-sourced hardware dataset showed both slow-CPU
  and fast-GPU-on-tiny-model runs legitimately outside the old range, so both
  rows are now clean_full.
"""
import json
import math
import unittest
from pathlib import Path

import inferguard_cli as ig

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_inference_logs.jsonl"


def load_fixture() -> list[dict]:
    return ig.parse_records_file(FIXTURE_PATH)


def triage(rows):
    """Return {bucket: [request_id, ...]} plus the classified rows."""
    out = {"clean_full": [], "salvaged_decode": [], "salvaged_prefill": [], "quarantined": []}
    classified = []
    for r in rows:
        c = ig.classify_inference_row(ig.normalize_inference_row(r))
        out[c["bucket"]].append(r.get("request_id"))
        classified.append(c)
    return out, classified


class TestTriageRouting(unittest.TestCase):
    def test_triage_buckets_and_zero_prompt_tokens(self):
        buckets, classified = triage(load_fixture())
        self.assertEqual(buckets["clean_full"], ["req-001", "req-002", "req-006", "req-009"])
        self.assertEqual(buckets["salvaged_decode"], ["req-003", "req-004"])
        self.assertEqual(buckets["salvaged_prefill"], ["req-007"])
        self.assertEqual(
            buckets["quarantined"],
            ["req-005", "req-008", "req-010"],
        )
        reasons = {r["request_id"]: c["reason"] for r, c in zip(load_fixture(), classified)}
        self.assertTrue(reasons["req-005"].startswith("ttft_s_out_of_bounds"))
        zero_prompt = sum(c["reason"] == "missing_or_zero_prompt_tokens" for c in classified)
        self.assertEqual(zero_prompt, 2)

    def test_observable_subspace_isolation(self):
        _, classified = triage(load_fixture())
        summary = ig.summarize_group_metrics(classified)
        group = summary["rtx4090|llama-3.1-8b|q4_k_m|llama.cpp|chat-1x"]
        decode = [c["decode_tps"] for c in classified if c["bucket"] in ("clean_full", "salvaged_decode")]
        self.assertEqual(decode, [94.5, 91.2, 88.4, 86.0, 4.2, 480.0])
        self.assertTrue(all(math.isfinite(x) for x in decode))
        self.assertEqual(group["metrics"]["decode_tps"]["count"], 6)
        clean = [c for c in classified if c["bucket"] == "clean_full"]
        self.assertEqual([c["ttft_s"] for c in clean], [0.14, 0.26, 0.18, 0.19])
        self.assertEqual([c["prefill_tps"] for c in clean], [3650.0, 3920.0, 1400.0, 1500.0])
        self.assertEqual(group["metrics"]["ttft_s"]["count"], 4)
        # Prefill also counts req-007 (salvaged_prefill): 4 clean + 1 prefill-only.
        self.assertEqual(group["metrics"]["prefill_tps"]["count"], 5)

    def test_malformed_json_line_is_quarantined(self):
        malformed_lines = [
            '{"request_id": "bad-json", "prompt_tokens": 10, "decode_tps": ',
            '{"request_id": "nan-row", "prompt_tokens": 10, "ttft_sec": NaN, "prefill_tps": 1000.0, "decode_tps": 50.0}',
        ]
        rows = []
        for raw in malformed_lines:
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError:
                rows.append({"_malformed_raw": raw})
        buckets, _ = triage(rows)
        self.assertEqual(len(buckets["quarantined"]), 2)


if __name__ == "__main__":
    unittest.main()
