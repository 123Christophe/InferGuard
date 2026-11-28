# Changelog

## [Unreleased]
- 2026-11-28 – **Changed (README):** the paid tiers go from "planned, not yet built" to **available in preview, free while in preview** (prices shown as after-preview), with a link to FLEET.md. The test command now matches CI (`python -m unittest discover`).
- 2026-11-28 – **Added:** `inferguard_fleet.py`, InferGuard beyond a single machine (the planned Node / Team CI / Enterprise tiers). It's a separate file; `inferguard_cli.py` is **unchanged** (flags, outputs, exit codes, triage buckets).
  - **Node:**
    - a per-machine `agent` tails the log and forwards runs to a `serve` collector, with a store-and-forward spool;
    - server-side triage with the CLI's own rules;
    - windowed baseline alerts with confirmation and auto-clear;
    - stale-node detection, peer-outlier detection (a node slower than identical-profile peers), GPU usage metering;
    - a dashboard.
  - **Team CI:**
    - versioned shared baselines (push, pull, history, rollback);
    - `team-gate` (pulls the shared baseline, gates, writes the sticky PR comment, records the result, exit 1 on regression);
    - example GitHub workflows in `examples/team-ci/` (PR gate + promote-on-main).
  - **Enterprise:**
    - org isolation, roles (agent / member / admin), SHA-256-hashed revocable tokens;
    - audit log, retention prune, CSV/JSON export;
    - Slack-compatible webhook alerts, per-org settings.
  - Zero dependencies (stdlib + SQLite). Only metrics are stored centrally, never raw log lines.
  - Docs: `FLEET.md`. **Tests:** `tests/test_fleet.py` (28 new, real collector on a local port); **72/72 pass.**
  - Found and fixed while testing: SQLite connections must be closed explicitly (`with sqlite3.connect()` only commits), or a long-running collector leaks file handles.
  - Not included: billing / licence enforcement, SSO, built-in TLS (use a reverse proxy).
- 2026-11-26 – **Fixed:** baseline `cv_pct` is now **robust**: it uses the median absolute deviation (1.4826·MAD/|median|) instead of stdev.
  - **Why:** after the decode bounds were widened to 0.1–25000, a single broken row inside the bounds could inflate the baseline's CV and switch off the gate. A pasted onboarding sample (decode 98/100/99/101/**9500**) produced CV 4204% and an effective tolerance of 10510%, so the decode gate could never fail for that profile. With the fix, CV is 1.48%, and a 30% slowdown now fails the gate (exit 1).
  - **Added:** each metric now has an `outliers` count (|x − median| > 5 robust σ). `stdev` is still reported for reference.
  - **Tests:** `tests/test_robust_cv.py` (4 new). **44/44 pass.**
  - *Behaviour change: baselines saved after this change have smaller `cv_pct` wherever there were outliers, so gates get stricter there. Clean, roughly normal data is essentially unchanged.*
- 2026-11-26 – **Changed:** widened the `decode_tps` sanity bounds from (10.0-420.0) to (0.1-25000.0). Why: ran a real crowd-sourced consumer-hardware dataset (LocalScore, 3,706 runs across 606 distinct machines) and found the old bounds were quarantining genuine measurements at both ends, large models running slowly on weak CPUs (under 10 t/s) and small models running very fast on strong GPUs (up to ~11,855 t/s) — not garbage data, just outside the old range. After the change, that dataset goes from 2,867 kept / 839 quarantined to all 3,706 kept, and `llm-speed-runs-2026-11-06.csv` drops from 18 quarantined to 12 (the remaining 12 are genuine TTFT/prefill bound violations, unrelated to this change). **Tests:** updated `test_malformed_and_out_of_bounds_lines_quarantined` (its out-of-bounds fixture value was inside the new range, so it was replaced with a clearly-broken value) and Gemini's fixture test (`tests/test_triage_routing.py`): req-006 (4.2 t/s) and req-009 (480.0 t/s) now correctly classify as `clean_full` instead of `quarantined`. **40/40 tests pass.** `prefill_tps` and `ttft_s` bounds are unchanged; this run didn't surface a problem with them. *Behaviour change for pilots: a profile whose baseline was saved before this change may see its decode stats shift if any of its rows were previously quarantined at the old floor/ceiling — rare in practice since those values are no longer treated as sane either way, just differently bucketed.*
- 2026-11-25 – Fixed 4 gaps found on real data and Gemini's fixture. **40/40 tests pass.** On `llm-speed-runs-2026-11-06.csv` (803 rows), triage went from clean 466 / salvaged 173 / quarantined 164 to **clean 466 / salvaged 319 / quarantined 18**. All 18 quarantined rows are genuine out-of-range values.
  - **Changed:** canonical rows read an explicit `quant` / `dtype` column as quantization. Before, all 803 rows got `default_quant` and 14 quant levels shared profiles. Model-name guessing is still off for canonical rows. *Profile keys change for anyone whose logs use a `quant` column; `gate` reports those profiles as "Not gated" until a new baseline is saved.*
  - **Changed:** a row with valid decode and prompt tokens whose prefill or TTFT is *missing* now goes to `salvaged_decode` (reason `missing_prefill_or_ttft`) instead of `quarantined`. That recovers 146 concurrent-decode rows, plus all 12 rows of a file with no prefill column. Garbled or out-of-range values still quarantine.
  - **Fixed:** `ttft_sec` / `ttft_seconds` are read as TTFT in seconds.
  - **Fixed:** zero-prompt rows ignore whatever was written for prefill and TTFT (often `0.0` placeholders) and salvage decode, instead of being quarantined on the placeholder.
  - **Fixed:** a garbled value (NaN, text) under *any* TTFT alias quarantines the row. Before, only `ttft_s` was checked.
  - **Tests:** `tests/test_triage_routing.py` (Gemini's fixture) expects req-007 in `salvaged_prefill`, and its prefill count is 3, by design. `test_normalizers.py` adds 7 tests.
- 2026-11-25 – Added: `.github/workflows/` with both workflows on disk. The PR gate now **posts the PR comment**: one sticky comment, updated in place on each push and found by the CLI's marker. It is posted on pass and on regression. The gate's exit code is recorded first and the job fails in a final step, so a regression still blocks the merge. On PRs from forks the token is read-only, so posting is allowed to fail without hiding the gate result.
- 2026-11-25 – Fixed: a vLLM TTFT given in ms is always converted. Previously a value under 50 ms was read as seconds (30 ms became 30 s) and fired false TTFT surges. Unit-less `ttft` / `time_to_first_token` values are read as ms only when they are above the 20 s sanity ceiling.
- 2026-11-25 – Added: a **new triage bucket `salvaged_prefill`**. Prefill-only rows, such as a llama-bench pp test with `n_gen=0`, used to be quarantined, so llama-bench prefill never reached a baseline. They now feed `prefill_tps` only. `triage_counts` gains a `salvaged_prefill` key; the existing three buckets are unchanged.
- 2026-11-25 – Fixed: `parse_records_file` reads a single JSON array (`llama-bench -o json`) and files with a UTF-8 BOM.
- 2026-11-25 – Fixed: `WatchLogTailer` reads in binary, so byte offsets are correct with CRLF on Windows. It now detects a file rewritten to the same or a larger size (by comparing the first 64 bytes) and a replaced file (inode change), as well as truncation.
- 2026-11-25 – Changed: **`watch` scores non-overlapping windows** of `--window-rows` rows (new flag, default 20) instead of every row since startup. A breach now clears when performance recovers, `--confirm-windows` means consecutive windows, and memory use is bounded. If you relied on cumulative scoring, note that it is gone.
- 2026-11-25 – Fixed: profile keys stay compatible with existing baselines. Rows already in InferGuard's schema (those with `decode_tps`) keep their pre-normalizer key: no quantization guessed from the model name, no synthesized workload, no default runtime. Garbled metric values still quarantine the row. Reports now include `new_profiles`; `gate` warns on stderr and the PR comment shows "Not gated" when a profile has no baseline, so a key change can no longer pass silently.
- 2026-11-25 – Added: first working copy of `inferguard_cli.py` (v3: triage, CV%-scaled dip/surge gate, watch, PR comment, llama.cpp/vLLM normalizers), `test_inferguard_suite.py` (11 tests) and `test_normalizers.py` (19 tests). **30/30 pass.**

### Gaps found on real data (2026-11-25): all fixed, see the top entry
- Rows already in InferGuard's format ignore a `quant` column; only `quantization` is read. All 803 rows got `default_quant`, which merges 14 quant levels into the same profiles.
- A row whose prefill or TTFT is *missing* but whose decode is valid is quarantined instead of salvaged. That affects 146 concurrent-decode rows, plus all 12 rows in a file with no prefill column.
- `ttft_sec` is not read as TTFT (only `ttft_s`, `ttft_ms` and `ttft` are), so complete rows that use it are quarantined. Found by `tests/fixtures/sample_inference_logs.jsonl`.
- A zero-prompt row with `0.0` placeholders for prefill and TTFT is quarantined (prefill out of bounds) instead of salvaged. Zero placeholders are common in real logs.
- `tests/test_triage_routing.py` (Gemini's fixture, converted to unittest, expectations unchanged) is **1/3**. It fails on the two gaps above, and on req-007, which Gemini expects quarantined but the code routes to `salvaged_prefill` by design.
- Triage on that file: clean_full 466, salvaged_decode 173 (matches the earlier "173 ZERO_PROMPT_TOKENS" finding), quarantined 164.

### Known limits (not bugs)
- The vLLM normalizer reads JSON/CSV rows with known key names only. It does not read vLLM server text logs ("Avg prompt throughput: …") or `benchmark_serving` per-request arrays.
- Watch windows mix all profiles. A window of 20 rows spread over several profiles gives each profile only a few samples, so profiles under `--min-samples-for-cv` fall back to `--min-tol-pct`.
- The workflows have not been run on GitHub yet. They parse as valid YAML, but the comment step is untested until the first real PR.
