#!/usr/bin/env python3
"""
inferguard_cli.py - Zero-dependency log normalization, hygiene, CV%-adaptive
regression gating, and stateful watch monitoring for self-hosted LLM inference.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any


SANITY_LIMITS: dict[str, tuple[float, float]] = {
    "decode_tps": (0.1, 25000.0),
    "prefill_tps": (0.1, 35000.0),
    "ttft_s": (0.001, 20.0),
}

METRIC_DIRECTIONS: dict[str, str] = {
    "decode_tps": "dip",
    "prefill_tps": "dip",
    "ttft_s": "surge",
}

_QUANT_PATTERN = re.compile(
    r"(?i)\b(q[2-8]_[0-9a-z_]+|iq[1-4]_[a-z0-9_]+|fp16|bf16|fp8|int4|int8)\b"
)


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            parsed = float(s)
            return parsed if math.isfinite(parsed) else None
        except ValueError:
            return None
    return None


def _to_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            try:
                f = float(s)
                return int(f) if math.isfinite(f) and f.is_integer() else None
            except ValueError:
                return None
    return None


def _pick_first_float(raw: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key in raw and raw[key] is not None:
            val = _to_float(raw[key])
            if val is not None:
                return val
    return None


def _pick_first_int(raw: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if key in raw and raw[key] is not None:
            val = _to_int(raw[key])
            if val is not None:
                return val
    return None


LLAMA_RUNTIME_HINTS = ("llama.cpp", "llama_cpp", "llama-bench", "llamacpp")


def _infer_quantization(raw: dict[str, Any], model_val: str) -> str:
    for field in ("quantization", "quant", "model_type", "dtype"):
        val = raw.get(field)
        if isinstance(val, str) and val.strip():
            return val.strip()
    match = _QUANT_PATTERN.search(model_val)
    if match:
        return match.group(1).lower()
    return "default_quant"


def _explicit_quantization(raw: dict[str, Any]) -> str | None:
    """Quantization from an explicit column only (never guessed from the model name)."""
    for field in ("quantization", "quant", "dtype"):
        val = raw.get(field)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _ttft_seconds(raw: dict[str, Any]) -> float | None:
    """TTFT in seconds. Keys that name their unit are trusted as-is.

    Unit-less keys ("ttft", "time_to_first_token") are read as milliseconds only
    when the value is above the TTFT sanity ceiling (a value no real run reaches
    in seconds); below it they are taken as seconds.
    """
    seconds = _pick_first_float(
        raw, ("ttft_s", "ttft_sec", "ttft_seconds", "time_to_first_token_s")
    )
    if seconds is not None:
        return seconds
    millis = _pick_first_float(raw, ("ttft_ms", "time_to_first_token_ms"))
    if millis is not None:
        return millis / 1000.0
    unitless = _pick_first_float(raw, ("ttft", "time_to_first_token"))
    if unitless is not None:
        return unitless / 1000.0 if unitless > SANITY_LIMITS["ttft_s"][1] else unitless
    return None


def is_llama_bench_row(raw: dict[str, Any]) -> bool:
    return any(
        k in raw
        for k in ("n_prompt", "n_gen", "avg_ts", "model_filename", "backends", "n_threads")
    )


def _is_canonical_row(raw: dict[str, Any]) -> bool:
    """A row already in InferGuard's own schema (it carries decode_tps).

    Canonical rows keep the profile key they had before the normalizers existed:
    no quantization guessed from the model name, no synthesized workload, and no
    default runtime. Only aliases and units are filled in.
    """
    return "decode_tps" in raw


def normalize_llama_cpp_row(raw: dict[str, Any]) -> dict[str, Any]:
    canonical = _is_canonical_row(raw)
    model_str = str(raw.get("model") or raw.get("model_filename") or "unknown_model").strip()
    hw_str = str(raw.get("hardware") or raw.get("backends") or raw.get("device") or "unknown_hw").strip()
    quant_str = _explicit_quantization(raw) if canonical else _infer_quantization(raw, model_str)

    n_prompt = _pick_first_int(raw, ("prompt_tokens", "n_prompt", "num_prompt_tokens"))
    n_gen = _pick_first_int(raw, ("completion_tokens", "n_gen", "gen_tokens"))
    avg_ts = _pick_first_float(raw, ("avg_ts", "ts_per_s", "tokens_per_second"))

    decode_tps = _pick_first_float(raw, ("decode_tps", "gen_tps", "tg_tps"))
    prefill_tps = _pick_first_float(raw, ("prefill_tps", "pp_tps"))

    # llama-bench writes one row per test: a tg row (n_gen > 0) measures decode,
    # a pp row (n_gen == 0) measures prefill. avg_ts is that test's throughput.
    if decode_tps is None and avg_ts is not None and (n_gen is None or n_gen > 0):
        decode_tps = avg_ts
    if prefill_tps is None and avg_ts is not None and (n_prompt or 0) > 0 and n_gen == 0:
        prefill_tps = avg_ts

    workload = raw.get("workload")
    if not workload and is_llama_bench_row(raw):
        workload = f"pp{n_prompt or 0}_tg{n_gen or 0}"

    runtime = raw.get("runtime") or (None if canonical else "llama.cpp")

    return {
        "hardware": hw_str,
        "model": model_str,
        "quantization": quant_str,
        "runtime": runtime,
        "workload": workload,
        "prompt_tokens": n_prompt,
        "prefill_tps": prefill_tps,
        "ttft_s": _ttft_seconds(raw),
        "decode_tps": decode_tps,
    }


def normalize_vllm_row(raw: dict[str, Any]) -> dict[str, Any]:
    canonical = _is_canonical_row(raw)
    model_str = str(raw.get("model") or raw.get("model_name") or "unknown_model").strip()
    hw_str = str(raw.get("hardware") or raw.get("gpu") or raw.get("device") or "unknown_hw").strip()
    quant_str = _explicit_quantization(raw) if canonical else _infer_quantization(raw, model_str)

    prompt_tokens = _pick_first_int(
        raw, ("prompt_tokens", "num_prompt_tokens", "input_tokens", "n_prompt")
    )
    completion_tokens = _pick_first_int(
        raw, ("completion_tokens", "num_generation_tokens", "output_tokens", "n_gen")
    )

    decode_tps = _pick_first_float(
        raw, ("decode_tps", "generation_tps", "output_tokens_per_s", "tokens_per_second")
    )
    if decode_tps is None and completion_tokens is not None and completion_tokens > 0:
        decode_time_s = _pick_first_float(raw, ("decode_time_s", "tpot_total_s"))
        if decode_time_s is None:
            decode_time_ms = _pick_first_float(raw, ("decode_time_ms",))
            if decode_time_ms is not None:
                decode_time_s = decode_time_ms / 1000.0
        if decode_time_s and decode_time_s > 0:
            decode_tps = completion_tokens / decode_time_s

    prefill_tps = _pick_first_float(raw, ("prefill_tps", "prompt_tps", "input_tokens_per_s"))
    if prefill_tps is None and prompt_tokens is not None and prompt_tokens > 0:
        prefill_time_s = _pick_first_float(raw, ("prefill_time_s",))
        if prefill_time_s is None:
            prefill_time_ms = _pick_first_float(raw, ("prefill_time_ms",))
            if prefill_time_ms is not None:
                prefill_time_s = prefill_time_ms / 1000.0
        if prefill_time_s and prefill_time_s > 0:
            prefill_tps = prompt_tokens / prefill_time_s

    workload = raw.get("workload") or (
        None if canonical else (raw.get("endpoint") or raw.get("task"))
    )
    runtime = raw.get("runtime") or (None if canonical else "vllm")

    return {
        "hardware": hw_str,
        "model": model_str,
        "quantization": quant_str,
        "runtime": runtime,
        "workload": workload,
        "prompt_tokens": prompt_tokens,
        "prefill_tps": prefill_tps,
        "ttft_s": _ttft_seconds(raw),
        "decode_tps": decode_tps,
    }


_CORRUPTION_ALIASES: dict[str, tuple[str, ...]] = {
    "decode_tps": ("decode_tps",),
    "prefill_tps": ("prefill_tps",),
    "ttft_s": (
        "ttft_s", "ttft_sec", "ttft_seconds", "time_to_first_token_s",
        "ttft_ms", "time_to_first_token_ms", "ttft", "time_to_first_token",
    ),
}


def normalize_inference_row(raw: dict[str, Any]) -> dict[str, Any]:
    if "_malformed_raw" in raw:
        return raw
    runtime_hint = str(raw.get("runtime") or "").strip().lower()
    if runtime_hint in LLAMA_RUNTIME_HINTS or is_llama_bench_row(raw):
        out = normalize_llama_cpp_row(raw)
    else:
        out = normalize_vllm_row(raw)
    # A canonical metric that is present but unparseable ("junk", NaN) is corrupt,
    # not missing: carry it through so triage quarantines the row as before.
    # Blank values (empty CSV cells) count as missing. Every alias a metric can
    # arrive under is checked, so e.g. a NaN under "ttft_sec" still quarantines.
    for field, aliases in _CORRUPTION_ALIASES.items():
        if out.get(field) is not None:
            continue
        for alias in aliases:
            val = raw.get(alias)
            if val is None or (isinstance(val, str) and not val.strip()):
                continue
            if _to_float(val) is None:
                out[field] = val
                break
    return out


def build_profile_key(row: dict[str, Any]) -> str:
    parts = [
        str(row.get("hardware") or "unknown_hw").strip(),
        str(row.get("model") or "unknown_model").strip(),
        str(row.get("quantization") or "default_quant").strip(),
        str(row.get("runtime") or "unknown_runtime").strip(),
        str(row.get("workload") or "default_workload").strip(),
    ]
    return "|".join(parts)


def classify_inference_row(raw: dict[str, Any]) -> dict[str, Any]:
    key = build_profile_key(raw)
    decode_tps = _to_float(raw.get("decode_tps"))
    prefill_tps = _to_float(raw.get("prefill_tps"))
    ttft_s = _to_float(raw.get("ttft_s"))
    prompt_tokens = _to_int(raw.get("prompt_tokens"))

    p_min, p_max = SANITY_LIMITS["prefill_tps"]
    t_min, t_max = SANITY_LIMITS["ttft_s"]

    if decode_tps is None:
        # Prefill-only benchmark rows (e.g. a llama-bench pp test) carry no decode
        # throughput but a valid prefill measurement: keep it for prefill_tps only.
        if (
            raw.get("decode_tps") is None
            and prefill_tps is not None
            and p_min <= prefill_tps <= p_max
            and prompt_tokens is not None
            and prompt_tokens > 0
            and (ttft_s is None or t_min <= ttft_s <= t_max)
        ):
            return {
                "bucket": "salvaged_prefill",
                "reason": "prefill_only_row",
                "key": key,
                "prefill_tps": prefill_tps,
            }
        return {"bucket": "quarantined", "reason": "missing_or_invalid_decode_tps", "key": key}

    d_min, d_max = SANITY_LIMITS["decode_tps"]
    if decode_tps < d_min or decode_tps > d_max:
        return {"bucket": "quarantined", "reason": f"decode_tps_out_of_bounds({decode_tps})", "key": key}

    # Without prompt tokens, prefill and TTFT are undefined: whatever the log wrote
    # there (often 0.0 placeholders) is ignored, and the decode measurement is kept.
    if prompt_tokens is None or prompt_tokens <= 0:
        return {
            "bucket": "salvaged_decode",
            "reason": "missing_or_zero_prompt_tokens",
            "key": key,
            "decode_tps": decode_tps,
        }

    if raw.get("prefill_tps") is not None:
        if prefill_tps is None or prefill_tps < p_min or prefill_tps > p_max:
            return {"bucket": "quarantined", "reason": f"prefill_tps_out_of_bounds({raw.get('prefill_tps')})", "key": key}

    if raw.get("ttft_s") is not None:
        if ttft_s is None or ttft_s < t_min or ttft_s > t_max:
            return {"bucket": "quarantined", "reason": f"ttft_s_out_of_bounds({raw.get('ttft_s')})", "key": key}

    # Prefill or TTFT simply not recorded (e.g. a concurrent-decode benchmark):
    # the decode measurement is still valid, so salvage it instead of discarding.
    if prefill_tps is None or ttft_s is None:
        return {
            "bucket": "salvaged_decode",
            "reason": "missing_prefill_or_ttft",
            "key": key,
            "decode_tps": decode_tps,
        }

    return {
        "bucket": "clean_full",
        "reason": "ok",
        "key": key,
        "decode_tps": decode_tps,
        "prefill_tps": prefill_tps,
        "ttft_s": ttft_s,
    }


MAD_TO_SIGMA = 1.4826      # MAD * 1.4826 estimates sigma for normally distributed data
OUTLIER_SIGMAS = 5.0       # |x - median| beyond this many robust sigmas counts as an outlier


def _compute_stats(values: list[float]) -> dict[str, float | int] | None:
    """Median-anchored stats. cv_pct is ROBUST (MAD-based) so one wild row that
    passes the wide sanity bounds (e.g. 9500 t/s among ~100 t/s) cannot inflate
    the tolerance and silently disable the gate. stdev is kept for reference."""
    if not values:
        return None
    n = len(values)
    med = statistics.median(values)
    outliers = 0
    if n >= 2 and med != 0.0:
        stdev = statistics.stdev(values)
        mad = statistics.median([abs(v - med) for v in values])
        robust_sigma = MAD_TO_SIGMA * mad
        cv_pct = (robust_sigma / abs(med)) * 100.0
        if robust_sigma > 0.0:
            outliers = sum(1 for v in values if abs(v - med) > OUTLIER_SIGMAS * robust_sigma)
    else:
        stdev = 0.0
        cv_pct = 0.0
    return {
        "count": n,
        "median": round(med, 4),
        "stdev": round(stdev, 4),
        "cv_pct": round(cv_pct, 2),
        "outliers": outliers,
    }


def summarize_group_metrics(classified_rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, dict[str, Any]] = {}
    for row in classified_rows:
        key = row["key"]
        entry = buckets.setdefault(
            key,
            {
                "triage_counts": {
                    "clean_full": 0,
                    "salvaged_decode": 0,
                    "salvaged_prefill": 0,
                    "quarantined": 0,
                },
                "_decode_vals": [],
                "_prefill_vals": [],
                "_ttft_vals": [],
            },
        )
        b = row["bucket"]
        entry["triage_counts"][b] += 1
        if b == "clean_full":
            entry["_decode_vals"].append(row["decode_tps"])
            entry["_prefill_vals"].append(row["prefill_tps"])
            entry["_ttft_vals"].append(row["ttft_s"])
        elif b == "salvaged_decode":
            entry["_decode_vals"].append(row["decode_tps"])
        elif b == "salvaged_prefill":
            entry["_prefill_vals"].append(row["prefill_tps"])

    summary: dict[str, Any] = {}
    for key, data in buckets.items():
        summary[key] = {
            "triage_counts": data["triage_counts"],
            "metrics": {
                "decode_tps": _compute_stats(data["_decode_vals"]),
                "prefill_tps": _compute_stats(data["_prefill_vals"]),
                "ttft_s": _compute_stats(data["_ttft_vals"]),
            },
        }
    return summary


def evaluate_metric_gate(
    baseline_metric: dict[str, Any] | None,
    current_metric: dict[str, Any] | None,
    direction: str,
    min_tol_pct: float = 10.0,
    cv_multiplier: float = 2.5,
    min_samples_for_cv: int = 5,
) -> dict[str, Any]:
    if direction not in ("dip", "surge"):
        raise ValueError(f"Unsupported direction: {direction}")

    if not baseline_metric or not current_metric:
        return {
            "status": "skipped",
            "breached": False,
            "reason": "insufficient_metric_data",
            "delta_pct": None,
            "effective_tol_pct": round(min_tol_pct, 2),
        }

    base_med = float(baseline_metric["median"])
    curr_med = float(current_metric["median"])
    base_count = int(baseline_metric.get("count", 0))
    base_cv = float(baseline_metric.get("cv_pct", 0.0))

    if base_med <= 0.0:
        return {
            "status": "guarded",
            "breached": False,
            "reason": "non_positive_baseline_median",
            "delta_pct": None,
            "effective_tol_pct": round(min_tol_pct, 2),
        }

    delta_pct = ((curr_med - base_med) / base_med) * 100.0
    if base_count >= min_samples_for_cv:
        effective_tol = max(min_tol_pct, cv_multiplier * base_cv)
        cv_applied = True
    else:
        effective_tol = min_tol_pct
        cv_applied = False

    breached = (delta_pct < -effective_tol) if direction == "dip" else (delta_pct > effective_tol)

    return {
        "status": "fail" if breached else "pass",
        "breached": breached,
        "direction": direction,
        "delta_pct": round(delta_pct, 2),
        "effective_tol_pct": round(effective_tol, 2),
        "cv_applied": cv_applied,
        "baseline_median": base_med,
        "current_median": curr_med,
    }


def evaluate_baseline_diff(
    baseline_summary: dict[str, Any],
    current_summary: dict[str, Any],
    min_tol_pct: float = 10.0,
    cv_multiplier: float = 2.5,
    min_samples_for_cv: int = 5,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    any_breach = False
    new_profiles: list[str] = []

    for key, cur_group in current_summary.items():
        base_group = baseline_summary.get(key)
        if not base_group:
            results[key] = {"status": "new_profile", "breached": False, "checks": {}}
            new_profiles.append(key)
            continue

        checks: dict[str, Any] = {}
        group_breached = False
        for metric_name, direction in METRIC_DIRECTIONS.items():
            res = evaluate_metric_gate(
                baseline_metric=base_group.get("metrics", {}).get(metric_name),
                current_metric=cur_group.get("metrics", {}).get(metric_name),
                direction=direction,
                min_tol_pct=min_tol_pct,
                cv_multiplier=cv_multiplier,
                min_samples_for_cv=min_samples_for_cv,
            )
            checks[metric_name] = res
            if res["breached"]:
                group_breached = True
                any_breach = True

        results[key] = {
            "status": "fail" if group_breached else "pass",
            "breached": group_breached,
            "triage_counts": cur_group.get("triage_counts", {}),
            "checks": checks,
        }

    # Profiles with no baseline are not gated. Report them so a key change (e.g. a
    # renamed workload) shows up instead of letting the gate pass silently.
    return {"has_regression": any_breach, "profiles": results, "new_profiles": new_profiles}


class WatchWindowTracker:
    def __init__(self, confirm_windows: int = 2) -> None:
        if confirm_windows < 1:
            raise ValueError("confirm_windows must be >= 1")
        self.confirm_windows = confirm_windows
        self._streak: dict[tuple[str, str], int] = {}

    def record_window(self, diff_report: dict[str, Any]) -> list[dict[str, Any]]:
        confirmed_alerts: list[dict[str, Any]] = []
        for key, pdata in diff_report.get("profiles", {}).items():
            for metric_name, check in pdata.get("checks", {}).items():
                pair = (key, metric_name)
                if check.get("breached"):
                    streak = self._streak.get(pair, 0) + 1
                    self._streak[pair] = streak
                    if streak >= self.confirm_windows:
                        confirmed_alerts.append(
                            {
                                "profile": key,
                                "metric": metric_name,
                                "streak": streak,
                                "delta_pct": check["delta_pct"],
                                "effective_tol_pct": check["effective_tol_pct"],
                                "direction": check["direction"],
                            }
                        )
                else:
                    self._streak[pair] = 0
        return confirmed_alerts


class WatchLogTailer:
    """Byte-offset log tailer.

    Reads in binary so offsets are real byte positions (CRLF-safe on Windows).
    Detects truncation (size shrank), replacement by a different file (inode
    changed), and rewrite-in-place to the same or larger size (the first bytes
    no longer match what was read before).
    """

    _HEAD_BYTES = 64

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self._pending = b""
        self._buffer = ""
        self._head = b""
        self._ino: int | None = None

    def _reset(self) -> None:
        self.offset = 0
        self._pending = b""
        self._buffer = ""
        self._head = b""

    def read_new_records(self) -> list[dict[str, Any]]:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return []

        if self._ino and st.st_ino and st.st_ino != self._ino:
            self._reset()
        self._ino = st.st_ino or None
        if st.st_size < self.offset:
            self._reset()

        with self.path.open("rb") as fh:
            if self.offset and self._head:
                if fh.read(len(self._head)) != self._head:
                    self._reset()
            if st.st_size <= self.offset:
                return []
            fh.seek(self.offset)
            chunk = fh.read()
            self.offset += len(chunk)
            if len(self._head) < self._HEAD_BYTES:
                fh.seek(0)
                self._head = fh.read(min(self._HEAD_BYTES, self.offset))

        parts = (self._pending + chunk).split(b"\n")
        self._pending = parts.pop()
        self._buffer = self._pending.decode("utf-8", errors="replace")

        records: list[dict[str, Any]] = []
        for raw_line in parts:
            stripped = raw_line.decode("utf-8", errors="replace").strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    records.append(obj)
                else:
                    records.append({"_malformed_raw": stripped})
            except json.JSONDecodeError:
                records.append({"_malformed_raw": stripped})
        return records


def format_pr_comment_multi(
    diff_report: dict[str, Any],
    max_breaches_shown: int = 8,
    collapse_passing_above: int = 3,
) -> str:
    marker = "<!-- inferguard-cli-pr-comment -->"
    profiles = diff_report.get("profiles", {})
    failing: list[str] = []
    passing: list[str] = []
    breach_lines: list[str] = []

    for key, pdata in profiles.items():
        if pdata.get("breached"):
            failing.append(key)
            for m_name, chk in pdata.get("checks", {}).items():
                if chk.get("breached"):
                    breach_lines.append(
                        f"- **`{key}`** (`{m_name}`, {chk['direction']}): "
                        f"`{chk['delta_pct']}%` vs limit `±{chk['effective_tol_pct']}%`"
                    )
        else:
            passing.append(key)

    status_badge = "REGRESSION DETECTED" if diff_report.get("has_regression") else "PASSED"
    lines: list[str] = [
        marker,
        f"### InferGuard Gate: {status_badge}",
        f"- **Failing profiles:** {len(failing)} | **Passing / other profiles:** {len(passing)}",
    ]

    new_profiles = diff_report.get("new_profiles") or []
    if new_profiles:
        lines.append(
            f"- **Not gated (no baseline for this profile):** {len(new_profiles)}. "
            "Check that the profile key hasn't changed."
        )

    if breach_lines:
        shown = breach_lines[:max_breaches_shown]
        lines.append("\n#### Breaches")
        lines.extend(shown)
        if len(breach_lines) > max_breaches_shown:
            lines.append(f"- *...and {len(breach_lines) - max_breaches_shown} more breach(es) truncated.*")

    if passing:
        if len(passing) > collapse_passing_above:
            lines.append("\n<details>")
            lines.append(f"<summary>Passing profiles ({len(passing)})</summary>\n")
            for p in passing:
                lines.append(f"- `{p}`: pass")
            lines.append("\n</details>")
        else:
            lines.append("\n#### Passing Profiles")
            for p in passing:
                lines.append(f"- `{p}`: pass")

    return "\n".join(lines)


def parse_records_file(path: Path) -> list[dict[str, Any]]:
    """Load records from CSV, JSONL, or a single JSON array (llama-bench -o json)."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if path.suffix.lower() == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        return [dict(row) for row in reader]

    if text.lstrip().startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list):
            return [
                item if isinstance(item, dict) else {"_malformed_raw": json.dumps(item)}
                for item in data
            ]

    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            rows.append({"_malformed_raw": s})
    return rows


def cmd_baseline_save(args: argparse.Namespace) -> int:
    rows = parse_records_file(Path(args.input))
    classified = [classify_inference_row(normalize_inference_row(r)) for r in rows]
    summary = summarize_group_metrics(classified)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    baseline_summary = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    rows = parse_records_file(Path(args.input))
    classified = [classify_inference_row(normalize_inference_row(r)) for r in rows]
    current_summary = summarize_group_metrics(classified)

    report = evaluate_baseline_diff(
        baseline_summary=baseline_summary,
        current_summary=current_summary,
        min_tol_pct=args.min_tol_pct,
        cv_multiplier=args.cv_multiplier,
        min_samples_for_cv=args.min_samples_for_cv,
    )

    if baseline_summary and report["new_profiles"]:
        print(
            f"warning: {len(report['new_profiles'])} profile(s) have no baseline and were not gated: "
            + ", ".join(report["new_profiles"]),
            file=sys.stderr,
        )

    if args.pr_comment_out:
        Path(args.pr_comment_out).write_text(format_pr_comment_multi(report), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if args.fail_on_regression and report["has_regression"]:
        return 1
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    baseline_summary = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    tailer = WatchLogTailer(Path(args.input))
    tracker = WatchWindowTracker(confirm_windows=args.confirm_windows)
    if args.window_rows < 1:
        raise SystemExit("--window-rows must be >= 1")
    # Tumbling windows: each window is scored on its own rows only, so a breach
    # clears when performance recovers and memory stays bounded.
    pending: list[dict[str, Any]] = []

    while True:
        new_rows = tailer.read_new_records()
        if new_rows:
            pending.extend(classify_inference_row(normalize_inference_row(r)) for r in new_rows)
            while len(pending) >= args.window_rows:
                window, pending = pending[: args.window_rows], pending[args.window_rows :]
                report = evaluate_baseline_diff(
                    baseline_summary=baseline_summary,
                    current_summary=summarize_group_metrics(window),
                    min_tol_pct=args.min_tol_pct,
                    cv_multiplier=args.cv_multiplier,
                    min_samples_for_cv=args.min_samples_for_cv,
                )
                alerts = tracker.record_window(report)
                if alerts:
                    print(json.dumps({"confirmed_alerts": alerts}, indent=2), flush=True)
                    if args.exit_on_alert:
                        return 1
        if args.max_polls is not None and args.max_polls <= 1:
            break
        if args.max_polls is not None:
            args.max_polls -= 1
        time.sleep(args.interval)

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inferguard_cli.py")
    sub = parser.add_subparsers(dest="command", required=True)

    p_save = sub.add_parser("baseline-save", help="Save versioned baseline JSON")
    p_save.add_argument("--input", required=True)
    p_save.add_argument("--output", required=True)
    p_save.set_defaults(func=cmd_baseline_save)

    p_gate = sub.add_parser("gate", help="Evaluate current logs against baseline")
    p_gate.add_argument("--baseline", required=True)
    p_gate.add_argument("--input", required=True)
    p_gate.add_argument("--min-tol-pct", type=float, default=10.0)
    p_gate.add_argument("--cv-multiplier", type=float, default=2.5)
    p_gate.add_argument("--min-samples-for-cv", type=int, default=5)
    p_gate.add_argument("--pr-comment-out", default=None)
    p_gate.add_argument("--fail-on-regression", action="store_true")
    p_gate.set_defaults(func=cmd_gate)

    p_watch = sub.add_parser("watch", help="Tail logs and monitor sustained regressions")
    p_watch.add_argument("--baseline", required=True)
    p_watch.add_argument("--input", required=True)
    p_watch.add_argument("--interval", type=float, default=2.0)
    p_watch.add_argument("--confirm-windows", type=int, default=2)
    p_watch.add_argument(
        "--window-rows", type=int, default=20,
        help="Rows per scored window (windows do not overlap)",
    )
    p_watch.add_argument("--min-tol-pct", type=float, default=10.0)
    p_watch.add_argument("--cv-multiplier", type=float, default=2.5)
    p_watch.add_argument("--min-samples-for-cv", type=int, default=5)
    p_watch.add_argument("--exit-on-alert", action="store_true")
    p_watch.add_argument("--max-polls", type=int, default=None)
    p_watch.set_defaults(func=cmd_watch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
