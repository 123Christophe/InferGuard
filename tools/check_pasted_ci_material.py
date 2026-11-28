"""Checks the pasted onboarding/test material against the real inferguard_cli.py."""
import json, os, subprocess, sys, tempfile
CLI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inferguard_cli.py")
PY = sys.executable

def jl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

def save(log, out):
    subprocess.run([PY, CLI, "baseline-save", "--input", log, "--output", out], check=True, capture_output=True)
    return json.load(open(out))

def gate(base, cand, tol="10.0"):
    r = subprocess.run([PY, CLI, "gate", "--baseline", base, "--input", cand, "--min-tol-pct", tol,
                        "--cv-multiplier", "2.5", "--min-samples-for-cv", "5", "--fail-on-regression"],
                       capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr

with tempfile.TemporaryDirectory() as t:
    # 1) The pasted 5-row sample, after the robust-CV fix
    S = [dict(hardware="rtx4090", model="llama3-8b", quantization="q4_k_m", runtime="llama.cpp", workload="chat", **r) for r in [
        dict(prompt_tokens=256, prefill_tps=2400.0, ttft_s=0.09, decode_tps=98.0),
        dict(prompt_tokens=256, prefill_tps=2380.0, ttft_s=0.10, decode_tps=100.0),
        dict(prompt_tokens=256, prefill_tps=2420.0, ttft_s=0.09, decode_tps=99.0),
        dict(prompt_tokens=0, decode_tps=101.0),
        dict(prompt_tokens=256, prefill_tps=2400.0, ttft_s=0.09, decode_tps=9500.0)]]
    jl(f"{t}/s.jsonl", S)
    b = save(f"{t}/s.jsonl", f"{t}/s.json")
    print("0) real baseline top-level keys:", list(b), "| has 'profiles' key:", "profiles" in b)
    prof = next(iter(b.values()))
    print("1) pasted sample  triage:", prof["triage_counts"], " decode:", prof["metrics"]["decode_tps"])
    # a real 30% slowdown on that profile: does the gate catch it now?
    slow = [dict(r, decode_tps=70.0) for r in S[:4]]
    jl(f"{t}/slow.jsonl", slow)
    rc, out, _ = gate(f"{t}/s.json", f"{t}/slow.jsonl")
    print("   30% slowdown vs that baseline -> gate exit", rc)

    # 2) The pasted 7-scenario row shape
    rows = [{"profile": "llama3-70b-fp8", "status": "clean_full", "decode_tps": 200.0 + (i % 3) - 1,
             "prefill_tps": 1800.0, "ttft_s": 0.030} for i in range(12)]
    jl(f"{t}/b.jsonl", rows)
    b2 = save(f"{t}/b.jsonl", f"{t}/b.json")
    print("2) 7-scenario rows -> profile keys:", list(b2), " triage:", next(iter(b2.values()))["triage_counts"],
          " prefill:", next(iter(b2.values()))["metrics"]["prefill_tps"])
    for name, dec, tol, expect in [("dedicated healthy", 194.0, "10.0", 0), ("fallback 15% @20", 170.0, "20.0", 0),
                                   ("fallback 35% @20", 130.0, "20.0", 1), ("dedicated 15% @10", 170.0, "10.0", 1)]:
        jl(f"{t}/c.jsonl", [dict(r, decode_tps=dec + (i % 3) - 1) for i, r in enumerate(rows)])
        rc, _, _ = gate(f"{t}/b.json", f"{t}/c.jsonl", tol)
        print(f"   {name:20s} exit {rc} (paste expects {'0' if expect == 0 else 'non-zero'})")

    # 3) Fallback across hardware: h100 candidate vs an rtx4090 main baseline
    h = [dict(r, hardware="h100") for r in S[:4]]
    h = [dict(r, decode_tps=30.0) for r in h]            # catastrophic 70% slowdown
    jl(f"{t}/h.jsonl", h)
    rc, out, err = gate(f"{t}/s.json", f"{t}/h.jsonl", "20.0")
    rep = json.loads(out) if out.strip().startswith("{") else {}
    print("3) h100 candidate (70% slower) vs rtx4090 fallback baseline -> exit", rc,
          " new_profiles:", rep.get("new_profiles"))
