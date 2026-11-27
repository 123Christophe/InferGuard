# InferGuard

A single-file, zero-dependency CLI that triages local inference logs, tracks
per-hardware/model/quant/runtime baselines, and gates CI on regressions.

## What it does

- **Triage** — every inference run is sorted clean / salvageable / quarantined.
- **Baselines** — tracked per hardware, model, quantization, and runtime, so a
  regression is caught against the right comparison, not an apples-to-oranges
  average.
- **CI gate** — fails the build and posts a PR comment when a metric breaches
  its tolerance against baseline.

Runs entirely on your own machine. Reads your own logs. Sends nothing anywhere.

## Usage

```
python inferguard_cli.py baseline-save --input run.csv --output baseline.json
python inferguard_cli.py gate --input current.csv --baseline baseline.json \
  --pr-comment-out pr_comment.md --fail-on-regression
python inferguard_cli.py watch --baseline baseline.json --input run.csv --interval 30
```

## Tests

```
python -m pytest test_inferguard_suite.py test_normalizers.py
```
