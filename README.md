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

## Pricing

The CLI above — triage, baselines, the CI regression gate — is free. Not a
trial, no ticking clock. Run it tonight against your own logs.

Paid tiers are for running InferGuard beyond a single machine. These are
**planned, not yet built** — reach out if one of these would solve a real
problem for your team, that's genuinely useful input before we build it:

| Tier | Price | For |
|------|-------|-----|
| Node | $49 / GPU / month | Running across a fleet of machines instead of one box |
| Team CI | $299 / month flat | Shared baselines and automatic PR-gating across a whole team's pipeline |
| Enterprise | $1,490 / month flat | Larger scale, dedicated support |

Interested in any of these before they exist? Open an issue — real demand
decides what gets built next, not guesswork.
