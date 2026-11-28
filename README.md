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
python -m unittest discover
```

## Pricing

The CLI above — triage, baselines, the CI regression gate — is free. Not a
trial, no ticking clock. Run it tonight against your own logs.

Paid tiers are for running InferGuard beyond a single machine. They're
**available now in preview, free while in preview**. In return, tell us what
works and what doesn't. Same single-file, zero-dependency approach:
`inferguard_fleet.py`. See [FLEET.md](FLEET.md).

| Tier | Price after preview | For |
|------|-------|-----|
| Node | $49 / GPU / month | A fleet of machines: an agent per box reports to one collector. Alerts, stale-node detection, and a GPU that's slower than its identical peers. |
| Team CI | $299 / month flat | Shared, versioned baselines with rollback, plus automatic PR gating across the whole team's pipeline |
| Enterprise | $1,490 / month flat | Multiple orgs, roles, audit log, retention, export, webhook alerts, dedicated support |

Only metrics leave a machine, never raw log lines. Want to try the preview on
your fleet or pipeline? Open an issue or message me. I'll help you set it up.
