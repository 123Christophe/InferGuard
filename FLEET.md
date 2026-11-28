# InferGuard Fleet: beyond a single machine

`inferguard_fleet.py` adds a central collector, agents, shared baselines and team gating on top of
the free CLI. It is still **one file, zero dependencies** (Python standard library + SQLite) and
uses the CLI's own triage, statistics and gate, so a fleet or team result is computed exactly
like a local `gate` (a test asserts this).

**Only metrics leave a machine:** the profile key, the triage bucket and decode/prefill/TTFT.
Raw log lines are never stored centrally.

## Set up the collector (once)

```
python inferguard_fleet.py init  --db fleet.db --org acme          # prints an admin token once
python inferguard_fleet.py serve --db fleet.db --host 0.0.0.0 --port 8787
```

- By default it binds `127.0.0.1`. To accept other machines, use `--host 0.0.0.0` behind a TLS
  reverse proxy (nginx/Caddy).
- Tokens travel in the `Authorization` header, so don't expose plain HTTP on an untrusted network.
- Dashboard: open `http://HOST:8787/` and paste a member or admin token.

Every command below takes `--token`, or reads `INFERGUARD_TOKEN` from the environment.

## Node: a fleet of machines

```
python inferguard_fleet.py token-create --server http://HOST:8787 --name gpu-box-1 --role agent
python inferguard_fleet.py agent --server http://HOST:8787 --input /var/log/llm/run.jsonl \
    --node-id gpu-box-1 --gpu rtx4090
python inferguard_fleet.py status --server http://HOST:8787
python inferguard_fleet.py usage  --server http://HOST:8787 --days 30
```

- **The agent tails the log on each machine** (rotation- and truncation-safe, same tailer as
  `watch`). New runs are sent in batches.
- **Collector unreachable?** Batches wait in a spool file and are sent oldest-first when it
  comes back. Nothing is lost.
- **The collector re-triages every run with the same rules** and scores tumbling windows per node
  and profile against the org's baseline.
  - A breach must hold for `confirm_windows` windows before it alerts.
  - The alert clears when the metric recovers.
- **Stale nodes:** no report within `stale_seconds`.
- **Peer outliers:** a node slower than the other nodes running the *identical* profile
  (hardware/model/quant/runtime/workload). Needs at least 3 nodes on that profile. This catches a
  bad GPU, driver or thermal problem even without a baseline.
- **`usage`** counts the GPUs that reported in the period (for per-GPU billing).

## Team CI: shared baselines and automatic PR gating

```
python inferguard_cli.py   baseline-save --input main_run.jsonl --output baseline.json
python inferguard_fleet.py baseline-push --server ... --name main --input baseline.json --note "v1.4"
python inferguard_fleet.py baseline-history  --server ... --name main
python inferguard_fleet.py baseline-rollback --server ... --name main --version 3
python inferguard_fleet.py team-gate --server ... --baseline-name main --input candidate.jsonl \
    --repo org/repo --ref $SHA --pr 42 --pr-comment-out pr_comment.md --fail-on-regression
```

- Baselines are versioned. Every push is a new version, and rollback re-publishes an old one, so
  history is never rewritten.
- `team-gate` pulls the current shared baseline, gates the candidate run, writes the usual sticky
  PR comment (naming the baseline version), records the result centrally (`/v1/gates`), and exits
  1 on regression.
- Ready-made GitHub workflows:
  - `examples/team-ci/inferguard-team-pr.yml` gates every PR.
  - `examples/team-ci/inferguard-team-promote.yml` publishes main's passing run as the next
    baseline version.

## Enterprise

- **Organisations:** each org's data is isolated; a token belongs to one org.
- **Roles:**
  - `agent`: send runs, read baselines;
  - `member`: plus fleet view, gates, baseline push and rollback;
  - `admin`: plus tokens, config, audit, export, retention.
- **Token storage:** stored only as SHA-256 hashes; revocable (`token-revoke`).
- **Audit log:** token creation and revocation, baseline pushes and rollbacks, gate records,
  config changes, exports, retention prunes.
- **Retention:** `prune --days N` (default `retention_days` = 90).
- **Export:** `export --what rows|gates|audit|alerts --format csv|json`.
- **Webhook alerts:** `config webhook_url=https://hooks.slack.com/...` sends a Slack-compatible
  `{"text": ...}` plus the structured alerts.
- **Settings** (`config key=value`): `baseline_name`, `window_rows`, `confirm_windows`,
  `min_tol_pct`, `cv_multiplier`, `min_samples_for_cv`, `stale_seconds`, `peer_min_nodes`,
  `peer_rows`, `peer_min_tol_pct`, `webhook_url`, `retention_days`.
- **Dedicated support** is a service, not software.

## Not included (yet)

- Billing and licence enforcement (plans aren't gated in code).
- SSO/SAML (needs third-party libraries).
- Built-in TLS (use a reverse proxy).
- A hosted multi-tenant service.

## Tests

`python -m unittest discover` covers:
- auth, roles, isolation, body limits and hashed tokens;
- ingest and triage, alerts and recovery, stale nodes, peer outliers, usage, webhooks;
- the agent spool;
- baseline versioning and rollback;
- team-gate pass/fail, exit codes, and equality with the local gate;
- audit, export, retention, and the dashboard.
