#!/usr/bin/env python3
"""InferGuard Fleet: InferGuard beyond a single machine (Node, Team CI, Enterprise).

Zero dependencies (standard library only, SQLite included). The free single-file CLI
(inferguard_cli.py) is unchanged; this module imports its triage, stats and gate logic so
fleet results are computed exactly the same way.

  NODE        `agent` runs on every machine: tails the local inference log, sends batches of
              runs to a central `serve` collector (store-and-forward spool when the collector
              is unreachable). The collector triages server-side with the same rules, scores
              tumbling windows per node+profile against the org's baseline, confirms alerts
              over consecutive windows, flags nodes that stopped reporting, and flags a node
              that is slower than its peers running the identical profile. GPU usage metering.
  TEAM CI     Shared, versioned baselines on the collector (push, pull, history, rollback) and
              `team-gate`: pull the shared baseline, gate the candidate run, write the PR
              comment, record the gate result centrally, exit non-zero on regression.
  ENTERPRISE  Multiple orgs, role-based tokens (agent < member < admin), audit log of every
              change, data retention, CSV/JSON export, webhook alerts (Slack-compatible).

Only triaged METRICS are stored centrally (profile key, bucket, decode/prefill/ttft), never the
raw log lines. Tokens are stored as SHA-256 hashes and compared in constant time.

Quick start:
  python inferguard_fleet.py init --db fleet.db --org acme            # prints an admin token once
  python inferguard_fleet.py serve --db fleet.db --port 8787
  python inferguard_fleet.py token-create --server http://HOST:8787 --name gpu-box-1 --role agent
  python inferguard_fleet.py agent --server http://HOST:8787 --input run.jsonl --node-id box1 --gpu rtx4090
  python inferguard_fleet.py baseline-push --server ... --name main --input baseline.json
  python inferguard_fleet.py team-gate --server ... --baseline-name main --input candidate.jsonl \
      --repo org/repo --ref $SHA --pr 12 --pr-comment-out pr_comment.md --fail-on-regression
Tokens: pass --token or set INFERGUARD_TOKEN.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import io
import json
import os
import secrets
import socket
import sqlite3
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inferguard_cli as ig  # noqa: E402

API = "/v1"
ROLES = {"agent": 1, "member": 2, "admin": 3}
MAX_BODY = 8 * 1024 * 1024
DEFAULTS = {"baseline_name": "main", "window_rows": 20, "confirm_windows": 2, "min_tol_pct": 10.0,
            "cv_multiplier": 2.5, "min_samples_for_cv": 5, "stale_seconds": 300,
            "peer_min_nodes": 3, "peer_rows": 50, "peer_min_tol_pct": 10.0, "webhook_url": "",
            "retention_days": 90}

SCHEMA = """
CREATE TABLE IF NOT EXISTS orgs (org TEXT PRIMARY KEY, created TEXT, config TEXT);
CREATE TABLE IF NOT EXISTS tokens (id INTEGER PRIMARY KEY, org TEXT, name TEXT, role TEXT,
    token_hash TEXT UNIQUE, created TEXT, revoked INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS nodes (org TEXT, node_id TEXT, hostname TEXT, gpu TEXT, first_seen TEXT,
    last_seen TEXT, last_seen_epoch REAL, PRIMARY KEY (org, node_id));
CREATE TABLE IF NOT EXISTS rows_ (id INTEGER PRIMARY KEY, org TEXT, node_id TEXT, ts TEXT, ts_epoch REAL,
    key TEXT, bucket TEXT, reason TEXT, decode_tps REAL, prefill_tps REAL, ttft_s REAL, evaluated INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS rows_node_key ON rows_(org, node_id, key, evaluated);
CREATE INDEX IF NOT EXISTS rows_ts ON rows_(org, ts_epoch);
CREATE TABLE IF NOT EXISTS baselines (id INTEGER PRIMARY KEY, org TEXT, name TEXT, version INTEGER,
    created TEXT, created_by TEXT, note TEXT, summary TEXT, UNIQUE (org, name, version));
CREATE TABLE IF NOT EXISTS gates (id INTEGER PRIMARY KEY, org TEXT, repo TEXT, ref TEXT, pr TEXT, ts TEXT,
    baseline_name TEXT, baseline_version INTEGER, has_regression INTEGER, report TEXT, by_ TEXT);
CREATE TABLE IF NOT EXISTS streaks (org TEXT, node_id TEXT, key TEXT, metric TEXT, streak INTEGER,
    PRIMARY KEY (org, node_id, key, metric));
CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY, org TEXT, ts TEXT, node_id TEXT, key TEXT,
    metric TEXT, kind TEXT, detail TEXT, active INTEGER DEFAULT 1, cleared_ts TEXT);
CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY, org TEXT, ts TEXT, actor TEXT, action TEXT, detail TEXT);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ============================================================================ store
class Store:
    """SQLite store. One connection per call (thread-safe with ThreadingHTTPServer); WAL mode."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        with self.conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        """Commit on success, roll back on error, ALWAYS close (sqlite3's own context manager
        only commits; it never closes, which leaks file handles in a long-running server)."""
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    # -- orgs, tokens, audit
    def create_org(self, org: str, config: dict | None = None) -> None:
        cfg = dict(DEFAULTS, **(config or {}))
        with self.conn() as c:
            c.execute("INSERT OR IGNORE INTO orgs VALUES (?,?,?)", (org, now_iso(), json.dumps(cfg)))

    def org_config(self, org: str) -> dict:
        with self.conn() as c:
            r = c.execute("SELECT config FROM orgs WHERE org=?", (org,)).fetchone()
        return dict(DEFAULTS, **(json.loads(r["config"]) if r else {}))

    def set_org_config(self, org: str, updates: dict) -> dict:
        cfg = self.org_config(org)
        for k, v in updates.items():
            if k not in DEFAULTS:
                raise ValueError(f"unknown setting: {k}")
            cfg[k] = type(DEFAULTS[k])(v) if DEFAULTS[k] != "" else str(v)
        with self.conn() as c:
            c.execute("UPDATE orgs SET config=? WHERE org=?", (json.dumps(cfg), org))
        return cfg

    def create_token(self, org: str, name: str, role: str) -> str:
        if role not in ROLES:
            raise ValueError(f"role must be one of {sorted(ROLES)}")
        tok = "igf_" + secrets.token_urlsafe(32)
        with self.conn() as c:
            c.execute("INSERT INTO tokens (org,name,role,token_hash,created) VALUES (?,?,?,?,?)",
                      (org, name, role, token_hash(tok), now_iso()))
        return tok

    def authenticate(self, token: str) -> dict | None:
        if not token:
            return None
        h = token_hash(token)
        with self.conn() as c:
            r = c.execute("SELECT org,name,role,token_hash,revoked FROM tokens WHERE token_hash=?", (h,)).fetchone()
        if not r or r["revoked"] or not hmac.compare_digest(r["token_hash"], h):
            return None
        return {"org": r["org"], "name": r["name"], "role": r["role"]}

    def revoke_token(self, org: str, name: str) -> int:
        with self.conn() as c:
            return c.execute("UPDATE tokens SET revoked=1 WHERE org=? AND name=?", (org, name)).rowcount

    def audit(self, org: str, actor: str, action: str, detail: dict | None = None) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO audit (org,ts,actor,action,detail) VALUES (?,?,?,?,?)",
                      (org, now_iso(), actor, action, json.dumps(detail or {})))

    # -- baselines (Team CI)
    def push_baseline(self, org: str, name: str, summary: dict, actor: str, note: str = "") -> int:
        if not isinstance(summary, dict):
            raise ValueError("baseline summary must be a JSON object")
        with self._lock, self.conn() as c:
            v = (c.execute("SELECT MAX(version) m FROM baselines WHERE org=? AND name=?", (org, name)).fetchone()["m"] or 0) + 1
            c.execute("INSERT INTO baselines (org,name,version,created,created_by,note,summary) VALUES (?,?,?,?,?,?,?)",
                      (org, name, v, now_iso(), actor, note, json.dumps(summary)))
        self.audit(org, actor, "baseline.push", {"name": name, "version": v, "profiles": len(summary), "note": note})
        return v

    def get_baseline(self, org: str, name: str, version: int | None = None) -> dict | None:
        q = "SELECT * FROM baselines WHERE org=? AND name=? " + ("AND version=?" if version else "ORDER BY version DESC LIMIT 1")
        args = (org, name, version) if version else (org, name)
        with self.conn() as c:
            r = c.execute(q, args).fetchone()
        if not r:
            return None
        return {"name": r["name"], "version": r["version"], "created": r["created"], "created_by": r["created_by"],
                "note": r["note"], "summary": json.loads(r["summary"])}

    def baseline_history(self, org: str, name: str) -> list[dict]:
        with self.conn() as c:
            rows = c.execute("SELECT version,created,created_by,note,summary FROM baselines WHERE org=? AND name=? "
                             "ORDER BY version DESC", (org, name)).fetchall()
        return [{"version": r["version"], "created": r["created"], "created_by": r["created_by"], "note": r["note"],
                 "profiles": len(json.loads(r["summary"]))} for r in rows]

    def rollback_baseline(self, org: str, name: str, version: int, actor: str) -> int:
        old = self.get_baseline(org, name, version)
        if not old:
            raise KeyError(f"{name} v{version} not found")
        return self.push_baseline(org, name, old["summary"], actor, note=f"rollback to v{version}")

    # -- gates (Team CI)
    def record_gate(self, org: str, repo: str, ref: str, pr: str, baseline_name: str, baseline_version: int | None,
                    report: dict, actor: str) -> int:
        with self.conn() as c:
            cur = c.execute("INSERT INTO gates (org,repo,ref,pr,ts,baseline_name,baseline_version,has_regression,report,by_) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (org, repo, ref, str(pr or ""), now_iso(), baseline_name, baseline_version,
                             int(bool(report.get("has_regression"))), json.dumps(report), actor))
            gid = cur.lastrowid
        self.audit(org, actor, "gate.record", {"id": gid, "repo": repo, "pr": pr, "regression": bool(report.get("has_regression"))})
        return gid

    def gates(self, org: str, repo: str | None = None, limit: int = 50) -> list[dict]:
        q = "SELECT id,repo,ref,pr,ts,baseline_name,baseline_version,has_regression,by_ FROM gates WHERE org=?"
        args: list[Any] = [org]
        if repo:
            q += " AND repo=?"
            args.append(repo)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self.conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    # -- ingest (Node)
    def ingest(self, org: str, node_id: str, hostname: str, gpu: str, raw_rows: list[dict], actor: str) -> dict:
        ts, ep = now_iso(), time.time()
        counts: dict[str, int] = {}
        recs = []
        for raw in raw_rows:
            if not isinstance(raw, dict):
                raw = {"_malformed_raw": str(raw)}
            row = ig.classify_inference_row(ig.normalize_inference_row(raw))
            counts[row["bucket"]] = counts.get(row["bucket"], 0) + 1
            recs.append((org, node_id, ts, ep, row["key"], row["bucket"], row.get("reason"),
                         row.get("decode_tps"), row.get("prefill_tps"), row.get("ttft_s")))
        with self.conn() as c:
            c.execute("INSERT INTO nodes (org,node_id,hostname,gpu,first_seen,last_seen,last_seen_epoch) VALUES (?,?,?,?,?,?,?) "
                      "ON CONFLICT(org,node_id) DO UPDATE SET hostname=excluded.hostname, gpu=excluded.gpu, "
                      "last_seen=excluded.last_seen, last_seen_epoch=excluded.last_seen_epoch",
                      (org, node_id, hostname, gpu, ts, ts, ep))
            c.executemany("INSERT INTO rows_ (org,node_id,ts,ts_epoch,key,bucket,reason,decode_tps,prefill_tps,ttft_s) "
                          "VALUES (?,?,?,?,?,?,?,?,?,?)", recs)
        return {"accepted": len(recs), "triage": counts}

    # -- retention (Enterprise)
    def prune(self, org: str, days: int) -> int:
        cutoff = time.time() - days * 86400
        with self.conn() as c:
            n = c.execute("DELETE FROM rows_ WHERE org=? AND ts_epoch < ?", (org, cutoff)).rowcount
        if n:
            self.audit(org, "system", "retention.prune", {"rows": n, "days": days})
        return n


# ============================================================================ evaluation
def _rows_to_classified(rows: list[sqlite3.Row]) -> list[dict]:
    out = []
    for r in rows:
        d = {"bucket": r["bucket"], "key": r["key"]}
        if r["decode_tps"] is not None:
            d["decode_tps"] = r["decode_tps"]
        if r["prefill_tps"] is not None:
            d["prefill_tps"] = r["prefill_tps"]
        if r["ttft_s"] is not None:
            d["ttft_s"] = r["ttft_s"]
        out.append(d)
    return out


def evaluate_windows(store: Store, org: str, notify=None) -> list[dict]:
    """Score every complete tumbling window (per node + profile) not yet evaluated, against the
    org's baseline. A breach must persist for `confirm_windows` windows to alert (same rule as
    `watch`); an alert clears when that metric passes again. Returns NEW alerts."""
    cfg = store.org_config(org)
    base = store.get_baseline(org, cfg["baseline_name"])
    if not base:
        return []
    W = int(cfg["window_rows"])
    new_alerts: list[dict] = []
    with store._lock, store.conn() as c:
        pairs = c.execute("SELECT node_id, key, COUNT(*) n FROM rows_ WHERE org=? AND evaluated=0 "
                          "GROUP BY node_id, key HAVING n >= ?", (org, W)).fetchall()
        for p in pairs:
            pending = c.execute("SELECT * FROM rows_ WHERE org=? AND node_id=? AND key=? AND evaluated=0 ORDER BY id",
                                (org, p["node_id"], p["key"])).fetchall()
            for i in range(0, len(pending) - W + 1, W):
                window = pending[i:i + W]
                report = ig.evaluate_baseline_diff(base["summary"], ig.summarize_group_metrics(_rows_to_classified(window)),
                                                   min_tol_pct=cfg["min_tol_pct"], cv_multiplier=cfg["cv_multiplier"],
                                                   min_samples_for_cv=cfg["min_samples_for_cv"])
                c.executemany("UPDATE rows_ SET evaluated=1 WHERE id=?", [(r["id"],) for r in window])
                checks = report["profiles"].get(p["key"], {}).get("checks", {})
                for metric, chk in checks.items():
                    sk = (org, p["node_id"], p["key"], metric)
                    cur = c.execute("SELECT streak FROM streaks WHERE org=? AND node_id=? AND key=? AND metric=?", sk).fetchone()
                    streak = (cur["streak"] if cur else 0)
                    if chk.get("breached"):
                        streak += 1
                        if streak == int(cfg["confirm_windows"]):
                            detail = {"delta_pct": chk["delta_pct"], "effective_tol_pct": chk["effective_tol_pct"],
                                      "direction": chk["direction"], "baseline": f"{base['name']} v{base['version']}",
                                      "streak": streak}
                            c.execute("INSERT INTO alerts (org,ts,node_id,key,metric,kind,detail) VALUES (?,?,?,?,?,?,?)",
                                      (org, now_iso(), p["node_id"], p["key"], metric, "baseline_regression", json.dumps(detail)))
                            new_alerts.append({"node_id": p["node_id"], "profile": p["key"], "metric": metric,
                                               "kind": "baseline_regression", **detail})
                    else:
                        if streak:
                            c.execute("UPDATE alerts SET active=0, cleared_ts=? WHERE org=? AND node_id=? AND key=? AND metric=? "
                                      "AND kind='baseline_regression' AND active=1", (now_iso(), *sk))
                        streak = 0
                    c.execute("INSERT INTO streaks VALUES (?,?,?,?,?) ON CONFLICT(org,node_id,key,metric) "
                              "DO UPDATE SET streak=excluded.streak", (*sk, streak))
    if new_alerts and notify:
        notify(org, new_alerts)
    return new_alerts


def peer_outliers(store: Store, org: str) -> list[dict]:
    """A node slower than its peers on the IDENTICAL profile (same hardware/model/quant/runtime/
    workload). Needs >= peer_min_nodes nodes on the profile. Compares each node's recent median
    decode_tps with the median of the node medians, tolerance = max(peer_min_tol_pct,
    cv_multiplier * robust CV across nodes)."""
    cfg = store.org_config(org)
    out = []
    with store.conn() as c:
        keys = c.execute("SELECT key, COUNT(DISTINCT node_id) n FROM rows_ WHERE org=? AND decode_tps IS NOT NULL "
                         "GROUP BY key HAVING n >= ?", (org, int(cfg["peer_min_nodes"]))).fetchall()
        for k in keys:
            meds = {}
            for n in c.execute("SELECT DISTINCT node_id FROM rows_ WHERE org=? AND key=?", (org, k["key"])).fetchall():
                vals = [r["decode_tps"] for r in c.execute(
                    "SELECT decode_tps FROM rows_ WHERE org=? AND key=? AND node_id=? AND decode_tps IS NOT NULL "
                    "ORDER BY id DESC LIMIT ?", (org, k["key"], n["node_id"], int(cfg["peer_rows"]))).fetchall()]
                if vals:
                    meds[n["node_id"]] = statistics.median(vals)
            if len(meds) < int(cfg["peer_min_nodes"]):
                continue
            fleet = statistics.median(meds.values())
            if fleet <= 0:
                continue
            mad = statistics.median([abs(v - fleet) for v in meds.values()])
            cv = ig.MAD_TO_SIGMA * mad / fleet * 100.0
            tol = max(float(cfg["peer_min_tol_pct"]), float(cfg["cv_multiplier"]) * cv)
            for node, m in meds.items():
                delta = (m - fleet) / fleet * 100.0
                if delta < -tol:
                    out.append({"node_id": node, "profile": k["key"], "metric": "decode_tps", "kind": "peer_outlier",
                                "node_median": round(m, 3), "fleet_median": round(fleet, 3),
                                "delta_pct": round(delta, 2), "tol_pct": round(tol, 2), "peers": len(meds)})
    return out


def fleet_status(store: Store, org: str) -> dict:
    cfg = store.org_config(org)
    now = time.time()
    with store.conn() as c:
        nodes = c.execute("SELECT * FROM nodes WHERE org=? ORDER BY node_id", (org,)).fetchall()
        node_list = []
        for n in nodes:
            prof = {}
            for r in c.execute("SELECT key, COUNT(*) cnt, SUM(bucket='quarantined') q FROM rows_ WHERE org=? AND node_id=? "
                               "GROUP BY key", (org, n["node_id"])).fetchall():
                vals = [x["decode_tps"] for x in c.execute(
                    "SELECT decode_tps FROM rows_ WHERE org=? AND node_id=? AND key=? AND decode_tps IS NOT NULL "
                    "ORDER BY id DESC LIMIT 50", (org, n["node_id"], r["key"])).fetchall()]
                prof[r["key"]] = {"rows": r["cnt"], "quarantined": r["q"] or 0,
                                  "recent_decode_tps_median": round(statistics.median(vals), 3) if vals else None}
            age = now - (n["last_seen_epoch"] or 0)
            node_list.append({"node_id": n["node_id"], "hostname": n["hostname"], "gpu": n["gpu"],
                              "last_seen": n["last_seen"], "seconds_since_seen": round(age, 1),
                              "stale": age > float(cfg["stale_seconds"]), "profiles": prof})
        alerts = [dict(a, detail=json.loads(a["detail"])) for a in
                  c.execute("SELECT id,ts,node_id,key,metric,kind,detail FROM alerts WHERE org=? AND active=1 ORDER BY id DESC",
                            (org,)).fetchall()]
    base = store.get_baseline(org, cfg["baseline_name"])
    return {"org": org, "generated": now_iso(),
            "baseline": {"name": cfg["baseline_name"], "version": base["version"] if base else None},
            "nodes": node_list, "stale_nodes": [n["node_id"] for n in node_list if n["stale"]],
            "active_alerts": alerts, "peer_outliers": peer_outliers(store, org)}


def usage(store: Store, org: str, days: int = 30) -> dict:
    """GPU metering for the Node tier: distinct (node, gpu) pairs that reported in the period."""
    cutoff = time.time() - days * 86400
    with store.conn() as c:
        r = c.execute("SELECT node_id, gpu FROM nodes WHERE org=? AND last_seen_epoch >= ?", (org, cutoff)).fetchall()
    return {"org": org, "period_days": days, "billable_gpus": len(r), "nodes": [dict(x) for x in r]}


def export(store: Store, org: str, what: str, fmt: str = "json") -> str:
    tables = {"rows": ("rows_", "id,node_id,ts,key,bucket,reason,decode_tps,prefill_tps,ttft_s"),
              "gates": ("gates", "id,repo,ref,pr,ts,baseline_name,baseline_version,has_regression,by_"),
              "audit": ("audit", "id,ts,actor,action,detail"),
              "alerts": ("alerts", "id,ts,node_id,key,metric,kind,detail,active,cleared_ts")}
    if what not in tables:
        raise ValueError(f"export what= one of {sorted(tables)}")
    t, cols = tables[what]
    with store.conn() as c:
        rows = [dict(r) for r in c.execute(f"SELECT {cols} FROM {t} WHERE org=? ORDER BY id", (org,)).fetchall()]
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols.split(","))
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue()
    return json.dumps(rows, indent=1)


def send_webhook(url: str, org: str, alerts: list[dict]) -> None:
    """Slack-compatible ({"text": ...}) plus the structured alerts. Never raises."""
    if not url:
        return
    lines = [f"InferGuard [{org}]: {len(alerts)} new alert(s)"]
    for a in alerts[:10]:
        lines.append(f"- {a['kind']} on {a['node_id']} `{a['profile']}` {a['metric']}: {a.get('delta_pct')}%")
    body = json.dumps({"text": "\n".join(lines), "alerts": alerts}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}),
                               timeout=5).read()
    except Exception as e:  # noqa: BLE001
        print(f"webhook failed: {e}", file=sys.stderr)


# ============================================================================ HTTP server
DASHBOARD = """<!doctype html><html><head><meta charset="utf-8"><title>InferGuard Fleet</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font:14px system-ui,sans-serif;margin:24px;background:#0f1115;color:#e6e6e6}
h1{font-size:18px}table{border-collapse:collapse;width:100%;margin:10px 0 24px}td,th{border-bottom:1px solid #2a2f3a;
padding:6px 8px;text-align:left;font-size:13px}th{color:#9aa4b2}.bad{color:#ff6b6b}.ok{color:#5fd38d}.warn{color:#ffc14d}
input,button{background:#1b1f27;color:#e6e6e6;border:1px solid #2a2f3a;padding:6px 10px;border-radius:4px}</style></head>
<body><h1>InferGuard Fleet</h1>
<p><input id="t" type="password" placeholder="API token" size="48"> <button onclick="go()">Load</button>
 <span id="msg"></span></p><div id="out"></div>
<script>
const $=id=>document.getElementById(id);
try{$('t').value=sessionStorage.getItem('igf')||''}catch(e){}
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function go(){const tok=$('t').value;try{sessionStorage.setItem('igf',tok)}catch(e){}
 const r=await fetch('/v1/fleet',{headers:{Authorization:'Bearer '+tok}});
 if(!r.ok){$('msg').textContent='error '+r.status;return}
 const f=await r.json();$('msg').textContent='org '+f.org+' · baseline '+f.baseline.name+' v'+(f.baseline.version??'none')+' · '+f.generated;
 let h='<h2>Alerts</h2><table><tr><th>kind</th><th>node</th><th>profile</th><th>metric</th><th>detail</th></tr>';
 for(const a of f.active_alerts)h+=`<tr class="bad"><td>${esc(a.kind)}</td><td>${esc(a.node_id)}</td><td>${esc(a.key)}</td><td>${esc(a.metric)}</td><td>${esc(JSON.stringify(a.detail))}</td></tr>`;
 for(const a of f.peer_outliers)h+=`<tr class="warn"><td>peer_outlier</td><td>${esc(a.node_id)}</td><td>${esc(a.profile)}</td><td>${esc(a.metric)}</td><td>${esc(a.delta_pct)}% vs fleet (tol ${esc(a.tol_pct)}%)</td></tr>`;
 h+='</table><h2>Nodes</h2><table><tr><th>node</th><th>gpu</th><th>last seen</th><th>profiles</th></tr>';
 for(const n of f.nodes)h+=`<tr><td class="${n.stale?'bad':'ok'}">${esc(n.node_id)}${n.stale?' (stale)':''}</td><td>${esc(n.gpu)}</td><td>${esc(n.last_seen)}</td><td>${Object.entries(n.profiles).map(([k,v])=>esc(k)+': '+esc(v.recent_decode_tps_median)+' t/s, '+esc(v.rows)+' rows').join('<br>')}</td></tr>`;
 $('out').innerHTML=h+'</table>'}
</script></body></html>"""


def make_handler(store: Store):
    class H(BaseHTTPRequestHandler):
        server_version = "InferGuardFleet/1.0"

        def log_message(self, fmt, *a):  # quiet by default
            if os.environ.get("INFERGUARD_FLEET_LOG"):
                super().log_message(fmt, *a)

        def _send(self, code: int, obj: Any, ctype: str = "application/json") -> None:
            body = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _auth(self, need: str) -> dict | None:
            h = self.headers.get("Authorization", "")
            ident = store.authenticate(h[7:] if h.startswith("Bearer ") else "")
            if not ident:
                self._send(401, {"error": "invalid or missing token"})
                return None
            if ROLES[ident["role"]] < ROLES[need]:
                self._send(403, {"error": f"needs role {need}, token has {ident['role']}"})
                return None
            return ident

        def _body(self) -> Any:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise OverflowError
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            p = u.path.rstrip("/")
            try:
                if p in ("", "/dashboard"):
                    return self._send(200, DASHBOARD, "text/html; charset=utf-8")
                if p == API + "/health":
                    return self._send(200, {"ok": True, "version": "1.0"})
                if p == API + "/fleet":
                    i = self._auth("member")
                    return i and self._send(200, fleet_status(store, i["org"]))
                if p == API + "/usage":
                    i = self._auth("member")
                    return i and self._send(200, usage(store, i["org"], int(q.get("days", 30))))
                if p == API + "/gates":
                    i = self._auth("member")
                    return i and self._send(200, store.gates(i["org"], q.get("repo"), int(q.get("limit", 50))))
                if p == API + "/audit":
                    i = self._auth("admin")
                    return i and self._send(200, json.loads(export(store, i["org"], "audit")))
                if p == API + "/export":
                    i = self._auth("admin")
                    if not i:
                        return None
                    fmt = q.get("format", "json")
                    data = export(store, i["org"], q.get("what", "rows"), fmt)
                    store.audit(i["org"], i["name"], "export", {"what": q.get("what", "rows"), "format": fmt})
                    return self._send(200, data, "text/csv" if fmt == "csv" else "application/json")
                if p == API + "/config":
                    i = self._auth("admin")
                    return i and self._send(200, store.org_config(i["org"]))
                if p.startswith(API + "/baselines/"):
                    i = self._auth("agent")
                    if not i:
                        return None
                    rest = p[len(API + "/baselines/"):]
                    if rest.endswith("/history"):
                        return self._send(200, store.baseline_history(i["org"], rest[:-len("/history")]))
                    b = store.get_baseline(i["org"], rest, int(q["version"]) if "version" in q else None)
                    return self._send(200, b) if b else self._send(404, {"error": "no such baseline"})
                return self._send(404, {"error": "not found"})
            except (ValueError, KeyError) as e:
                return self._send(400, {"error": str(e)})

        def do_POST(self):  # noqa: N802
            p = urlparse(self.path).path.rstrip("/")
            try:
                if p == API + "/ingest":
                    i = self._auth("agent")
                    if not i:
                        return None
                    b = self._body()
                    rows = b.get("rows") or []
                    if not isinstance(rows, list) or not b.get("node_id"):
                        return self._send(400, {"error": "need node_id and rows[]"})
                    res = store.ingest(i["org"], str(b["node_id"])[:128], str(b.get("hostname", ""))[:128],
                                       str(b.get("gpu", ""))[:128], rows, i["name"])
                    cfg = store.org_config(i["org"])
                    res["new_alerts"] = evaluate_windows(store, i["org"],
                                                         notify=lambda o, a: threading.Thread(
                                                             target=send_webhook, args=(cfg["webhook_url"], o, a),
                                                             daemon=True).start())
                    return self._send(200, res)
                if p == API + "/gates":
                    i = self._auth("member")
                    if not i:
                        return None
                    b = self._body()
                    gid = store.record_gate(i["org"], b.get("repo", ""), b.get("ref", ""), b.get("pr", ""),
                                            b.get("baseline_name", ""), b.get("baseline_version"), b.get("report") or {}, i["name"])
                    return self._send(200, {"id": gid})
                if p == API + "/tokens":
                    i = self._auth("admin")
                    if not i:
                        return None
                    b = self._body()
                    tok = store.create_token(i["org"], str(b["name"]), str(b.get("role", "agent")))
                    store.audit(i["org"], i["name"], "token.create", {"name": b["name"], "role": b.get("role", "agent")})
                    return self._send(200, {"token": tok, "note": "shown once; store it securely"})
                if p == API + "/tokens/revoke":
                    i = self._auth("admin")
                    if not i:
                        return None
                    b = self._body()
                    n = store.revoke_token(i["org"], str(b["name"]))
                    store.audit(i["org"], i["name"], "token.revoke", {"name": b["name"], "revoked": n})
                    return self._send(200, {"revoked": n})
                if p == API + "/config":
                    i = self._auth("admin")
                    if not i:
                        return None
                    cfg = store.set_org_config(i["org"], self._body())
                    store.audit(i["org"], i["name"], "config.update", {k: v for k, v in cfg.items() if k != "webhook_url"})
                    return self._send(200, cfg)
                if p == API + "/prune":
                    i = self._auth("admin")
                    if not i:
                        return None
                    days = int(self._body().get("days", store.org_config(i["org"])["retention_days"]))
                    return self._send(200, {"pruned_rows": store.prune(i["org"], days)})
                if p.startswith(API + "/baselines/"):
                    rest = p[len(API + "/baselines/"):]
                    i = self._auth("member")
                    if not i:
                        return None
                    b = self._body()
                    if rest.endswith("/rollback"):
                        v = store.rollback_baseline(i["org"], rest[:-len("/rollback")], int(b["version"]), i["name"])
                    else:
                        v = store.push_baseline(i["org"], rest, b.get("summary"), i["name"], str(b.get("note", "")))
                    return self._send(200, {"name": rest.replace("/rollback", ""), "version": v})
                return self._send(404, {"error": "not found"})
            except OverflowError:
                return self._send(413, {"error": f"body over {MAX_BODY} bytes"})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                return self._send(400, {"error": str(e)})

    return H


def make_server(store: Store, host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(store))


# ============================================================================ client
class Client:
    def __init__(self, server: str, token: str | None = None, timeout: float = 15.0) -> None:
        self.server = server.rstrip("/")
        self.token = token or os.environ.get("INFERGUARD_TOKEN", "")
        self.timeout = timeout

    def call(self, method: str, path: str, body: Any = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.server + path, data=data, method=method,
                                     headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
                ctype = r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            raise RuntimeError(f"{method} {path} -> HTTP {e.code}: {msg}") from None
        return json.loads(raw) if "json" in ctype else raw.decode()


class Agent:
    """Tails one inference log and forwards new runs to the collector. When the collector is
    unreachable, batches go to a spool file (JSONL) and are re-sent, oldest first, on the next
    successful contact, so a network blip loses nothing."""

    def __init__(self, client: Client, log_path: Path, node_id: str, gpu: str, spool: Path,
                 hostname: str | None = None, batch: int = 500) -> None:
        self.client, self.node_id, self.gpu, self.spool, self.batch = client, node_id, gpu, spool, batch
        self.hostname = hostname or socket.gethostname()
        self.tailer = ig.WatchLogTailer(log_path)

    def _send(self, rows: list[dict]) -> dict:
        return self.client.call("POST", API + "/ingest",
                                {"node_id": self.node_id, "hostname": self.hostname, "gpu": self.gpu, "rows": rows})

    def _flush_spool(self) -> int:
        if not self.spool.exists():
            return 0
        lines = [l for l in self.spool.read_text(encoding="utf-8").splitlines() if l.strip()]
        sent = 0
        for i, line in enumerate(lines):
            try:
                self._send(json.loads(line))
                sent += 1
            except (RuntimeError, OSError):
                rest = lines[i:]
                tmp = self.spool.with_suffix(".tmp")
                tmp.write_text("\n".join(rest) + "\n", encoding="utf-8")
                os.replace(tmp, self.spool)
                return sent
        self.spool.unlink()
        return sent

    def poll_once(self) -> dict:
        rows = self.tailer.read_new_records()
        out = {"read": len(rows), "sent": 0, "spooled": 0, "spool_flushed": 0, "alerts": []}
        try:
            out["spool_flushed"] = self._flush_spool()
        except (RuntimeError, OSError):
            pass
        for i in range(0, len(rows), self.batch):
            chunk = rows[i:i + self.batch]
            try:
                if self.spool.exists():  # keep order: never jump ahead of spooled data
                    raise OSError("spool not empty")
                res = self._send(chunk)
                out["sent"] += len(chunk)
                out["alerts"] += res.get("new_alerts", [])
            except (RuntimeError, OSError):
                with self.spool.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(chunk) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                out["spooled"] += len(chunk)
        return out


def team_gate(client: Client, baseline_name: str, input_path: Path, repo: str, ref: str, pr: str,
              min_tol_pct: float = 10.0, cv_multiplier: float = 2.5, min_samples_for_cv: int = 5,
              pr_comment_out: str | None = None) -> dict:
    """Team CI: pull the team's shared baseline, gate the candidate run exactly like `gate`,
    write the PR comment, and record the result on the collector."""
    b = client.call("GET", f"{API}/baselines/{baseline_name}")
    rows = ig.parse_records_file(input_path)
    current = ig.summarize_group_metrics([ig.classify_inference_row(ig.normalize_inference_row(r)) for r in rows])
    report = ig.evaluate_baseline_diff(b["summary"], current, min_tol_pct=min_tol_pct, cv_multiplier=cv_multiplier,
                                       min_samples_for_cv=min_samples_for_cv)
    if pr_comment_out:
        comment = ig.format_pr_comment_multi(report) + f"\n\n_Shared baseline: `{baseline_name}` v{b['version']}_"
        Path(pr_comment_out).write_text(comment, encoding="utf-8")
    gid = client.call("POST", API + "/gates", {"repo": repo, "ref": ref, "pr": pr, "baseline_name": baseline_name,
                                               "baseline_version": b["version"], "report": report})["id"]
    return {"gate_id": gid, "baseline_version": b["version"], "report": report}


# ============================================================================ CLI
def _client(a) -> Client:
    return Client(a.server, a.token)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="inferguard_fleet.py", description="InferGuard beyond a single machine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def srv(p):
        p.add_argument("--server", required=True)
        p.add_argument("--token", default=None, help="or set INFERGUARD_TOKEN")
        return p

    p = sub.add_parser("init", help="create the database, an org and its first admin token")
    p.add_argument("--db", required=True)
    p.add_argument("--org", default="default")
    p = sub.add_parser("serve", help="run the collector (HTTP API + dashboard)")
    p.add_argument("--db", required=True)
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to accept other machines (put TLS in front)")
    p.add_argument("--port", type=int, default=8787)
    p = srv(sub.add_parser("token-create", help="admin: create a token (agent/member/admin)"))
    p.add_argument("--name", required=True)
    p.add_argument("--role", default="agent", choices=sorted(ROLES))
    p = srv(sub.add_parser("token-revoke", help="admin: revoke a token by name"))
    p.add_argument("--name", required=True)
    p = srv(sub.add_parser("agent", help="Node: tail a log on this machine and report to the collector"))
    p.add_argument("--input", required=True)
    p.add_argument("--node-id", default=socket.gethostname())
    p.add_argument("--gpu", default="unknown")
    p.add_argument("--interval", type=float, default=5.0)
    p.add_argument("--spool", default="inferguard_agent_spool.jsonl")
    p.add_argument("--max-polls", type=int, default=None)
    p = srv(sub.add_parser("baseline-push", help="Team CI: upload a baseline JSON as a new shared version"))
    p.add_argument("--name", default="main")
    p.add_argument("--input", required=True, help="baseline JSON from `inferguard_cli.py baseline-save`")
    p.add_argument("--note", default="")
    p = srv(sub.add_parser("baseline-pull", help="Team CI: download the shared baseline"))
    p.add_argument("--name", default="main")
    p.add_argument("--version", type=int, default=None)
    p.add_argument("--output", required=True)
    p = srv(sub.add_parser("baseline-history", help="Team CI: list versions"))
    p.add_argument("--name", default="main")
    p = srv(sub.add_parser("baseline-rollback", help="Team CI: make an old version current again"))
    p.add_argument("--name", default="main")
    p.add_argument("--version", type=int, required=True)
    p = srv(sub.add_parser("team-gate", help="Team CI: gate a run against the shared baseline and record it"))
    p.add_argument("--baseline-name", default="main")
    p.add_argument("--input", required=True)
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p.add_argument("--ref", default=os.environ.get("GITHUB_SHA", ""))
    p.add_argument("--pr", default="")
    p.add_argument("--min-tol-pct", type=float, default=10.0)
    p.add_argument("--cv-multiplier", type=float, default=2.5)
    p.add_argument("--min-samples-for-cv", type=int, default=5)
    p.add_argument("--pr-comment-out", default=None)
    p.add_argument("--fail-on-regression", action="store_true")
    srv(sub.add_parser("status", help="fleet overview (nodes, stale, alerts, peer outliers)"))
    p = srv(sub.add_parser("usage", help="GPU metering for billing"))
    p.add_argument("--days", type=int, default=30)
    p = srv(sub.add_parser("export", help="Enterprise: export rows/gates/audit/alerts"))
    p.add_argument("--what", default="rows", choices=["rows", "gates", "audit", "alerts"])
    p.add_argument("--format", default="csv", choices=["csv", "json"])
    p.add_argument("--output", default=None)
    p = srv(sub.add_parser("config", help="Enterprise: show or set org settings (key=value ...)"))
    p.add_argument("settings", nargs="*")
    p = srv(sub.add_parser("prune", help="Enterprise: delete metric rows older than N days"))
    p.add_argument("--days", type=int, default=None)
    a = ap.parse_args(argv)

    if a.cmd == "init":
        st = Store(a.db)
        st.create_org(a.org)
        tok = st.create_token(a.org, "admin", "admin")
        st.audit(a.org, "cli", "org.init", {"org": a.org})
        print(json.dumps({"org": a.org, "admin_token": tok, "note": "shown once; store it securely"}, indent=1))
        return 0
    if a.cmd == "serve":
        st = Store(a.db)
        httpd = make_server(st, a.host, a.port)
        print(f"InferGuard Fleet collector on http://{a.host}:{a.port}  (dashboard at /)", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    c = _client(a)
    if a.cmd == "token-create":
        print(json.dumps(c.call("POST", API + "/tokens", {"name": a.name, "role": a.role}), indent=1))
    elif a.cmd == "token-revoke":
        print(json.dumps(c.call("POST", API + "/tokens/revoke", {"name": a.name})))
    elif a.cmd == "agent":
        ag = Agent(c, Path(a.input), a.node_id, a.gpu, Path(a.spool))
        polls = a.max_polls
        while True:
            res = ag.poll_once()
            if res["read"] or res["spooled"] or res["spool_flushed"] or res["alerts"]:
                print(json.dumps(res), flush=True)
            if polls is not None:
                polls -= 1
                if polls <= 0:
                    break
            time.sleep(a.interval)
    elif a.cmd == "baseline-push":
        summary = json.loads(Path(a.input).read_text(encoding="utf-8"))
        print(json.dumps(c.call("POST", f"{API}/baselines/{a.name}", {"summary": summary, "note": a.note})))
    elif a.cmd == "baseline-pull":
        q = f"?version={a.version}" if a.version else ""
        b = c.call("GET", f"{API}/baselines/{a.name}{q}")
        Path(a.output).write_text(json.dumps(b["summary"], indent=2), encoding="utf-8")
        print(json.dumps({"name": b["name"], "version": b["version"], "profiles": len(b["summary"])}))
    elif a.cmd == "baseline-history":
        print(json.dumps(c.call("GET", f"{API}/baselines/{a.name}/history"), indent=1))
    elif a.cmd == "baseline-rollback":
        print(json.dumps(c.call("POST", f"{API}/baselines/{a.name}/rollback", {"version": a.version})))
    elif a.cmd == "team-gate":
        res = team_gate(c, a.baseline_name, Path(a.input), a.repo, a.ref, a.pr, a.min_tol_pct, a.cv_multiplier,
                        a.min_samples_for_cv, a.pr_comment_out)
        print(json.dumps(res["report"], indent=2))
        if a.fail_on_regression and res["report"]["has_regression"]:
            return 1
    elif a.cmd == "status":
        print(json.dumps(c.call("GET", API + "/fleet"), indent=1))
    elif a.cmd == "usage":
        print(json.dumps(c.call("GET", f"{API}/usage?days={a.days}"), indent=1))
    elif a.cmd == "export":
        data = c.call("GET", f"{API}/export?what={a.what}&format={a.format}")
        text = data if isinstance(data, str) else json.dumps(data, indent=1)
        if a.output:
            Path(a.output).write_text(text, encoding="utf-8")
        else:
            print(text)
    elif a.cmd == "config":
        if a.settings:
            upd = dict(s.split("=", 1) for s in a.settings)
            print(json.dumps(c.call("POST", API + "/config", upd), indent=1))
        else:
            print(json.dumps(c.call("GET", API + "/config"), indent=1))
    elif a.cmd == "prune":
        print(json.dumps(c.call("POST", API + "/prune", {} if a.days is None else {"days": a.days})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
