"""Tests for inferguard_fleet (Node, Team CI, Enterprise). Each test runs a real collector on a
free local port with a temporary SQLite database. Standard library only."""
import http.client
import json
import os
import sqlite3
from contextlib import closing
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import inferguard_cli as ig  # noqa: E402
import inferguard_fleet as fl  # noqa: E402

PROFILE = {"hardware": "rtx4090", "model": "llama-3.1-8b", "quantization": "q4_k_m",
           "runtime": "llama.cpp", "workload": "chat-1x"}
KEY = "rtx4090|llama-3.1-8b|q4_k_m|llama.cpp|chat-1x"


def rows(decode, n, start=0, **over):
    """n realistic runs around `decode` t/s with small deterministic jitter."""
    out = []
    for i in range(n):
        j = ((i + start) % 5 - 2) * 0.01  # -2%..+2%
        r = dict(PROFILE, request_id=f"r{start + i}", prompt_tokens=512, decode_tokens=128,
                 ttft_sec=0.14 * (1 - j), prefill_tps=3600.0 * (1 + j), decode_tps=decode * (1 + j))
        r.update(over)
        out.append(r)
    return out


def baseline_from(decode=100.0, n=30):
    return ig.summarize_group_metrics([ig.classify_inference_row(ig.normalize_inference_row(r)) for r in rows(decode, n)])


class FleetCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "fleet.db"
        self.store = fl.Store(self.db)
        self.store.create_org("acme")
        self.admin_tok = self.store.create_token("acme", "admin", "admin")
        self.httpd = fl.make_server(self.store, "127.0.0.1", 0)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.admin = fl.Client(self.url, self.admin_tok)
        self.member = fl.Client(self.url, self.admin.call("POST", "/v1/tokens", {"name": "ci", "role": "member"})["token"])
        self.agent_c = fl.Client(self.url, self.admin.call("POST", "/v1/tokens", {"name": "box", "role": "agent"})["token"])

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def ingest(self, node, data, gpu="rtx4090", client=None):
        return (client or self.agent_c).call("POST", "/v1/ingest", {"node_id": node, "gpu": gpu, "hostname": node, "rows": data})


class TestAuthAndRoles(FleetCase):
    def test_no_token_401(self):
        with self.assertRaisesRegex(RuntimeError, "401"):
            fl.Client(self.url, "nope").call("GET", "/v1/fleet")

    def test_agent_cannot_read_fleet_403(self):
        with self.assertRaisesRegex(RuntimeError, "403"):
            self.agent_c.call("GET", "/v1/fleet")

    def test_member_cannot_create_tokens(self):
        with self.assertRaisesRegex(RuntimeError, "403"):
            self.member.call("POST", "/v1/tokens", {"name": "x", "role": "admin"})

    def test_revoked_token_rejected(self):
        self.ingest("n1", rows(100, 2))
        self.admin.call("POST", "/v1/tokens/revoke", {"name": "box"})
        with self.assertRaisesRegex(RuntimeError, "401"):
            self.ingest("n1", rows(100, 2))

    def test_tokens_stored_hashed(self):
        with closing(sqlite3.connect(self.db)) as c, c:
            stored = [r[0] for r in c.execute("SELECT token_hash FROM tokens")]
        self.assertNotIn(self.admin_tok, stored)
        self.assertIn(fl.token_hash(self.admin_tok), stored)

    def test_oversized_body_413(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.putrequest("POST", "/v1/ingest")
        conn.putheader("Authorization", f"Bearer {self.agent_c.token}")
        conn.putheader("Content-Length", str(fl.MAX_BODY + 1))
        conn.endheaders()
        self.assertEqual(conn.getresponse().status, 413)

    def test_orgs_are_isolated(self):
        self.ingest("acme-node", rows(100, 3))
        self.store.create_org("other")
        other = fl.Client(self.url, self.store.create_token("other", "o", "member"))
        self.assertEqual(other.call("GET", "/v1/fleet")["nodes"], [])
        self.assertEqual(len(self.member.call("GET", "/v1/fleet")["nodes"]), 1)


class TestNodeTier(FleetCase):
    def test_ingest_triages_server_side_and_stores_only_metrics(self):
        bad = rows(100, 1, decode_tps=-5)
        res = self.ingest("n1", rows(100, 4) + bad)
        self.assertEqual(res["accepted"], 5)
        self.assertEqual(res["triage"].get("quarantined"), 1)
        with closing(sqlite3.connect(self.db)) as c, c:
            cols = [r[1] for r in c.execute("PRAGMA table_info(rows_)")]
        self.assertNotIn("request_id", cols)  # raw log fields are not kept

    def test_fleet_status_lists_nodes_with_medians(self):
        self.ingest("n1", rows(100, 10))
        self.ingest("n2", rows(80, 10), gpu="a100")
        st = self.member.call("GET", "/v1/fleet")
        self.assertEqual({n["node_id"] for n in st["nodes"]}, {"n1", "n2"})
        n1 = next(n for n in st["nodes"] if n["node_id"] == "n1")
        self.assertAlmostEqual(n1["profiles"][KEY]["recent_decode_tps_median"], 100.0, delta=1.0)

    def test_stale_node_flagged(self):
        self.ingest("n1", rows(100, 2))
        self.admin.call("POST", "/v1/config", {"stale_seconds": 0})
        time.sleep(0.05)
        self.assertEqual(self.member.call("GET", "/v1/fleet")["stale_nodes"], ["n1"])

    def test_confirmed_alert_then_clears(self):
        self.admin.call("POST", "/v1/config", {"window_rows": 10, "confirm_windows": 2})
        self.member.call("POST", "/v1/baselines/main", {"summary": baseline_from(100)})
        self.assertEqual(self.ingest("n1", rows(100, 10))["new_alerts"], [])
        r1 = self.ingest("n1", rows(60, 10))  # first bad window: not yet confirmed
        self.assertEqual(r1["new_alerts"], [])
        r2 = self.ingest("n1", rows(60, 10, start=10))  # second bad window: confirmed
        self.assertTrue(any(a["metric"] == "decode_tps" for a in r2["new_alerts"]))
        self.assertTrue(self.member.call("GET", "/v1/fleet")["active_alerts"])
        self.ingest("n1", rows(100, 10, start=20))  # recovered
        active = [a for a in self.member.call("GET", "/v1/fleet")["active_alerts"] if a["metric"] == "decode_tps"]
        self.assertEqual(active, [])

    def test_no_alert_without_baseline(self):
        self.admin.call("POST", "/v1/config", {"window_rows": 5})
        self.assertEqual(self.ingest("n1", rows(10, 20))["new_alerts"], [])

    def test_peer_outlier_needs_three_nodes(self):
        self.ingest("a", rows(100, 10))
        self.ingest("b", rows(70, 10))
        self.assertEqual(self.member.call("GET", "/v1/fleet")["peer_outliers"], [])
        self.ingest("c", rows(101, 10))
        outs = self.member.call("GET", "/v1/fleet")["peer_outliers"]
        self.assertEqual([o["node_id"] for o in outs], ["b"])
        self.assertLess(outs[0]["delta_pct"], -20)

    def test_usage_counts_gpus(self):
        for n in ("a", "b", "c"):
            self.ingest(n, rows(100, 1))
        self.assertEqual(self.member.call("GET", "/v1/usage")["billable_gpus"], 3)

    def test_webhook_fires_on_alert(self):
        got = []

        class Hook(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        hs = ThreadingHTTPServer(("127.0.0.1", 0), Hook)
        threading.Thread(target=hs.serve_forever, daemon=True).start()
        try:
            self.admin.call("POST", "/v1/config", {"window_rows": 10, "confirm_windows": 1,
                                                   "webhook_url": f"http://127.0.0.1:{hs.server_address[1]}/hook"})
            self.member.call("POST", "/v1/baselines/main", {"summary": baseline_from(100)})
            self.ingest("n1", rows(50, 10))
            for _ in range(50):
                if got:
                    break
                time.sleep(0.05)
            self.assertTrue(got and "InferGuard [acme]" in got[0]["text"])
        finally:
            hs.shutdown()
            hs.server_close()


class TestAgent(FleetCase):
    def test_agent_forwards_new_lines_only(self):
        log = Path(self.tmp.name) / "run.jsonl"
        log.write_text("\n".join(json.dumps(r) for r in rows(100, 5)) + "\n", encoding="utf-8")
        ag = fl.Agent(self.agent_c, log, "box1", "rtx4090", Path(self.tmp.name) / "spool.jsonl")
        self.assertEqual(ag.poll_once()["sent"], 5)
        self.assertEqual(ag.poll_once()["sent"], 0)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rows(100, 1)[0]) + "\n")
        self.assertEqual(ag.poll_once()["sent"], 1)

    def test_spool_when_collector_down_then_flush_in_order(self):
        log = Path(self.tmp.name) / "run.jsonl"
        log.write_text("\n".join(json.dumps(r) for r in rows(100, 4)) + "\n", encoding="utf-8")
        spool = Path(self.tmp.name) / "spool.jsonl"
        dead = fl.Client("http://127.0.0.1:9", self.agent_c.token, timeout=1)
        ag = fl.Agent(dead, log, "box1", "rtx4090", spool)
        self.assertEqual(ag.poll_once()["spooled"], 4)
        self.assertTrue(spool.exists())
        ag.client = self.agent_c  # collector is back
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rows(100, 1)[0]) + "\n")
        res = ag.poll_once()
        self.assertEqual((res["spool_flushed"], res["sent"]), (1, 1))
        self.assertFalse(spool.exists())
        with closing(sqlite3.connect(self.db)) as c, c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM rows_").fetchone()[0], 5)


class TestTeamCI(FleetCase):
    def test_baseline_versions_history_rollback(self):
        self.assertEqual(self.member.call("POST", "/v1/baselines/main", {"summary": baseline_from(100)})["version"], 1)
        self.assertEqual(self.member.call("POST", "/v1/baselines/main", {"summary": baseline_from(90), "note": "v2"})["version"], 2)
        self.assertEqual(self.member.call("GET", "/v1/baselines/main")["version"], 2)
        self.assertEqual(self.member.call("GET", "/v1/baselines/main?version=1")["version"], 1)
        self.assertEqual(self.member.call("POST", "/v1/baselines/main/rollback", {"version": 1})["version"], 3)
        cur = self.member.call("GET", "/v1/baselines/main")
        self.assertEqual(cur["note"], "rollback to v1")
        self.assertEqual(cur["summary"], self.member.call("GET", "/v1/baselines/main?version=1")["summary"])
        self.assertEqual([h["version"] for h in self.member.call("GET", "/v1/baselines/main/history")], [3, 2, 1])

    def test_agent_cannot_push_baseline(self):
        with self.assertRaisesRegex(RuntimeError, "403"):
            self.agent_c.call("POST", "/v1/baselines/main", {"summary": baseline_from(100)})

    def _cand(self, decode):
        p = Path(self.tmp.name) / f"cand_{decode}.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows(decode, 20)) + "\n", encoding="utf-8")
        return p

    def test_team_gate_pass_fail_recorded_and_comment(self):
        self.member.call("POST", "/v1/baselines/main", {"summary": baseline_from(100)})
        out = Path(self.tmp.name) / "pr.md"
        ok = fl.team_gate(self.member, "main", self._cand(100), "acme/repo", "sha1", "7", pr_comment_out=str(out))
        self.assertFalse(ok["report"]["has_regression"])
        self.assertIn("inferguard-cli-pr-comment", out.read_text(encoding="utf-8"))
        self.assertIn("Shared baseline: `main` v1", out.read_text(encoding="utf-8"))
        bad = fl.team_gate(self.member, "main", self._cand(70), "acme/repo", "sha2", "8")
        self.assertTrue(bad["report"]["has_regression"])
        hist = self.member.call("GET", "/v1/gates?repo=acme/repo")
        self.assertEqual([g["has_regression"] for g in hist], [1, 0])

    def test_team_gate_cli_exit_code(self):
        self.member.call("POST", "/v1/baselines/main", {"summary": baseline_from(100)})
        args = ["team-gate", "--server", self.url, "--token", self.member.token, "--input", str(self._cand(70)),
                "--repo", "acme/repo", "--fail-on-regression"]
        devnull = open(os.devnull, "w")
        old, sys.stdout = sys.stdout, devnull
        try:
            self.assertEqual(fl.main(args), 1)
            args[args.index(str(self._cand(70)))] = str(self._cand(100))
            self.assertEqual(fl.main(args), 0)
        finally:
            sys.stdout = old
            devnull.close()

    def test_gate_matches_free_cli_exactly(self):
        base = baseline_from(100)
        self.member.call("POST", "/v1/baselines/main", {"summary": base})
        cand = self._cand(85)
        team = fl.team_gate(self.member, "main", cand, "r", "s", "")["report"]
        local = ig.evaluate_baseline_diff(base, ig.summarize_group_metrics(
            [ig.classify_inference_row(ig.normalize_inference_row(r)) for r in ig.parse_records_file(cand)]))
        self.assertEqual(team, local)


class TestEnterprise(FleetCase):
    def test_audit_records_changes(self):
        self.member.call("POST", "/v1/baselines/main", {"summary": baseline_from(100)})
        actions = [a["action"] for a in self.admin.call("GET", "/v1/audit")]
        self.assertIn("token.create", actions)
        self.assertIn("baseline.push", actions)

    def test_member_cannot_read_audit(self):
        with self.assertRaisesRegex(RuntimeError, "403"):
            self.member.call("GET", "/v1/audit")

    def test_export_csv_and_json(self):
        self.ingest("n1", rows(100, 3))
        csv_text = self.admin.call("GET", "/v1/export?what=rows&format=csv")
        self.assertTrue(csv_text.startswith("id,node_id,ts,key,bucket"))
        self.assertEqual(len(csv_text.strip().splitlines()), 4)
        self.assertEqual(len(self.admin.call("GET", "/v1/export?what=rows&format=json")), 3)

    def test_retention_prune(self):
        self.ingest("n1", rows(100, 4))
        with closing(sqlite3.connect(self.db)) as c, c:
            c.execute("UPDATE rows_ SET ts_epoch = ts_epoch - 200*86400 WHERE id <= 2")
        self.assertEqual(self.admin.call("POST", "/v1/prune", {"days": 90})["pruned_rows"], 2)

    def test_config_rejects_unknown_setting(self):
        with self.assertRaisesRegex(RuntimeError, "400"):
            self.admin.call("POST", "/v1/config", {"nonsense": 1})

    def test_dashboard_served(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("GET", "/")
        r = conn.getresponse()
        self.assertEqual(r.status, 200)
        self.assertIn(b"InferGuard Fleet", r.read())


if __name__ == "__main__":
    unittest.main()
