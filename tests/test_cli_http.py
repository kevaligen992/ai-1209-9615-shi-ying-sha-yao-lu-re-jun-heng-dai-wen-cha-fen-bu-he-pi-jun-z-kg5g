"""Unit tests for coordinator orchestration, HTTP API router, and CLI commands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from silica_kiln_pad.cli import main as cli_main
from silica_kiln_pad.coordinator import KilnEvaluationCoordinator
from silica_kiln_pad.http_api import KilnApiRouter, create_server


class TestCliAndHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = KilnEvaluationCoordinator(db_path=":memory:")
        self.router = KilnApiRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_healthz_and_routes_endpoints(self) -> None:
        code, health = self.router.handle("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["package"], "silica_kiln_pad")

        rcode, rbody = self.router.handle("GET", "/routes")
        self.assertEqual(rcode, 200)
        paths = {item["path"] for item in rbody["routes"]}
        self.assertIn("/api/batches/evaluate", paths)
        self.assertIn("/api/rules/rollback", paths)

    def test_unknown_route_returns_404_json(self) -> None:
        code, body = self.router.handle("GET", "/api/unknown/endpoint")
        self.assertEqual(code, 404)
        self.assertEqual(body["error"], "not_found")

    def test_evaluate_replay_and_shard_retract_via_router(self) -> None:
        _, active = self.router.handle("GET", "/api/rules/active")
        lock_rev = active["rule"]["lock_rev"]
        payload = {
            "batch_id": "http-batch-1",
            "idempotency_key": "http-idem-1",
            "expected_lock_rev": lock_rev,
            "cutoff_cycle": 4,
            "micro_batch_size": 2,
            "samples": [
                {
                    "sample_id": "s1",
                    "zone_id": "SOAK_B",
                    "shard_id": "sh-a",
                    "cycle_id": 2,
                    "push_ts_sec": 100.0,
                    "tray_seq": 0,
                    "temp_c": 1482.0,
                    "flux_mw": 410.0,
                    "role": "ACTIVE_QUARTZ",
                },
                {
                    "sample_id": "s2",
                    "zone_id": "SOAK_B",
                    "shard_id": "sh-b",
                    "cycle_id": 2,
                    "push_ts_sec": 100.0,
                    "tray_seq": 1,
                    "temp_c": 1484.0,
                    "flux_mw": 420.0,
                    "role": "ACTIVE_QUARTZ",
                },
                {
                    "sample_id": "pad",
                    "zone_id": "SOAK_B",
                    "shard_id": "sh-a",
                    "cycle_id": 2,
                    "push_ts_sec": 100.0,
                    "tray_seq": 2,
                    "temp_c": -9999.0,
                    "flux_mw": 9999.0,
                    "role": "EMPTY_PUSHER",
                },
            ],
        }
        c1, r1 = self.router.handle("POST", "/api/batches/evaluate", payload)
        self.assertEqual(c1, 200)
        self.assertFalse(r1["result"]["replayed"])
        self.assertEqual(r1["result"]["active_count"], 2)
        self.assertEqual(r1["result"]["padded_count"], 1)

        c2, r2 = self.router.handle("POST", "/api/batches/evaluate", payload)
        self.assertEqual(c2, 200)
        self.assertTrue(r2["result"]["replayed"])

        c3, r3 = self.router.handle(
            "POST",
            "/api/shards/retract",
            {"batch_id": "http-batch-1", "shard_id": "sh-b", "expected_lock_rev": r1["result"]["lock_rev"]},
        )
        self.assertEqual(c3, 200)
        self.assertEqual(r3["batch"]["active_count"], 1)

    def test_optimistic_lock_conflict_returns_409(self) -> None:
        code, body = self.router.handle(
            "POST",
            "/api/rules/rollback",
            {"target_version": "v1.0", "expected_lock_rev": 999},
        )
        self.assertEqual(code, 409)
        self.assertEqual(body["error"], "OptimisticLockConflictError")

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, coord = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            coord.close()

    def test_cli_demo_bench_and_fault_replay_exit_zero(self) -> None:
        for argv in (["demo"], ["bench", "--items", "60", "--micro-batch", "12"], ["fault-replay", "--seed", "11"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)


if __name__ == "__main__":
    unittest.main()
