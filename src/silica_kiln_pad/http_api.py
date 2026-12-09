"""Standard-library ThreadingHTTPServer REST API for kiln evaluation."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any
from urllib.parse import urlparse

from silica_kiln_pad.coordinator import KilnEvaluationCoordinator
from silica_kiln_pad.crown_bias_fence.contracts import CrownBiasFenceError
from silica_kiln_pad.hearth_zone_feed.contracts import ZoneFeedError
from silica_kiln_pad.kiln_ledger_wal.contracts import (
    IdempotencyPayloadConflictError,
    LedgerError,
    OptimisticLockConflictError,
    RuleVersionNotFoundError,
    StaleRuleEpochError,
)
from silica_kiln_pad.thermal_grad_accum.contracts import ThermalGradError

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route catalog"},
    {"method": "GET", "path": "/api/rules/active", "summary": "Current active calibration rule"},
    {"method": "GET", "path": "/api/batches/{batch_id}", "summary": "Persisted batch ledger summary"},
    {"method": "POST", "path": "/api/batches/evaluate", "summary": "Evaluate and commit kiln tray batch"},
    {"method": "POST", "path": "/api/rules/rollback", "summary": "Roll back active calibration rule"},
    {"method": "POST", "path": "/api/shards/retract", "summary": "Retract a late or faulty collector shard"},
)


class KilnApiRouter:
    """Thread-safe JSON route dispatcher backing the ThreadingHTTPServer handler."""

    def __init__(self, coordinator: KilnEvaluationCoordinator) -> None:
        self.coordinator = coordinator
        self._lock = threading.Lock()

    def handle(self, method: str, raw_path: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method and path to coordinator operations."""
        path = urlparse(raw_path).path
        upper = method.upper()
        try:
            if upper == "GET" and path == "/healthz":
                rule = self.coordinator.active_rule()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "package": "silica_kiln_pad",
                    "wal_mode": self.coordinator.ledger.wal_mode(),
                    "active_version": rule.version_id,
                    "lock_rev": rule.lock_rev,
                }
            if upper == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}
            if upper == "GET" and path == "/api/rules/active":
                return HTTPStatus.OK, {"rule": asdict(self.coordinator.active_rule())}
            if upper == "GET" and path.startswith("/api/batches/"):
                batch_id = path[len("/api/batches/") :].strip("/")
                if not batch_id:
                    return HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path}
                view = self.coordinator.ledger.get_batch_summary(batch_id)
                return HTTPStatus.OK, {"batch": asdict(view)}

            body = payload or {}
            if upper == "POST" and path == "/api/batches/evaluate":
                with self._lock:
                    result = self.coordinator.evaluate_and_commit(
                        batch_id=str(body["batch_id"]),
                        idempotency_key=str(body["idempotency_key"]),
                        expected_lock_rev=int(body["expected_lock_rev"]),
                        samples=list(body.get("samples", [])),
                        cutoff_cycle=int(body["cutoff_cycle"]),
                        cutoff_ts_sec=float(body["cutoff_ts_sec"]) if body.get("cutoff_ts_sec") is not None else None,
                        micro_batch_size=int(body["micro_batch_size"]) if body.get("micro_batch_size") is not None else 8,
                    )
                return HTTPStatus.OK, {"result": result}

            if upper == "POST" and path == "/api/rules/rollback":
                with self._lock:
                    info = self.coordinator.rollback_rule(
                        target_version=str(body["target_version"]),
                        expected_lock_rev=int(body["expected_lock_rev"]),
                        reason=str(body.get("reason", "api-rollback")),
                    )
                return HTTPStatus.OK, {"rollback": info}

            if upper == "POST" and path == "/api/shards/retract":
                with self._lock:
                    view = self.coordinator.retract_shard(
                        batch_id=str(body["batch_id"]),
                        shard_id=str(body["shard_id"]),
                        expected_lock_rev=int(body["expected_lock_rev"]),
                    )
                return HTTPStatus.OK, {"batch": asdict(view)}

            return HTTPStatus.NOT_FOUND, {"error": "not_found", "method": upper, "path": path}

        except (
            OptimisticLockConflictError,
            IdempotencyPayloadConflictError,
            StaleRuleEpochError,
        ) as exc:
            return HTTPStatus.CONFLICT, {"error": type(exc).__name__, "detail": str(exc)}
        except RuleVersionNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": type(exc).__name__, "detail": str(exc)}
        except (KeyError, TypeError, ValueError, ZoneFeedError, ThermalGradError, CrownBiasFenceError, LedgerError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": type(exc).__name__, "detail": str(exc)}


def make_http_handler(router: KilnApiRouter) -> type[BaseHTTPRequestHandler]:
    """Bind a KilnApiRouter instance to a BaseHTTPRequestHandler subclass."""

    class KilnHttpHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            status_code, body = router.handle("GET", self.path)
            self._send_json(status_code, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)})
                return
            status_code, body = router.handle("POST", self.path, payload)
            self._send_json(status_code, body)

    return KilnHttpHandler


def create_server(host: str = "0.0.0.0", port: int = 8000, db_path: str = ":memory:") -> tuple[ThreadingHTTPServer, KilnEvaluationCoordinator]:
    """Construct a ThreadingHTTPServer wired to a KilnEvaluationCoordinator."""
    coordinator = KilnEvaluationCoordinator(db_path=db_path)
    router = KilnApiRouter(coordinator)
    server = ThreadingHTTPServer((host, port), make_http_handler(router))
    return server, coordinator
