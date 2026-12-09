"""Command-line interface for kiln thermal batch evaluation, bench, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
from typing import Sequence

from silica_kiln_pad.coordinator import KilnEvaluationCoordinator
from silica_kiln_pad.flux_pad_replay.service import FluxPadReplayService
from silica_kiln_pad.http_api import create_server


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="silica-kiln-pad",
        description="Quartz sand continuous pusher kiln thermal equilibrium evaluator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end kiln evaluation, rollback, and replay demo")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite ledger database path")

    bench_p = sub.add_parser("bench", help="Profile throughput and tracemalloc peak memory")
    bench_p.add_argument("--items", type=int, default=2000, help="Number of tray samples to process")
    bench_p.add_argument("--micro-batch", type=int, default=32, help="Micro-batch slice size")

    replay_p = sub.add_parser("fault-replay", help="Run numeric parity, padding, and rollback checks")
    replay_p.add_argument("--seed", type=int, default=9615, help="Deterministic seed for synthetic trays")

    serve_p = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer API")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("KILN_DB_PATH", ":memory:"),
        help="SQLite ledger database path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute CLI subcommand and return process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = KilnEvaluationCoordinator(db_path=args.db_path)
        try:
            output = coord.run_demo()
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0
        finally:
            coord.close()

    if args.command == "bench":
        if args.items <= 0 or args.micro_batch <= 0:
            parser.error("--items and --micro-batch must be positive")
        probe = FluxPadReplayService().run_bench(items=args.items, micro_batch_size=args.micro_batch)
        print(json.dumps(probe.to_dict(), ensure_ascii=False, indent=2))
        return 0 if probe.parity_max_diff <= 1e-12 and probe.padding_leak_delta <= 1e-12 else 1

    if args.command == "fault-replay":
        report = FluxPadReplayService().run_fault_replay(seed=args.seed)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.all_passed else 1

    if args.command == "serve":
        server, coord = create_server(host=args.host, port=args.port, db_path=args.db_path)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
