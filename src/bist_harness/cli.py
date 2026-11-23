"""Command-line entry point; research commands arrive in later milestones."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bist-harness",
        description="BIST educational financial research harness (initial setup).",
    )
    commands = parser.add_subparsers(dest="command")
    pilot = commands.add_parser("data-pilot", help="Audit three stocks and XU100 history")
    pilot.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    pilot.add_argument("--output", type=Path, default=Path("reports/data_pilot.json"))
    pilot.add_argument("--refresh", action="store_true", help="Create a new source snapshot")
    args = parser.parse_args()
    if args.command == "data-pilot":
        from .data.pilot import run_pilot
        raise SystemExit(0 if run_pilot(args.config, args.output, refresh=args.refresh) else 1)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
