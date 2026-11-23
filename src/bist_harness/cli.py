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
    publications = commands.add_parser("publications", help="Query the audited publication pilot")
    target = publications.add_mutually_exclusive_group(required=True)
    target.add_argument("--ticker")
    target.add_argument("--series", nargs="+")
    for flag in ("start", "end", "as-of"):
        publications.add_argument(f"--{flag}", required=True)
    args = parser.parse_args()
    if args.command == "data-pilot":
        from .data.pilot import run_pilot
        raise SystemExit(0 if run_pilot(args.config, args.output, refresh=args.refresh) else 1)
    elif args.command == "publications":
        from .data.fundamentals import get_fundamental_metrics
        from .data.macro import get_macro_context
        try:
            result = (get_fundamental_metrics(args.ticker, args.start, args.end, args.as_of)
                      if args.ticker else get_macro_context(args.series, args.start, args.end, args.as_of))
        except ValueError as exc:
            parser.error(str(exc))
        print(result.model_dump_json(indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
