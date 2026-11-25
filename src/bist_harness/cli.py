"""Command-line entry point; research commands arrive in later milestones."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bist-harness",
        description="BIST educational financial research harness (initial setup).",
    )
    commands = parser.add_subparsers(dest="command")
    dataset = commands.add_parser("sft-pilot", help="Build the time-split SFT review pilot")
    dataset.add_argument("--output", type=Path, default=Path("data/sft/pilot-v1"))
    context = commands.add_parser("context", help="Query dated KAP events or approved speech")
    context.add_argument("kind", choices=["news", "speech"])
    context.add_argument("key", help="Ticker/topic or approved speech source ID")
    context.add_argument("--as-of", required=True)
    context.add_argument("--registry", type=Path, default=Path("configs/approved_sources.yaml"))
    stt = commands.add_parser("transcribe", help="Transcribe a local clip to segment JSON on CPU")
    stt.add_argument("clip", type=Path)
    stt.add_argument("output", type=Path)
    stt.add_argument("--language", default="tr")
    stt.add_argument("--offset", type=float, default=0)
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
    technical = commands.add_parser("technical-events", help="Build the daily reversal-event table")
    technical.add_argument("--ticker", default="ASELS.IS")
    technical.add_argument("--start", default="2024-01-01")
    technical.add_argument("--as-of", default="2026-09-10")
    technical.add_argument("--output", type=Path)
    research = commands.add_parser("research", help="Run a dated research scenario")
    research.add_argument("scenario", choices=["sector","calendar","technical","fundamental"])
    research.add_argument("--start")
    research.add_argument("--as-of")
    research.add_argument("--params", type=Path, help="JSON object overriding scenario parameters")
    research.add_argument("--output", type=Path)
    backtest = commands.add_parser("backtest", help="Run strategy, cost and forward-period comparisons")
    backtest.add_argument("--config", type=Path, default=Path("configs/backtest.yaml"))
    backtest.add_argument("--output", type=Path, default=Path("data/backtest"))
    args = parser.parse_args()
    if args.command == "sft-pilot":
        from .llm.pilot import build_pilot
        from .llm.review import review_sheet
        for split, path in build_pilot(args.output).items():
            print(f"{split}: {path}")
        print(review_sheet(args.output))
        return
    if args.command == "context":
        from .context.news import get_news_events
        from .context.speech import get_speech_features
        query = get_news_events if args.kind == "news" else get_speech_features
        try:
            print(query(args.key, args.as_of, registry=args.registry).model_dump_json(indent=2))
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if args.command == "transcribe":
        import json
        from .context.speech import transcribe_clip
        try:
            segments = transcribe_clip(args.clip, args.offset, args.language)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
        except (ImportError, ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if args.command == "backtest":
        from .backtest.runner import run_suite
        run_suite(args.config, args.output)
        print(args.output / "summary.json")
        return
    if args.command == "research":
        from .analytics.research import run_research
        import json
        request = {}
        if args.params:
            try:
                request = json.loads(args.params.read_text(encoding="utf-8"))
                if not isinstance(request, dict):
                    raise ValueError("expected a JSON object")
            except (ValueError, OSError) as exc:
                parser.error(str(exc))
        request.update({k:v for k,v in {"start":args.start,"as_of":args.as_of}.items() if v})
        result = run_research(args.scenario, request)
        output = result.model_dump_json(indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output)
        raise SystemExit(int(result.status == "ERROR"))
    if args.command == "technical-events":
        from .analytics.audit import run
        output = args.output or Path("data/technical") / f"{args.ticker}_{args.start}_{args.as_of}"
        try:
            report = run(args.ticker, args.start, args.as_of, output)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"{report['events']} events; {output / 'summary.json'}")
        return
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
