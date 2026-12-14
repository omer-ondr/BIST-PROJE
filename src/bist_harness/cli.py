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
    sft_v2 = commands.add_parser("sft-v2", help="Build multi-scenario BIST SFT dataset")
    sft_v2.add_argument("--output", type=Path, default=Path("data/sft/bist-v2"))
    exam_demo = commands.add_parser("exam-demo", help="Run the 5 sample exam questions with MCP tools")
    exam_demo.add_argument("--output", type=Path, default=Path("reports/exam_evaluation.json"))
    analyze = commands.add_parser("analyze", help="Run the 17-state agentic financial harness")
    analyze.add_argument("--id", required=True, dest="analysis_id")
    analyze.add_argument("--tickers", nargs="+", required=True)
    analyze.add_argument("--as-of", required=True)
    analyze.add_argument("--scenario", default="sector_laggard")
    analyze.add_argument("--start", default="2024-01-01")
    review_cmd = commands.add_parser("review", help="Record human review decision on a logged analysis")
    review_cmd.add_argument("analysis_id")
    review_cmd.add_argument("decision", choices=["ACCEPT", "MODIFY", "REJECT"])
    review_cmd.add_argument("--reason", required=True)
    replay_cmd = commands.add_parser("replay", help="Replay an analysis from episodic memory")
    replay_cmd.add_argument("analysis_id")
    replay_cmd.add_argument("--mode", choices=["recorded", "recompute"], default="recorded")
    exp_cmd = commands.add_parser("experiments", help="Run H-A..H-E and S-A..S-E experiment suite")
    exp_cmd.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    live_cmd = commands.add_parser("live-question", help="Answer a question with the fine-tuned model through the stateful agent")
    live_cmd.add_argument("--question", required=True, help="Natural language question (TR or EN), used verbatim")
    live_cmd.add_argument("--as-of", default="2026-11-30", help="Analysis cutoff (YYYY-MM-DD); data run through 30.11.2026")
    live_cmd.add_argument("--config", type=Path, default=Path("configs/inference.yaml"))
    live_cmd.add_argument("--base", action="store_true", help="Run the base model without the adapter (comparison)")
    live_cmd.add_argument("--temperature", type=float, default=0.0)
    live_cmd.add_argument("--seed", type=int, default=42)
    live_cmd.add_argument("--trace-dir", type=Path, default=Path("reports/traces"))
    live_cmd.add_argument("--analysis-id", default=None)
    rt_cmd = commands.add_parser("review-trace", help="HUMAN_REVIEW: record a decision for an agent trace")
    rt_cmd.add_argument("trace", type=Path)
    rt_cmd.add_argument("decision", choices=["ACCEPT", "MODIFY", "REJECT"])
    rt_cmd.add_argument("--reason", required=True)
    rt_cmd.add_argument("--reviewer", default="group")
    traces_cmd = commands.add_parser("generate-traces", help="Generate full LoRA execution traces for the 5 exam scenarios")
    traces_cmd.add_argument("--output", type=Path, default=Path("reports/scenario_traces.json"))
    traces_cmd.add_argument("--markdown", type=Path, default=Path("reports/scenario_traces.md"))
    traces_cmd.add_argument("--adapter-dir", type=Path, default=Path("artifacts/qwen-bist-v2"))
    sub_cmd = commands.add_parser("package-submission", help="Build unified RAG JSON and root submission.json manifest")
    sub_cmd.add_argument("--output", type=Path, default=Path("submission.json"))
    sub_cmd.add_argument("--rag-output", type=Path, default=Path("artifacts/rag_knowledge_base.json"))
    sub_cmd.add_argument("--traces", type=Path, default=Path("reports/scenario_traces.json"))
    args = parser.parse_args()
    if args.command == "package-submission":
        from .submission import build_rag_file, build_submission_manifest
        build_rag_file(args.rag_output)
        build_submission_manifest(output_path=args.output, traces_path=args.traces, rag_path=args.rag_output)
        print(f"packaged RAG -> {args.rag_output} and manifest -> {args.output}")
        return
    if args.command == "live-question":
        import json
        import yaml
        from .llm.agent import model_generate_fn, run_agent
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        gen = model_generate_fn(cfg, temperature=args.temperature, seed=args.seed, use_adapter=not args.base)
        res = run_agent(args.question, gen, as_of=args.as_of, trace_dir=args.trace_dir, analysis_id=args.analysis_id)
        print(json.dumps(res["output"], indent=2, ensure_ascii=False))
        return
    if args.command == "review-trace":
        import json
        from .llm.agent import review_trace
        print(json.dumps(review_trace(args.trace, args.decision, args.reason, args.reviewer), ensure_ascii=False, indent=2))
        return
    if args.command == "generate-traces":
        from .llm.live_runner import run_five_scenarios_with_model
        bundle = run_five_scenarios_with_model(args.output, args.markdown, adapter_dir=args.adapter_dir)
        print(f"generated {bundle['scenario_count']} scenario traces -> {args.output}")
        return
    if args.command == "sft-v2":
        from .llm.sft_builder import build_bist_v2_dataset
        for split, path in build_bist_v2_dataset(args.output).items():
            print(f"{split}: {path}")
        return
    if args.command == "exam-demo":
        from .llm.sft_builder import run_exam_questions
        rep = run_exam_questions(args.output)
        print(f"all_passed={rep['all_passed']} -> {args.output}")
        raise SystemExit(0 if rep["all_passed"] else 1)
    if args.command == "analyze":
        from .data.alignment import instant
        from .harness import run_analysis
        from .schemas import AnalysisRequest
        req = AnalysisRequest(analysis_id=args.analysis_id, tickers=args.tickers, as_of=instant(args.as_of),
                              scenario=args.scenario, config_hash="cli-v1")
        print(run_analysis(req, start_date=args.start).model_dump_json(indent=2))
        return
    if args.command == "review":
        import json
        from .harness import record_review
        print(json.dumps(record_review(args.analysis_id, args.decision, args.reason), ensure_ascii=False, indent=2))
        return
    if args.command == "replay":
        from .harness import replay_analysis
        print(replay_analysis(args.analysis_id, mode=args.mode).model_dump_json(indent=2))
        return
    if args.command == "experiments":
        from .harness.experiments import run_experiment_suite
        print(run_experiment_suite(args.config))
        return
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
