"""python -m causaliv.suite run --usecase finance --text \"...\""""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="causaliv.suite", description="Comprehensive Causal AutoML suite")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run a built-in use case end-to-end")
    run_p.add_argument(
        "--usecase",
        choices=["finance", "marketing", "vision", "policy", "generic_iv"],
        default="finance",
    )
    run_p.add_argument("--text", default=None, help="Intent hint for hybrid rotator")
    run_p.add_argument("--json", action="store_true", help="Print JSON instead of markdown")
    run_p.add_argument("--slm", action="store_true", help="Prefer SLM registry annotation if available")

    sub.add_parser("info", help="Show package methods")

    search_p = sub.add_parser(
        "search",
        help="Begin causality search via causalsearch (question → DAG / evidence / estimand)",
    )
    search_p.add_argument("question", help="Natural-language causal question")
    search_p.add_argument("--network", action="store_true", help="Allow live web search")
    search_p.add_argument("--slm", action="store_true", help="Prefer SLM intent parse")
    search_p.add_argument("--json", action="store_true", help="Print JSON report")

    args = parser.parse_args(argv)

    if args.cmd == "info":
        from causaliv import __version__
        from causaliv.loop import IVCausalSuite

        print(json.dumps({"version": __version__, **IVCausalSuite().info()}, indent=2))
        return 0

    if args.cmd == "run":
        from causaliv.usecases import run_usecase

        result = run_usecase(args.usecase, text=args.text, prefer_slm=args.slm)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2, default=str))
        else:
            print(result.to_markdown())
            print("\n--- insights ---")
            print(result.insights.to_markdown())
        return 0 if result.ok else 1

    if args.cmd == "search":
        from causaliv.suite import begin_causality_search

        report = begin_causality_search(
            args.question,
            allow_network=args.network,
            prefer_slm=args.slm,
        )
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, default=str))
        else:
            print(report.to_markdown())
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
