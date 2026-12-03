"""Command line entry point: ``gizirag <stage> [options]``.

Typical order:
  validate -> retrieve -> sensitivity -> generate -> evaluate -> judge -> ragas
  -> human-sheet / human-agreement -> statistics -> benchmark
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import load_config


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gizirag", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--root", default=".", help="folder that relative config paths start from")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="stage", required=True)

    sub.add_parser("validate", help="check corpus, dataset and gold chunks")
    p = sub.add_parser("retrieve", help="rank the chunks of every question (R0-R2, R7)")
    p.add_argument("--methods", nargs="+", default=["bm25", "dense"], choices=["bm25", "dense"])
    sub.add_parser("sensitivity", help="BM25 parameter grid and statistics scope (R3, R6)")

    p = sub.add_parser("generate", help="generate answers for S0-S3 (J1)")
    p.add_argument("--tag", default="main")
    p.add_argument("--pilot-docs", type=int, default=None, help="only the first N documents")
    p.add_argument("--dry-run", action="store_true", help="print the job plan and exit")
    p.add_argument("--model", default=None, help="override generation.generator.model")
    p.add_argument("--effort", default=None, help="override generation.generator.effort")
    p.add_argument(
        "--live", action="store_true", help="send requests one by one instead of as a batch"
    )
    p.add_argument(
        "--scenarios", nargs="+", default=None, help="override generation.scenarios (e.g. S0B)"
    )

    p = sub.add_parser("evaluate", help="Exact Match, F1 and BERTScore (J2, J3)")
    p.add_argument("--tag", default="main")
    p.add_argument("--no-bertscore", action="store_true")
    p = sub.add_parser("judge", help="LLM-as-judge (J5)")
    p.add_argument("--tag", default="main")
    p.add_argument("--model", default=None, help="second judge for a cross-check (own file)")
    for name, text in (
        ("ragas", "RAGAS metrics (J4)"),
        ("statistics", "significance tests (R4, J7)"),
    ):
        sub.add_parser(name, help=text).add_argument("--tag", default="main")

    p = sub.add_parser("human-sheet", help="blind sample for manual validation (J6)")
    p.add_argument("--tag", default="main")
    p = sub.add_parser("human-agreement", help="Spearman between human and judge scores (J6)")
    p.add_argument("--tag", default="main")
    p.add_argument("--exclude", nargs="*", default=[], help="sheet items to leave out, e.g. V006")
    p.add_argument("--sheet", default=None, help="scored sheet (default: the generated sheet)")

    p = sub.add_parser("benchmark", help="computational performance (K1-K4)")
    p.add_argument("--methods", nargs="+", default=["bm25", "dense"], choices=["bm25", "dense"])
    p.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"])
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--tag", default="main", help="writes benchmark_<tag>.json unless main")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    from . import pipeline as pl

    cfg = load_config(args.config, root=args.root)
    ws = pl.load_workspace(cfg)

    if args.stage == "validate":
        _print(pl.stage_validate(ws))
    elif args.stage == "retrieve":
        _print(pl.stage_retrieve(ws, args.methods))
    elif args.stage == "sensitivity":
        print(pl.stage_bm25_sensitivity(ws).to_string(index=False))
    elif args.stage == "generate":
        _print(
            pl.stage_generate(
                ws,
                args.tag,
                args.pilot_docs,
                args.dry_run,
                model=args.model,
                effort=args.effort,
                live=args.live,
                scenarios=args.scenarios,
            )
        )
    elif args.stage == "evaluate":
        frame = pl.stage_evaluate(ws, args.tag, with_bertscore=not args.no_bertscore)
        metrics = [c for c in frame.columns if c in ("em", "f1") or c.startswith("bertscore")]
        print(
            frame[frame["repeat"] == 0]
            .groupby(["scenario", "k"])[metrics]
            .mean()
            .round(4)
            .to_string()
        )
    elif args.stage == "judge":
        _print(pl.stage_judge(ws, args.tag, args.model))
    elif args.stage == "ragas":
        _print(pl.stage_ragas(ws, args.tag))
    elif args.stage in {"human-sheet", "human-agreement"}:
        from .io import read_jsonl, write_json
        from .judge.human_validation import agreement, make_blind_sheet

        sheet = cfg.output("human_validation", f"sheet_{args.tag}.csv")
        key = cfg.output("human_validation", f"key_{args.tag}.csv")
        if args.stage == "human-sheet":
            n = make_blind_sheet(
                pl.load_answers(ws, args.tag),
                ws.items_by_qid,
                cfg.evaluation.human_per_question_type,
                cfg.seed,
                sheet,
                key,
            )
            _print({"items": n, "sheet": sheet, "hidden_key": key})
        else:
            judged = {
                r["key"]: r["score"]
                for r in read_jsonl(cfg.output("evaluation", f"judge_{args.tag}.jsonl"))
            }
            scored = Path(args.sheet) if args.sheet else sheet
            result = agreement(
                scored, key, judged, cfg.statistics.bootstrap, cfg.seed, set(args.exclude)
            )
            result["sheet"] = scored.name
            suffix = "".join(f"_excl_{item}" for item in sorted(args.exclude))
            write_json(cfg.output("human_validation", f"agreement_{args.tag}{suffix}.json"), result)
            _print(result)
    elif args.stage == "statistics":
        result = pl.stage_statistics(ws, args.tag)
        _print(
            {k: v for k, v in result.items() if k != "answers"}
            | {"answers": "see outputs/statistics" if "answers" in result else "not available"}
        )
    elif args.stage == "benchmark":
        _print(pl.stage_benchmark(ws, args.methods, args.device, args.repeats, args.tag))
    return 0


if __name__ == "__main__":
    sys.exit(main())
