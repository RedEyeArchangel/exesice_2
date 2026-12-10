"""Terminal commands for the HumanEval stages: one subcommand per stage."""

import argparse
from pathlib import Path

from token_viewer.humaneval.archive import import_archive
from token_viewer.humaneval.comparison import status_lines
from token_viewer.humaneval.exchange import EXPORTS, export_run, import_export
from token_viewer.humaneval.generate import generate
from token_viewer.humaneval.grade import grade
from token_viewer.humaneval.registry import get_experiment, load_registry


def parse_tasks(spec: str | None) -> list[str] | None:
    """'0-4,10' -> HumanEval/0 ... HumanEval/4, HumanEval/10; None means all."""
    if spec is None:
        return None
    numbers: list[int] = []
    for part in spec.split(","):
        first, _, last = part.partition("-")
        numbers += range(int(first), int(last or first) + 1)
    return [f"HumanEval/{n}" for n in numbers]


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments and run one stage."""
    parser = argparse.ArgumentParser(prog="humaneval")
    sub = parser.add_subparsers(dest="stage", required=True)

    gen = sub.add_parser("generate", help="store one answer per task")
    gen.add_argument("experiment", help="a table name of registry.toml")
    gen.add_argument(
        "--tasks", help="task numbers, such as 0-19 or 0,5,7; all if left out"
    )

    gen.add_argument(
        "--repeat",
        type=int,
        help="a deliberate repeat: run number 2, 3, ... of the same identity",
    )

    grd = sub.add_parser("grade", help="grade a run's answers with both oracles")
    grd.add_argument("run", help="a run id, or a prefix such as the experiment name")

    exp = sub.add_parser("export", help="export a run in the exchange format")
    exp.add_argument("run", help="a run id, or a prefix such as the experiment name")
    exp.add_argument("--out", type=Path, default=EXPORTS, help="default: exports/")

    imp = sub.add_parser(
        "import", help="import an EvalPlus archive or an exported run folder"
    )
    imp.add_argument(
        "path",
        type=Path,
        help="a pinned zip in downloads/, such as gpt-4_temp_0.0.zip, "
        "or a folder holding run.json",
    )

    sub.add_parser("status", help="say what is complete, partial or missing")

    args = parser.parse_args(argv)
    if args.stage == "generate":
        r = generate(
            get_experiment(args.experiment),
            parse_tasks(args.tasks),
            repeat=args.repeat,
        )
        print(
            f"{r.run_id}: {r.requested} requested, {r.reused} reused, {r.failed} failed"
        )
        if r.stopped:
            print(f"stopped early: {r.stopped}")
    elif args.stage == "grade":
        for score in grade(args.run):
            print(score)
    elif args.stage == "export":
        print(f"exported to {export_run(args.run, args.out)}")
    elif args.stage == "import":
        if args.path.suffix == ".zip":
            run_id, added, reused = import_archive(args.path.name)
            print(f"{run_id}: {added} answers added, {reused} reused")
        elif (args.path / "run.json").exists():
            run_id, answers, verdicts = import_export(args.path)
            print(f"{run_id}: {answers} answers and {verdicts} verdicts added")
        else:
            raise SystemExit(f"{args.path}: neither a .zip nor a folder with run.json")
    elif args.stage == "status":
        for line in status_lines(registry_names=list(load_registry())):
            print(line)


if __name__ == "__main__":
    main()
