"""Import a run from EvalPlus's own layout: a zip of bare programs.

<top>/args.txt                 the generation's settings, a printed Namespace
<top>/HumanEval_<n>/0.py       one program per task, bare code, no request

The zip is read in memory, never extracted; args.txt is read as text, never
evaluated. Nothing of the requests was recorded, and the records say so:
request null, no attempts, null for everything the archive does not hold.
"""

import re
import zipfile
from pathlib import Path
from typing import Any

from token_viewer.humaneval.dataset import DOWNLOADS, checked_path, pinned
from token_viewer.humaneval.generate import TOOL
from token_viewer.humaneval.store import (
    RUNS,
    answer_path,
    identity,
    now,
    read_answers,
    read_json,
    task_counts,
    write_json,
)

TOTAL_TASKS = 164
# The run folder may sit deeper: JawTitan/EvalPlus/humaneval/<run>/ in two of
# the three archives of release v0.1.0.
_PROGRAM = re.compile(r"^(?P<root>(?:[^/]+/)*?)HumanEval_(?P<n>\d+)/0\.py$")
_ARG = re.compile(r"(\w+)=('[^']*'|[^,()]+)")


def parse_args_txt(text: str) -> dict[str, Any]:
    """Namespace(model='gpt-4', temperature=0.0, greedy=True) -> a dict."""
    args: dict[str, Any] = {}
    for name, raw in _ARG.findall(text):
        value = raw.strip()
        if value.startswith("'"):
            args[name] = value[1:-1]
        elif value in ("True", "False", "None"):
            args[name] = {"True": True, "False": False, "None": None}[value]
        else:
            try:
                args[name] = int(value)
            except ValueError:
                try:
                    args[name] = float(value)
                except ValueError:
                    args[name] = value
    return args


def imported_answer(task_id: str, program: str) -> dict[str, Any]:
    """An answer as the archive holds it: the program as content, little else."""
    return {
        "task_id": task_id,
        "prompt_sha256": None,  # the archive does not say which prompt it saw
        "request": None,
        "attempts": [],
        "final": {
            "status": "ok" if program.strip() else "empty",
            "content": program,
            "reasoning": None,
            "reasoning_field": None,
            "finish_reason": None,
            "usage": None,
            "reported_model": None,
            "reported_provider": None,
        },
    }


def import_archive(
    file: str, runs: Path = RUNS, downloads: Path = DOWNLOADS
) -> tuple[str, int, int]:
    """Import a pinned archive; return the run id, answers added and reused."""
    path = checked_path(file, downloads)  # size and SHA-256 before reading
    entry = pinned(file)
    with zipfile.ZipFile(path) as z:
        matches = [(m, name) for name in z.namelist() if (m := _PROGRAM.match(name))]
        roots = {m["root"] for m, _ in matches}
        if len(roots) != 1:
            raise ValueError(f"{file}: expected one run folder, found {sorted(roots)}")
        root = roots.pop()  # such as "gpt-4_temp_0.0/"
        top = root.rstrip("/").rsplit("/", 1)[-1]
        programs = {int(m["n"]): z.read(name).decode("utf-8") for m, name in matches}
        # code-llama-7b's archive holds no args.txt: then nothing is declared.
        args_name = f"{root}args.txt"
        args = (
            parse_args_txt(z.read(args_name).decode("utf-8"))
            if args_name in z.namelist()
            else {}
        )

    gen_id = identity(
        {"source": "imported", "archive_sha256": entry["sha256"], "args": args}
    )
    run_dir = runs / f"{top}-{gen_id['short']}"
    added = reused = 0
    for n in sorted(programs):
        task_id = f"HumanEval/{n}"
        target = answer_path(run_dir, task_id)
        if target.exists():
            reused += 1
            continue
        write_json(target, imported_answer(task_id, programs[n]))
        added += 1

    run_path = run_dir / "run.json"
    created = read_json(run_path)["created"] if run_path.exists() else now()
    write_json(
        run_path,
        {
            "format": "eaas-humaneval-run",
            "version": 1,
            "run_id": run_dir.name,
            "source": "imported",
            "created": created,
            "updated": now(),
            "experiment": top,
            "generation_identity": gen_id,
            # args.txt names only dataset='humaneval': not which file or release.
            "dataset": {
                "name": args.get("dataset", "humaneval"),
                "release": None,
                "file": None,
                "sha256": None,
            },
            "tasks": task_counts(read_answers(run_dir), TOTAL_TASKS),
            "provenance": {
                "declared": {
                    "archive": {
                        k: entry.get(k)
                        for k in ("release", "page", "file", "sha256", "license")
                    },
                    "args": args,
                },
                # The archive holds no response: no provider or model reported.
                "measured": {"reported": [], "mixed": False},
            },
            "tool": TOOL,
        },
    )
    return run_dir.name, added, reused
