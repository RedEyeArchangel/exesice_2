"""Grade: every stored answer of a run, with each oracle, under a verdict identity.

runs/<run_id>/verdicts/<short>/verdict.json     the verdict identity in full
runs/<run_id>/verdicts/<short>/tasks/<n>.json   one verdict per task

A verdict on disk is never computed again; a new extractor, runner or time
limit is a new identity, so it grades again without generating again.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from token_viewer.humaneval.dataset import DOWNLOADS, load_tasks, pinned, sha256_hex
from token_viewer.humaneval.extract import EXTRACTOR_VERSION, extract_code
from token_viewer.humaneval.runner import (
    RUNNER_VERSION,
    TIME_LIMIT_SECONDS,
    run_one,
    runner_versions,
)
from token_viewer.humaneval.store import (
    RUNS,
    identity,
    read_answers,
    read_json,
    task_number,
    write_json,
)

# Which file's `test` field is which oracle (HUMANEVAL.md, section 10).
ORACLE_FILES = {
    "base": "HumanEvalPlus.jsonl.gz",  # HumanEval's original check()
    "plus": "HumanEvalPlus-OriginFmt.jsonl.gz",  # base and plus inputs
}
# Tests not valid for a task: graded "excluded", outside every denominator.
EXCLUDED: dict[str, dict[str, str]] = {
    "base": {},
    "plus": {
        # The test unpacks the returned root as if it were the coefficients,
        # _poly(*candidate(*inp), inp): even the reference solution fails it.
        "HumanEval/32": "plus test calls _poly(*candidate(*inp), inp): invalid",
    },
}
NOT_GRADED = ("error", "missing")


@dataclass
class Score:
    """One oracle's count over a run."""

    oracle: str
    short: str
    passed: int = 0
    graded: int = 0
    excluded: int = 0
    reused: int = 0

    def __str__(self) -> str:
        """pass@1 with its denominator."""
        share = 100 * self.passed / self.graded if self.graded else 0.0
        return (
            f"{self.oracle}: {self.passed}/{self.graded} = {share:.1f} % pass@1"
            f" ({self.excluded} excluded, {self.reused} reused) [{self.short}]"
        )


def find_run(name: str, runs: Path = RUNS) -> Path:
    """A run by its id, or by a prefix that names exactly one run."""
    matches = [p for p in runs.glob(f"{name}*") if (p / "run.json").exists()]
    exact = [p for p in matches if p.name == name]
    if exact or len(matches) == 1:
        return (exact or matches)[0]
    known = ", ".join(sorted(p.name for p in runs.glob("*")))
    raise KeyError(f"no single run for {name!r}; runs: {known}")


def verdict_identity(run: dict[str, Any], oracle: str) -> dict[str, Any]:
    """Everything that decides a verdict, on top of the answers."""
    file = ORACLE_FILES[oracle]
    return identity(
        {
            "generation_identity": run["generation_identity"]["hash"],
            "oracle": oracle,
            "tests_sha256": sha256_hex(f"{pinned(file)['sha256']}:test".encode()),
            "excluded": sorted(EXCLUDED[oracle]),
            "extractor": EXTRACTOR_VERSION,
            "runner": RUNNER_VERSION,
            "time_limit_seconds": TIME_LIMIT_SECONDS,
            "runner_environment": runner_versions(),
        }
    )


def verdict(
    answer: dict[str, Any], task: dict[str, Any], test: str, oracle: str
) -> dict[str, Any]:
    """Grade one answer with one oracle."""
    final = answer["final"]
    code = extract_code(final["content"], task["entry_point"])
    record: dict[str, Any] = {
        "task_id": answer["task_id"],
        "code_sha256": sha256_hex(code.encode("utf-8")) if code is not None else None,
        "code": code,
        "seconds": 0.0,
        "detail": None,
    }
    if answer["task_id"] in EXCLUDED[oracle]:
        cause, detail = "excluded", EXCLUDED[oracle][answer["task_id"]]
    elif code is None:
        cause = "cut_off" if final["status"] == "length" else "no_code"
        detail = None
    else:
        cause, detail, seconds = run_one(
            task["prompt"], code, test, task["entry_point"]
        )
        record["seconds"] = round(seconds, 3)
    status = {"passed": "passed", "excluded": "excluded"}.get(cause, "failed")
    return {**record, "status": status, "cause": cause, "detail": detail}


def grade_task(
    folder: Path, tasks: dict[str, dict[str, Any]], oracle: str, answer: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Return a task's verdict, and whether it was already on disk."""
    path = folder / "tasks" / f"{task_number(answer['task_id'])}.json"
    if path.exists():
        return read_json(path), True
    task = tasks[answer["task_id"]]
    result = verdict(answer, task, task["test"], oracle)
    write_json(path, result)
    return result, False


def grade(
    run_name: str,
    oracles: tuple[str, ...] = ("base", "plus"),
    runs: Path = RUNS,
    downloads: Path = DOWNLOADS,
) -> list[Score]:
    """Grade every gradable answer of a run; reuse every verdict on disk."""
    run_dir = find_run(run_name, runs)
    run = read_json(run_dir / "run.json")
    answers = [
        a for a in read_answers(run_dir) if a["final"]["status"] not in NOT_GRADED
    ]
    scores = []
    for oracle in oracles:
        tasks = {t["task_id"]: t for t in load_tasks(downloads, ORACLE_FILES[oracle])}
        ident = verdict_identity(run, oracle)
        folder = run_dir / "verdicts" / ident["short"]
        write_json(
            folder / "verdict.json",
            {
                "format": "eaas-humaneval-verdicts",
                "version": 1,
                **ident,
            },
        )
        score = Score(oracle, ident["short"])

        # Threads only wait for child processes: the work runs in the children.
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
            for result, reused in pool.map(
                partial(grade_task, folder, tasks, oracle), answers
            ):
                score.reused += reused
                score.passed += result["status"] == "passed"
                score.graded += result["status"] in ("passed", "failed")
                score.excluded += result["status"] == "excluded"
        scores.append(score)
    return scores
