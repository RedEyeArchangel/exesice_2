"""The store controller: an empty store, a real pairing, refused commands."""

from pathlib import Path
from typing import Any

import pytest

from token_viewer.humaneval.controller import CommandError
from token_viewer.humaneval.store import write_json
from token_viewer.humaneval.store_controller import StoreComparisonController

OK = {"ok": 0, "length": 0, "empty": 0, "error": 0, "missing": 0}


def make_run(runs: Path, name: str, source: str, verdicts: dict[int, str]) -> None:
    """A run whose tasks 0.. are answered and graded with base and plus."""
    run_dir = runs / name
    write_json(
        run_dir / "run.json",
        {
            "format": "eaas-humaneval-run",
            "version": 1,
            "run_id": name,
            "source": source,
            "experiment": name,
            "generation_identity": {
                "hash": name * 8,
                "short": name,
                "fields": {"route": "echo", "model": "m", "thinking": "off"},
            },
            "tasks": {"total": 3, "status": {**OK, "ok": len(verdicts)}},
            "provenance": {"declared": None, "measured": None},
        },
    )
    for n in verdicts:
        final: dict[str, Any] = {
            "status": "ok",
            "content": "def f(): pass",
            "reasoning": None,
            "reasoning_field": None,
            "finish_reason": None,
            "usage": None,
        }
        answer: dict[str, Any] = {
            "task_id": f"T/{n}",
            "prompt_sha256": None,
            "request": None,
            "attempts": [],
            "final": final,
        }
        write_json(run_dir / "answers" / f"{n}.json", answer)
    for oracle in ("base", "plus"):
        folder = run_dir / "verdicts" / oracle
        write_json(
            folder / "verdict.json", {"hash": oracle, "fields": {"oracle": oracle}}
        )
        for n, status in verdicts.items():
            write_json(
                folder / "tasks" / f"{n}.json",
                {
                    "task_id": f"T/{n}",
                    "code": "def f(): pass",
                    "status": status,
                    "cause": "passed" if status == "passed" else "assertion_failed",
                    "seconds": 0.1,
                    "detail": None,
                },
            )


@pytest.fixture(autouse=True)
def no_dataset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # no downloads/: task ids come from the answers


def test_an_empty_store_answers(tmp_path: Path) -> None:
    vm = StoreComparisonController(tmp_path / "runs").view_model()
    assert vm.experiments == []
    assert vm.tasks == []
    assert vm.notice is not None


def test_scores_count_only_shared_tasks(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_run(runs, "aaa", "generated", {0: "passed", 1: "failed", 2: "passed"})
    make_run(runs, "bbb", "imported", {0: "passed", 1: "passed"})
    vm = StoreComparisonController(runs).view_model()
    assert (vm.left.experiment, vm.right.experiment) == ("aaa", "bbb")
    base = vm.left.scores[0]
    assert (base.passed, base.denominator) == (1, 2)  # T/2 is not shared
    assert [row.shared for row in vm.tasks] == [True, True, False]


def test_unknown_keys_are_refused(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    make_run(runs, "aaa", "generated", {0: "passed"})
    controller = StoreComparisonController(runs)
    with pytest.raises(CommandError):
        controller.select_experiment("left", "nope")
    with pytest.raises(CommandError):
        controller.select_run("left", "nope")
    with pytest.raises(CommandError):
        controller.select_task("T/99")
    with pytest.raises(CommandError):
        controller.check("left")
    vm = controller.select_task("T/0")
    assert vm.task is not None
    assert vm.task.left.input is not None
    assert vm.task.left.input.note.startswith("Nothing recorded")


def test_status_says_what_is_partial(tmp_path: Path) -> None:
    from token_viewer.humaneval.comparison import status_lines

    runs = tmp_path / "runs"
    make_run(runs, "aaa", "generated", {0: "passed", 1: "failed"})
    lines = status_lines(runs, registry_names=["aaa", "other"])
    assert lines == [
        "aaa [generated]: answers partial 2/3, base complete, plus complete",
        "other [registry]: no run yet",
    ]
