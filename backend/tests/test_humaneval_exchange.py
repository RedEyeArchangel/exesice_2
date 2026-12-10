"""Export and import in the exchange format; the key scan before export."""

from pathlib import Path
from typing import Any

import pytest

from token_viewer.humaneval.exchange import export_run, import_export, read_jsonl
from token_viewer.humaneval.store import read_answers, read_json, write_json

BACKEND = Path(__file__).parent.parent


def answer(
    n: int, status: str = "ok", content: str = "def f(): pass"
) -> dict[str, Any]:
    final = {"status": status, "content": content, "reported_model": "m"}
    return {"task_id": f"HumanEval/{n}", "attempts": [], "final": final}


def make_run(runs: Path, answers: list[dict[str, Any]]) -> Path:
    run_dir = runs / "r-1"
    write_json(
        run_dir / "run.json",
        {"format": "eaas-humaneval-run", "version": 1, "run_id": "r-1"},
    )
    for a in answers:
        write_json(run_dir / "answers" / f"{a['task_id'].split('/')[1]}.json", a)
    verdict = {"task_id": "HumanEval/0", "status": "passed", "cause": "passed"}
    write_json(run_dir / "verdicts" / "abc" / "verdict.json", {"short": "abc"})
    write_json(run_dir / "verdicts" / "abc" / "tasks" / "0.json", verdict)
    return run_dir


@pytest.fixture(autouse=True)
def no_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here: only the patterns are scanned


def test_round_trip(tmp_path: Path) -> None:
    make_run(tmp_path / "a", [answer(0), answer(2)])
    folder = export_run("r-1", tmp_path / "out", runs=tmp_path / "a")
    assert len(read_jsonl(folder / "answers.jsonl")) == 2
    assert len(read_jsonl(folder / "verdicts" / "abc" / "verdicts.jsonl")) == 1

    run_id, answers, verdicts = import_export(folder, runs=tmp_path / "b")
    assert (run_id, answers, verdicts) == ("r-1", 2, 1)
    assert read_answers(tmp_path / "b" / "r-1") == read_answers(tmp_path / "a" / "r-1")
    again = import_export(folder, runs=tmp_path / "b")
    assert again == ("r-1", 0, 0)


def test_import_keeps_stored_answers_but_fills_failures(tmp_path: Path) -> None:
    make_run(tmp_path / "a", [answer(0, content="theirs"), answer(1)])
    folder = export_run("r-1", tmp_path / "out", runs=tmp_path / "a")
    make_run(tmp_path / "b", [answer(0, content="mine"), answer(1, status="error")])

    _, added, _ = import_export(folder, runs=tmp_path / "b")
    assert added == 1
    mine = read_json(tmp_path / "b" / "r-1" / "answers" / "0.json")
    assert mine["final"]["content"] == "mine"
    filled = read_json(tmp_path / "b" / "r-1" / "answers" / "1.json")
    assert filled["final"]["status"] == "ok"


@pytest.mark.parametrize(
    "leak",
    ["nvapi-AbCdEfGh12345678", "sk-or-v1-0123456789ab", "Bearer abcdefgh12345"],
)
def test_export_refuses_a_key(tmp_path: Path, leak: str) -> None:
    make_run(tmp_path / "a", [answer(0, content=f"error: {leak}")])
    with pytest.raises(ValueError, match="not exported"):
        export_run("r-1", tmp_path / "out", runs=tmp_path / "a")
    assert not (tmp_path / "out").exists()


def test_export_refuses_the_home_folder(tmp_path: Path) -> None:
    make_run(tmp_path / "a", [answer(0, content=f"File {Path.home()}/x.py")])
    with pytest.raises(ValueError, match="home folder"):
        export_run("r-1", tmp_path / "out", runs=tmp_path / "a")
