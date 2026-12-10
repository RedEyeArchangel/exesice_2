"""Generate with the echo: reuse on a second call, continue after a stop."""

from pathlib import Path

import pytest

from token_viewer.humaneval.echo import echo_completion
from token_viewer.humaneval.generate import generate
from token_viewer.humaneval.registry import Experiment, get_experiment
from token_viewer.humaneval.store import read_answers, read_json

BACKEND = Path(__file__).parent.parent
DOWNLOADS = BACKEND / "downloads"
TARGET = "token_viewer.humaneval.routes.echo_completion"
TASKS = [f"HumanEval/{n}" for n in range(5)]

needs_data = pytest.mark.skipif(
    not (DOWNLOADS / "HumanEvalPlus.jsonl.gz").exists(),
    reason="downloads/ not filled",
)


@pytest.fixture
def echo(monkeypatch: pytest.MonkeyPatch) -> Experiment:
    monkeypatch.chdir(BACKEND)  # sources.toml is read relative to backend/
    return get_experiment("echo")


@needs_data
def test_second_call_requests_nothing(echo: Experiment, tmp_path: Path) -> None:
    first = generate(echo, TASKS, runs=tmp_path, downloads=DOWNLOADS)
    second = generate(echo, TASKS, runs=tmp_path, downloads=DOWNLOADS)
    assert (first.requested, first.reused) == (5, 0)
    assert (second.requested, second.reused) == (0, 5)
    run = read_json(tmp_path / first.run_id / "run.json")
    assert run["tasks"]["status"]["ok"] == 5
    assert run["tasks"]["status"]["missing"] == 164 - 5


@needs_data
def test_interrupted_call_continues(
    echo: Experiment, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def dies_after_two(prompt: str, solution: str) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls > 2:
            raise KeyboardInterrupt
        return echo_completion(prompt, solution)

    monkeypatch.setattr(TARGET, dies_after_two)
    with pytest.raises(KeyboardInterrupt):
        generate(echo, TASKS, runs=tmp_path, downloads=DOWNLOADS)
    monkeypatch.undo()
    monkeypatch.chdir(BACKEND)

    report = generate(echo, TASKS, runs=tmp_path, downloads=DOWNLOADS)
    assert (report.requested, report.reused) == (3, 2)
    assert len(read_answers(tmp_path / report.run_id)) == 5


@needs_data
def test_a_repeat_bypasses_reuse_as_a_run_of_its_own(
    echo: Experiment, tmp_path: Path
) -> None:
    first = generate(echo, TASKS, runs=tmp_path, downloads=DOWNLOADS)
    repeat = generate(echo, TASKS, runs=tmp_path, downloads=DOWNLOADS, repeat=2)
    assert repeat.run_id == f"{first.run_id}-r2"
    assert (repeat.requested, repeat.reused) == (5, 0)
    again = generate(echo, TASKS, runs=tmp_path, downloads=DOWNLOADS, repeat=2)
    assert (again.requested, again.reused) == (0, 5)
    same = read_json(tmp_path / repeat.run_id / "run.json")["generation_identity"]
    assert (
        same == read_json(tmp_path / first.run_id / "run.json")["generation_identity"]
    )
