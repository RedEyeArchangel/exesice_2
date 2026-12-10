"""The HTTP routes offline: which outcomes fail, are retried, or stop the call."""

from pathlib import Path
from typing import Any

import pytest
import requests

from token_viewer.humaneval.generate import Report, generate
from token_viewer.humaneval.registry import Experiment, get_experiment
from token_viewer.humaneval.store import read_answer, read_json

BACKEND = Path(__file__).parent.parent
DOWNLOADS = BACKEND / "downloads"
TASKS = [f"HumanEval/{n}" for n in range(3)]

pytestmark = pytest.mark.skipif(
    not (DOWNLOADS / "HumanEvalPlus.jsonl.gz").exists(),
    reason="downloads/ not filled",
)


class FakeResponse:
    """Just what send_http reads of a requests.Response."""

    def __init__(
        self, status: int, body: object, headers: dict[str, str] | None = None
    ) -> None:
        """Hold a status, a JSON body and headers."""
        self.status_code = status
        self._body = body
        self.text = str(body)
        self.headers = headers or {}

    def json(self) -> object:
        """Return the body, as Response.json() does."""
        return self._body


def chat(content: str | None, finish: str = "stop") -> dict[str, Any]:
    message = {"role": "assistant", "content": content}
    return {"model": "m", "choices": [{"message": message, "finish_reason": finish}]}


OK = FakeResponse(200, chat("```python\ndef f(): pass\n```"))


@pytest.fixture
def nemotron(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Experiment:
    monkeypatch.chdir(BACKEND)
    monkeypatch.setattr(
        "token_viewer.humaneval.generate.read_key", lambda _route: "test-key"
    )
    return get_experiment("nemotron-nvidia-build-greedy")


Answer = FakeResponse | Exception


def run_with(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exp: Experiment,
    *answers: Answer,
) -> tuple[Report, list[dict[str, Any]]]:
    """Run generate with requests.post answering from this list, in order."""
    queue = list(answers)
    sent: list[dict[str, Any]] = []

    def post(url: str, **kwargs: dict[str, Any]) -> FakeResponse:
        sent.append(kwargs["json"])
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr("token_viewer.humaneval.routes.requests.post", post)
    report = generate(exp, TASKS, runs=tmp_path, downloads=DOWNLOADS)
    return report, sent


@pytest.mark.parametrize(
    "failure",
    [
        FakeResponse(500, {"error": "boom"}),
        FakeResponse(202, {}),
        FakeResponse(200, {"error": {"message": "overloaded"}}),
        FakeResponse(200, {"choices": [{"error": {"message": "x"}}]}),
        requests.Timeout("read timed out"),
    ],
)
def test_failure_is_recorded_and_retried_next_call(
    nemotron: Experiment,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Answer,
) -> None:
    report, _ = run_with(monkeypatch, tmp_path, nemotron, failure, OK, OK)
    assert (report.requested, report.failed) == (3, 1)
    run_dir = tmp_path / report.run_id
    record = read_answer(run_dir, "HumanEval/0")
    assert record is not None
    assert record["final"]["status"] == "error"

    again, _ = run_with(monkeypatch, tmp_path, nemotron, OK)
    assert (again.requested, again.reused) == (1, 2)
    record = read_answer(run_dir, "HumanEval/0")
    assert record is not None
    assert [a["status"] for a in record["attempts"]] == ["failed", "answered"]
    assert record["final"]["status"] == "ok"


def test_429_stops_the_call(
    nemotron: Experiment, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limited = FakeResponse(429, {"error": "slow down"}, {"Retry-After": "30"})
    report, sent = run_with(monkeypatch, tmp_path, nemotron, limited)
    assert len(sent) == 1
    assert report.stopped == "HTTP 429 on HumanEval/0: retry after 30"


def test_length_and_empty_are_answers_not_retried(
    nemotron: Experiment, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cut = FakeResponse(200, chat("```python\ndef f(", "length"))
    empty = FakeResponse(200, chat(None))
    report, _ = run_with(monkeypatch, tmp_path, nemotron, cut, empty, OK)
    run = read_json(tmp_path / report.run_id / "run.json")
    assert run["tasks"]["status"]["length"] == 1
    assert run["tasks"]["status"]["empty"] == 1

    again, sent = run_with(monkeypatch, tmp_path, nemotron)
    assert (again.requested, sent) == (0, [])


def test_request_switches_thinking_off_and_holds_no_key(
    nemotron: Experiment, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, sent = run_with(monkeypatch, tmp_path, nemotron, OK, OK, OK)
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent[0]["max_tokens"] == 2048
    stored = (tmp_path / report.run_id).rglob("*.json")
    assert not any("test-key" in p.read_text() for p in stored)
