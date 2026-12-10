"""Generate: one answer per task, stored; a stored answer is never requested again."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from token_viewer.humaneval.dataset import (
    DOWNLOADS,
    TASKS_FILE,
    load_tasks,
    pinned,
    sha256_hex,
)
from token_viewer.humaneval.registry import Experiment, build_messages
from token_viewer.humaneval.routes import (
    URLS,
    read_key,
    send_echo,
    send_http,
    thinking_fields,
)
from token_viewer.humaneval.store import (
    RUNS,
    answer_path,
    identity,
    measured_provenance,
    now,
    read_answer,
    read_answers,
    read_json,
    task_counts,
    write_json,
)

TOOL = {"name": "token-viewer humaneval", "version": "0.1.0"}
FAILED_FINAL: dict[str, Any] = {
    "status": "error",
    "content": None,
    "reasoning": None,
    "reasoning_field": None,
    "finish_reason": None,
    "usage": None,
    "reported_model": None,
    "reported_provider": None,
}


@dataclass
class Report:
    """What one generate call did."""

    run_id: str
    requested: int = 0
    reused: int = 0
    failed: int = 0
    stopped: str | None = None  # why the call stopped early, after a 429


def generation_identity(experiment: Experiment) -> dict[str, Any]:
    """Everything that decides the answers; price and declared stay out."""
    return identity(
        {
            "route": experiment.route,
            "model": experiment.model,
            "routing": experiment.routing,
            "thinking": experiment.thinking,
            "prompt_template": experiment.prompt_template,
            "sampling": experiment.sampling,
            "dataset_sha256": pinned(TASKS_FILE)["sha256"],
        }
    )


def build_request(experiment: Experiment, prompt: str) -> dict[str, Any]:
    """The body as sent: model, messages and exactly the registry's sampling."""
    return {
        "model": experiment.model,
        "messages": build_messages(experiment, prompt),
        **experiment.sampling,
        **thinking_fields(experiment),
        **({"provider": experiment.routing} if experiment.routing else {}),
    }


def final_from_response(response: dict[str, Any]) -> dict[str, Any]:
    """Read a chat completion body into the record's `final` (HUMANEVAL.md, 5)."""
    choice = response["choices"][0]
    message = choice.get("message") or {}
    content = message.get("content")
    finish = choice.get("finish_reason")
    if finish == "length":
        status = "length"
    elif not content:
        status = "empty"
    else:
        status = "ok"
    field = next(
        (f for f in ("reasoning_content", "reasoning") if message.get(f)), None
    )
    return {
        "status": status,
        "content": content,
        "reasoning": message.get(field) if field else None,
        "reasoning_field": field,
        "finish_reason": finish,
        "usage": response.get("usage"),
        "reported_model": response.get("model"),
        "reported_provider": response.get("provider"),
    }


def generate(
    experiment: Experiment,
    task_ids: list[str] | None = None,
    runs: Path = RUNS,
    downloads: Path = DOWNLOADS,
    repeat: int | None = None,
) -> Report:
    """Store one answer per task; reuse every answer already stored.

    repeat: a deliberate repeat of the same identity, as a run of its own
    (run id ending in -r<repeat>): it bypasses the first run's answers, and
    reuses only its own, so an interrupted repeat continues too.
    """
    if experiment.route != "echo" and experiment.route not in URLS:
        raise ValueError(f"unknown route {experiment.route!r}")
    key = None if experiment.route == "echo" else read_key(experiment.route)
    gen_id = generation_identity(experiment)
    run_id = f"{experiment.name}-{gen_id['short']}"
    if repeat is not None:
        run_id += f"-r{repeat}"
    run_dir = runs / run_id
    report = Report(run_id)
    tasks = load_tasks(downloads)
    wanted = [t for t in tasks if task_ids is None or t["task_id"] in task_ids]

    write_run(run_dir, experiment, gen_id, tasks)
    for task in wanted:
        stored = read_answer(run_dir, task["task_id"])
        if stored is not None and stored["final"]["status"] != "error":
            report.reused += 1
            continue
        record = request_answer(experiment, task, stored, key)
        write_json(answer_path(run_dir, task["task_id"]), record)
        report.requested += 1
        last = record["attempts"][-1]
        if last["status"] == "failed":
            report.failed += 1
            if last["http_status"] == 429:
                # Spare the limit: stop, and say when to call again.
                wait = last["retry_after"] or "a while"
                report.stopped = f"HTTP 429 on {task['task_id']}: retry after {wait}"
                break
    write_run(run_dir, experiment, gen_id, tasks)
    return report


def request_answer(
    experiment: Experiment,
    task: dict[str, Any],
    stored: dict[str, Any] | None,
    key: str | None,
) -> dict[str, Any]:
    """Send one request; keep the earlier failed attempts of a stored record."""
    request = build_request(experiment, task["prompt"])
    attempts: list[dict[str, Any]] = stored["attempts"] if stored else []
    n = len(attempts) + 1
    if key is None:
        attempts.append(send_echo(task, n))
    else:
        attempts.append(send_http(experiment.route, request, key, n))
    last = attempts[-1]
    return {
        "task_id": task["task_id"],
        "prompt_sha256": sha256_hex(task["prompt"].encode("utf-8")),
        "request": request,
        "attempts": attempts,
        "final": dict(FAILED_FINAL)
        if last["status"] == "failed"
        else final_from_response(last["response"]),
    }


def write_run(
    run_dir: Path,
    experiment: Experiment,
    gen_id: dict[str, Any],
    tasks: list[dict[str, Any]],
) -> None:
    """Write run.json from the answers stored so far."""
    run_path = run_dir / "run.json"
    created = read_json(run_path)["created"] if run_path.exists() else now()
    answers = read_answers(run_dir)
    entry = pinned(TASKS_FILE)
    write_json(
        run_path,
        {
            "format": "eaas-humaneval-run",
            "version": 1,
            "run_id": run_dir.name,
            "source": "generated",
            "created": created,
            "updated": now(),
            "experiment": experiment.name,
            "generation_identity": gen_id,
            "dataset": {
                "name": "HumanEval+",
                "release": "v0.1.10",
                "file": entry["file"],
                "sha256": entry["sha256"],
            },
            "tasks": task_counts(answers, len(tasks)),
            "provenance": {
                "declared": experiment.declared or None,
                "measured": measured_provenance(answers),
            },
            "tool": TOOL,
        },
    )
