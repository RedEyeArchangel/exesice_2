"""The store: one folder per run, one file per task's answer.

runs/<run_id>/run.json             the description, exchange format fields
runs/<run_id>/answers/<n>.json     one answer record per task

One file per task: a process that dies loses at most the task it was on, and
the next call continues from the files that exist.
"""

import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from token_viewer.humaneval.dataset import sha256_hex

RUNS = Path("runs")  # commands run in backend/


def now() -> str:
    """Return the local time as ISO 8601 with its time zone."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def canonical_json(value: object) -> str:
    """Serialise as HUMANEVAL.md, section 7, asks for identity hashes."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def identity(fields: dict[str, Any]) -> dict[str, Any]:
    """Return an identity: its hash, short hash and the fields hashed."""
    digest = sha256_hex(canonical_json(fields).encode("utf-8"))
    return {"hash": digest, "short": digest[:12], "fields": fields}


def write_json(path: Path, value: object) -> None:
    """Write a file whole: to a temporary name first, then replace the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2))
        f.flush()
        os.fsync(f.fileno())  # else a crash can keep the rename but lose the data

    # On Windows, replace fails while a reader holds the target open: retry.
    # ponytail: 10 tries over ~1 s, raise the count if the back end reads slowly.
    for attempt in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1)


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file of the store: every one holds an object."""
    value: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return value


def task_number(task_id: str) -> int:
    """HumanEval/12 -> 12."""
    return int(task_id.rsplit("/", 1)[1])


def answer_path(run_dir: Path, task_id: str) -> Path:
    """Where a task's answer record lives in a run."""
    return run_dir / "answers" / f"{task_number(task_id)}.json"


def read_answer(run_dir: Path, task_id: str) -> dict[str, Any] | None:
    """Return a task's stored answer record, or None if it has none."""
    path = answer_path(run_dir, task_id)
    return read_json(path) if path.exists() else None


def read_answers(run_dir: Path) -> list[dict[str, Any]]:
    """Return every stored answer record of a run, in the dataset's order."""
    paths = sorted((run_dir / "answers").glob("*.json"), key=lambda p: int(p.stem))
    return [read_json(p) for p in paths]


def measured_provenance(answers: list[dict[str, Any]]) -> dict[str, Any]:
    """What the answers themselves reported: provider and model, with counts."""
    counts = Counter(
        (a["final"]["reported_provider"], a["final"]["reported_model"])
        for a in answers
        if a["final"]["reported_provider"] or a["final"]["reported_model"]
    )
    reported = [
        {"provider": provider, "model": model, "answers": n}
        for (provider, model), n in counts.most_common()
    ]
    return {"reported": reported, "mixed": len(reported) > 1}


STATUSES = ("ok", "length", "empty", "error", "missing")


def task_counts(answers: list[dict[str, Any]], total: int) -> dict[str, Any]:
    """run.json's `tasks`: total, answered, and a count per answer status."""
    counts = Counter(a["final"]["status"] for a in answers)
    counts["missing"] = total - sum(counts.values())
    return {
        "total": total,
        "answered": total - counts["missing"] - counts["error"],
        "status": {s: counts[s] for s in STATUSES},
    }
