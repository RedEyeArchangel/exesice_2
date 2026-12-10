"""The exchange format, version 1 (HUMANEVAL.md, section 7): export and import.

<run>/run.json
<run>/answers.jsonl              one line per task with an answer record
<run>/verdicts/<short>/verdict.json
<run>/verdicts/<short>/verdicts.jsonl

The store keeps one file per task; the format keeps one line per task. Export
and import only translate between the two.
"""

import getpass
import json
import re
import shutil
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from token_viewer.humaneval.grade import find_run
from token_viewer.humaneval.store import (
    RUNS,
    answer_path,
    read_answers,
    read_json,
    task_number,
    write_json,
)

EXPORTS = Path("exports")
FORMAT = ("eaas-humaneval-run", 1)
KEY_PATTERNS = [r"nvapi-[\w-]{8,}", r"sk-or-[\w-]{8,}", r"Bearer\s+\S{8,}"]


def jsonl(records: list[dict[str, Any]]) -> str:
    """One compact JSON object per line."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line."""
    lines = path.read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def leaks(text: str, env_file: Path = Path(".env")) -> list[str]:
    """What in a text looks like a key or names this machine: empty if clean."""
    found = [m.group()[:12] + "…" for p in KEY_PATTERNS for m in re.finditer(p, text)]
    keys = [v for v in dotenv_values(env_file).values() if v and len(v) >= 8]
    found += [f"the value of a key in {env_file}" for k in keys if k in text]
    if str(Path.home()) in text:
        found.append("your home folder")
    user = getpass.getuser()
    if len(user) >= 3 and re.search(rf"\b{re.escape(user)}\b", text):
        found.append(f"your user name {user!r}")
    return found


def export_run(run_name: str, out: Path = EXPORTS, runs: Path = RUNS) -> Path:
    """Write a run in the exchange format, after a scan for keys and paths."""
    run_dir = find_run(run_name, runs)
    run = read_json(run_dir / "run.json")
    if (run.get("format"), run.get("version")) != FORMAT:
        raise ValueError(f"{run_dir} is not a run of format version 1")
    files: dict[str, str] = {
        "run.json": json.dumps(run, ensure_ascii=False, indent=2) + "\n",
        "answers.jsonl": jsonl(read_answers(run_dir)),
    }
    for folder in sorted((run_dir / "verdicts").glob("*")):
        tasks = sorted((folder / "tasks").glob("*.json"), key=lambda p: int(p.stem))
        files[f"verdicts/{folder.name}/verdict.json"] = (
            folder / "verdict.json"
        ).read_text("utf-8")
        files[f"verdicts/{folder.name}/verdicts.jsonl"] = jsonl(
            [read_json(p) for p in tasks]
        )

    found = sorted({hit for text in files.values() for hit in leaks(text)})
    if found:
        raise ValueError(f"not exported, the run holds: {', '.join(found)}")

    target: Path = out / str(run["run_id"])
    if target.exists():
        shutil.rmtree(target)  # an export is rebuilt whole from the store
    for name, text in files.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
    return target


def import_export(folder: Path, runs: Path = RUNS) -> tuple[str, int, int]:
    """Bring an exported run into the store; keep what the store already has.

    Returns the run id, the answers added and the verdicts added.
    """
    run = read_json(folder / "run.json")
    if (run.get("format"), run.get("version")) != FORMAT:
        raise ValueError(f"{folder} is not an export of format version 1")
    run_dir = runs / run["run_id"]
    if not (run_dir / "run.json").exists():
        write_json(run_dir / "run.json", run)

    added_answers = 0
    for answer in read_jsonl(folder / "answers.jsonl"):
        path = answer_path(run_dir, answer["task_id"])
        stored = read_json(path) if path.exists() else None
        # A stored answer wins, unless it is a failure the export answered.
        if stored is None or (
            stored["final"]["status"] == "error"
            and answer["final"]["status"] != "error"
        ):
            write_json(path, answer)
            added_answers += 1

    added_verdicts = 0
    for vfolder in sorted((folder / "verdicts").glob("*")):
        target = run_dir / "verdicts" / vfolder.name
        if not (target / "verdict.json").exists():
            write_json(target / "verdict.json", read_json(vfolder / "verdict.json"))
        for v in read_jsonl(vfolder / "verdicts.jsonl"):
            path = target / "tasks" / f"{task_number(v['task_id'])}.json"
            if not path.exists():
                write_json(path, v)
                added_verdicts += 1
    return run["run_id"], added_answers, added_verdicts
