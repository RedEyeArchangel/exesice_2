"""The comparison's model: what the store holds, read fresh for every command.

Model side: imports no view, no FastAPI. The controller asks this module what
the runs, answers and verdicts are; it never opens a store file itself.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from token_viewer.humaneval.dataset import DOWNLOADS, load_tasks, sha256_hex
from token_viewer.humaneval.store import RUNS, read_answers, read_json
from token_viewer.humaneval.vocabulary import Oracle

ORACLES: tuple[Oracle, ...] = ("base", "plus")
FINAL = ("ok", "length", "empty")  # an answer that can be graded


@dataclass
class Verdicts:
    """One verdict identity's verdicts of a run, by task."""

    identity: dict[str, Any]
    by_task: dict[str, dict[str, Any]]


@dataclass
class Run:
    """One stored run with its answers and its newest verdicts per oracle."""

    run_id: str
    meta: dict[str, Any]
    answers: dict[str, dict[str, Any]]
    verdicts: dict[str, Verdicts] = field(default_factory=dict)

    @property
    def answered(self) -> int:
        """Tasks with a final answer: status ok, length or empty."""
        return sum(a["final"]["status"] in FINAL for a in self.answers.values())

    def has_final(self, task_id: str) -> bool:
        """Whether this run holds a gradable answer for the task."""
        answer = self.answers.get(task_id)
        return answer is not None and answer["final"]["status"] in FINAL

    def answer_set(self) -> str:
        """A hash of every answer's content: equal runs, equal hash."""
        contents = sorted(
            (t, a["final"]["content"] or "") for t, a in self.answers.items()
        )
        return sha256_hex(repr(contents).encode("utf-8"))

    def prompt_set(self) -> str | None:
        """A hash of the prompts the answers were given for, None if unknown."""
        hashes = [a["prompt_sha256"] for a in self.answers.values()]
        if not hashes or None in hashes:
            return None
        return sha256_hex(",".join(sorted(hashes)).encode("utf-8"))


@dataclass
class Experiment:
    """All runs of one generation identity."""

    key: str  # the generation identity's short form
    name: str
    runs: list[Run]


def newest_verdicts(run_dir: Path) -> dict[str, Verdicts]:
    """Per oracle, the verdict identity written last: the current grading."""
    newest: dict[str, tuple[float, Path]] = {}
    for path in (run_dir / "verdicts").glob("*/verdict.json"):
        oracle = read_json(path)["fields"]["oracle"]
        mtime = path.stat().st_mtime
        if oracle not in newest or mtime > newest[oracle][0]:
            newest[oracle] = (mtime, path.parent)
    result = {}
    for oracle, (_, folder) in newest.items():
        by_task = {}
        for p in (folder / "tasks").glob("*.json"):
            v = read_json(p)
            by_task[v["task_id"]] = v
        result[oracle] = Verdicts(read_json(folder / "verdict.json"), by_task)
    return result


def read_experiments(runs: Path = RUNS) -> list[Experiment]:
    """Every run of the store, grouped by generation identity, sorted by name."""
    groups: dict[str, Experiment] = {}
    for run_path in sorted(runs.glob("*/run.json")):
        meta = read_json(run_path)
        run_dir = run_path.parent
        run = Run(
            run_id=meta["run_id"],
            meta=meta,
            answers={a["task_id"]: a for a in read_answers(run_dir)},
            verdicts=newest_verdicts(run_dir),
        )
        key = meta["generation_identity"]["short"]
        name = meta.get("experiment") or meta["run_id"]
        groups.setdefault(key, Experiment(key, name, [])).runs.append(run)
    return sorted(groups.values(), key=lambda e: e.name)


def read_tasks(downloads: Path = DOWNLOADS) -> dict[str, dict[str, Any]] | None:
    """The dataset's tasks by id, in order; None when it is not downloaded."""
    try:
        return {t["task_id"]: t for t in load_tasks(downloads)}
    except (FileNotFoundError, ValueError):
        return None


@dataclass
class SharedScore:
    """pass@1 of one side with one oracle, over the tasks both sides share."""

    passed: int
    denominator: int
    excluded: list[str]


def shared_score(mine: Run, other: Run, oracle: str) -> SharedScore:
    """Count over tasks both sides answered and both graded with this oracle."""
    mine_v = mine.verdicts.get(oracle)
    other_v = other.verdicts.get(oracle)
    passed = denominator = 0
    excluded: list[str] = []
    if mine_v is None or other_v is None:
        return SharedScore(0, 0, [])
    for task_id in mine.answers:
        if not (mine.has_final(task_id) and other.has_final(task_id)):
            continue
        a, b = mine_v.by_task.get(task_id), other_v.by_task.get(task_id)
        if a is None or b is None:
            continue
        if "excluded" in (a["status"], b["status"]):
            excluded.append(task_id)
            continue
        denominator += 1
        passed += a["status"] == "passed"
    return SharedScore(passed, denominator, sorted(excluded, key=_task_order))


def _task_order(task_id: str) -> int:
    """HumanEval/12 sorts after HumanEval/2."""
    return int(task_id.rsplit("/", 1)[1])


def status_lines(
    runs: Path = RUNS, registry_names: list[str] | None = None
) -> list[str]:
    """One line per run: answers and each oracle, complete, partial or missing."""

    def state(done: int, total: int) -> str:
        if done == 0:
            return "missing"
        return "complete" if done == total else f"partial {done}/{total}"

    lines = []
    seen = set()
    for experiment in read_experiments(runs):
        seen.add(experiment.name)
        for run in experiment.runs:
            total = int(run.meta["tasks"]["total"])
            failed = run.meta["tasks"]["status"].get("error", 0)
            gradable = [t for t in run.answers if run.has_final(t)]
            parts = [f"answers {state(run.answered, total)}"]
            if failed:
                parts.append(f"{failed} failed")
            for oracle in ORACLES:
                graded = run.verdicts.get(oracle)
                done = sum(t in graded.by_task for t in gradable) if graded else 0
                parts.append(f"{oracle} {state(done, len(gradable))}")
            lines.append(f"{run.run_id} [{run.meta['source']}]: " + ", ".join(parts))
    for name in registry_names or []:
        if name not in seen:
            lines.append(f"{name} [registry]: no run yet")
    return lines
