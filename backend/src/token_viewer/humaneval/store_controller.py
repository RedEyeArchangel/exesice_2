"""The comparison's controller on the real store.

It keeps each side's choice and the chosen task, reads the store again through
the model (comparison.py) on every command, and turns what it reads into the
view-models. It renders nothing, calls no provider and runs no model code.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from token_viewer.humaneval.comparison import (
    ORACLES,
    Experiment,
    Run,
    read_experiments,
    read_tasks,
    shared_score,
)
from token_viewer.humaneval.controller import CommandError, ComparisonController
from token_viewer.humaneval.dataset import shared_run_name
from token_viewer.humaneval.extract import extract_code
from token_viewer.humaneval.store import RUNS
from token_viewer.humaneval.view_models import (
    ComparisonViewModel,
    ExperimentOption,
    InputView,
    MessageView,
    OutputView,
    Provenance,
    ReportedCount,
    RunOption,
    Score,
    SentField,
    SideView,
    StoreView,
    TaskDetail,
    TaskRow,
    TaskSide,
    VerdictCell,
    VerdictView,
)
from token_viewer.humaneval.vocabulary import OWNER, RunState, Side, Thinking

# The fields that count as sampling and length (HUMANEVAL.md, section 3).
SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "seed",
    "max_tokens",
)
SIDES: tuple[Side, Side] = ("left", "right")


class StoreComparisonController(ComparisonController):
    """Compares two runs of the store, task by task."""

    def __init__(self, runs: Path = RUNS) -> None:
        """Remember where the store is; read nothing yet (api.py imports this)."""
        self._runs = runs
        self._experiment: dict[Side, str | None] = {"left": None, "right": None}
        self._run: dict[Side, str | None] = {"left": None, "right": None}
        self._task: str | None = None

    # The commands ----------------------------------------------------------

    def view_model(self) -> ComparisonViewModel:
        """Read the store and build what the page shows now."""
        experiments = read_experiments(self._runs)
        self._fill_defaults(experiments)
        tasks = read_tasks()
        runs = {side: self._chosen_run(experiments, side) for side in SIDES}
        task_ids = self._task_ids(tasks, runs)
        left, right = runs["left"], runs["right"]
        note = None
        if left and right and None in (left.prompt_set(), right.prompt_set()):
            note = (
                "One side recorded no prompts: its answers are paired with the "
                "other side's by task id."
            )
        return ComparisonViewModel(
            title="HumanEval+ comparison",
            notice=None
            if experiments
            else (
                "The store holds no run yet: start with "
                "uv run humaneval generate echo in backend."
            ),
            store=StoreView(path=str(self._runs.absolute()), read_at=_now()),
            experiments=[
                ExperimentOption(
                    key=e.key,
                    name=e.name,
                    runs=len(e.runs),
                    answered=max(r.answered for r in e.runs),
                    total=_total(e.runs[0]),
                )
                for e in experiments
            ],
            left=self._side("left", experiments, runs),
            right=self._side("right", experiments, runs),
            comparable=left is not None and right is not None,
            comparison_note=note,
            tasks=[self._row(t, runs) for t in task_ids],
            task=(
                self._detail(self._task, task_ids, tasks, runs)
                if self._task in task_ids
                else None
            ),
        )

    def select_experiment(self, side: Side, key: str) -> ComparisonViewModel:
        """Show an experiment on one side, with its newest run."""
        experiment = _find(read_experiments(self._runs), key)
        if experiment is None:
            raise CommandError(f"The store holds no experiment {key!r}.")
        self._experiment[side] = key
        self._run[side] = experiment.runs[-1].run_id
        return self.view_model()

    def select_run(self, side: Side, key: str) -> ComparisonViewModel:
        """Show another run of the side's experiment."""
        experiment = _find(read_experiments(self._runs), self._experiment[side])
        if experiment is None or key not in {r.run_id for r in experiment.runs}:
            raise CommandError(f"The experiment on the {side} has no run {key!r}.")
        self._run[side] = key
        return self.view_model()

    def select_task(self, task_id: str) -> ComparisonViewModel:
        """Show one task on both sides."""
        vm = self.view_model()
        if task_id not in {row.task_id for row in vm.tasks}:
            raise CommandError(f"There is no task {task_id!r}.")
        self._task = task_id
        return self.view_model()

    def check(self, side: Side) -> ComparisonViewModel:
        """Not built: the menu item Check was not chosen."""
        raise CommandError(
            "Check is not built: it belongs to the menu item Check, "
            "which this group did not choose."
        )

    # Choosing --------------------------------------------------------------

    def _fill_defaults(self, experiments: list[Experiment]) -> None:
        """Generated run on the left, imported on the right, when unchosen."""
        if not experiments:
            return

        def first(source: str) -> Experiment:
            matches = [e for e in experiments if e.runs[0].meta["source"] == source]
            # Left: a real model before the echo. Right: the shared run first.
            shared = shared_run_name()
            matches.sort(
                key=lambda e: (
                    e.runs[0].meta.get("experiment") == "echo",
                    e.runs[0].meta.get("experiment") != shared,
                )
            )
            return (matches or experiments)[0]

        defaults: tuple[tuple[Side, str], ...] = (
            ("left", "generated"),
            ("right", "imported"),
        )
        for side, source in defaults:
            if _find(experiments, self._experiment[side]) is None:
                chosen = first(source)
                self._experiment[side] = chosen.key
                self._run[side] = chosen.runs[-1].run_id

    def _chosen_run(self, experiments: list[Experiment], side: Side) -> Run | None:
        """The run a side shows, or None."""
        experiment = _find(experiments, self._experiment[side])
        if experiment is None:
            return None
        for run in experiment.runs:
            if run.run_id == self._run[side]:
                return run
        return experiment.runs[-1]

    # Building the view-models ----------------------------------------------

    def _side(
        self,
        side: Side,
        experiments: list[Experiment],
        runs: dict[Side, Run | None],
    ) -> SideView:
        """One side: its runs, provenance, scores and notices."""
        experiment = _find(experiments, self._experiment[side])
        run = runs[side]
        if experiment is None or run is None:
            return SideView(
                side=side,
                experiment=None,
                run=None,
                runs=[],
                provenance=None,
                scores=[],
                truncated=0,
                notices=[],
            )
        other = runs["right" if side == "left" else "left"]
        scores = []
        for oracle in ORACLES:
            graded = run.verdicts.get(oracle)
            s = shared_score(run, other, oracle) if other else None
            scores.append(
                Score(
                    oracle=oracle,
                    passed=s.passed if s else 0,
                    denominator=s.denominator if s else 0,
                    pass_at_1=s.passed / s.denominator if s and s.denominator else None,
                    excluded=s.excluded if s else [],
                    verdict_identity=graded.identity["hash"] if graded else None,
                )
            )
        return SideView(
            side=side,
            experiment=experiment.key,
            run=run.run_id,
            runs=[
                RunOption(
                    key=r.run_id,
                    label=f"{r.meta.get('created', '')} ({r.run_id})",
                    state=_state(r),
                    answered=r.answered,
                    total=_total(r),
                    source=r.meta["source"],
                )
                for r in experiment.runs
            ],
            provenance=_provenance(experiment, run),
            scores=scores,
            truncated=sum(
                a["final"]["status"] == "length" for a in run.answers.values()
            ),
            notices=_notices(experiment, run),
        )

    @staticmethod
    def _task_ids(
        tasks: dict[str, dict[str, Any]] | None, runs: dict[Side, Run | None]
    ) -> list[str]:
        """The dataset's task ids, or the answered ones without the dataset."""
        if tasks is not None:
            return list(tasks)
        ids = {t for r in runs.values() if r for t in r.answers}
        return sorted(ids, key=lambda t: int(t.rsplit("/", 1)[1]))

    @staticmethod
    def _row(task_id: str, runs: dict[Side, Run | None]) -> TaskRow:
        """One row of the task list."""
        left, right = runs["left"], runs["right"]
        prompts = [
            (r.answers.get(task_id) or {}).get("prompt_sha256") if r else None
            for r in (left, right)
        ]
        return TaskRow(
            task_id=task_id,
            left=_cells(left, task_id),
            right=_cells(right, task_id),
            shared=bool(
                left and right and left.has_final(task_id) and right.has_final(task_id)
            ),
            same_prompt=None if None in prompts else prompts[0] == prompts[1],
        )

    @staticmethod
    def _detail(
        task_id: str,
        task_ids: list[str],
        tasks: dict[str, dict[str, Any]] | None,
        runs: dict[Side, Run | None],
    ) -> TaskDetail:
        """The chosen task, side by side."""
        task = (tasks or {}).get(task_id)
        return TaskDetail(
            task_id=task_id,
            prompt=task["prompt"] if task else None,
            position=task_ids.index(task_id) + 1,
            count=len(task_ids),
            left=_task_side(runs["left"], task_id, task),
            right=_task_side(runs["right"], task_id, task),
        )


# Helpers: pure functions from stored records to view-models ------------------


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _find(experiments: list[Experiment], key: str | None) -> Experiment | None:
    return next((e for e in experiments if e.key == key), None)


def _total(run: Run) -> int:
    return int(run.meta.get("tasks", {}).get("total", 164))


def _state(run: Run) -> RunState:
    if run.answered == 0:
        return "empty"
    return "complete" if run.answered == _total(run) else "partial"


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _provenance(experiment: Experiment, run: Run) -> Provenance:
    """The provenance line: what was sent, what was declared, what was reported."""
    meta = run.meta
    fields = meta["generation_identity"]["fields"]
    declared = (meta.get("provenance") or {}).get("declared") or {}
    measured = (meta.get("provenance") or {}).get("measured") or {}
    thinking: Thinking
    if meta["source"] == "imported":
        args = declared.get("args") or {}
        archive = (declared.get("archive") or {}).get("file") or "an archive"
        route, model_id, thinking, routing = (
            f"import: {archive}",
            args.get("model", "not declared"),
            "unavailable",
            None,
        )
        sampling = {k: args[k] for k in SAMPLING_FIELDS if k in args}
        not_sent = None  # the archive does not say what else was sent
    else:
        route, model_id = fields["route"], fields["model"]
        thinking, routing = fields["thinking"], fields.get("routing")
        sampling = fields.get("sampling") or {}
        not_sent = [k for k in SAMPLING_FIELDS if k not in sampling]
    return Provenance(
        declared_repo=declared.get("repo"),
        declared_revision=declared.get("revision"),
        route=route,
        model_id=model_id,
        routing=_json(routing) if routing else None,
        reported=[
            ReportedCount(
                provider=r["provider"] or "not reported",
                model=r["model"] or "not reported",
                answers=r["answers"],
            )
            for r in measured.get("reported", [])
        ],
        mixed=bool(measured.get("mixed")),
        thinking=thinking,
        sampling=[SentField(name=k, value=_json(v)) for k, v in sampling.items()],
        not_sent=not_sent,
        runs=len(experiment.runs),
        distinct_answer_sets=len({r.answer_set() for r in experiment.runs}),
        generation_identity=meta["generation_identity"]["hash"],
        prompt_set=run.prompt_set(),
        check=None,
    )


def _notices(experiment: Experiment, run: Run) -> list[str]:
    """What is partial, failed or not graded, with the command that fixes it."""
    status = run.meta.get("tasks", {}).get("status", {})
    notices = []
    fix = (
        f"uv run humaneval generate {experiment.name}"
        if run.meta["source"] == "generated"
        else "uv run humaneval import <its archive>"
    )
    if status.get("missing"):
        notices.append(f"{status['missing']} tasks have no answer: {fix}")
    if status.get("error"):
        notices.append(f"{status['error']} tasks failed and are not graded: {fix}")
    for oracle in ORACLES:
        graded = run.verdicts.get(oracle)
        todo = [
            t
            for t in run.answers
            if run.has_final(t) and (graded is None or t not in graded.by_task)
        ]
        if todo:
            notices.append(
                f"{len(todo)} answers not graded with {oracle}: "
                f"uv run humaneval grade {run.run_id}"
            )
    return notices


def _cells(run: Run | None, task_id: str) -> list[VerdictCell]:
    """The task list's cells of one side."""
    cells = []
    for oracle in ORACLES:
        v = (
            run.verdicts[oracle].by_task.get(task_id)
            if run and oracle in run.verdicts
            else None
        )
        cells.append(
            VerdictCell(oracle=oracle, status=v["status"], cause=v["cause"])
            if v
            else VerdictCell(oracle=oracle, status="not_graded", cause=None)
        )
    return cells


def _task_side(run: Run | None, task_id: str, task: dict[str, Any] | None) -> TaskSide:
    """Steps 2 to 4 of one side for the chosen task."""
    verdicts = []
    for oracle in ORACLES:
        graded = run.verdicts.get(oracle) if run else None
        v = graded.by_task.get(task_id) if graded else None
        if v is None:
            verdicts.append(
                VerdictView(
                    oracle=oracle,
                    status="not_graded",
                    cause=None,
                    owner=None,
                    seconds=None,
                    limit_seconds=None,
                    runner=None,
                    detail="",
                )
            )
            continue
        f = graded.identity["fields"] if graded else {}
        env = f.get("runner_environment", {})
        verdicts.append(
            VerdictView(
                oracle=oracle,
                status=v["status"],
                cause=v["cause"],
                owner=OWNER[v["cause"]],
                seconds=v["seconds"],
                limit_seconds=f.get("time_limit_seconds"),
                runner=(
                    f"{f.get('runner')}, extractor {f.get('extractor')}, "
                    f"Python {env.get('python')}, numpy {env.get('numpy')}"
                ),
                detail=v["detail"] or "",
            )
        )
    answer = run.answers.get(task_id) if run else None
    if answer is None:
        return TaskSide(input=None, output=None, verdicts=verdicts)

    request = answer["request"]
    final = answer["final"]
    usage = final.get("usage") or {}
    if request is None:
        input_view = InputView(
            messages=[],
            sent=[],
            prompt_tokens=None,
            note="Nothing recorded: the archive holds the program only.",
        )
    else:
        input_view = InputView(
            messages=[
                MessageView(role=m["role"], content=m["content"])
                for m in request.get("messages", [])
            ],
            sent=[
                SentField(name=k, value=_json(v))
                for k, v in request.items()
                if k != "messages"
            ],
            prompt_tokens=usage.get("prompt_tokens"),
            note="The request body as sent, without headers.",
        )
    graded_code = next(
        (v for v in (_verdict(run, o, task_id) for o in ORACLES) if v), None
    )
    code = (
        graded_code["code"]
        if graded_code
        else extract_code(final["content"], task["entry_point"] if task else None)
    )
    return TaskSide(
        input=input_view,
        output=OutputView(
            status=final["status"],
            content=final["content"],
            reasoning=final["reasoning"],
            reasoning_field=final["reasoning_field"],
            code=code,
            finish_reason=final["finish_reason"],
            completion_tokens=usage.get("completion_tokens"),
            attempts=len(answer["attempts"]),
        ),
        verdicts=verdicts,
    )


def _verdict(run: Run | None, oracle: str, task_id: str) -> dict[str, Any] | None:
    graded = run.verdicts.get(oracle) if run else None
    return graded.by_task.get(task_id) if graded else None
