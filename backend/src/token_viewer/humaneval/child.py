"""The runner's child script: grades one answer with one oracle.

Runs in the runner environment (runner/.venv, numpy only), never in the back
end: started by runner.py as `python -I child.py <folder>`, in a fresh
temporary folder, with no key in its environment. Standard library only.

Reads <folder>/input.json (prompt, code, test, entry_point), writes
<folder>/result.json (cause, detail). Model code may print anything: the
result goes to a file, not to stdout.

Two namespaces, so that the answer and the tests share nothing but the
candidate function: the tests' imports (numpy as np) never reach the answer.
"""

import json
import sys
from pathlib import Path


def cause_of(exc: BaseException) -> str:
    """Map an exception raised by model code to a cause of the vocabulary."""
    if isinstance(exc, AssertionError):
        return "assertion_failed"
    if isinstance(exc, RecursionError):
        return "recursion_error"
    if isinstance(exc, MemoryError):
        return "memory_error"
    if isinstance(exc, ModuleNotFoundError):
        return "environment_error" if exc.name == "numpy" else "import_error"
    if isinstance(exc, ImportError):
        return "import_error"
    return "runtime_error"  # SystemExit included


def detail_of(exc: BaseException) -> str:
    """A short text of an exception, without a traceback's folders."""
    return f"{type(exc).__name__}: {exc}"[:500]


def grade(data: dict[str, str]) -> tuple[str, str | None]:
    """Return (cause, detail) for one answer and one oracle."""
    entry = data["entry_point"]
    try:
        program = compile(data["code"], "<answer>", "exec")
    except SyntaxError as exc:
        return "syntax_error", detail_of(exc)

    # The prompt's helpers and imports, without its stub of the entry point.
    answer_ns: dict[str, object] = {"__name__": "__answer__"}
    try:
        exec(data["prompt"], answer_ns)  # noqa: S102  # the dataset's own prompt
        answer_ns.pop(entry, None)
        exec(program, answer_ns)  # noqa: S102  # model code: why this child exists
    except BaseException as exc:  # every failure has a cause
        return cause_of(exc), detail_of(exc)
    candidate = answer_ns.get(entry)
    if not callable(candidate):
        return "missing_entry_point", f"no callable named {entry}"

    test_ns: dict[str, object] = {"__name__": "__test__"}
    try:
        exec(data["prompt"], test_ns)  # noqa: S102  # helpers such as encode_cyclic
        # Tests may call the function by name (HumanEval/33): the candidate, not
        # the prompt's stub.
        test_ns[entry] = candidate
        exec(data["test"], test_ns)  # noqa: S102  # the dataset's tests
        check = test_ns["check"]
        if not callable(check):
            raise TypeError("the tests define no callable check")
    except BaseException as exc:
        return "test_load_error", detail_of(exc)

    try:
        check(candidate)
    except BaseException as exc:
        return cause_of(exc), detail_of(exc)
    return "passed", None


def main() -> None:
    """Grade the input of the folder given as the only argument."""
    folder = Path(sys.argv[1])
    data = json.loads((folder / "input.json").read_text("utf-8"))
    cause, detail = grade(data)
    result = {"cause": cause, "detail": detail}
    (folder / "result.json").write_text(json.dumps(result), "utf-8")


if __name__ == "__main__":
    main()
