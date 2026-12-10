"""The runner: each cause it must detect, in a real child process."""

from pathlib import Path

import pytest

from token_viewer.humaneval.runner import RUNNER_PYTHON, run_one

BACKEND = Path(__file__).parent.parent
PROMPT = 'def add(a, b):\n    """Add two numbers."""\n'
BASE = "def check(candidate):\n    assert candidate(1, 2) == 3\n"
PLUS = "import numpy as np\n\ndef check(candidate):\n    assert candidate(1, 2) == 3\n"

pytestmark = pytest.mark.skipif(
    not (BACKEND / RUNNER_PYTHON).exists(), reason="runner/.venv not set up"
)


@pytest.fixture(autouse=True)
def in_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(BACKEND)  # the runner's interpreter is ../runner from here


@pytest.mark.parametrize(
    ("code", "test", "cause"),
    [
        ("def add(a, b):\n    return a + b\n", BASE, "passed"),
        ("def add(a, b):\n    return a - b\n", BASE, "assertion_failed"),
        ("def add(a, b)\n    return a + b\n", BASE, "syntax_error"),
        ("def plus(a, b):\n    return a + b\n", BASE, "missing_entry_point"),
        ("def add(a, b):\n    return 1 / 0\n", BASE, "runtime_error"),
        ("import sys\nsys.exit(0)\n", BASE, "runtime_error"),
        ("import nosuchmodule\n", BASE, "import_error"),
        ("def add(a, b):\n    return add(a, b)\n", BASE, "recursion_error"),
        # The tests import numpy as np; the answer must not see it.
        ("def add(a, b):\n    return int(np.add(a, b))\n", PLUS, "runtime_error"),
        ("def add(a, b):\n    return a + b\n", "def check(:\n", "test_load_error"),
        ("import os\nos._exit(0)\n", BASE, "no_result"),
    ],
)
def test_cause(code: str, test: str, cause: str) -> None:
    assert run_one(PROMPT, code, test, "add")[0] == cause


def test_timeout() -> None:
    code = "def add(a, b):\n    while True:\n        pass\n"
    assert run_one(PROMPT, code, BASE, "add", time_limit=1)[0] == "timeout"


def test_child_sees_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "secret")
    code = (
        "import os\n"
        "def add(a, b):\n"
        "    assert 'NVIDIA_API_KEY' not in os.environ\n"
        "    return a + b\n"
    )
    assert run_one(PROMPT, code, BASE, "add")[0] == "passed"
