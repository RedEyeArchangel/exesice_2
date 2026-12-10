"""The runner: one child process of the runner environment per answer and oracle.

What it guarantees: model code never runs in this process; each run has a
time limit, a fresh temporary folder as its working folder, and an
environment without any key. What it does not: the child can still read and
write the account's files and open connections (HUMANEVAL.md, section 6).
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RUNNER_VERSION = "runner-2"  # 2: the entry point name bound in the tests
TIME_LIMIT_SECONDS = 30.0
CHILD = Path(__file__).with_name("child.py")
_VENV = Path("..") / "runner" / ".venv"  # commands run in backend/
RUNNER_PYTHON = (
    _VENV / "Scripts" / "python.exe"
    if sys.platform == "win32"
    else _VENV / "bin" / "python"
)


def child_env() -> dict[str, str]:
    """An environment with no key: only what Python needs to start."""
    env = {"PYTHONUTF8": "1"}
    if sys.platform == "win32":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return env


def run_one(
    prompt: str,
    code: str,
    test: str,
    entry_point: str,
    time_limit: float = TIME_LIMIT_SECONDS,
) -> tuple[str, str | None, float]:
    """Grade one answer with one oracle; return (cause, detail, seconds)."""
    with tempfile.TemporaryDirectory(prefix="humaneval-") as tmp:
        folder = Path(tmp)
        data = {
            "prompt": prompt,
            "code": code,
            "test": test,
            "entry_point": entry_point,
        }
        (folder / "input.json").write_text(json.dumps(data), "utf-8")
        start = time.monotonic()
        try:
            subprocess.run(  # noqa: S603  # a fixed interpreter and script, no shell
                [str(RUNNER_PYTHON.absolute()), "-I", "-X", "utf8", str(CHILD), tmp],
                cwd=tmp,
                env=child_env(),
                timeout=time_limit,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return "timeout", f"over {time_limit:g} s", time.monotonic() - start
        seconds = time.monotonic() - start
        result_path = folder / "result.json"
        if not result_path.exists():
            return "no_result", "the child ended without a result", seconds
        result = json.loads(result_path.read_text("utf-8"))
        return result["cause"], result["detail"], seconds


def runner_versions() -> dict[str, str]:
    """The runner environment's Python and numpy versions, asked of it."""
    out = subprocess.run(  # noqa: S603  # a fixed interpreter and command, no shell
        [
            str(RUNNER_PYTHON.absolute()),
            "-I",
            "-c",
            "import sys, numpy; print(sys.version.split()[0], numpy.__version__)",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=child_env(),
    ).stdout.split()
    return {"python": out[0], "numpy": out[1]}
