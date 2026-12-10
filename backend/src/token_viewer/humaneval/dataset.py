"""The pinned downloads: checked against sources.toml before they are read."""

import gzip
import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

SOURCES_PATH = Path("sources.toml")  # commands run in backend/
DOWNLOADS = Path("downloads")
TASKS_FILE = "HumanEvalPlus.jsonl.gz"


def pinned(file: str, sources: Path = SOURCES_PATH) -> dict[str, Any]:
    """Return the sources.toml entry whose `file` is this name."""
    with sources.open("rb") as f:
        data = tomllib.load(f)
    entries = [*data["humanevalplus"]["files"], data["shared_run"]]
    entries += data.get("more_runs", [])
    for entry in entries:
        if entry["file"] == file:
            return dict(entry)
    raise KeyError(f"{file} is not pinned in {sources}")


def checked_path(file: str, downloads: Path = DOWNLOADS) -> Path:
    """Return the path of a download after checking its size and SHA-256."""
    entry = pinned(file)
    path = downloads / file
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: download {entry['url']}")
    data = path.read_bytes()
    if len(data) != entry["bytes"] or sha256_hex(data) != entry["sha256"]:
        raise ValueError(f"{path} does not match sources.toml: download it again")
    return path


def sha256_hex(data: bytes) -> str:
    """Return the SHA-256 of some bytes as 64 hex digits."""
    return hashlib.sha256(data).hexdigest()


def load_tasks(
    downloads: Path = DOWNLOADS, file: str = TASKS_FILE
) -> list[dict[str, Any]]:
    """Read the 164 tasks of a HumanEval+ file, in the dataset's order."""
    path = checked_path(file, downloads)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def shared_run_name(sources: Path = SOURCES_PATH) -> str | None:
    """The shared run's folder name, such as gpt-4_temp_0.0, or None."""
    try:
        with sources.open("rb") as f:
            return str(tomllib.load(f)["shared_run"]["name"])
    except (FileNotFoundError, KeyError):
        return None
