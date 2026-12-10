"""Tests for the registry reader and the prompt template."""

import json
from pathlib import Path

from token_viewer.humaneval.registry import (
    build_messages,
    get_experiment,
    load_registry,
)

BACKEND = Path(__file__).parent.parent
SAMPLES = BACKEND.parent / "samples"


def test_registry_reads_both_starter_entries() -> None:
    registry = load_registry(BACKEND / "registry.toml")
    assert registry["echo"].sampling == {}
    assert registry["nemotron-nvidia-build-greedy"].sampling["max_tokens"] == 2048


def test_template_matches_the_sample_request_byte_for_byte() -> None:
    task = json.loads((SAMPLES / "humaneval_0_task.json").read_text())
    answer = json.loads((SAMPLES / "humaneval_0_answer_echo.json").read_text())
    echo = get_experiment("echo", BACKEND / "registry.toml")
    assert build_messages(echo, task["prompt"]) == answer["request"]["messages"]
