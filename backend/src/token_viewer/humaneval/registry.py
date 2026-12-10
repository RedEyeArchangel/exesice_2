"""The registry of experiments and the prompt templates (HUMANEVAL.md, section 3).

Model side: imports no view, no FastAPI.
"""

import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REGISTRY_PATH = Path("registry.toml")  # commands run in backend/


@dataclass(frozen=True)
class Experiment:
    """One table of registry.toml: what is sent and what is claimed."""

    name: str
    route: str
    model: str
    thinking: str
    prompt_template: str
    # Absent tables stay empty: a sampling field left out is not sent.
    sampling: dict[str, Any] = field(default_factory=dict)
    declared: dict[str, Any] = field(default_factory=dict)
    price: dict[str, Any] = field(default_factory=dict)
    routing: dict[str, Any] | None = None


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, Experiment]:
    """Read every experiment of the registry, by name."""
    with path.open("rb") as f:
        tables = tomllib.load(f)
    return {name: Experiment(name=name, **table) for name, table in tables.items()}


def get_experiment(name: str, path: Path = REGISTRY_PATH) -> Experiment:
    """Return one experiment, or raise KeyError naming the known ones."""
    registry = load_registry(path)
    if name not in registry:
        known = ", ".join(sorted(registry))
        raise KeyError(f"no experiment {name!r} in {path}; known: {known}")
    return registry[name]


def humaneval_chat_v1(prompt: str) -> list[dict[str, str]]:
    """One user message: the instruction and the prompt in a Python block."""
    content = (
        "Complete the following Python function. Reply with the complete "
        "function in one Python code block.\n\n"
        f"```python\n{prompt}```"
    )
    return [{"role": "user", "content": content}]


PROMPT_TEMPLATES: dict[str, Callable[[str], list[dict[str, str]]]] = {
    "humaneval-chat-v1": humaneval_chat_v1,
}


def build_messages(experiment: Experiment, prompt: str) -> list[dict[str, str]]:
    """Build the messages for a task's prompt with the experiment's template."""
    return PROMPT_TEMPLATES[experiment.prompt_template](prompt)
