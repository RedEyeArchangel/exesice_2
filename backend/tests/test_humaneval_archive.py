"""Import of EvalPlus's archive layout: args.txt as text, bare programs."""

from pathlib import Path

import pytest

from token_viewer.humaneval.archive import import_archive, parse_args_txt
from token_viewer.humaneval.store import read_answer, read_json

BACKEND = Path(__file__).parent.parent
DOWNLOADS = BACKEND / "downloads"


def test_args_txt_is_parsed_not_evaluated() -> None:
    text = "Namespace(model='gpt-4', bs=1, temperature=0.0, greedy=True, x=None)"
    args = parse_args_txt(text)
    assert args == {
        "model": "gpt-4",
        "bs": 1,
        "temperature": 0.0,
        "greedy": True,
        "x": None,
    }
    # Code in args.txt stays text: nothing runs, every value is a plain value.
    hostile = parse_args_txt("Namespace(a=__import__('os').system('x'))")
    assert hostile == {"a": "__import__"}


@pytest.mark.skipif(
    not (DOWNLOADS / "gpt-4_temp_0.0.zip").exists(), reason="downloads/ not filled"
)
def test_gpt4_import_records_only_what_the_archive_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(BACKEND)
    run_id, added, reused = import_archive("gpt-4_temp_0.0.zip", runs=tmp_path)
    assert (added, reused) == (164, 0)
    assert import_archive("gpt-4_temp_0.0.zip", runs=tmp_path)[1:] == (0, 164)

    record = read_answer(tmp_path / run_id, "HumanEval/0")
    assert record is not None
    assert (record["request"], record["attempts"], record["prompt_sha256"]) == (
        None,
        [],
        None,
    )
    assert record["final"]["content"].startswith("from typing import List")
    run = read_json(tmp_path / run_id / "run.json")
    assert run["source"] == "imported"
    assert run["provenance"]["measured"] == {"reported": [], "mixed": False}


@pytest.mark.skipif(
    not (DOWNLOADS / "code-llama-7b_temp_0.0.zip").exists(),
    reason="downloads/ not filled",
)
def test_a_deeper_layout_without_args_txt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(BACKEND)
    run_id, added, _ = import_archive("code-llama-7b_temp_0.0.zip", runs=tmp_path)
    assert run_id.startswith("code-llama-7b_temp_0.0-")
    assert added == 164
    run = read_json(tmp_path / run_id / "run.json")
    assert run["provenance"]["declared"]["args"] == {}
