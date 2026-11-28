"""Tests for the ``submit`` tool: the only ending a gated run has."""

import subprocess
from pathlib import Path

import pytest

from domyn.agents.completion import CompletionState, submit_tool


@pytest.fixture
def state(tmp_path: Path) -> CompletionState:
    subprocess.run(["git", "-C", str(tmp_path), "init"], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.email=t@example.com",
            "-c",
            "user.name=t",
            "commit",
            "--allow-empty",
            "-m",
            "start",
        ],
        check=True,
        capture_output=True,
    )
    return CompletionState(tmp_path)


def _checklist(state: CompletionState, body: str = "- [x] the file exists\n") -> None:
    state.checklist_path.parent.mkdir(parents=True, exist_ok=True)
    state.checklist_path.write_text(body)


def test_the_tool_is_named_submit_and_reads_as_a_tool(state: CompletionState) -> None:
    tool = submit_tool(state)
    assert tool.name == "submit"
    assert "Hand in the work" in (tool.description or "")


def test_submit_accepts_when_the_work_is_there(state: CompletionState) -> None:
    (state.directory / "answer.txt").write_text("done\n")
    _checklist(state)
    tool = submit_tool(state)
    message = tool(reason="wrote answer.txt", evidence="cat answer.txt -> done")
    assert message.startswith("Accepted:")
    assert "answer.txt" in message
    assert state.submitted


def test_submit_refuses_and_says_why_without_ending_the_run(state: CompletionState) -> None:
    tool = submit_tool(state)
    message = tool(reason="wrote it", evidence="cat answer.txt")
    assert message.startswith("Refused:")
    assert "unchanged" in message
    assert "no checklist" in message
    assert not state.submitted


def test_submit_reports_the_open_checklist_items(state: CompletionState) -> None:
    (state.directory / "answer.txt").write_text("done\n")
    _checklist(state, "- [x] one\n- [ ] two\n")
    tool = submit_tool(state)
    message = tool(reason="did one", evidence="cat answer.txt")
    assert "Refused:" in message
    assert "- [ ] two" in message


@pytest.mark.asyncio
async def test_execute_returns_the_same_words_as_a_tool_result(state: CompletionState) -> None:
    (state.directory / "answer.txt").write_text("done\n")
    _checklist(state)
    result = await submit_tool(state).execute(
        reason="wrote answer.txt", evidence="cat answer.txt -> done"
    )
    assert "Accepted:" in str(result.output if hasattr(result, "output") else result)
