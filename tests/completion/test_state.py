"""Tests for the completion record: the baseline, the checklist, the submission."""

import json
import subprocess
from pathlib import Path

import pytest

from domyn.agents.completion import (
    COMPLETION_DIR,
    CompletionState,
    SubmissionRefusedError,
    read_submission,
)


def _git(directory: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(directory), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init")
    _git(
        tmp_path,
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=t",
        "commit",
        "--allow-empty",
        "-m",
        "start",
    )
    return tmp_path


def test_a_new_file_is_a_change_in_a_repository(repo: Path) -> None:
    state = CompletionState(repo)
    assert state.changed_paths() == []
    (repo / "answer.txt").write_text("done\n")
    assert state.changed_paths() == ["answer.txt"]


def test_a_modified_file_is_a_change(repo: Path) -> None:
    (repo / "a.txt").write_text("one\n")
    _git(repo, "add", "a.txt")
    _git(repo, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-m", "a")
    state = CompletionState(repo)
    (repo / "a.txt").write_text("two\n")
    assert state.changed_paths() == ["a.txt"]


def test_a_dirty_tree_at_the_start_is_not_this_run_s_work(repo: Path) -> None:
    (repo / "pre-existing.txt").write_text("was here before\n")
    state = CompletionState(repo)
    (repo / "mine.txt").write_text("mine\n")
    assert state.changed_paths() == ["mine.txt"]


def test_without_git_the_fingerprint_answers(tmp_path: Path) -> None:
    state = CompletionState(tmp_path)
    assert state.changed_paths() == []
    (tmp_path / "answer.txt").write_text("done\n")
    assert state.changed_paths() == ["answer.txt"]


def test_the_checklist_is_required_and_must_not_be_empty(repo: Path) -> None:
    state = CompletionState(repo)
    (repo / "answer.txt").write_text("done\n")
    assert any("no checklist" in finding for finding in state.findings())

    state.checklist_path.parent.mkdir(parents=True)
    state.checklist_path.write_text("   \n")
    assert any("is empty" in finding for finding in state.findings())

    state.checklist_path.write_text("- [x] the file exists\n")
    assert state.findings() == []


def test_an_unchanged_tree_is_reported(repo: Path) -> None:
    state = CompletionState(repo)
    state.checklist_path.parent.mkdir(parents=True)
    state.checklist_path.write_text("- [x] done\n")
    findings = state.findings()
    assert len(findings) == 1
    assert "unchanged" in findings[0]


def test_submit_records_the_submission(repo: Path) -> None:
    state = CompletionState(repo)
    (repo / "answer.txt").write_text("done\n")
    state.checklist_path.parent.mkdir(parents=True)
    state.checklist_path.write_text("- [x] the file exists\n")

    submission = state.submit("wrote answer.txt", "cat answer.txt -> done")
    assert state.submitted
    assert submission.changed == ["answer.txt"]
    assert submission.checklist_satisfied

    stored = json.loads((repo / COMPLETION_DIR / "submission.json").read_text())
    assert stored["reason"] == "wrote answer.txt"
    assert read_submission(repo) is not None


@pytest.mark.parametrize(
    ("reason", "evidence", "expected"),
    [
        ("", "ran it", "reason is empty"),
        ("did it", "  ", "evidence is empty"),
    ],
)
def test_submit_refuses_an_empty_reason_or_evidence(
    repo: Path, reason: str, evidence: str, expected: str
) -> None:
    state = CompletionState(repo)
    (repo / "answer.txt").write_text("done\n")
    state.checklist_path.parent.mkdir(parents=True)
    state.checklist_path.write_text("- [x] done\n")
    with pytest.raises(SubmissionRefusedError, match=expected):
        state.submit(reason, evidence)


def test_submit_refuses_while_the_checklist_has_open_items(repo: Path) -> None:
    state = CompletionState(repo)
    (repo / "answer.txt").write_text("done\n")
    state.checklist_path.parent.mkdir(parents=True)
    state.checklist_path.write_text("- [x] one\n- [ ] two\n")
    with pytest.raises(SubmissionRefusedError, match="unchecked"):
        state.submit("wrote it", "cat answer.txt")
    assert not state.submitted


def test_an_honest_incomplete_submission_is_recorded(repo: Path) -> None:
    state = CompletionState(repo)
    (repo / "answer.txt").write_text("done\n")
    state.checklist_path.parent.mkdir(parents=True)
    state.checklist_path.write_text("- [x] one\n- [ ] two\n")
    submission = state.submit("did one of two", "cat answer.txt", checklist_satisfied=False)
    assert submission.checklist_satisfied is False
    assert state.submitted


def test_read_submission_of_an_empty_folder_is_none(tmp_path: Path) -> None:
    assert read_submission(tmp_path) is None
