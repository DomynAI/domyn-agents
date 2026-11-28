"""Tests for the independent verifier: discovery, baseline, and the refusal it causes."""

import subprocess
from pathlib import Path

import pytest

from domyn.agents.completion import CompletionState, Verifier, discover, submit_tool


def _git(directory: Path) -> None:
    subprocess.run(["git", "-C", str(directory), "init"], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(directory),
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


class TestDiscovery:
    def test_a_go_module(self, tmp_path: Path) -> None:
        (tmp_path / "go.mod").write_text("module x\n")
        plan = discover(tmp_path)
        assert plan.ecosystem == "go"
        assert [c.argv for c in plan.test] == [("go", "test", "./...")]

    def test_a_rust_crate(self, tmp_path: Path) -> None:
        (tmp_path / "Cargo.toml").write_text("[package]\n")
        plan = discover(tmp_path)
        assert plan.ecosystem == "rust"
        assert ("cargo", "test") in [c.argv for c in plan.test]

    def test_a_node_project_with_a_test_script(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text('{"scripts": {"test": "jest", "build": "tsc"}}')
        plan = discover(tmp_path)
        assert plan.ecosystem == "node"
        assert [c.argv for c in plan.test] == [("npm", "test")]
        assert [c.argv for c in plan.build] == [("npm", "run", "build")]

    def test_a_node_project_without_scripts_declares_nothing(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text('{"name": "x"}')
        assert discover(tmp_path).empty

    def test_a_python_project_with_tests(self, tmp_path: Path) -> None:
        (tmp_path / "tests").mkdir()
        plan = discover(tmp_path)
        assert plan.ecosystem == "python"
        assert plan.test[0].argv == ("python", "-m", "pytest", "-q")

    def test_a_makefile_with_a_test_target(self, tmp_path: Path) -> None:
        (tmp_path / "Makefile").write_text("all:\n\techo hi\ntest:\n\techo testing\n")
        plan = discover(tmp_path)
        assert plan.ecosystem == "make"
        assert [c.argv for c in plan.test] == [("make", "test")]

    def test_a_makefile_without_a_test_target_declares_nothing(self, tmp_path: Path) -> None:
        (tmp_path / "Makefile").write_text("all:\n\techo hi\n")
        assert discover(tmp_path).empty

    def test_cmake_builds_then_tests(self, tmp_path: Path) -> None:
        (tmp_path / "CMakeLists.txt").write_text("project(x)\n")
        plan = discover(tmp_path)
        assert len(plan.build) == 2
        assert plan.test[0].argv[0] == "ctest"

    def test_an_empty_folder_declares_nothing(self, tmp_path: Path) -> None:
        plan = discover(tmp_path)
        assert plan.ecosystem == "unknown"
        assert plan.empty


class TestVerification:
    def _python_project(self, tmp_path: Path, body: str) -> Path:
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_it.py").write_text(body)
        return tmp_path

    def test_a_passing_suite_is_ok(self, tmp_path: Path) -> None:
        self._python_project(tmp_path, "def test_ok():\n    assert True\n")
        verification = Verifier(tmp_path).verify()
        assert verification.ok
        assert "pass" in verification.message()

    def test_a_failing_suite_blocks(self, tmp_path: Path) -> None:
        self._python_project(tmp_path, "def test_ok():\n    assert False\n")
        verification = Verifier(tmp_path).verify()
        assert not verification.ok
        assert "the tests fail" in verification.message()

    def test_a_suite_that_was_already_failing_is_a_note(self, tmp_path: Path) -> None:
        self._python_project(tmp_path, "def test_ok():\n    assert False\n")
        verifier = Verifier(tmp_path)
        assert verifier.capture_baseline() is False
        verification = verifier.verify()
        assert verification.ok
        assert "the same tests as before" in verification.message()

    def test_a_suite_that_regressed_blocks_even_with_a_baseline(self, tmp_path: Path) -> None:
        self._python_project(tmp_path, "def test_ok():\n    assert True\n")
        verifier = Verifier(tmp_path)
        assert verifier.capture_baseline() is True
        (tmp_path / "tests" / "test_it.py").write_text("def test_ok():\n    assert False\n")
        assert not verifier.verify().ok

    def test_a_new_failure_on_a_red_suite_blocks(self, tmp_path: Path) -> None:
        self._python_project(tmp_path, "def test_one():\n    assert False\n")
        verifier = Verifier(tmp_path)
        verifier.capture_baseline()
        (tmp_path / "tests" / "test_it.py").write_text(
            "def test_one():\n    assert False\n\ndef test_two():\n    assert False\n"
        )
        verification = verifier.verify()
        assert not verification.ok
        assert "test_two" in verification.message()

    def test_fixing_a_red_suite_is_a_pass(self, tmp_path: Path) -> None:
        self._python_project(tmp_path, "def test_one():\n    assert False\n")
        verifier = Verifier(tmp_path)
        verifier.capture_baseline()
        (tmp_path / "tests" / "test_it.py").write_text("def test_one():\n    assert True\n")
        assert verifier.verify().ok

    def test_nothing_declared_is_reported_as_unchecked(self, tmp_path: Path) -> None:
        verification = Verifier(tmp_path).verify()
        assert verification.ok
        assert "no build or test entrypoint" in verification.message()

    def test_a_missing_tool_blocks_instead_of_passing(self, tmp_path: Path) -> None:
        (tmp_path / "go.mod").write_text("module x\n")
        verifier = Verifier(tmp_path)
        verifier.plan.build[0] = verifier.plan.build[0].__class__(
            ("definitely-not-a-real-tool-xyz",), "test"
        )
        verification = verifier.verify()
        assert not verification.ok
        assert "not installed" in verification.message()


class TestSubmitWithAVerifier:
    def _state(self, tmp_path: Path) -> CompletionState:
        _git(tmp_path)
        state = CompletionState(tmp_path)
        (tmp_path / "answer.txt").write_text("done\n")
        state.checklist_path.parent.mkdir(parents=True)
        state.checklist_path.write_text("- [x] the file exists\n")
        return state

    def test_a_failing_suite_refuses_the_submission(self, tmp_path: Path) -> None:
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_it.py").write_text("def test_ok():\n    assert False\n")
        state = self._state(tmp_path)
        message = submit_tool(state, Verifier(tmp_path))(reason="did it", evidence="ran it")
        assert message.startswith("Refused:")
        assert "independent verification" in message
        assert not state.submitted

    def test_a_passing_suite_accepts_the_submission(self, tmp_path: Path) -> None:
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_it.py").write_text("def test_ok():\n    assert True\n")
        state = self._state(tmp_path)
        message = submit_tool(state, Verifier(tmp_path))(reason="did it", evidence="ran it")
        assert message.startswith("Accepted:")
        assert state.submitted

    def test_without_a_verifier_nothing_is_run(self, tmp_path: Path) -> None:
        (tmp_path / "tests").mkdir()
        (tmp_path / "tests" / "test_it.py").write_text("def test_ok():\n    assert False\n")
        state = self._state(tmp_path)
        assert submit_tool(state)(reason="did it", evidence="ran it").startswith("Accepted:")
