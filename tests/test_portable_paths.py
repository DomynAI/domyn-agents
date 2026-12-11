r"""Paths written by tests in a form that only works where the separator is ``/``.

Both mistakes pass on macOS and Linux and fail only on the Windows runner, so they are
looked for in the test sources rather than waited for there:

- a path put between double quotes in YAML: ``paths: ["{skills_dir}"]`` is
  ``"C:\Users\..."`` on Windows, and ``\U`` starts an escape in a double-quoted YAML
  scalar, so the file does not load. Write ``{skills_dir.as_posix()}``.
- an expected path joined with ``/``: ``f"{folder}/poem"`` is ``C:\...\mine/poem``
  where the code under test returns ``C:\...\mine\poem``. Write
  ``str(Path(folder) / "poem")``, as the code builds it.

A value counts as a path when its expression names one (``skills_dir``, ``tmp_path``,
``folder``…): the check reads the source, not the value, so a path under another name
is not seen.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

TESTS = Path(__file__).parent

PATH_LIKE = re.compile(r"path|dir|folder|root|file|home|project|workspace|tmp", re.IGNORECASE)
"""An expression whose text matches this is taken to hold a path."""

YAML_KEY = re.compile(r"^\s*(?:- )?[A-Za-z_][\w-]*:(?:\s|$)", re.MULTILINE)
"""A line of YAML: a mapping key, possibly the first of a list item."""


def _names_a_path(value: ast.FormattedValue) -> bool:
    expr = ast.unparse(value.value)
    return bool(PATH_LIKE.search(expr)) and not expr.endswith(".as_posix()")


def _text(node: ast.JoinedStr) -> str:
    return "".join(
        part.value
        for part in node.values
        if isinstance(part, ast.Constant) and isinstance(part.value, str)
    )


def quoted_paths_in_yaml(source: str) -> list[str]:
    """The paths of ``source`` put between double quotes in an f-string written as YAML."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.JoinedStr) or not YAML_KEY.search(_text(node)):
            continue
        parts = node.values
        for i, part in enumerate(parts):
            if not isinstance(part, ast.FormattedValue) or not _names_a_path(part):
                continue
            before, after = (
                parts[i - 1] if i else None,
                parts[i + 1] if i + 1 < len(parts) else None,
            )
            if (
                isinstance(before, ast.Constant)
                and str(before.value).endswith('"')
                and isinstance(after, ast.Constant)
                and str(after.value).startswith('"')
            ):
                found.append(f"{part.lineno}: {ast.unparse(part.value)}")
    return found


def slash_joined_paths_in_asserts(source: str) -> list[str]:
    """The expected values of ``source``'s asserts that join a path with ``/``."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Assert):
            continue
        for inner in ast.walk(node.test):
            if not isinstance(inner, ast.JoinedStr) or len(inner.values) < 2:
                continue
            first, second = inner.values[0], inner.values[1]
            if (
                isinstance(first, ast.FormattedValue)
                and _names_a_path(first)
                and isinstance(second, ast.Constant)
                and str(second.value).startswith("/")
            ):
                found.append(f"{inner.lineno}: {ast.unparse(inner)}")
    return found


def _offenders(check: object) -> list[str]:
    assert callable(check)
    return [
        f"{path.relative_to(TESTS.parent)}:{hit}"
        for path in sorted(TESTS.rglob("*.py"))
        for hit in check(path.read_text(encoding="utf-8"))
    ]


class TestTheTestsWritePortablePaths:
    def test_no_path_is_double_quoted_in_yaml(self) -> None:
        assert _offenders(quoted_paths_in_yaml) == [], (
            "a Windows path in a double-quoted YAML scalar does not load (\\U is an "
            "escape): write the path with .as_posix()"
        )

    def test_no_expected_path_is_joined_with_a_slash(self) -> None:
        assert _offenders(slash_joined_paths_in_asserts) == [], (
            "the code under test joins with the system's separator: build the expected "
            'path the same way, str(Path(folder) / "name")'
        )


class TestTheChecks:
    """On the lines that failed on the Windows runner, and their fixes."""

    def test_a_path_in_quotes_in_yaml_is_found(self) -> None:
        source = 'config = f"""\nresources:\n  - id: x\n    paths: ["{skills_dir}"]\n"""\n'

        assert quoted_paths_in_yaml(source) == ["4: skills_dir"]

    def test_the_same_path_as_posix_is_not(self) -> None:
        source = (
            'config = f"""\nresources:\n  - id: x\n    paths: ["{skills_dir.as_posix()}"]\n"""\n'
        )

        assert quoted_paths_in_yaml(source) == []

    def test_a_quoted_value_that_is_not_a_path_is_not(self) -> None:
        source = "text = f'---\\nname: {name}\\ndescription: \"{description}\"\\n---\\n'\n"

        assert quoted_paths_in_yaml(source) == []

    def test_a_quoted_path_outside_yaml_is_not(self) -> None:
        source = "line = f'sleep 30 & echo $! > \"{pid_file}\"; wait\\n'\n"

        assert quoted_paths_in_yaml(source) == []

    def test_an_expected_path_joined_with_a_slash_is_found(self) -> None:
        source = 'assert result == [f"{folder}/poem", builtin]\n'

        assert slash_joined_paths_in_asserts(source) == ["1: f'{folder}/poem'"]

    def test_the_same_path_joined_by_path_is_not(self) -> None:
        source = 'assert result == [str(Path(folder) / "poem"), builtin]\n'

        assert slash_joined_paths_in_asserts(source) == []

    def test_a_url_joined_with_a_slash_is_not(self) -> None:
        source = 'assert request.url == f"{base_url}/v1/models"\n'

        assert slash_joined_paths_in_asserts(source) == []
