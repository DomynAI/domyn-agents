"""`JsonFile`: the helper the CLI's small global state files share."""

import json
from pathlib import Path

from domyn.agents.core.file_utils import JsonFile


class TestReading:
    def test_missing_or_garbage_is_empty(self, tmp_path: Path) -> None:
        f = JsonFile(lambda: tmp_path / "s.json")
        assert f.read() == {}
        for text in ("nope", "[1]", "3"):
            (tmp_path / "s.json").write_text(text, encoding="utf-8")
            assert f.read() == {}


class TestUpdating:
    def test_keeps_other_keys_and_leaves_no_other_file(self, tmp_path: Path) -> None:
        path = tmp_path / "s.json"
        path.write_text('{"a": 1}', encoding="utf-8")
        JsonFile(lambda: path).update(lambda s: {**s, "b": 2})
        assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
        assert [p.name for p in tmp_path.iterdir()] == ["s.json"]

    def test_creates_the_folder(self, tmp_path: Path) -> None:
        path = tmp_path / "new" / "s.json"
        JsonFile(lambda: path).update(lambda s: {**s, "a": 1})
        assert JsonFile(lambda: path).read() == {"a": 1}

    def test_an_unwritable_folder_is_ignored(self, tmp_path: Path) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("x", encoding="utf-8")
        JsonFile(lambda: blocker / "s.json").update(lambda s: {**s, "a": 1})
