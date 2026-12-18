"""`file_lock` and `JsonFile`: the helpers the CLI's small global state files share."""

import json
import threading
from pathlib import Path

from domyn.agents.core import file_utils
from domyn.agents.core.file_utils import JsonFile, file_lock


class TestReading:
    def test_missing_or_garbage_is_empty(self, tmp_path: Path) -> None:
        f = JsonFile(lambda: tmp_path / "s.json")
        assert f.read() == {}
        for text in ("nope", "[1]", "3"):
            (tmp_path / "s.json").write_text(text, encoding="utf-8")
            assert f.read() == {}


class TestUpdating:
    def test_keeps_other_keys_and_leaves_no_temporary_file(self, tmp_path: Path) -> None:
        path = tmp_path / "s.json"
        path.write_text('{"a": 1}', encoding="utf-8")
        JsonFile(lambda: path).update(lambda s: {**s, "b": 2})
        assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
        assert sorted(p.name for p in tmp_path.iterdir()) == ["s.json", "s.json.lock"]

    def test_creates_the_folder(self, tmp_path: Path) -> None:
        path = tmp_path / "new" / "s.json"
        JsonFile(lambda: path).update(lambda s: {**s, "a": 1})
        assert JsonFile(lambda: path).read() == {"a": 1}

    def test_concurrent_changes_to_different_keys_are_all_kept(self, tmp_path: Path) -> None:
        path = tmp_path / "s.json"
        f = JsonFile(lambda: path)
        threads = [
            threading.Thread(target=f.update, args=(lambda s, i=i: {**s, f"k{i}": i},))
            for i in range(12)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert f.read() == {f"k{i}": i for i in range(12)}

    def test_a_lock_that_is_held_skips_the_write_instead_of_failing(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setattr(file_utils, "LOCK_SECONDS", 0.1)
        path = tmp_path / "s.json"
        with file_lock(tmp_path / "s.json.lock", 5):
            # flock is per open file description, so a second open in the same process waits.
            JsonFile(lambda: path).update(lambda s: {**s, "a": 1})
        assert not path.exists()

    def test_an_unwritable_folder_is_ignored(self, tmp_path: Path) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("x", encoding="utf-8")
        JsonFile(lambda: blocker / "s.json").update(lambda s: {**s, "a": 1})


class TestThePlatformIsNotLookedUpPerCall:
    """A test that patches `sys.platform` to check a message must not break the lock:
    on Windows it once asked for `fcntl`, which does not exist there."""

    def test_json_file_works_with_any_platform_name(self, tmp_path: Path, monkeypatch) -> None:
        import sys

        path = tmp_path / "s.json"
        for name in ("darwin", "linux", "win32"):
            monkeypatch.setattr(sys, "platform", name)
            JsonFile(lambda: path).update(lambda s, n=name: {**s, n: 1})
        assert JsonFile(lambda: path).read() == {"darwin": 1, "linux": 1, "win32": 1}
