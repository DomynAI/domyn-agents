"""Downloading a file whose checksum is known, and unpacking an archive safely."""

import hashlib
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import httpx
import pytest
import respx

from domyn.agents.llm.engines import transfer
from domyn.agents.llm.engines.transfer import TransferError, download, extract_archive, find_binary

URL = "https://github.com/ggml-org/llama.cpp/releases/download/b1/asset.bin"
PAYLOAD = bytes(range(256)) * 4096  # 1 MiB
SHA = hashlib.sha256(PAYLOAD).hexdigest()


class TestDownloading:
    @respx.mock
    def test_the_file_arrives_checked_and_nothing_partial_is_left(self, tmp_path: Path) -> None:
        respx.get(URL).mock(return_value=httpx.Response(200, content=PAYLOAD))
        seen: list[tuple[int, int]] = []

        result = download(
            URL, tmp_path / "a" / "asset.bin", size=len(PAYLOAD), sha256=SHA,
            on_progress=lambda done, total: seen.append((done, total)),
        )  # fmt: skip

        assert result.read_bytes() == PAYLOAD
        assert not list(tmp_path.rglob("*.partial"))
        assert seen[-1] == (len(PAYLOAD), len(PAYLOAD))

    @respx.mock
    def test_a_file_already_there_is_left_alone(self, tmp_path: Path) -> None:
        route = respx.get(URL).mock(return_value=httpx.Response(200, content=PAYLOAD))
        target = tmp_path / "asset.bin"
        target.write_bytes(PAYLOAD)

        download(URL, target, size=len(PAYLOAD), sha256=SHA)

        assert not route.called

    @respx.mock
    def test_a_cut_download_is_resumed_from_where_it_stopped(self, tmp_path: Path) -> None:
        target = tmp_path / "asset.bin"
        half = len(PAYLOAD) // 2
        (tmp_path / "asset.bin.partial").write_bytes(PAYLOAD[:half])
        route = respx.get(URL).mock(return_value=httpx.Response(206, content=PAYLOAD[half:]))

        download(URL, target, size=len(PAYLOAD), sha256=SHA)

        assert route.calls.last.request.headers["range"] == f"bytes={half}-"
        assert target.read_bytes() == PAYLOAD

    @respx.mock
    def test_a_server_that_ignores_the_range_restarts_the_file(self, tmp_path: Path) -> None:
        (tmp_path / "asset.bin.partial").write_bytes(b"junk" * 10)
        respx.get(URL).mock(return_value=httpx.Response(200, content=PAYLOAD))

        download(URL, tmp_path / "asset.bin", size=len(PAYLOAD), sha256=SHA)

        assert (tmp_path / "asset.bin").read_bytes() == PAYLOAD

    @respx.mock
    def test_a_file_with_the_wrong_checksum_is_removed_and_refused(self, tmp_path: Path) -> None:
        respx.get(URL).mock(return_value=httpx.Response(200, content=PAYLOAD))

        with pytest.raises(TransferError, match="checksum"):
            download(URL, tmp_path / "asset.bin", size=len(PAYLOAD), sha256="0" * 64)

        assert not list(tmp_path.iterdir())

    @respx.mock
    def test_a_short_file_is_kept_to_be_resumed_and_says_so(self, tmp_path: Path) -> None:
        respx.get(URL).mock(return_value=httpx.Response(200, content=PAYLOAD[:100]))

        with pytest.raises(TransferError, match="resume"):
            download(URL, tmp_path / "asset.bin", size=len(PAYLOAD), sha256=SHA)

        assert (tmp_path / "asset.bin.partial").stat().st_size == 100

    @respx.mock
    def test_a_failed_request_says_what_to_do_and_not_what_the_server_said(
        self, tmp_path: Path
    ) -> None:
        respx.get(URL).mock(return_value=httpx.Response(503, text="secret internal detail"))

        with pytest.raises(TransferError) as raised:
            download(URL, tmp_path / "asset.bin", size=len(PAYLOAD), sha256=SHA)

        assert "secret internal detail" not in str(raised.value)
        assert "resume" in str(raised.value)

    @respx.mock
    @pytest.mark.parametrize("status", [401, 403, 404, 410])
    def test_a_file_that_is_gone_is_not_told_to_be_retried(
        self, tmp_path: Path, status: int
    ) -> None:
        """A model removed or made private answers 4xx for everyone: running the command
        again cannot help, and saying so would send people round in circles."""
        respx.get(URL).mock(return_value=httpx.Response(status, text="repository not found"))

        with pytest.raises(TransferError) as raised:
            download(URL, tmp_path / "asset.bin", size=len(PAYLOAD), sha256=SHA)

        message = str(raised.value)
        assert f"asset.bin is not available at github.com (HTTP {status})" in message
        assert "removed, renamed or made private" in message
        assert "will not help" in message and "update domyn" in message
        assert "resume" not in message
        assert "repository not found" not in message

    @respx.mock
    @pytest.mark.parametrize("status", [429, 500, 502, 503])
    def test_a_server_that_is_busy_or_broken_is_worth_retrying(
        self, tmp_path: Path, status: int
    ) -> None:
        respx.get(URL).mock(return_value=httpx.Response(status))

        with pytest.raises(TransferError, match=rf"HTTP {status}.*resume"):
            download(URL, tmp_path / "asset.bin", size=len(PAYLOAD), sha256=SHA)

    @respx.mock
    def test_only_the_hosts_the_engine_downloads_from_are_asked(self, tmp_path: Path) -> None:
        with pytest.raises(TransferError, match="refusing"):
            download("https://evil.example.com/a.bin", tmp_path / "a", size=1, sha256=SHA)

    @respx.mock
    def test_a_cdn_redirect_from_an_allowed_host_is_followed(self, tmp_path: Path) -> None:
        respx.get(URL).mock(
            return_value=httpx.Response(302, headers={"location": "https://cdn.example.net/x"})
        )
        respx.get("https://cdn.example.net/x").mock(
            return_value=httpx.Response(200, content=PAYLOAD)
        )

        download(URL, tmp_path / "asset.bin", size=len(PAYLOAD), sha256=SHA)

        assert (tmp_path / "asset.bin").read_bytes() == PAYLOAD


def _tar(members: list[tuple[tarfile.TarInfo, bytes | None]], path: Path) -> Path:
    with tarfile.open(path, "w:gz") as bundle:
        for info, data in members:
            bundle.addfile(info, io.BytesIO(data) if data is not None else None)
    return path


def _file(name: str, data: bytes) -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o755
    return info, data


class TestUnpacking:
    def test_a_release_tarball_is_unpacked_with_its_modes_and_its_binary_found(
        self, tmp_path: Path
    ) -> None:
        link = tarfile.TarInfo("llama-b1/libx.dylib")
        link.type = tarfile.SYMTYPE
        link.linkname = "libx.1.dylib"
        archive = _tar(
            [
                _file("llama-b1/llama-server", b"#!/bin/sh\n"),
                _file("llama-b1/libx.1.dylib", b"lib"),
                (link, None),
            ],
            tmp_path / "a.tar.gz",
        )

        extract_archive(archive, tmp_path / "out")

        binary = find_binary(tmp_path / "out", "llama-server")
        assert binary == tmp_path / "out" / "llama-b1" / "llama-server"
        if sys.platform != "win32":
            # Windows has no executable bit, and a link needs a privilege there.
            assert binary.stat().st_mode & 0o111
            assert (tmp_path / "out" / "llama-b1" / "libx.dylib").is_symlink()
        assert not list(tmp_path.glob(".*partial"))

    @pytest.mark.parametrize("name", ["../escape.txt", "a/../../escape.txt"])
    def test_a_member_that_leaves_the_folder_is_refused_and_nothing_is_left(
        self, tmp_path: Path, name: str
    ) -> None:
        archive = _tar([_file(name, b"x")], tmp_path / "a.tar.gz")

        with pytest.raises(TransferError):
            extract_archive(archive, tmp_path / "out")

        assert not (tmp_path / "out").exists()
        assert not (tmp_path / "escape.txt").exists()
        assert not list(tmp_path.glob(".*partial"))

    def test_an_absolute_member_is_contained_in_the_folder(self, tmp_path: Path) -> None:
        archive = _tar([_file("/tmp/domyn-test-absolute-member.txt", b"x")], tmp_path / "a.tar.gz")

        extract_archive(archive, tmp_path / "out")

        assert not Path("/tmp/domyn-test-absolute-member.txt").exists()
        assert (tmp_path / "out" / "tmp" / "domyn-test-absolute-member.txt").is_file()

    def test_a_link_that_leaves_the_folder_is_refused(self, tmp_path: Path) -> None:
        link = tarfile.TarInfo("evil")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../../etc/passwd"
        archive = _tar([(link, None)], tmp_path / "a.tar.gz")

        with pytest.raises(TransferError):
            extract_archive(archive, tmp_path / "out")

        assert not (tmp_path / "out").exists()

    def test_a_zip_is_unpacked_and_a_zip_slip_refused(self, tmp_path: Path) -> None:
        good = tmp_path / "good.zip"
        with zipfile.ZipFile(good, "w") as bundle:
            bundle.writestr("llama/llama-server.exe", b"MZ")
        extract_archive(good, tmp_path / "out")
        assert find_binary(tmp_path / "out", "llama-server") is not None

        bad = tmp_path / "bad.zip"
        with zipfile.ZipFile(bad, "w") as bundle:
            bundle.writestr("../escape.txt", b"x")
        with pytest.raises(TransferError, match="outside"):
            extract_archive(bad, tmp_path / "out2")
        assert not (tmp_path / "escape.txt").exists()

    def test_something_that_is_not_an_archive_is_said_so(self, tmp_path: Path) -> None:
        broken = tmp_path / "a.tar.gz"
        broken.write_bytes(b"not an archive")
        with pytest.raises(TransferError, match="cannot be unpacked"):
            extract_archive(broken, tmp_path / "out")
        with pytest.raises(TransferError, match="do not know"):
            extract_archive(tmp_path / "a.rar", tmp_path / "out")

    def test_a_folder_in_the_way_is_replaced_whole(self, tmp_path: Path) -> None:
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "stale").write_text("old")
        archive = _tar([_file("llama-server", b"x")], tmp_path / "a.tar.gz")

        extract_archive(archive, tmp_path / "out")

        assert not (tmp_path / "out" / "stale").exists()
        assert (tmp_path / "out" / "llama-server").is_file()


def test_the_shallowest_binary_wins(tmp_path: Path) -> None:
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "llama-server").write_text("deep")
    (tmp_path / "a" / "llama-server").write_text("shallow")
    assert find_binary(tmp_path, "llama-server") == tmp_path / "a" / "llama-server"
    assert find_binary(tmp_path / "a" / "b", "missing") is None
    assert (
        transfer.sha256_of(tmp_path / "a" / "llama-server")
        == hashlib.sha256(b"shallow").hexdigest()
    )
