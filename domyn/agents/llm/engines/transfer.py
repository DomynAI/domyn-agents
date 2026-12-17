"""Downloading a file whose checksum is known, and unpacking an archive safely.

Blocking, for the engine to run in a thread. A download is written to ``<name>.partial``
beside its destination, resumed from there when it was cut short, checked against the
expected size and sha256 and only then renamed: nothing that looks installed is ever
half there.
"""

import hashlib
import os
import shutil
import stat
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx

from domyn.agents.core.user_agent import with_user_agent
from domyn.agents.llm.engines.errors import LocalEngineError
from domyn.agents.logger import get_logger

ProgressCallback = Callable[[int, int], None]
"""``(bytes_done, bytes_total)``."""

_CHUNK = 1 << 20
_ALLOWED_HOSTS = ("github.com", "huggingface.co")


class TransferError(LocalEngineError):
    """A download or an archive could not be used. The message is for the person."""


def sha256_of(path: Path, chunk: int = _CHUNK) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _check_host(url: str) -> None:
    host = httpx.URL(url).host
    if not any(host == allowed or host.endswith("." + allowed) for allowed in _ALLOWED_HOSTS):
        raise TransferError(f"refusing to download from {host}")


_GONE = frozenset({401, 403, 404, 410})
"""Statuses that say the file is not there for anyone, or not for us: asking again changes
nothing. What a removed, renamed, private or gated file answers."""


def _refusal(name: str, url: str, status: int) -> str:
    """What to tell the person for a server that answered ``status`` instead of the file.

    Only the status, never the body: a server's error text can carry details of its
    deployment. A file that is gone is not a reason to run the command again."""
    host = httpx.URL(url).host
    if status in _GONE:
        return (
            f"{name} is not available at {host} (HTTP {status}): it may have been removed, "
            "renamed or made private. Running the command again will not help: update domyn, "
            "whose release pins the file it downloads."
        )
    return f"{host} did not give {name} (HTTP {status}); run the command again to resume it"


def download(
    url: str,
    destination: Path,
    *,
    size: int,
    sha256: str,
    on_progress: ProgressCallback | None = None,
    client: httpx.Client | None = None,
) -> Path:
    """Fetch ``url`` to ``destination`` and return it. Already there with the right size and
    checksum: left alone.

    The first request goes only to the hosts in ``_ALLOWED_HOSTS``; the redirects it is
    answered with (a CDN) are followed. What decides whether the file is trusted is the
    checksum, not where it came from.
    """
    _check_host(url)
    if destination.is_file() and destination.stat().st_size == size:
        if sha256_of(destination) == sha256:
            return destination
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    own_client = client is None
    http = client or httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(30.0, read=120.0),
        headers=with_user_agent(),
    )
    try:
        have = partial.stat().st_size if partial.is_file() else 0
        if have > size:
            partial.unlink()
            have = 0
        headers = with_user_agent()
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with http.stream("GET", url, headers=headers) as response:
                if have and response.status_code == 200:
                    # The server ignored the range and is sending the whole file.
                    have = 0
                elif response.status_code not in (200, 206):
                    response.raise_for_status()
                mode = "ab" if have else "wb"
                done = have
                with open(partial, mode) as out:
                    for chunk in response.iter_bytes(_CHUNK):
                        out.write(chunk)
                        done += len(chunk)
                        if on_progress is not None:
                            on_progress(done, size)
        except httpx.HTTPStatusError as exc:
            get_logger().debug(f"engine: download detail: {exc}")
            raise TransferError(_refusal(destination.name, url, exc.response.status_code)) from exc
        except httpx.HTTPError as exc:
            get_logger().debug(f"engine: download detail: {exc}")
            raise TransferError(
                f"the download from {httpx.URL(url).host} failed ({type(exc).__name__}); "
                "run the command again to resume it"
            ) from exc
    finally:
        if own_client:
            http.close()
    if partial.stat().st_size != size:
        raise TransferError(
            f"{destination.name} came to {partial.stat().st_size} bytes, expected {size}; "
            "run the command again to resume it"
        )
    if sha256_of(partial) != sha256:
        partial.unlink()
        raise TransferError(
            f"{destination.name} does not match its checksum: it was removed, run the "
            "command again to download it afresh"
        )
    os.replace(partial, destination)
    return destination


def extract_archive(archive: Path, destination: Path) -> None:
    """Unpack a ``.tar.gz`` or ``.zip`` into ``destination``, which must not exist.

    Nothing is written outside it and no link leaves it, however the archive names its
    members. Built in a temporary folder beside ``destination`` and renamed, so a cut
    extraction leaves nothing that looks installed.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = destination.with_name(f".{destination.name}.partial")
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir()
    try:
        if archive.name.endswith((".tar.gz", ".tgz")):
            _extract_tar(archive, scratch)
        elif archive.suffix == ".zip":
            _extract_zip(archive, scratch)
        else:
            raise TransferError(f"do not know how to unpack {archive.name}")
        if destination.exists():
            shutil.rmtree(destination)
        scratch.rename(destination)
    except BaseException:
        shutil.rmtree(scratch, ignore_errors=True)
        raise


def _extract_tar(archive: Path, scratch: Path) -> None:
    try:
        with tarfile.open(archive, "r:gz") as bundle:
            # The "data" filter refuses absolute paths, `..`, links that leave the
            # destination, devices and setuid bits: what a release archive needs and no more.
            bundle.extractall(scratch, filter="data")
    except (tarfile.TarError, OSError) as exc:
        raise TransferError(f"{archive.name} cannot be unpacked ({type(exc).__name__})") from exc


def _extract_zip(archive: Path, scratch: Path) -> None:
    root = scratch.resolve()
    try:
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                target = (root / info.filename).resolve()
                if target != root and root not in target.parents:
                    raise TransferError(f"the archive names a path outside itself: {info.filename}")
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise TransferError(f"the archive holds a link: {info.filename}")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info) as source, open(target, "wb") as out:
                    shutil.copyfileobj(source, out)
                if mode & 0o111:
                    target.chmod(target.stat().st_mode | 0o111)
    except (zipfile.BadZipFile, OSError) as exc:
        raise TransferError(f"{archive.name} cannot be unpacked ({type(exc).__name__})") from exc


def find_binary(root: Path, name: str) -> Path | None:
    """The executable ``name`` (``.exe`` on Windows) under ``root``, shallowest first."""
    candidates = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.name in (name, name + ".exe")),
        key=lambda p: len(p.parts),
    )
    return candidates[0] if candidates else None
