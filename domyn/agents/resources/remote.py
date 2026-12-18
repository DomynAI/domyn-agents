"""``remote_store``: a bucket or container (S3, GCS, Azure) given as a URI, over ``fsspec``.

The URI's scheme selects the backend (``s3://``, ``gs://``, ``az://``, ...), so there is
one general way to reach any store rather than a code path per provider. The base
install has no backend: ``fsspec`` is the ``remote`` extra, and each provider has its
own (``s3``, ``gcs``, ``azure``). A backend that is not installed is an error naming
the extra to install, checked when the configuration loads (an import, no network).
Credentials come from the environment, as the backend reads them; connectivity and
rights are only found out on use.

Only the file-store view exists. There is no mount view: the library does no mounting,
so a bundle that runs commands in its workspace refuses a ``remote_store`` at load, and so
does the ``files`` bundle until the file tools run over this view.

The ``Workspace`` fence applies on top: every path goes through ``relative_path``
first, so a path can only name something under the URI.
"""

from __future__ import annotations

import asyncio
import builtins
import posixpath
from typing import Any
from urllib.parse import urlsplit

from pydantic import Field, field_validator

from domyn.agents.resources.base import (
    FindQuery,
    Resource,
    ResourceEntry,
    ResourceError,
)

# scheme -> (extra to install, package that provides the backend)
_EXTRAS: dict[str, tuple[str, str]] = {
    "s3": ("s3", "s3fs"),
    "s3a": ("s3", "s3fs"),
    "gs": ("gcs", "gcsfs"),
    "gcs": ("gcs", "gcsfs"),
    "az": ("azure", "adlfs"),
    "abfs": ("azure", "adlfs"),
    "abfss": ("azure", "adlfs"),
}


class RemoteStoreResource(Resource):
    """A remote store reached through ``fsspec``."""

    type: str = "remote_store"
    uri: str = Field(min_length=1, description="Where it is, e.g. s3://bucket/prefix")
    storage_options: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Passed to the backend as given. Leave empty to use the environment's "
            "credentials; never put a secret here, a configuration is shared."
        ),
    )

    @field_validator("uri")
    @classmethod
    def _has_scheme(cls, value: str) -> str:
        parts = urlsplit(value)
        if not parts.scheme or len(parts.scheme) < 2:
            raise ValueError(
                f"'{value}' has no scheme: a remote_store is given as a URI such as "
                "s3://bucket/prefix (a folder on this machine is a local_dir)"
            )
        return value.rstrip("/")

    @property
    def scheme(self) -> str:
        return urlsplit(self.uri).scheme.lower()

    # -- load time ---------------------------------------------------------

    @property
    def _filesystem_class(self) -> Any:
        try:
            import fsspec
        except ImportError as exc:
            raise ResourceError(
                f"Resource {self.id!r} is a remote_store, which needs fsspec: install "
                "`domyn[remote]` plus the extra for its scheme "
                f"({self._extra_hint()})"
            ) from exc
        try:
            return fsspec.get_filesystem_class(self.scheme)
        except ValueError as exc:
            raise ResourceError(
                f"Resource {self.id!r}: no filesystem is known for '{self.scheme}://'"
            ) from exc
        except ImportError as exc:
            raise ResourceError(
                f"Resource {self.id!r} ({self.uri}) needs a backend that is not installed: "
                f"{self._extra_hint()}"
            ) from exc

    def _extra_hint(self) -> str:
        extra, package = _EXTRAS.get(self.scheme, ("remote", "fsspec"))
        return f"install `domyn[{extra}]` (the package {package})"

    def check(self) -> builtins.list[str]:
        """The backend for the scheme is installed. No network."""
        _ = self._filesystem_class  # raises when it is not installed
        return []

    def describe(self) -> str:
        return f"{self.type} {self.id!r} ({self.uri})"

    # -- file-store view ---------------------------------------------------

    @property
    def _fs(self) -> Any:
        # fsspec hands back one filesystem per set of options, and with it the folder
        # listings it has seen: a skill another writer adds to the bucket would never
        # be listed while the process runs (s3fs, gcsfs, adlfs). Skills and
        # instructions are read again on every turn to see such changes.
        options = {"use_listings_cache": False, **self.storage_options}
        return self._filesystem_class(**options)

    @property
    def _root(self) -> str:
        """The URI as the backend names paths: its own strip of the protocol."""
        return str(self._filesystem_class._strip_protocol(self.uri)).rstrip("/")

    def _full(self, relative: str) -> str:
        root = self._root
        return f"{root}/{relative}" if relative else root

    def _relative_to_root(self, full: str) -> str:
        root = self._root
        stripped = str(full).rstrip("/")
        if stripped == root:
            return ""
        return stripped[len(root) :].lstrip("/") if stripped.startswith(root) else stripped

    def _entry(self, info: dict[str, Any]) -> ResourceEntry:
        is_dir = info.get("type") == "directory"
        size = None if is_dir else info.get("size")
        return ResourceEntry(
            self._relative_to_root(info["name"]), is_dir, int(size) if size is not None else None
        )

    def _list_sync(self, relative: str) -> builtins.list[ResourceEntry]:
        fs = self._fs
        try:
            infos = fs.ls(self._full(relative), detail=True)
        except FileNotFoundError:
            return []
        entries = [self._entry(info) for info in infos]
        # Some backends list the folder itself, or a name with a trailing slash.
        return sorted(
            (e for e in entries if e.path and e.path != relative),
            key=lambda e: posixpath.basename(e.path),
        )

    def _read_sync(self, relative: str) -> bytes:
        try:
            data = self._fs.cat_file(self._full(relative))
        except FileNotFoundError:
            raise FileNotFoundError(f"'{relative}' is not in resource {self.id!r}") from None
        return bytes(data)

    def _write_sync(self, relative: str, data: bytes) -> None:
        fs = self._fs
        target = self._full(relative)
        fs.makedirs(posixpath.dirname(target), exist_ok=True)
        fs.pipe_file(target, data)

    def _stat_sync(self, relative: str) -> ResourceEntry | None:
        try:
            info = self._fs.info(self._full(relative))
        except FileNotFoundError:
            return None
        entry = self._entry(info)
        return ResourceEntry(relative, entry.is_dir, entry.size)

    def _find_sync(self, query: FindQuery) -> builtins.list[ResourceEntry]:
        # One `find` instead of a listing per folder. The backend knows no hidden
        # folders, skipped names or file names, so `searched` applies them on what it
        # gives; `maxdepth` counts the files directly in the folder as level 1.
        maxdepth = None if query.max_depth is None else query.max_depth + 1
        try:
            infos = self._fs.find(
                self._full(query.base), maxdepth=maxdepth, withdirs=False, detail=True
            )
        except FileNotFoundError:
            return []
        # `find` on a file gives the file itself, which `searched` leaves out: it is
        # not under the folder searched.
        return query.searched((self._entry(info) for info in infos.values()), self.id)

    async def _list(self, relative: str) -> builtins.list[ResourceEntry]:
        return await asyncio.to_thread(self._list_sync, relative)

    async def _find(
        self,
        relative: str,
        names: frozenset[str],
        max_depth: int | None,
        skip_dirs: frozenset[str],
        limit: int | None,
    ) -> builtins.list[ResourceEntry]:
        query = FindQuery(
            base=relative, names=names, max_depth=max_depth, skip_dirs=skip_dirs, limit=limit
        )
        return await asyncio.to_thread(self._find_sync, query)

    async def _read(self, relative: str) -> bytes:
        return await asyncio.to_thread(self._read_sync, relative)

    async def _write(self, relative: str, data: bytes) -> None:
        await asyncio.to_thread(self._write_sync, relative, data)

    async def _stat(self, relative: str) -> ResourceEntry | None:
        return await asyncio.to_thread(self._stat_sync, relative)
