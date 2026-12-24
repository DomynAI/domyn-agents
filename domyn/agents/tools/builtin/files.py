"""Reading, searching and changing files.

Split by risk rather than by subject matter, because that split is what the
approval gate keys on. Reading and searching are ungated: they cannot damage
anything, and gating them would train the user to approve without reading.
Writing and editing are gated, with the *path* as the approved subject — so
"yes, you may keep editing this file" is expressible, while "yes, you may write
anywhere" is not.

``append_file`` exists because of a failure mode that has nothing to do with
files: a model writing a whole HTML document into one JSON string argument has
to escape every quote and newline in it, and over a few thousand characters it
misses one. Splitting the write into several smaller calls is the only route
out that does not depend on the model getting a long escape right.

``edit_file`` replaces an exact string rather than taking a diff or a line
range. Line numbers go stale between the read and the write, and a diff is a
format the model gets subtly wrong. An exact match that must occur exactly once
fails loudly when the file is not what the model thought it was, which is the
failure you want.

Documents — PDF, Word, Excel, PowerPoint, OpenDocument, RTF, EPUB — are read by
converting them to markdown first, because a model handed the bytes of a PDF
learns nothing from them. Which files are documents, and what a failed
conversion means, is ``domyn.agents.core.documents``: the same answers every
other reader of files gets. A file's name decides only what is tried first; the
content settles it, so text saved under a document's name is read as text and
a document saved under another name is converted. Converted text is windowed
like any other file, so its line numbers are lines of the markdown, not of the
file. A PDF is read page by page: what a page holds that is not text is marked
on that page, and the first window says what was left out, since the mark may
be windows away.
"""

# No `from __future__ import annotations` here: FunctionTool reads the signature
# of each tool at construction time and cannot resolve string annotations. The
# tools are defined in this module, so the import has to stay off.

import asyncio
import base64
import contextlib
import inspect
import io
import itertools
import json
import os
import re
import sys
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

import anydoc
from pydantic import AliasChoices, BeforeValidator, Field
from pydantic.json_schema import SkipJsonSchema

from domyn.agents.core import ApprovalType, documents
from domyn.agents.tools.arguments import ZERO_IS_THE_FIRST
from domyn.agents.tools.builtin.workspace import Workspace, WorkspaceError, is_ignored

if TYPE_CHECKING:
    from domyn.agents.tools.builtin.backends import CommandBackend, CommandResult

# The most one read returns. It has to fit inside what the model is actually
# shown: the tool-use context manager keeps the start and the end of a longer
# tool result, within ``max_tool_result_chars`` (20 000 by default, event-id
# header included). A longer window loses its middle, and the note's
# ``start_line`` then reads on past lines the model never saw.
MAX_READ_CHARS = 12_000
MAX_MATCHES = 200
MAX_LISTED = 500


# How many lines a read returns when the caller does not say. Enough to see a
# whole small file at once, small enough that a large one arrives in pieces the
# model can decide about.
DEFAULT_READ_LINES = 500

# Largest document converted. The converter parses a document whole — a PDF
# keeps its index at the end, and the Office and OpenDocument formats are zip
# or compound-file packages — so this is a refusal rather than a window, and a
# conversion needs many times the file's size in memory while it runs.
MAX_DOCUMENT_BYTES = 25 * 1024 * 1024

# Runs of pages a line names before it counts the rest: a PDF with a scan on
# every other page must not open with a line of hundreds of numbers.
_LISTED_RUNS = 20


def _positive_int(value: object, fallback: int) -> int:
    """Read a number the model supplied, whatever shape it arrived in.

    The schema says integer and a model may still send ``"200"``; see
    ``shell._seconds`` for the same lesson learned from a crash. Anything
    unusable falls back rather than failing: the caller asked to read a file.
    """
    try:
        number = int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback
    return number if number > 0 else fallback


def _read_text(path: str, workspace: Workspace) -> str:
    """The whole file, for callers that need it — ``edit_file`` matching.

    Not what the model gets: see ``read_file``, which reads a window.
    """
    resolved = workspace.resolve(path, must_exist=True)
    if resolved.is_dir():
        raise WorkspaceError(f"'{path}' is a directory. Use list_dir for that.")
    try:
        return resolved.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise WorkspaceError(
            f"'{path}' is not UTF-8 text. Binary files cannot be read here."
        ) from None


def _contained(workspace: Workspace, found: Path) -> bool:
    """Whether a file a glob found is inside the workspace once resolved.

    Checked as every path a tool is given is checked: a glob can climb out with
    ``..``, and a symlink in the workspace can point anywhere.
    """
    try:
        workspace.resolve(found)
    except WorkspaceError:
        return False
    return True


def _files_to_search(workspace: Workspace, scope: Path, glob: str) -> list[Path]:
    """The files under the directory ``scope`` that ``glob`` names.

    Read as ripgrep reads a glob, which is what models write: without a ``/`` it
    matches a file's name at any depth, with one a path from the root that holds
    ``scope``: the workspace, as ``path`` is, or the extra root ``scope`` is in.
    Read from ``scope`` instead, ``src/*.py`` under ``src`` named
    ``src/src/*.py``, and the search found nothing without saying why.
    """
    if "/" not in glob:
        found = scope.rglob(glob)
    elif glob.startswith("**/") and "/" not in glob[3:]:
        # A name at any depth: what it names under ``scope`` is the same from
        # either place, and reading it from ``scope`` walks ``scope`` only.
        found = scope.glob(glob)
    else:
        # From the root that holds ``scope``, but only what is under ``scope``:
        # ``path`` still bounds the search. A directory the glob names may be
        # ``scope`` itself or one above it (``**/src/*.py`` under ``src``), which
        # a glob read from ``scope`` cannot see; and an extra root, such as a
        # skill directory, is outside the workspace root.
        base = next(
            (root for root in workspace.roots if root == scope or root in scope.parents),
            workspace.root,
        )
        found = (p for p in base.glob(glob) if p == scope or scope in p.parents)
    return sorted(
        p
        for p in found
        if p.is_file() and not is_ignored(p, workspace.root) and _contained(workspace, p)
    )


def _matches(workspace: Workspace, base: Path, pattern: str, argument: str) -> list[Path]:
    """The files under ``base`` that a glob pattern names, never one outside the workspace.

    ``Path.glob`` does not know about the workspace. A pattern with ``..`` climbs out
    of ``base`` (``../*`` lists the parent), and a match can be a symlink to anywhere,
    which the caller then reads. So the pattern has to be relative and stay inside
    ``base``, and every match is resolved and checked against the roots, the same way
    a path the model typed is.

    What goes wrong is reported in words the model can act on: pathlib's own errors
    (``NotImplementedError: Non-relative patterns are unsupported``) say neither
    what was wrong nor what to do instead.
    """
    parts = PurePosixPath(pattern.replace("\\", "/")).parts
    if not pattern.strip():
        raise WorkspaceError(f"{argument} is empty. Give a pattern such as '**/*.py'.")
    # Absolute either way: `C:\…` or `C:…` is one on Windows, where PurePosixPath
    # alone let it through to glob's own, unhelpful error.
    absolute = PurePosixPath(pattern).is_absolute() or bool(PureWindowsPath(pattern).anchor)
    if pattern.startswith("~") or absolute or ".." in parts:
        raise WorkspaceError(
            f"{argument} {pattern!r} must be relative to the folder searched and stay inside "
            "it: no absolute path, '~' or '..'. To search another folder, give it as 'path' "
            "and keep the pattern relative to it, e.g. path='/abs/folder', pattern='*.py'."
        )
    try:
        candidates = sorted(base.glob(pattern))
    except (ValueError, NotImplementedError) as exc:
        raise WorkspaceError(f"{argument} {pattern!r} is not a usable pattern: {exc}") from None

    inside: list[Path] = []
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if workspace.contains(resolved) and not is_ignored(
            candidate, workspace.anchor(base) or workspace.root
        ):
            inside.append(candidate)
    return inside


@dataclass(frozen=True)
class _Window:
    lines: list[str]
    more: bool
    """Something follows the window."""
    last_seen: int
    continues_at: int | None = None
    """Where the last line goes on, in characters from its start, when it alone
    exceeded the budget and was cut."""
    line_length: int | None = None
    """The first line's length, when the read was asked to start past its end."""
    document: bool = False
    """The lines are a document's converted text, not the file's own."""
    omitted: str = ""
    """What a document's conversion left out, said on its first window."""


def _read_window(resolved: Path, start: int, count: int, start_char: int = 0) -> _Window:
    """Lines ``start..start+count-1`` of a text file, and what is around them.

    Iterated rather than read whole and sliced. Slicing would still pull the
    entire file into memory, which makes "read it in pieces" true only for the
    model and not for the process doing the reading — and a large enough file
    would take the session down before the window was ever computed.
    """
    with resolved.open(encoding="utf-8") as handle:
        return _window(handle, start, count, start_char)


def _window(source: Iterable[str], start: int, count: int, start_char: int = 0) -> _Window:
    """Lines ``start..start+count-1`` of ``source``, within the read budget.

    ``start_char`` skips that many characters of the first line. It is the way
    on through a line too long for one read, which is cut where the budget
    ends: continuing from the next line would skip the rest of it.
    """
    lines: list[str] = []
    budget = MAX_READ_CHARS
    last = 0

    for number, line in enumerate(source, start=1):
        last = number
        if number < start:
            continue
        offset = start_char if number == start else 0
        if offset:
            length = len(line.rstrip("\r\n"))
            if offset >= length:
                return _Window([], more=True, last_seen=last, line_length=length)
            line = line[offset:]
        if len(lines) >= count:
            # One line past the window is enough to know something follows;
            # counting the rest would mean reading the whole file to say so.
            return _Window(lines, more=True, last_seen=last)
        if len(line) > budget:
            if lines:
                # The window is full. Stop before this line so the next read
                # starts on it whole: cutting it here would report a
                # truncation that did not happen.
                return _Window(lines, more=True, last_seen=last)
            # A minified bundle or a base64 blob is one line and can be
            # megabytes. Without cutting it the line budget is no budget at
            # all, and the caller gets the whole file it asked not to get. A
            # line over only by its line break fits: cut there, the next read
            # would be offered a start_char with nothing left after it.
            if len(line.rstrip("\r\n")) > budget:
                lines.append(line[:budget])
                return _Window(lines, more=True, last_seen=last, continues_at=offset + budget)
        budget -= len(line)
        lines.append(line)
    return _Window(lines, more=False, last_seen=last)


def _read_file(
    path: str,
    resolved: Path,
    start: int,
    count: int,
    start_char: int = 0,
    vision: bool = False,
    shell: bool = False,
) -> _Window:
    """A window of a file, read the way ``domyn.agents.core.documents`` reads files.

    A text file is read a window at a time, never whole. What has to be read
    whole goes through ``documents.extract_text`` instead: a document, which
    the converter parses whole; a CSV, whose reading depends on whether all of
    it is UTF-8; and a file that turns out not to be UTF-8, which may be a
    document under another name.

    Over ``MAX_DOCUMENT_BYTES`` nothing is converted. A file whose name says it
    is a document is refused unless it reads as text; any other file is read
    as text or refused as binary.
    """
    size = resolved.stat().st_size
    named = anydoc.format_from_path(resolved)
    if size > MAX_DOCUMENT_BYTES or named is None:
        try:
            return _read_window(resolved, start, count, start_char)
        except UnicodeDecodeError:
            if size > MAX_DOCUMENT_BYTES:
                if named not in (None, "csv"):
                    raise _too_large(path, size) from None
                raise _binary(path, resolved, vision=vision, shell=shell) from None
    try:
        extracted = documents.extract_text(resolved)
    except documents.NotTextError:
        raise _binary(path, resolved, vision=vision, shell=shell) from None
    except documents.DocumentError as error:
        raise _conversion_failure(path, error) from None
    if extracted.converted:
        return _document_window(extracted, start, count, start_char)
    # Read whole, but windowed as a text file is: newlines translated the same.
    return _window(io.StringIO(extracted.text, newline=None), start, count, start_char)


# The first bytes of the formats a model is likely to meet in a file that is not
# text. Documents (PDF, docx, ...) are converted to text before this point; these
# are the ones that are not.
_MAGIC: list[tuple[bytes, str]] = [
    (b"\x89PNG\r\n\x1a\n", "PNG image"),
    (b"\xff\xd8\xff", "JPEG image"),
    (b"GIF87a", "GIF image"),
    (b"GIF89a", "GIF image"),
    (b"SQLite format 3\x00", "SQLite database"),
    (b"\x7fELF", "ELF binary"),
    (b"\x1f\x8b", "gzip archive"),
    (b"BZh", "bzip2 archive"),
    (b"\xfd7zXZ\x00", "xz archive"),
    (b"7z\xbc\xaf\x27\x1c", "7z archive"),
    (b"PK\x03\x04", "ZIP archive"),
    (b"PK\x05\x06", "ZIP archive"),
    (b"%PDF-", "PDF document"),
    (b"BM", "BMP image"),
    (b"II*\x00", "TIFF image"),
    (b"MM\x00*", "TIFF image"),
    (b"\x00\x00\x01\x00", "ICO image"),
    (b"OggS", "Ogg stream"),
    (b"fLaC", "FLAC audio"),
    (b"PAR1", "Parquet file"),
    (b"MZ", "Windows executable"),
    (b"\xfe\xed\xfa\xce", "Mach-O binary"),
    (b"\xce\xfa\xed\xfe", "Mach-O binary"),
    (b"\xcf\xfa\xed\xfe", "Mach-O binary"),
]

# How to get at the content of a format that is not text, for the error message.
_INSPECT: dict[str, str] = {
    "SQLite database": "sqlite3",
    "ZIP archive": "unzip -l",
    "gzip archive": "zcat",
    "bzip2 archive": "bzcat",
    "xz archive": "xzcat",
    "7z archive": "7z l",
    "Parquet file": "Python with pyarrow or pandas",
    "ELF binary": "file, strings or objdump",
    "Windows executable": "file or strings",
    "Mach-O binary": "file, strings or objdump",
}


# What an ISO base media file (``....ftyp<brand>``) holds, by its major brand: the
# same box starts an MP4, a QuickTime movie, an M4A, and a HEIC or AVIF photo.
_FTYP_BRANDS: dict[bytes, str] = {
    **dict.fromkeys(
        (b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1"), "HEIC image"
    ),
    **dict.fromkeys((b"avif", b"avis"), "AVIF image"),
    b"qt  ": "QuickTime video",
    **dict.fromkeys((b"M4A ", b"M4B "), "M4A audio"),
}


def _sniff(head: bytes) -> str | None:
    """The kind of file ``head`` (its first bytes) starts, or None if not known."""
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WebP image"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "WAV audio"
    if head[4:8] == b"ftyp":
        return _FTYP_BRANDS.get(head[8:12], "MP4 video")
    if len(head) > 262 and head[257:262] == b"ustar":
        return "tar archive"
    for magic, kind in _MAGIC:
        if head.startswith(magic):
            return kind
    return None


def _image_size(resolved: Path) -> tuple[int, int] | None:
    """Width and height of an image, read from its header, or None.

    Pillow reads only the header to answer this, whatever comes before the frame in
    the file (a JPEG's EXIF block is often larger than any fixed number of bytes
    read up front). It is imported here, not with the module: the file tools' host
    imports this module for every call, and only an image needs it.
    """
    import warnings

    from PIL import Image

    try:
        with warnings.catch_warnings():
            # A huge image is only being measured here, never decoded.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(resolved) as image:
                width, height = image.size
    except Exception:  # any image Pillow cannot read just has no size
        return None
    return (width, height) if width and height else None


def _size(size: int) -> str:
    if size < 1024:
        return f"{size} bytes"
    if size < 1024 * 1024:
        return f"{max(1, round(size / 1024))} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _binary(
    path: str, resolved: Path, *, vision: bool = False, shell: bool = False
) -> WorkspaceError:
    """Say what a file that is not text is, and how to get at its content.

    A model told only "not UTF-8 text" tries the same file again under another
    name, or gives up. Naming the format — and, for an image, the one tool that
    can show it or the way to work from its pixels — is the next step. A tool is
    named only when this session has it: ``vision`` for ``read_image``, ``shell``
    for ``run_command``.
    """
    try:
        size = resolved.stat().st_size
        with resolved.open("rb") as file:
            head = file.read(512)
    except OSError:
        return WorkspaceError(f"'{path}' is not UTF-8 text. Binary files cannot be read here.")
    kind = _sniff(head)
    image = kind is not None and kind.endswith(" image")
    details: list[str] = []
    if image:
        dimensions = _image_size(resolved)
        if dimensions:
            details.append(f"{dimensions[0]}x{dimensions[1]}")
    details.append(_size(size))
    description = f"{kind or 'binary file'} ({', '.join(details)})"
    if image and vision:
        return WorkspaceError(f"'{path}' is a {description}, not text. Look at it with read_image.")
    if image and shell:
        return WorkspaceError(
            f"'{path}' is a {description}, not text, and this session cannot show you "
            "images. Work from its data with run_command: for example Python with Pillow "
            "for its pixels, or tesseract for any text in it. Install what is missing."
        )
    if image:
        return WorkspaceError(
            f"'{path}' is a {description}, not text, and no tool of this session can "
            "show an image or run a command to read it."
        )
    if shell:
        hint = _INSPECT.get(kind or "", "xxd or file")
        return WorkspaceError(
            f"'{path}' is a {description}, not text. Inspect it with run_command and a "
            f"tool for its format, such as {hint}."
        )
    return WorkspaceError(
        f"'{path}' is a {description}, not text, and no tool of this session can read it."
    )


def _too_large(path: str, size: int) -> WorkspaceError:
    return WorkspaceError(
        f"'{path}' is {_megabytes(size)}, over the {_megabytes(MAX_DOCUMENT_BYTES)} "
        "limit for converting a document. A document is converted whole, so reading "
        "part of it is not possible either. Retrying will not help; try a smaller or "
        "split-up version."
    )


def _refuse_hard_link(path: str, resolved: Path) -> None:
    """Refuse to write a file that has another name on disk.

    ``Workspace.resolve`` follows symlinks and ``..``, but a hard link has
    nothing to follow: the name is inside the workspace, the data may also be a
    file outside it, and writing through one name changes both. Checked before
    anything reads the file, so the file outside is not read either. A file
    that does not exist yet has no other name, and a directory always has more
    than one, so only existing files are checked.
    """
    if resolved.is_file() and resolved.stat().st_nlink > 1:
        raise WorkspaceError(
            f"'{path}' is a hard link: the same file also has another name, possibly "
            "outside the workspace, and writing here would change it there too. "
            "Write to a new file instead."
        )


def _refuse_text_over_document(path: str, resolved: Path) -> None:
    """Refuse to write text over a document, which ``read_file`` shows converted.

    What the model read of a document is a markdown conversion, not the file,
    and every write tool here writes plain text: writing that back, appending
    to it or editing it would replace the document instead of changing it, and
    a later read would show the text as if nothing had happened. Decided as
    reading decides (``documents.document_format``): a document under another
    name is protected, text under a document's name (a TSV saved as ``.xls``)
    is not, and a CSV is protected only when it is not UTF-8, the one kind that
    reads converted. A file over ``MAX_DOCUMENT_BYTES`` is never converted, so
    it is left to the approval gate.
    """
    if not resolved.is_file() or resolved.stat().st_size > MAX_DOCUMENT_BYTES:
        return
    kind = documents.document_format(resolved.read_bytes(), resolved)
    if kind is not None:
        raise WorkspaceError(
            f"'{path}' is a document ({kind}): what read_file shows of it is a markdown "
            "conversion, not its contents, and write_file, append_file and edit_file write "
            "plain text, so they would replace the document instead of changing it. Write "
            f"the changed text to a new file instead, such as "
            f"'{PurePosixPath(path).with_suffix('.md')}'."
        )


def _conversion_failure(path: str, error: documents.DocumentError) -> WorkspaceError:
    """What to tell the model about a document that could not be converted.

    Every one of these is a property of the file, so each says retrying will
    not help: a model told only "could not read it" tries again in a slightly
    different way.
    """
    if error.kind == "encrypted":
        reason = "is password-protected, so its content cannot be read"
    elif error.kind == "needs_ocr":
        reason = _needs_ocr(error)
    elif error.kind == "no_text":
        reason = "has no text the converter can extract"
    elif error.kind == "resource_limit":
        reason = (
            "could not be converted: it crosses a safety limit on how deeply "
            "nested or how heavily compressed a document may be, or on how long "
            "or how much memory reading one may take"
        )
    else:
        reason = (
            "could not be read as a document: it appears corrupt, truncated, or "
            "not the kind of file its extension claims"
        )
    return WorkspaceError(f"'{path}' {reason}. Retrying will not help.")


def _document_window(
    extracted: documents.Text, start: int, count: int, start_char: int = 0
) -> _Window:
    """Lines ``start..start+count-1`` of a document's converted text. The first
    window also says what the conversion left out."""
    window = _window(_document_lines(extracted.text), start, count, start_char)
    omitted = _omitted(extracted) if start == 1 and not start_char else ""
    return replace(window, document=True, omitted=omitted)


def _omitted(extracted: documents.Text) -> str:
    """A line saying what a PDF's text leaves out, or nothing.

    Each page not read and each image left out is marked on its page, but a
    later window may hold the mark, so it is said up front too, naming the
    pages: told only how many, a model reads on hunting for them.
    """
    pages, images = extracted.pages_not_read, extracted.images_not_read or 0
    if not pages and not images:
        return ""
    listed = []
    if pages:
        which = "is" if len(pages) == 1 else "are"
        listed.append(
            f"{_page_numbers(pages)} of its {extracted.page_count} pages, which {which} not text"
        )
    if images:
        listed.append(f"{images} image{'' if images == 1 else 's'} on its pages of text")
    each = "It is" if len(pages) + images == 1 else "Each is"
    return f"[Not included: {', and '.join(listed)}. {each} marked on its page.]"


def _needs_ocr(error: documents.DocumentError) -> str:
    """Why a PDF whose pages need OCR could not be read. Only when they are all
    its pages is it said to have no text: one the page reader cannot open is
    converted whole by anydoc, which refuses it for any page without text."""
    pages, count = error.pages, error.page_count
    if not pages or not count:
        return "could not be converted: it is scanned or made of images, and only text is read"
    if len(pages) == count:
        which = "its only page is" if count == 1 else f"all its {count} pages are"
        return f"has no text on any page: {which} scanned or made of images, and only text is read"
    verb = "is" if len(pages) == 1 else "are"
    return (
        f"could not be converted: {_page_numbers(pages)} of its {count} pages {verb} "
        "scanned or made of images, and only text is read"
    )


def _page_numbers(pages: tuple[int, ...]) -> str:
    """``page 32``, ``pages 2, 5-7``: consecutive pages joined into a run, and
    the runs past ``_LISTED_RUNS`` counted rather than listed."""
    runs: list[list[int]] = []
    for page in pages:
        if runs and page == runs[-1][-1] + 1:
            runs[-1].append(page)
        else:
            runs.append([page])
    shown, rest = runs[:_LISTED_RUNS], runs[_LISTED_RUNS:]
    listed = ", ".join(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}" for run in shown)
    if rest:
        listed += f" and {sum(len(run) for run in rest)} more"
    return f"page {listed}" if len(pages) == 1 else f"pages {listed}"


def _document_lines(text: str) -> Iterator[str]:
    """The converted text as lines no window has to cut.

    A converter's line is a paragraph, and a dense page can make one longer
    than a whole window. Cut the way a text file's line is cut, the rest of it
    could never be read, so it is split here instead: a document's line numbers
    count lines of the converted text anyway, never lines of the file.
    """
    for line in io.StringIO(text):
        while len(line) > MAX_READ_CHARS:
            yield line[:MAX_READ_CHARS]
            line = line[MAX_READ_CHARS:]
        yield line


def _megabytes(size: int) -> str:
    return f"{size / (1024 * 1024):.1f} MB"


# One replacement of an `edit_file` call. No docstring: it would reach the model.
class Edit(TypedDict):
    old: Annotated[str, Field(description="Exact text to replace.")]
    new: Annotated[str, Field(description="Text to put in its place; empty deletes old.")]


def _edits_as_sent(value: object) -> object:
    """The ``edits`` of a call in the shape ``Edit`` describes: read from JSON text, which
    some models send for a list, with ``old_string`` and the like under their own names.
    Anything else is left for the type to judge."""
    if isinstance(value, str):
        with contextlib.suppress(ValueError):
            value = json.loads(value)
    if not isinstance(value, list):
        return value
    names = (("old", _OLD_ALIASES), ("new", _NEW_ALIASES))
    return [
        {name: text for name, also in names if (text := _first_of(item, name, also)) is not None}
        if isinstance(item, dict)
        else item
        for item in value
    ]


def _first_of(item: Mapping[str, Any], name: str, aliases: Sequence[str]) -> Any:
    """``item[name]``, else the value of the first alias it has, else None."""
    if name in item:
        return item[name]
    return next((item[alias] for alias in aliases if alias in item), None)


def _replacements(
    old: str | None,
    new: str | None,
    edits: object,
) -> list[tuple[str, str]]:
    """The (old, new) pairs an edit_file call asks for, checked for shape.

    A missing ``new`` is an error, never an empty string: a model that leaves it
    out means to put new code there, and defaulting it to "" would delete code.
    """
    if edits is not None:
        if old is not None or new is not None:
            raise WorkspaceError(
                "Give either edits or old and new, not both. Put all changes to one "
                'file in edits: [{"old": ..., "new": ...}, ...].'
            )
        if isinstance(edits, str):
            # Some models send an array argument as its JSON text.
            with contextlib.suppress(ValueError):
                edits = json.loads(edits)
        if not isinstance(edits, (list, tuple)):
            raise WorkspaceError('edits must be a list of {"old": ..., "new": ...} replacements.')
        if not edits:
            raise WorkspaceError("edits is empty: give at least one replacement.")
        total = len(edits)
        pairs: list[tuple[str, str]] = []
        for position, item in enumerate(edits, 1):
            if not isinstance(item, dict):
                raise WorkspaceError(
                    f'edit {position} of {total}: each edit must be an object with "old" and "new".'
                )
            before = _first_of(item, "old", _OLD_ALIASES)
            after = _first_of(item, "new", _NEW_ALIASES)
            if not isinstance(before, str) or not before:
                raise WorkspaceError(
                    f'edit {position} of {total}: missing "old", the exact text to replace.'
                )
            if not isinstance(after, str):
                raise WorkspaceError(
                    f'edit {position} of {total}: missing "new", the text to put in its '
                    "place. An edit that deletes text passes an empty string."
                )
            pairs.append((before, after))
        return pairs
    if old is None:
        raise WorkspaceError(
            'edit_file takes edits: [{"old": ..., "new": ...}, ...], or old and new for '
            "one replacement."
        )
    if not isinstance(old, str) or not old:
        raise WorkspaceError("old must be the exact text to replace, and not empty.")
    if not isinstance(new, str):
        raise WorkspaceError(
            'Missing "new": the text to put in place of old. An edit that deletes text '
            "passes new as an empty string."
        )
    return [(old, new)]


def _apply_edits(
    content: str,
    pairs: list[tuple[str, str]],
    display: str,
) -> tuple[str, list[int]]:
    """Apply every replacement to the original text, or none of them.

    Each old text must match exactly once in the file as it was before the call,
    and no two matches may overlap. Returns the new text and the line each
    replacement starts on in it.
    """
    total = len(pairs)
    found: list[tuple[int, int, str, int]] = []
    for position, (old, new) in enumerate(pairs, 1):
        occurrences = content.count(old)
        if occurrences == 0:
            raise WorkspaceError(
                f"edit {position} of {total}: that text does not appear in {display}. "
                "Read the file again — it may not be what you expect."
            )
        if occurrences > 1:
            raise WorkspaceError(
                f"edit {position} of {total}: that text appears {occurrences} times in "
                f"{display}. Include more surrounding context so the match is unique."
            )
        start = content.index(old)
        found.append((start, start + len(old), new, position))
    ordered = sorted(found, key=lambda item: item[0])
    for earlier, later in itertools.pairwise(ordered):
        if later[0] < earlier[1]:
            raise WorkspaceError(
                f"edit {later[3]} of {total}: its old text overlaps edit {earlier[3]} "
                f"of {total}. Make the two old texts distinct."
            )
    pieces: list[str] = []
    lines: list[int] = []
    cursor = 0
    line = 1
    for start, end, new, _ in ordered:
        between = content[cursor:start]
        pieces.append(between)
        line += between.count("\n")
        lines.append(line)
        pieces.append(new)
        line += new.count("\n")
        cursor = end
    pieces.append(content[cursor:])
    return "".join(pieces), lines


def _listed(lines: list[int]) -> str:
    """Line numbers as a phrase: "line 12", "lines 12 and 40", "lines 12, 40 and 88"."""
    if len(lines) == 1:
        return f"line {lines[0]}"
    return f"lines {', '.join(str(number) for number in lines[:-1])} and {lines[-1]}"


def build_tools(
    workspace: Workspace, vision: bool = False, shell: bool = False
) -> dict[str, Callable[..., str]]:
    """Build every file callable bound to one workspace.

    ``vision`` says whether ``read_image`` is mounted in this session, and ``shell``
    whether ``run_command`` is, so that a file that is not text points only at a
    tool the session has.
    """

    def read_file(
        path: Annotated[
            str,
            Field(
                description="Path to the file, relative to the workspace root.",
                validation_alias=_PATH_ALIASES,
            ),
        ],
        start_line: Annotated[
            int,
            Field(ge=1, description="First line to return, counting from 1.", alias="offset"),
            ZERO_IS_THE_FIRST,
        ] = 1,
        max_lines: Annotated[
            int,
            Field(
                ge=0,
                description=f"How many lines to return. 0 returns up to {DEFAULT_READ_LINES}.",
                alias="limit",
            ),
        ] = 0,
        start_char: Annotated[
            int,
            Field(
                ge=0,
                description=(
                    "Where to start inside start_line, in characters from its start. Only for a "
                    "line cut because it was too long for one read: the note after it gives the "
                    "value."
                ),
            ),
        ] = 0,
    ) -> str:
        """Read a text file or a document, or a range of lines from it.

        Large files come back in pieces: read a window, then call again with
        start_line set past the end of what you got. A line too long for one
        read is cut, and the note after it gives the start_char to go on with.

        PDF, Word, Excel, PowerPoint, OpenDocument, RTF and EPUB files come back
        converted to markdown: headings as # headings, tables as | tables |, a
        spreadsheet as one table per sheet. Their line numbers count lines of
        that text, not of the file. A PDF's pages each start with a
        "<!-- Page N -->" line, N counting the file's pages from 1, not the
        numbers printed on them. What a PDF holds that is not text, a scanned
        page or a large image, is not read: it is marked on its page with a
        line in [brackets] saying why, and the first lines say what was left
        out. A document cannot be changed with write_file, append_file or
        edit_file, which write plain text.
        """
        resolved = workspace.resolve(path, must_exist=True)
        if resolved.is_dir():
            raise WorkspaceError(f"'{path}' is a directory. Use list_dir for that.")

        start = _positive_int(start_line, 1)
        count = _positive_int(max_lines, DEFAULT_READ_LINES)
        offset = _positive_int(start_char, 0)

        window = _read_file(path, resolved, start, count, offset, vision, shell)

        if window.line_length is not None:
            raise WorkspaceError(
                f"'{path}' line {start} has {window.line_length} characters, so there is "
                f"nothing at character {offset}."
            )
        if not window.lines:
            if window.last_seen == 0:
                # A document with no text in it is not an empty file.
                return "(no text in this document)" if window.document else "(empty file)"
            # An empty result and a genuinely empty file look identical to a
            # model; saying how long the file is turns a dead end into a retry.
            raise WorkspaceError(
                f"'{path}' has {window.last_seen} lines, so there is nothing at line {start}."
            )

        body = "".join(window.lines)
        if window.omitted:
            body = f"{window.omitted}\n\n{body}"
        first, final = start, start + len(window.lines) - 1
        if not window.more and start == 1 and not offset:
            return body

        span = f"lines {first}-{final}"
        if offset:
            span += f", line {first} from character {offset}"
        if window.continues_at is not None:
            # Continuing from the next line would silently skip the rest of
            # the one that was cut: the way on is inside it.
            note = (
                f"\n\n[{span}; line {final} continues — read on with "
                f"start_line={final}, start_char={window.continues_at}]"
            )
        elif window.more:
            note = f"\n\n[{span}; more follow — read on with start_line={final + 1}]"
        else:
            note = f"\n\n[{span}, end of file]"
        return body.rstrip("\n") + note

    def list_dir(
        path: Annotated[
            str,
            Field(
                description=(
                    "Directory to list, relative to the workspace root. The root itself when not "
                    "given."
                ),
                validation_alias=_FOLDER_ALIASES,
            ),
        ] = ".",
    ) -> str:
        """List the contents of a directory."""
        resolved = workspace.resolve(path, must_exist=True)
        if not resolved.is_dir():
            raise WorkspaceError(f"'{path}' is not a directory.")
        # One entry the system will not describe (macOS refuses `.Trash`, `Library`… in a
        # home folder a container was not allowed into) must not fail the whole listing.
        kinds = {entry: _kind(entry) for entry in resolved.iterdir()}
        entries = sorted(kinds, key=lambda p: (kinds[p] != "dir ", p.name.lower()))
        lines = [
            f"{kinds[entry]}  {workspace.display(entry)}"
            for entry in entries[:MAX_LISTED]
            if not is_ignored(entry, workspace.root)
        ]
        if len(entries) > MAX_LISTED:
            lines.append(f"... and {len(entries) - MAX_LISTED} more")
        return "\n".join(lines) or "(empty)"

    def glob_files(
        pattern: Annotated[
            str,
            Field(
                description="Glob pattern, relative to `path`. Not an absolute path and no '..'.",
                validation_alias=AliasChoices("glob", "glob_pattern"),
            ),
        ],
        path: Annotated[
            str,
            Field(
                description=(
                    "Folder to search in, relative to the workspace root or an absolute path "
                    "inside one of the allowed folders. The whole workspace when not given."
                ),
                validation_alias=_FOLDER_ALIASES,
            ),
        ] = ".",
    ) -> str:
        """Find files by name pattern, e.g. '**/*.py' or 'src/*.ts'."""
        base = workspace.resolve(path, must_exist=True)
        if not base.is_dir():
            raise WorkspaceError(f"'{path}' is not a directory.")
        found = [
            workspace.display(p)
            for p in _matches(workspace, base, pattern, "pattern")
            if _is_file(p)
        ]
        if not found:
            return f"No files match {pattern!r}."
        if len(found) > MAX_LISTED:
            return "\n".join(found[:MAX_LISTED]) + f"\n... and {len(found) - MAX_LISTED} more"
        return "\n".join(found)

    def grep(
        pattern: Annotated[
            str,
            Field(
                description="Regular expression to search for.",
                validation_alias=AliasChoices("query", "regex"),
            ),
        ],
        path: Annotated[
            str,
            Field(
                description=(
                    "The directory to search in, or one file, relative to the workspace root. The"
                    " whole workspace when not given."
                ),
                validation_alias=_FOLDER_ALIASES,
            ),
        ] = ".",
        glob: Annotated[
            str,
            Field(
                description=(
                    "Which files under path to search. Without a '/' it matches the file name at "
                    "any depth, e.g. '*.py'; with one, the path from the workspace root, e.g. "
                    "'src/**/*.py'. Every file when not given. Not used when path is a file."
                ),
                validation_alias=AliasChoices("file_pattern", "include"),
            ),
        ] = "**/*",
    ) -> str:
        """Search file contents for a regular expression.

        Only text files are searched: PDF, Word, Excel and other documents are
        not, so read those with read_file instead.
        """
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise WorkspaceError(f"{pattern!r} is not a valid regular expression: {exc}") from None

        scope = workspace.resolve(path, must_exist=True)
        candidates = [scope] if scope.is_file() else _files_to_search(workspace, scope, glob)
        hits: list[str] = []
        searched = 0
        for candidate in candidates:
            try:
                text = candidate.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                # Binary files and unreadable ones are skipped rather than
                # reported: a search that lists every image it could not read is
                # a search whose output nobody reads.
                continue
            searched += 1
            for number, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    hits.append(f"{workspace.display(candidate)}:{number}: {line.strip()[:200]}")
                    if len(hits) >= MAX_MATCHES:
                        hits.append(f"... stopped at {MAX_MATCHES} matches; narrow the search")
                        return "\n".join(hits)
        if hits:
            return "\n".join(hits)
        # Two different answers. "No matches" read after a search that read no
        # file is taken for "the text is not there", when the arguments were wrong.
        where = workspace.display(scope)
        if not searched:
            if scope.is_file():
                return f"Nothing was searched: {where!r} is not a text file."
            return f"Nothing was searched: no text file under {where!r} matches the glob {glob!r}."
        files = "1 file" if searched == 1 else f"{searched} files"
        return f"No matches for {pattern!r} in {files} under {where!r}."

    def write_file(
        path: Annotated[
            str,
            Field(
                description="Path to write, relative to the workspace root.",
                validation_alias=_PATH_ALIASES,
            ),
        ],
        content: Annotated[
            str,
            Field(
                description="The full new contents of the file.", validation_alias=_CONTENT_ALIASES
            ),
        ],
    ) -> str:
        """Create a file or replace its entire contents."""
        workspace.refuse_write(path)
        resolved = workspace.resolve(path)
        _refuse_hard_link(path, resolved)
        _refuse_text_over_document(path, resolved)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        existed = resolved.exists()
        resolved.write_text(content, encoding="utf-8")
        verb = "Overwrote" if existed else "Created"
        return f"{verb} {workspace.display(resolved)} ({len(content)} characters)."

    def append_file(
        path: Annotated[
            str,
            Field(
                description="Path to append to, relative to the workspace root.",
                validation_alias=_PATH_ALIASES,
            ),
        ],
        content: Annotated[
            str, Field(description="Text to add at the end.", validation_alias=_CONTENT_ALIASES)
        ],
    ) -> str:
        """Add text to the end of a file, creating it if needed.

        Use this to write a long file in several smaller pieces instead of one
        large call.
        """
        workspace.refuse_write(path)
        resolved = workspace.resolve(path)
        _refuse_hard_link(path, resolved)
        _refuse_text_over_document(path, resolved)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with resolved.open("a", encoding="utf-8") as handle:
            handle.write(content)
        return f"Appended {len(content)} characters to {workspace.display(resolved)}."

    def edit_file(
        path: Annotated[
            str,
            Field(
                description="File to edit, relative to the workspace root.",
                validation_alias=_PATH_ALIASES,
            ),
        ],
        # Null is taken but not offered: it only means the argument was left out.
        old: Annotated[
            str | SkipJsonSchema[None],
            Field(
                description="Exact text to replace, for a single edit.",
                validation_alias=AliasChoices(*_OLD_ALIASES),
            ),
        ] = None,
        new: Annotated[
            str | SkipJsonSchema[None],
            Field(
                description="Text to put in its place, for a single edit.",
                validation_alias=AliasChoices(*_NEW_ALIASES),
            ),
        ] = None,
        edits: Annotated[
            list[Edit] | SkipJsonSchema[None],
            Field(description='Several replacements, each an object with "old" and "new".'),
            BeforeValidator(_edits_as_sent),
        ] = None,
    ) -> str:
        """Replace exact pieces of text in a file, several in one call.

        Put all changes to one file in one call: pass edits, a list of
        {"old": ..., "new": ...} replacements. Each old text must appear exactly
        once in the file as it was before the call, so include enough surrounding
        context to make it unique, and the edits must not overlap. It is all or
        nothing: if one edit fails, none is written. A single replacement may
        still be given as old and new.
        """
        workspace.refuse_write(path)
        resolved = workspace.resolve(path, must_exist=True)
        _refuse_hard_link(path, resolved)
        _refuse_text_over_document(path, resolved)
        content = _read_text(path, workspace)
        display = workspace.display(resolved)
        replacements = _replacements(old, new, edits)
        updated, lines = _apply_edits(content, replacements, display)
        resolved.write_text(updated, encoding="utf-8")
        count = len(replacements)
        word = "replacement" if count == 1 else "replacements"
        return f"Edited {display}: {count} {word}, at {_listed(lines)}."

    return {
        "read_file": read_file,
        "list_dir": list_dir,
        "glob_files": glob_files,
        "grep": grep,
        "write_file": write_file,
        "append_file": append_file,
        "edit_file": edit_file,
    }


def host_path(path: object, workspace: Workspace) -> object:
    """A path as the user means it on this machine, for a body that runs in a container.

    The container's ``~`` is its own scratch home, and the workspace is mounted at its
    *resolved* host path, so ``~/work/a.md`` or ``/tmp/work/a.md`` (``/private/tmp`` on
    macOS) would name nothing there. Expanded and resolved here, where the user's
    filesystem is, they name what is mounted. Only a result inside a mounted root is
    used: any other absolute path is the container's own (its ``/tmp``, ``/etc``) and
    is left as written, and a ``~`` that leads outside the mounts becomes the host path,
    which the container does not have: not found, the boundary working. Relative paths
    stay relative to the workspace root.
    """
    if not isinstance(path, str) or not (path.startswith("~") or os.path.isabs(path)):
        return path
    try:
        expanded = Path(path).expanduser()
        resolved = expanded.resolve()
    except (OSError, RuntimeError, ValueError):
        return path
    if workspace.contains(resolved):
        return str(resolved)
    return str(expanded) if path.startswith("~") else path


_WRITE_OPERATIONS = frozenset({"write_file", "append_file", "edit_file"})

# Names models send for a file tool's arguments, accepted when the declared name is
# absent; those of a single argument are in the tool's signature.
_PATH_NAMES = ["file_path", "filePath", "filename", "file"]
_PATH_ALIASES = AliasChoices(*_PATH_NAMES)
_FOLDER_ALIASES = AliasChoices(*_PATH_NAMES, "directory", "dir", "dir_path")
_OLD_ALIASES = ["old_string", "old_str", "old_text", "oldText"]
_NEW_ALIASES = ["new_string", "new_str", "new_text", "newText"]
_CONTENT_ALIASES = AliasChoices("contents", "text")


def _hosted(
    name: str,
    func: Callable[..., str],
    workspace: Workspace,
    host: "CommandBackend",
    vision: bool = False,
    shell: bool = False,
) -> Callable[..., Awaitable[str]]:
    """``func``, with its body run by ``host`` (see the end of this module) and the same signature.

    ``conversation_id`` is added for the runner to fill in: it is how the backend
    finds the conversation's container, and never reaches the model.
    """

    async def hosted(**arguments: Any) -> str:
        conversation_id = arguments.pop("conversation_id", "")
        # Refused here, on the host: the body is run against a workspace rebuilt from its
        # roots alone, and an image of another release would not know the flag anyway.
        if name in _WRITE_OPERATIONS:
            workspace.refuse_write(arguments.get("path", ""))
        # Idempotent, and where an `auto` backend decides: what it decides is what it
        # says to do next.
        await host.start()
        where = host.tool_host
        if where is not None and "path" in arguments:
            arguments["path"] = host_path(arguments["path"], workspace)
        if where is None:
            # In this process is this machine: `local` by another name (see `refuse_local_unless_allowed`).
            refuse_local_unless_allowed()
            return await asyncio.to_thread(
                run_file_operation,
                name,
                arguments,
                root=workspace.root,
                extra_roots=workspace.extra_roots,
                vision=vision,
                shell=shell,
            )
        result = await host.run(
            where.command,
            timeout=TOOL_BODY_SECONDS,
            conversation_id=conversation_id,
            stdin=request_text(
                name,
                arguments,
                root=workspace.root,
                extra_roots=(*workspace.extra_roots, *where.roots),
                vision=vision,
                shell=shell,
            ),
        )
        return answer_of(result, name)

    signature = inspect.signature(func)
    conversation = inspect.Parameter(
        "conversation_id", inspect.Parameter.KEYWORD_ONLY, default="", annotation=str
    )
    hosted.__signature__ = signature.replace(  # type: ignore[attr-defined]
        parameters=[*signature.parameters.values(), conversation]
    )
    hosted.__name__ = func.__name__
    hosted.__doc__ = func.__doc__
    hosted.__annotations__ = {**func.__annotations__, "conversation_id": str}
    return hosted


def _kind(entry: Path) -> str:
    """``dir ``, ``file`` or ``?   `` for an entry the system will not describe."""
    try:
        return "dir " if entry.is_dir() else "file"
    except OSError:
        return "?   "


def _is_file(entry: Path) -> bool:
    try:
        return entry.is_file()
    except OSError:
        return False


def refuse_local_unless_allowed() -> None:
    """Refuse to run a tool body in this process when the host does not allow ``local``.

    A body run here reads and writes this machine's disk, which is what ``local`` means,
    whichever backend led here: none (``file_tools(host=None)``), an ``auto`` that fell
    back, or a backend written outside the package that has no tool host. The check is
    here and not on the module because this module is needed where ``local`` is not:
    for the declarations of tools whose bodies run in a container, and in the container
    itself, whose tool host runs these bodies. Imported here, so that the tool host,
    which never reaches this branch, loads none of the backends.
    """
    from domyn.agents.tools.builtin.backends.base import refuse_if_disabled

    refuse_if_disabled("local")


def file_tools(
    workspace: Workspace,
    host: "CommandBackend | None" = None,
    vision: bool = False,
    shell: bool = False,
) -> list[Any]:
    """Every file tool, gated according to what it can damage.

    With a ``host``, the bodies run where it runs commands; without one, here, which
    the host must allow (``local`` in ``DOMYN_ALLOWED_BACKENDS``). ``vision`` and
    ``shell`` say whether ``read_image`` and ``run_command`` are mounted, so a file
    that is not text points only at a tool the session has.
    """
    from domyn.agents.tools.function_tool import FunctionTool

    if host is None:
        refuse_local_unless_allowed()

    built = build_tools(workspace, vision=vision, shell=shell)
    gated = _WRITE_OPERATIONS

    tools: list[Any] = []
    for name, func in built.items():
        tools.append(
            FunctionTool(
                func=(
                    func
                    if host is None
                    else _hosted(name, func, workspace, host, vision=vision, shell=shell)
                ),
                approval_type=ApprovalType.USER_CONFIRM if name in gated else None,
                # The path, so "keep editing this file" is expressible and
                # "write anywhere" is not.
                approval_subject=["path"] if name in gated else None,
            )
        )
    return tools


# --- running a tool body where the backend runs it --------------------------------------
#
# A tool is its declaration (schema, approval, what the model reads), which stays in the
# process that runs the agent, and its body, which is one of the functions above and runs
# wherever the backend puts it. On this machine that is this process. In a container it is
# one `main()` per call, so a file written by a command is the file `read_file` reads and a
# path a skill names means the same thing to both. The request and the answer are one JSON
# document each, on stdin and stdout, so a backend needs nothing but a way to run a command
# and pipe text to it. Only the file tools need this: the browser goes through the
# backend's shell, which already runs in the container.
#
# The request: {"operation": "read_file", "arguments": {...}, "root": "/work",
# "extra_roots": [...]}. The answer: {"ok": true, "result": "..."}, or {"ok": false,
# "error": "...", "workspace": true} when the tool refused (a path outside the workspace,
# a missing file) rather than broke.


TOOL_BODY_SECONDS = 120.0
"""How long a tool body may run in a container before the backend gives up on it."""
IMAGE_OPERATION = "load_image"
"""Not a tool: used by read image to read the image from the container."""


class OperationError(RuntimeError):
    """A tool body failed in the container for a reason that is not a refusal."""


def run_file_operation(
    operation: str,
    arguments: Mapping[str, Any],
    *,
    root: str | Path,
    extra_roots: Sequence[str | Path] = (),
    vision: bool = False,
    shell: bool = False,
) -> str:
    """Run one file tool against a workspace, in this process."""
    workspace = Workspace.at(root, also=extra_roots)
    if operation == IMAGE_OPERATION:
        from domyn.agents.tools.builtin.images import (
            load_image,  # Pillow is loaded only when reading an image
        )

        image, media_type = load_image(workspace=workspace, **arguments)
        return f"data:{media_type};base64,{base64.b64encode(image).decode()}"
    tools = build_tools(workspace, vision=vision, shell=shell)
    if operation not in tools:
        raise OperationError(f"unknown file operation: {operation}")
    return tools[operation](**arguments)


def serve(request: Mapping[str, Any]) -> dict[str, Any]:
    """The answer to one request: never raises, so the caller always has JSON to read."""
    try:
        result = run_file_operation(
            request["operation"],
            request["arguments"],
            root=request["root"],
            extra_roots=request.get("extra_roots", ()),
            vision=bool(request.get("vision", False)),
            shell=bool(request.get("shell", False)),
        )
    except WorkspaceError as exc:
        return {"ok": False, "error": str(exc), "workspace": True}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "workspace": False}
    return {"ok": True, "result": result}


def parse_answer(text: str) -> str:
    """The result in an answer, or the exception it stands for.

    The answer is the last line: anything a library printed first is not part of it.
    """
    lines = text.strip().splitlines()
    try:
        answer = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise OperationError("the container returned no answer") from exc
    if answer.get("ok"):
        return str(answer["result"])
    message = str(answer.get("error", "the operation failed"))
    raise WorkspaceError(message) if answer.get("workspace") else OperationError(message)


def answer_of(result: "CommandResult", operation: str) -> str:
    """What a tool body run through a backend returned, or the exception it stands for."""
    if result.backend_error:
        raise OperationError(result.backend_error)
    if result.timed_out:
        raise OperationError(f"{operation} took longer than {TOOL_BODY_SECONDS:.0f}s")
    if result.exit_code not in (0, None) and not result.stdout.strip():
        raise OperationError(f"{operation} failed: {result.stderr.strip()[-300:]}")
    return parse_answer(result.stdout)


def request_text(
    operation: str,
    arguments: Mapping[str, Any],
    *,
    root: Path,
    extra_roots: Sequence[PurePath],
    vision: bool = False,
    shell: bool = False,
) -> str:
    return json.dumps(
        {
            "operation": operation,
            "arguments": dict(arguments),
            "root": str(root),
            "extra_roots": [str(one) for one in extra_roots],
            "vision": vision,
            "shell": shell,
        }
    )


def main() -> int:
    """One request on stdin, one answer on stdout. A container starts it through
    ``backends/docker/tool_host.py``, which spares it importing the whole tools package."""
    answer = serve(json.loads(sys.stdin.read()))
    sys.stdout.write(json.dumps(answer) + "\n")
    return 0
