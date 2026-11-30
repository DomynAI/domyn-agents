"""Check that an HTML document is one file: everything it shows is inside it.

    python check_html.py document.html          # a report; exit status 1 if it needs another file
    python check_html.py document.html --json   # the same, as JSON

A document is handed on as a single file (attached, uploaded, opened offline), so anything it
loads from beside it, or from the network, is missing where it lands. What it reports:

- a script, stylesheet, font or picture loaded from a file or an address (`<script src>`,
  `<link href>`, `<img src>`, `srcset`, `<source>`, SVG `<image href>`, a CSS `url(...)` or
  `@import`), unless it is a `data:` URL;
- a frame of any kind (`<iframe>`, `<frame>`, `<object>`, `<embed>`), which is always another
  document.

Links the reader clicks (`<a href>`) are not loads and are left alone, and so are fragment
references (`url(#gradient)`, `<use href="#icon">`). What is inside a `<script>` is code, not
markup, and is not read.

Standard library only.
"""

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

FRAMES = {"iframe", "frame", "object", "embed", "portal"}
# Attributes that load what they name, by tag. `href` on <a> and <area> is a link, not a load.
LOADS = {
    "script": ("src",),
    "link": ("href",),
    "img": ("src", "srcset"),
    "source": ("src", "srcset"),
    "video": ("src", "poster"),
    "audio": ("src",),
    "track": ("src",),
    "input": ("src",),
    "image": ("href", "xlink:href"),
    "use": ("href", "xlink:href"),
    "feimage": ("href", "xlink:href"),
}
CSS_URL = re.compile(r"""url\(\s*(['"]?)(.*?)\1\s*\)""", re.IGNORECASE | re.DOTALL)
CSS_IMPORT = re.compile(r"@import\b", re.IGNORECASE)
DESCRIPTOR = re.compile(r"^\d+(\.\d+)?[wxh],?$")


@dataclass(frozen=True)
class Problem:
    kind: str
    detail: str
    line: int


def _inside(value: str) -> bool:
    """A reference that needs no other file: a data: URL or a fragment of this document."""
    value = value.strip()
    return not value or value.startswith("#") or value[:5].lower() == "data:"


def _srcset(value: str) -> list[str]:
    """The addresses of a srcset ("a.png 1x, data:image/png;base64,AAA 2x"). A data: URL
    holds commas, so it is split on whitespace and the descriptors (1x, 640w) dropped."""
    return [token.rstrip(",") for token in value.split() if not DESCRIPTOR.match(token)]


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found: list[Problem] = []
        self._in_style = False

    def _add(self, kind: str, detail: str) -> None:
        self.found.append(Problem(kind, detail[:200], self.getpos()[0]))

    def _css(self, text: str) -> None:
        for match in CSS_URL.finditer(text):
            if not _inside(match.group(2)):
                self._add("CSS loads another file", f"url({match.group(2).strip()})")
        if CSS_IMPORT.search(text):
            self._add("CSS loads another file", "@import")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name.lower(): value or "" for name, value in attrs}
        if tag in FRAMES:
            self._add("a frame", f"<{tag}> {values.get('src') or values.get('data') or ''}".strip())
        for name in LOADS.get(tag, ()):
            if name not in values:
                continue
            refs = _srcset(values[name]) if name == "srcset" else [values[name]]
            for ref in refs:
                if not _inside(ref):
                    self._add("loads another file", f"<{tag} {name}={ref.strip()!r}>")
        if "style" in values:
            self._css(values["style"])
        if tag == "style":
            self._in_style = True

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag == "style":
            self._in_style = False

    def handle_endtag(self, tag: str) -> None:
        if tag == "style":
            self._in_style = False

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self._css(data)


def check_text(html: str) -> list[Problem]:
    """Every reference in `html` that needs another file, in document order."""
    reader = _Reader()
    reader.feed(html)
    reader.close()
    return reader.found


def check(path: Path) -> list[Problem]:
    return check_text(Path(path).read_text(encoding="utf-8"))


def _size(n: int) -> str:
    return f"{n / 1_000_000:.1f} MB" if n >= 1_000_000 else f"{n / 1000:.0f} KB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("html", type=Path)
    parser.add_argument("--json", action="store_true", help="print the problems as JSON")
    args = parser.parse_args(argv)
    found = check(args.html)
    if args.json:
        print(json.dumps([asdict(p) for p in found], indent=2, ensure_ascii=False))
    elif not found:
        print(f"{args.html}: one file ({_size(args.html.stat().st_size)})")
    else:
        print(f"{args.html}: needs {len(found)} other file(s)")
        for p in found:
            print(f"  line {p.line}: {p.kind}: {p.detail}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
