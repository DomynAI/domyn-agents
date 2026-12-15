"""HTML documents and infographics as one file, in the house style the PDFs and slides use:
the shared palette (its backgrounds included) and DM Sans, taken from `skills/builtin/resources/`.

    import sys
    sys.path.insert(0, "<dir of this SKILL.md>/scripts")
    import html_page as h

    body = "".join([
        h.section("<h1>Sales grew 18% in 2026</h1><p class='intro'>Every region grew.</p>"),
        h.tiles([("18%", "growth on 2025"), ("4.2M", "revenue, EUR")]),
        h.image(Path("onboarding.png"), alt="Revenue by region", caption="Revenue by region"),
        h.callout("<b>Next.</b> Extend the offer to the south."),
    ])
    h.write(Path("Sales 2026.html"), body, title="Sales 2026")

The page is one file: the fonts are embedded as `data:` URLs, every picture is put in with
`image()` (a `data:` URL too), the styles are inline, and `write()` refuses a page that would
load anything from beside it or from the network (`check_html.py`, beside this file). An
interactive chart goes in the same way: its markup in `body`, plotly.js once in `head=`
(the `interactive-charts` skill says how).

Nothing about the look is written here. Every colour is read from the palette (`PALETTE`) by
key, never as hex; the size of every text role from the typography (`TYPOGRAPHY`); and the
settings a document shares with the PDFs (text colours and leading, the title rule, callouts,
tables, which backgrounds a page or a band may use) from `pdf_layout.json`, beside this file
(`LAYOUT`), so an HTML document and a PDF of the same content look alike.

The resources are found from this file's place in the tree (`parents[3]`, i.e.
`skills/builtin/`), so the module is imported from the skill, never copied out of it.

Standard library only.
"""

import base64
import json
import re
from collections.abc import Iterable, Sequence
from functools import cache
from html import escape as _escape
from html import unescape
from pathlib import Path

import check_html

__all__ = [
    "LAYOUT",
    "PALETTE",
    "TYPOGRAPHY",
    "callout",
    "color",
    "escape",
    "image",
    "page",
    "section",
    "table",
    "tiles",
    "write",
]

RESOURCES = Path(__file__).resolve().parents[3] / "resources"
FONTS = RESOURCES / "assets" / "fonts"
PALETTE = json.loads((RESOURCES / "palette.json").read_text(encoding="utf-8"))
TYPOGRAPHY = json.loads((RESOURCES / "typography.json").read_text(encoding="utf-8"))
LAYOUT = json.loads(
    Path(__file__).resolve().with_name("pdf_layout.json").read_text(encoding="utf-8")
)

FAMILY = "DM Sans"
# The widest the content runs, in CSS pixels; narrower screens get the whole width.
TEXT_WIDTH = 1100
SIDE_PADDING = 32
GRID_GAP = 24
# The width to draw a chart at (`seaborn_style.figure(width=...)`): the text column, and one
# of two charts side by side in a grid. `image()` shows a PNG at the size it was drawn, so
# its labels have the page's body size.
CHART_WIDTH = TEXT_WIDTH - 2 * SIDE_PADDING
HALF_CHART_WIDTH = (CHART_WIDTH - GRID_GAP) // 2
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def escape(text: str) -> str:
    """Plain text made safe inside markup: `&`, `<`, `>` and quotes."""
    return _escape(str(text), quote=True)


def color(key: str) -> str:
    """A palette colour by its dotted key ("text.light_background.body", "primary")."""
    node: object = PALETTE
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ValueError(f"no colour {key!r} in the palette")
        node = node[part]
    if not isinstance(node, str):
        raise ValueError(f"{key!r} is not a single colour in the palette")
    return node


def _rgba(spec: dict[str, object]) -> str:
    hex_colour = str(spec["color"]).lstrip("#")
    r, g, b = (int(hex_colour[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {spec['alpha']})"


def background(name: str) -> str:
    """A palette background as a CSS value: a colour, or a gradient drawn as the slides draw
    it, linear at `angle` degrees clockwise from left-to-right (CSS counts from the top, hence
    the 90) or radial from the top-left corner."""
    if name not in PALETTE["backgrounds"]:
        raise ValueError(f"no background {name!r}: one of {', '.join(PALETTE['backgrounds'])}")
    spec = PALETTE["backgrounds"][name]
    if isinstance(spec, str):
        return spec
    stops = ", ".join(f"{s['color']} {s['pos'] * 100:g}%" for s in spec["stops"])
    if spec["gradient"] == "radial":
        return f"radial-gradient(circle farthest-corner at 0 0, {stops})"
    return f"linear-gradient({90 + spec['angle']}deg, {stops})"


def _role(name: str) -> str:
    """font-size, weight and style of a typography role, with the layout's leading."""
    role = TYPOGRAPHY["roles"][name]
    style = TYPOGRAPHY["styles"][role["style"]]
    return (
        f"font-size: {role['size']}pt; font-weight: {700 if style['bold'] else 400}; "
        f"font-style: {'italic' if style.get('italic') else 'normal'};"
    )


def _text(name: str) -> str:
    """The CSS of one of the layout's text styles: its role (or font and size), colour, leading."""
    spec = LAYOUT["text"][name]
    if "role" in spec:
        declarations = _role(spec["role"])
    else:
        style = TYPOGRAPHY["styles"][spec["font"]]
        declarations = f"font-size: {spec['size']}pt; font-weight: {700 if style['bold'] else 400};"
    if "leading" in spec:
        declarations += f" line-height: {spec['leading']}pt;"
    if "color" in spec:
        declarations += f" color: {color(spec['color'])};"
    return declarations


@cache
def _font_faces() -> str:
    """@font-face for every DM Sans style the typography ships (regular, bold and their
    italics), as data: URLs, so the page has its font wherever it is opened."""
    faces, seen = [], set()
    for style in TYPOGRAPHY["styles"].values():
        if style["family"] != FAMILY or not style["file"] or style["file"] in seen:
            continue
        seen.add(style["file"])
        data = base64.b64encode((FONTS / style["file"]).read_bytes()).decode("ascii")
        faces.append(
            f'@font-face {{ font-family: "{FAMILY}"; '
            f"src: url(data:font/ttf;base64,{data}) format('truetype'); "
            f"font-weight: {700 if style['bold'] else 400}; "
            f"font-style: {'italic' if style.get('italic') else 'normal'}; }}"
        )
    return "\n".join(faces)


def _css(page_background: str) -> str:
    light, dark = PALETTE["text"]["light_background"], PALETTE["text"]["dark_background"]
    lines, surfaces = PALETTE["lines"], PALETTE["surfaces"]
    rule, table_spec, box = LAYOUT["h1_rule"], LAYOUT["table"], LAYOUT["callout"]
    shadow = _rgba(surfaces["shadow_light"])
    scale = TYPOGRAPHY["scale"]
    # Tiles: never narrower than `tile_width`, and never more columns than `tiles()` asks for
    # (`--cols`), so 6 tiles are 3 + 3 rather than the 4 + 2 that fit. Below the width that
    # holds 4 tiles in a row, 4 tiles are 2 + 2 rather than 3 + 1.
    tile_width, tile_gap = 200, 16
    four_tiles = 4 * tile_width + 3 * tile_gap + 2 * SIDE_PADDING
    tile_share = f"calc((100% - (var(--cols, 4) - 1) * {tile_gap}px) / var(--cols, 4) - 0.5px)"
    # A band is always on a cover background, all dark: its text takes the dark colours.
    bands = "\n".join(
        f".band-{name} {{ background: {background(name)}; }}"
        for name in LAYOUT["backgrounds"]["cover"]
    )
    return f"""{_font_faces()}
* {{ box-sizing: border-box; }}
html {{ background: {background(page_background)}; min-height: 100%; }}
body {{ margin: 0; font-family: "{FAMILY}", system-ui, sans-serif; {_text("body")} }}
main {{ max-width: {TEXT_WIDTH}px; margin: 0 auto; padding: 48px {SIDE_PADDING}px 64px; }}
h1 {{ {_text("h1")} margin: {LAYOUT["text"]["h1"].get("space_before", 0)}pt 0 0; }}
h1::after {{ content: ""; display: block; width: 48px;
  border-bottom: {max(rule["width"], 2)}px solid {color(rule["color"])};
  margin: {rule["space_before"]}pt 0 {rule["space_after"]}pt; }}
h2 {{ {_text("h2")} margin: {LAYOUT["text"]["h2"]["space_before"]}pt 0
  {LAYOUT["text"]["h2"]["space_after"]}pt; }}
h3 {{ {_text("h3")} margin: {LAYOUT["text"]["h3"]["space_before"]}pt 0
  {LAYOUT["text"]["h3"]["space_after"]}pt; }}
p, li {{ {_text("body")} margin: 0 0 {LAYOUT["text"]["body"]["space_after"]}pt; }}
.intro {{ {_text("intro")} margin: 0 0 {LAYOUT["text"]["intro"]["space_after"]}pt; }}
a {{ color: inherit; text-decoration: underline; }}
figure.chart {{ margin: 0 0 {LAYOUT["chart"]["space_after"]}pt; }}
figure.chart img {{ display: block; max-width: 100%; height: auto; }}
figcaption, .source {{ {_text("caption")} margin-top: {LAYOUT["text"]["caption"]["space_before"]}pt; }}
.band {{ border-radius: 16px; padding: 40px; margin: 0 0 24px; color: {dark["body"]}; }}
{bands}
.band h1, .band h2, .band h3, .band .intro {{ color: {dark["heading"]}; }}
.band h1::after {{ border-color: {lines["title_rule_dark"]}; }}
.band p, .band li {{ color: {dark["body"]}; }}
.tiles {{ display: grid; gap: {tile_gap}px; margin: 0 0 24px;
  grid-template-columns: repeat(auto-fit, minmax(max({tile_width}px, {tile_share}), 1fr)); }}
@media (max-width: {four_tiles - 1}px) {{ .tiles[data-cols="4"] {{ --cols: 2 !important; }} }}
.tile {{ background: {surfaces["card_light"]}; border: 1px solid {lines["divider_light"]};
  border-radius: 12px; padding: 20px 22px; box-shadow: 0 4px 16px {shadow};
  container-type: inline-size; }}
.tile .value {{ font-size: {scale["display_xl"]}pt;
  font-size: clamp({scale["heading_sm"]}pt, calc(150cqi / var(--chars, 4)), {scale["display_xxl"]}pt);
  font-weight: 700; line-height: 1.1; color: {PALETTE["primary"]}; white-space: nowrap; }}
.tile .label {{ {_text("body")} color: {light["muted"]}; margin-top: 6px; }}
.callout {{ border-radius: {box["radius"]}px; padding: {box["padding_y"]}pt {box["padding_x"]}pt;
  margin: {box["space_before"]}pt 0 {box["space_after"]}pt; {_text("callout")} }}
.callout p:last-child {{ margin-bottom: 0; }}
.callout-highlight {{ background: {color(box["highlight"]["fill"])};
  color: {color(box["highlight"]["text"])}; }}
.callout-highlight p {{ color: inherit; }}
.callout-light {{ background: {color(box["light"]["fill"])}; color: {color(box["light"]["text"])};
  border: {box["light"]["outline_width"]}px solid {color(box["light"]["outline"])}; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: {GRID_GAP}px; }}
table {{ border-collapse: collapse; width: 100%;
  margin: {table_spec["space_before"]}pt 0 {table_spec["space_after"]}pt; }}
th {{ {_text("table_header")} text-align: left;
  padding: {table_spec["header_padding_y"]}pt {table_spec["padding_x"]}pt;
  border-bottom: 1px solid {color(table_spec["grid_color"])}; }}
td {{ {_text("table_cell")} padding: {table_spec["padding_y"]}pt {table_spec["padding_x"]}pt;
  border-bottom: {table_spec["grid_width"]}pt solid {color(table_spec["grid_color"])}; }}
tbody tr:nth-child(even) td {{ background: {color(table_spec["band_row_color"])}; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
@media (max-width: 640px) {{ main {{ padding: 24px 16px 40px; }} .band {{ padding: 24px; }} }}
"""


def section(markup: str, background: str = LAYOUT["backgrounds"]["default_cover"]) -> str:
    """A band on one of the cover backgrounds (`blue`, `navy`, `violet`), its text in the dark
    background's colours: the opening of an infographic, with its title and takeaway."""
    if background not in LAYOUT["backgrounds"]["cover"]:
        raise ValueError(
            f"no band background {background!r}: one of {', '.join(LAYOUT['backgrounds']['cover'])}"
        )
    return f'<section class="band band-{background}">{markup}</section>'


def tiles(items: Iterable[tuple[str, str]]) -> str:
    """KPI tiles, one (value, label) each: the number big, a one-line label under it. Both are
    markup; pass plain text through `escape()`.

    The rows are balanced: up to 4 tiles go in one row, more in two rows of half each (6 are
    3 + 3, 5 are 3 + 2), and 4 are 2 + 2 on a screen too narrow for them in a row. A tile is
    never narrower than 200 px, so a phone takes fewer columns.

    A number is never broken across lines: every value of the row is drawn at the size at which
    the longest one fits its tile (`--chars`, its length without markup), so they match."""
    items = list(items)
    chars = max(len(unescape(re.sub(r"<[^>]*>", "", value))) for value, _ in items)
    columns = len(items) if len(items) <= 4 else (len(items) + 1) // 2
    cells = "".join(
        f'<div class="tile"><div class="value">{value}</div><div class="label">{label}</div></div>'
        for value, label in items
    )
    return (
        f'<div class="tiles" data-cols="{columns}" '
        f'style="--chars: {max(chars, 1)}; --cols: {columns}">{cells}</div>'
    )


def callout(markup: str, kind: str = "highlight") -> str:
    """A card with one short message: "highlight" (the `primary` card) for the key finding,
    "light" (outlined) for a note."""
    if kind not in ("highlight", "light"):
        raise ValueError(f"no callout {kind!r}: 'highlight' or 'light'")
    return f'<div class="callout callout-{kind}"><p>{markup}</p></div>'


def table(rows: Sequence[Sequence[str]], align: Sequence[str] | None = None) -> str:
    """The first row is the header, and every row has as many cells as it. Cells are markup;
    `align` is "left" or "right" per column (numbers right), "left" for any not given."""
    if not rows:
        raise ValueError("a table needs at least its header row")
    for i, row in enumerate(rows[1:], start=1):
        if len(row) != len(rows[0]):
            raise ValueError(f"row {i} has {len(row)} cells, the header has {len(rows[0])}")
    align = list(align or [])
    align += ["left"] * (len(rows[0]) - len(align))

    def cells(row: Sequence[str], tag: str) -> str:
        out = []
        for cell, side in zip(row, align, strict=False):
            numeric = ' class="num"' if side == "right" else ""
            out.append(f"<{tag}{numeric}>{cell}</{tag}>")
        return "".join(out)

    head = f"<thead><tr>{cells(rows[0], 'th')}</tr></thead>"
    body = "".join(f"<tr>{cells(row, 'td')}</tr>" for row in rows[1:])
    return f"<table>{head}<tbody>{body}</tbody></table>"


def image(png: Path, *, alt: str, caption: str | None = None) -> str:
    """A chart (or any PNG) put inside the page as a data: URL, with an optional caption under
    it (markup). The PNG is taken as written at 2x, as `seaborn_style.save` writes it, so it is
    shown at half its pixel size: the size it was drawn at, at most the text width."""
    data = Path(png).read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"{png} is not a PNG")
    # The IHDR chunk comes first: its width and height are bytes 16-23, big-endian.
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    encoded = base64.b64encode(data).decode("ascii")
    figcaption = f"<figcaption>{caption}</figcaption>" if caption else ""
    return (
        f'<figure class="chart"><img src="data:image/png;base64,{encoded}" '
        f'width="{max(width // 2, 1)}" height="{max(height // 2, 1)}" '
        f'alt="{escape(alt)}">{figcaption}</figure>'
    )


def page(
    body: str,
    *,
    title: str,
    background: str = LAYOUT["backgrounds"]["default_content"],
    head: str = "",
    lang: str = "en",
) -> str:
    """The whole document as one string: `body` (markup) on a content background (`white` or
    `tint`), with the house style inline; `head` is put at the end of <head> (plotly.js, once,
    when the page has interactive charts)."""
    if background not in LAYOUT["backgrounds"]["content"]:
        raise ValueError(
            f"no page background {background!r}: "
            f"one of {', '.join(LAYOUT['backgrounds']['content'])}"
        )
    return (
        f'<!doctype html>\n<html lang="{escape(lang)}">\n<head>\n<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(title)}</title>\n<style>\n{_css(background)}</style>\n{head}\n</head>\n"
        f"<body>\n<main>\n{body}\n</main>\n</body>\n</html>\n"
    )


def write(path: Path, body: str, *, title: str, **options: str) -> Path:
    """Write the document to `path` and return it, refusing a page that needs another file
    (a font, a picture, a script or a frame from beside it or from the network)."""
    html = page(body, title=title, **options)
    found = check_html.check_text(html)
    if found:
        listed = "\n".join(f"  line {p.line}: {p.kind}: {p.detail}" for p in found)
        raise ValueError(f"the page is not one file, it needs:\n{listed}")
    path = Path(path)
    path.write_text(html, encoding="utf-8")
    return path
