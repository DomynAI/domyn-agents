"""The house style for interactive charts: a Plotly template, set as the default when this
module is imported, and pages saved as self-contained HTML.

    import plotly_style                     # from here on, every figure is in the house style
    import plotly.express as px

    fig = px.bar(df, x="region", y="revenue", title="Revenue by region")
    plotly_style.save(fig, out, "revenue_by_region")   # revenue_by_region.html

A page holding several charts (a report, an infographic) stays one file too: each chart is
`div(fig)`, and the page carries plotly.js once, `script()` in its <head>.

Both write the figure's title (and subtitle) as HTML above the chart, not inside it: a Plotly
title does not wrap, and it sits in the band the legend grows into when it wraps.

The static charts (PNG, for reports, slides and documents) are `seaborn_style.py`'s, beside
this file, drawn with seaborn: this module writes no image, so it needs no kaleido and no
Chrome. Both read the same palette, so a page and a PNG of the same data match.

Importing it is the whole setup: the template is registered as "house" and made
`plotly.io.templates.default`, so `px.*`, `go.Figure` and `make_subplots` all pick it
up. For what a template cannot decide on its own (a reference line, the "actual" series
next to forecasts, positive against negative), take the colour from `PALETTE` by its key,
never as hex copied into a script, so that those stay consistent too:

    MUTED = plotly_style.PALETTE["text"]["light_background"]["muted"]
    fig.add_hline(0, line_color=MUTED)

Every colour comes from `palette.json`, beside this file: the palette the slides are built
from. The categorical order, the sequential and diverging scales and the text colours are
the ones `seaborn_style.py` describes, read from the same keys.

The font is DM Sans where the viewer has it installed, a system sans otherwise: a page
names its fonts and does not embed them.

Where it lives: in `skills/builtin/resources/`, with the palette, shared by every builtin
skill; the `interactive-charts` skill copies it, with palette.json, next to the script.

Needs `plotly` only.
"""

import json
import re
from html import escape, unescape
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import get_plotlyjs

NAME = "house"

# The palette shared with the slides; it travels with this file (copied beside it).
PALETTE_FILE = Path(__file__).resolve().with_name("palette.json")
if not PALETTE_FILE.is_file():
    raise SystemExit(
        f"plotly_style needs palette.json beside it ({PALETTE_FILE}): copy it from "
        "skills/builtin/resources/ along with plotly_style.py."
    )
# Every colour a chart uses, by its palette key: what the template does not set itself is
# taken from here by role, e.g. a reference line in PALETTE["text"]["light_background"]
# ["muted"], the second series' colour in PALETTE["charts"]["categorical"][1].
PALETTE = json.loads(PALETTE_FILE.read_text(encoding="utf-8"))

# The house style's DM Sans where the viewer has it, then the system sans a page falls back to.
FONT = (
    '"DM Sans", "DM Sans 14pt", Inter, system-ui, -apple-system, "Segoe UI", '
    "Helvetica, Arial, sans-serif"
)

# The legend sits above the plot by default. With subplot titles it would cover the first
# row's, so a figure that has both puts it on the right instead:
#     fig.update_layout(legend=plotly_style.LEGEND_RIGHT)
LEGEND_RIGHT = {"orientation": "v", "x": 1.02, "xanchor": "left", "y": 1, "yanchor": "top"}

# The title of a chart, written by `div()` and `save()` above it as HTML rather than drawn by
# Plotly. Drawn in the figure, it sat in the middle of the top margin while the legend, anchored
# just above the plot, grew upward into that same margin a row at a time: three rows of
# entries (eight series in a chart half a page wide) ran straight through it, and a long title
# was cut at the chart's right edge, since a Plotly title never wraps. As HTML it wraps, and the
# legend has the top margin to itself: Plotly widens a margin for a legend that does not fit
# in it, but only to keep it inside the figure, never away from a title.
_TEXT = PALETTE["text"]["light_background"]
TITLE_STYLE = (
    f"margin: 0; padding: 16px 16px 0; font-family: {escape(FONT)}; font-size: 17px;"
    f" font-weight: 400; line-height: 1.3; color: {_TEXT['title']};"
)
SUBTITLE_STYLE = (
    f"margin: 0; padding: 4px 16px 0; font-family: {escape(FONT)}; font-size: 13px;"
    f" line-height: 1.4; color: {_TEXT['muted']};"
)
# What is left of the top margin once the title is out of the figure: room for one row of
# legend. More rows widen it on their own.
TOP_MARGIN = 32

# Run after each chart is drawn (Plotly puts the chart's id in place of {plot_id}): redraw it
# whenever its box changes size. A chart is drawn while the page is still being read, so the
# first chart of a grid is drawn before its neighbours exist, as wide as the whole row, and its
# right half (the end of the x axis) was cut off once they arrived. `responsive` redraws on a
# window resize only, never on a change of the box.
REDRAW_ON_RESIZE = (
    "var gd = document.getElementById('{plot_id}');"
    " new ResizeObserver(function () { Plotly.Plots.resize(gd); }).observe(gd);"
)


def colorscale(kind: str) -> list[list[float | str]]:
    """A Plotly colour scale from the palette: "sequential" for magnitude, light (little)
    to dark (a lot); "diverging" for a value around a meaningful zero, negative to
    positive through a neutral midpoint."""
    charts = PALETTE["charts"]
    if kind == "sequential":
        return [[stop["pos"], stop["color"]] for stop in charts["sequential"]]
    if kind == "diverging":
        return [[0.0, charts["negative"]], [0.5, charts["neutral"]], [1.0, charts["positive"]]]
    raise ValueError(f"no colour scale {kind!r}: 'sequential' or 'diverging'")


def tint(color: str, alpha: float) -> str:
    """A "#rrggbb" colour at the given opacity, for a band or a fill in a series' colour."""
    r, g, b = (int(color.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def _template() -> go.layout.Template:
    text = PALETTE["text"]["light_background"]
    axis = {
        "showline": True,
        "linecolor": PALETTE["lines"]["divider_light"],
        "ticks": "outside",
        "tickcolor": PALETTE["lines"]["divider_light"],
        "ticklen": 4,
        "gridcolor": PALETTE["charts"]["grid"],
        "zeroline": False,
        "automargin": True,
        "title": {"standoff": 10, "font": {"color": text["body"]}},
        "tickfont": {"color": text["body"]},
    }
    colorbar = {"outlinewidth": 0, "thickness": 14, "tickfont": {"color": text["body"]}}
    return go.layout.Template(
        layout={
            "colorway": PALETTE["charts"]["categorical"],
            "font": {"family": FONT, "size": 13, "color": text["body"]},
            "title": {
                "x": 0,
                "xanchor": "left",
                "xref": "container",
                "pad": {"l": 16},
                "font": {"size": 17, "color": text["title"]},
            },
            "paper_bgcolor": PALETTE["surfaces"]["card_light"],
            "plot_bgcolor": PALETTE["surfaces"]["card_light"],
            "margin": {"l": 64, "r": 32, "t": 80, "b": 56},
            "xaxis": dict(axis, showgrid=False),
            "yaxis": dict(axis, showgrid=True),
            "colorscale": {
                "sequential": colorscale("sequential"),
                "sequentialminus": colorscale("sequential"),
                "diverging": colorscale("diverging"),
            },
            "coloraxis": {"colorbar": colorbar},
            "legend": {
                "orientation": "h",
                "x": 0,
                "xanchor": "left",
                "y": 1.02,
                "yanchor": "bottom",
                "title_text": "",
            },
            "hovermode": "closest",
            "hoverlabel": {
                "bgcolor": PALETTE["surfaces"]["card_light"],
                "bordercolor": PALETTE["lines"]["divider_light"],
                "font": {"family": FONT, "color": text["heading"]},
            },
            "annotationdefaults": {"font": {"color": text["body"], "size": 12}},
            "bargap": 0.2,
            "bargroupgap": 0.05,
        },
        data={
            "bar": [go.Bar(marker_line_width=0)],
            "histogram": [go.Histogram(marker_line_width=0)],
            "scatter": [go.Scatter(line={"width": 2}, marker={"size": 8})],
            "box": [go.Box(line={"width": 1.5}, marker={"size": 4})],
            "heatmap": [go.Heatmap(xgap=1, ygap=1, colorbar=colorbar)],
        },
    )


pio.templates[NAME] = _template()
pio.templates.default = NAME


def safe_name(text: str) -> str:
    """A string usable as a file name."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "chart"


def save(fig: go.Figure, out: Path, name: str) -> str:
    """Write the chart as <out>/<name>.html, the whole window, and return the file name.

    Self-contained, with plotly.js inline (about 4.8 MB): a page served on its own, as a
    frontend preview does, cannot load a script from beside it, and one from a CDN would
    not work offline. The chart is `div(fig)`, its title above it as HTML.
    """
    base = safe_name(name)
    # The tab's title in plain text: Plotly's markup out, a <br> read as a space.
    title = " ".join(re.sub(r"<[^>]+>", " ", fig.layout.title.text or "").split())
    page = (
        '<!DOCTYPE html>\n<html>\n<head>\n<meta charset="utf-8">\n'
        f"<title>{escape(unescape(title) or base)}</title>\n"
        "<style>\n"
        "html, body { height: 100%; margin: 0; }\n"
        f"body {{ display: flex; flex-direction: column;"
        f" background: {PALETTE['surfaces']['card_light']}; }}\n"
        "body > .plotly-chart { flex: 1; min-height: 0; display: flex; flex-direction: column; }\n"
        "body > .plotly-chart > div:last-child { flex: 1; min-height: 0; }\n"
        "</style>\n"
        f"{script()}\n</head>\n<body>\n{div(fig, height='100%')}\n</body>\n</html>\n"
    )
    (Path(out) / f"{base}.html").write_text(page, encoding="utf-8")
    return f"{base}.html"


def script() -> str:
    """plotly.js, inline, for a page that holds several charts made with `div()`: put it once,
    in the page's <head>. Inline for the reason `save()` gives: the page stays one file."""
    return f'<script type="text/javascript">{get_plotlyjs()}</script>'


def div(fig: go.Figure, height: int | str = 450) -> str:
    """One chart as markup to place inside a page, without plotly.js (the page has it once,
    from `script()`): the full width of where it is placed, `height` pixels tall (or a CSS
    length) unless the figure sets its own, redrawn whenever its box changes size (a grid laid
    out around it, the window resized).

    The figure's title and subtitle are written above the chart as HTML (`TITLE_STYLE`), and
    taken out of the figure, whose top margin shrinks to `TOP_MARGIN` unless it sets its own:
    the legend above the plot then never runs into the title. The figure passed in is not
    changed. The title is Plotly's markup (`<b>`, `<br>`…), put in the page as it is."""
    title = fig.layout.title.text
    subtitle = fig.layout.title.subtitle.text
    fig = go.Figure(fig)
    fig.update_layout(title_text=None, title_subtitle_text=None)
    if fig.layout.margin.t is None:
        fig.update_layout(margin_t=TOP_MARGIN)
    heading = ""
    if title:
        heading += f'<div role="heading" aria-level="3" style="{TITLE_STYLE}">{title}</div>'
    if subtitle:
        heading += f'<div style="{SUBTITLE_STYLE}">{subtitle}</div>'
    chart = fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        default_width="100%",
        default_height=height if isinstance(height, str) else f"{height}px",
        config={"responsive": True, "displaylogo": False},
        post_script=REDRAW_ON_RESIZE,
    )
    return (
        f'<div class="plotly-chart" style="background: {PALETTE["surfaces"]["card_light"]};">'
        f"{heading}{chart}</div>"
    )
