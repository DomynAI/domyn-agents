---
name: documents-style
description: Infographics, reports, one-pagers, briefs, memos and write-ups in the house style of the slides, as one HTML file, a PDF or Word. Use it first whenever an infographic, a report or another document is asked for, an interactive or dynamic one included. It builds the whole page, with every chart on it, interactive or static.
external_files:
  - scripts/
  - ../../resources/seaborn_style.py
  - ../../resources/palette.json
  - ../../resources/typography.json
  - ../../resources/assets/fonts/
---

# Documents

Documents and infographics in the house style, the one the slides use, in whatever format is
asked for. The house style below holds for every format. PDF and HTML have a module of their
own that applies it for you (see PDF and HTML); any other format (Word, …) follows the house
style the same way.

## The house style (every document)

Paths in this file are relative to this SKILL.md, whose location is the `[file: …]` line above this text: resolve
them from its directory, never from the working directory.

Every document takes its look from the resources shared by every builtin skill, the same ones
the slides and charts use:

| Path | What it is |
|---|---|
| `../../resources/typography.json` | the fonts and the text sizes, by role (`title`, `heading`, `intro`, `body`, `caption`, `table_cell`…), shared with the slides. Each role names a style (the face and whether it is bold, and the font file) and a size in points |
| `../../resources/palette.json` | every colour, by key: `primary` and the other accents, `text.light_background.*` / `text.dark_background.*`, `surfaces.*`, `lines.*`, `backgrounds.*` (the page backgrounds: `white`, `tint`, `blue`, `navy`, `violet`), `charts` |
| `../../resources/assets/fonts/` | DM Sans, the only font (OFL) |
| `../../resources/seaborn_style.py` | the chart style, for every chart in the document |

- **Font**: DM Sans for every piece of text, in the style and size of the element's role in
  `typography.json`. Never another font.
- **Colours**: only from `palette.json`, by key; never a colour of your own. Text on white or
  light backgrounds (`white`, `tint`) takes `text.light_background`, on `blue`, `navy`,
  `violet` or `card_highlight` `text.dark_background`.
- **Backgrounds** are the palette's `backgrounds.*`: plain white, or a gradient between its
  colours (`gradient` linear at `angle` degrees clockwise, or radial from the top-left corner),
  never an image. The house style has no
  logo of its own.
- **Never blue on blue**: on a blue, navy or violet background, no text in `primary`, `secondary`,
  `tertiary` or `quaternary`, links included. A link keeps the colour of the text around it,
  underlined.
- **Charts**: PNGs drawn with `seaborn_style.py`, never with colours of their own. In an HTML
  document, and only when the user asked for interactive charts, they are interactive (see
  HTML); PDF and Word always take PNGs.

## Numbers come from the build script (every document)

When the figures come from data (a file, a table), every number the document states is
computed by the build script, and only there: tiles, titles, intro lines, callouts, table
cells, chart titles and captions. A figure typed into a string before the script has run
is a guess, even when it looks close.

- **Compute first, then write.** The script computes each figure into a variable and puts it
  in the text with an f-string; no number is typed into a sentence or a tile.
- **The script prints every figure it puts in the document**, one per line, with what it is,
  its unit and its period, before building the file.
- **That output is the only source of numbers afterwards.** Your reply to the user quotes
  figures from it, rounded as the document rounds them, or quotes none. A number the output
  does not show, add it to the script and run it again; never estimate one from rows read
  with `read_file`.

## Infographic

An infographic is a document read at a glance: few words, the numbers carry it. Unless the
user asks for another format it is an HTML page, one file (see HTML); as a PDF it is built with
the PDF module.

- **Shape**, top to bottom: a band (`section()`) with the title written as the takeaway and one
  `intro` line; 3, 4 or 6 KPI tiles (`tiles()`: the number, and a one-line label with its
  unit and period), never 5, which leaves 2 under 3. The module lays the tiles out in balanced
  rows (4 in one row, 6 in 3 + 3), so never set their columns with CSS of your own. A tile's
  value is the number alone, at most 7 characters (`€1.6bn`, `+26%`, `585k`): round it,
  abbreviate it, and put everything else in the label; the module draws every value of the
  row at the size the longest one fits, so one long value shrinks them all; 2 to 4 charts,
  side by side in a `<div class="grid">` when they compare; short labelled blocks (an `h2`
  and two or three lines, or a small table) for what a number cannot say; the source of the
  data last, in `<p class="source">`.
- **Little text**: no paragraph longer than three lines, no executive summary. Each chart's
  title says what it shows; a chart that says nothing new is left out. An interactive chart's
  own title does not wrap: in a `grid`, keep it to a few words (about 40 characters), and
  write the takeaway in an `<h3>` above the chart.
- **Static charts** (PNG) unless the user asked for interactive ones.
- Work from the data you were given; never invent a figure to fill a tile.

## Looking at the result (at most 3 images)

The checker (`check_html.py`, `check_pdf.py`) is the check, and its pass is what you deliver
on. Looking at pictures of the result comes after it, is optional and stays short, because each
look is slow:

- **Only with the `read_image` tool.** Without it you cannot see an image: skip the look and
  deliver on the checker's pass, without saying you looked. Never try to see a picture another
  way (`read_file` on a PNG, OCR, guessing from its bytes).
- **At most 3 images per document, the looks after a fix included.** Pick the ones most
  likely to be wrong: for an HTML page, one screenshot of the whole page; for a PDF, the pages
  with the widest table or the most charts, and the last page. Never look again "to be sure".
- **One `read_image` per image**, asking everything at once: anything cut off, overlapping,
  crowded or hard to read, anything the person asked for that is missing. Fix every problem
  in the build script, rebuild, run the checker again; look once more only if the fix moved
  things around and images are left.
- **Never install anything to look** (a browser, poppler): when the tool to make the picture
  is missing, skip the look.
- The pictures are working files: delete them before delivering.

## HTML (one file)

An HTML document is **one file**, always: the fonts, the pictures, the styles and any script
are inside it, so it opens the same when it is attached, uploaded or read offline. Never link a
font or stylesheet, never a picture beside the page, never a CDN, never an `<iframe>`.

You write it as a short Python script with **`html_page.py`**, this skill's module (in
`scripts/`, standard library only). Import it from the skill by its absolute path, as for PDF:

```python
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "<dir of this SKILL.md>/scripts")
import html_page as h

# One row per analyst: team, day the pilot started, days to first answer before and after.
pilot = pd.read_csv("pilot.csv", parse_dates=["start"])
before = pilot["days_before"].median()
after = pilot["days_after"].median()
saving = (before - after) / before
analysts = len(pilot)
period = pilot["start"].max().strftime("%B %Y")

print(f"time saved: {saving:.0%} of the median days to first answer ({period})")
print(f"median days to first answer: {after:.0f} after, {before:.0f} before ({period})")
print(f"analysts in the pilot: {analysts} ({period})")

body = "".join(
    [
        h.section(
            f"<h1>Onboarding takes {saving:.0%} less time</h1>"
            f"<p class='intro'>New analysts reached their first answer in {after:.0f} days"
            f" instead of {before:.0f}.</p>"
        ),
        h.tiles(
            [
                (f"{after:.0f} days", f"median to first answer, was {before:.0f}"),
                (f"{analysts}", "analysts in the pilot"),
            ]
        ),
        h.image(
            Path("onboarding.png"),
            alt="Days to first answer, by team",
            caption="Days to first answer, by team",
        ),
        h.callout("<b>Next.</b> Extend the pilot to the legal team in Q4."),
        f"<p class='source'>Source: pilot logs, {period}</p>",
    ]
)
h.write(Path("Pilot results.html"), body, title="Pilot results")
```

What the module gives you (text is HTML markup: `<b>`, `<i>`, `<a href>`; pass plain text you
did not write as markup through `h.escape(...)`):

- the page itself, from `h.write(path, body, *, title, background="white", head="")`: DM Sans
  embedded, every colour and size of the house style, `h1`/`h2`/`h3`, `p`, `<p class="intro">`,
  lists and `<p class="source">` styled as in the PDFs. `background` is `white` or `tint`;
  `head` takes what goes once in `<head>` (plotly.js, for interactive charts). It refuses to
  write a page that needs another file;
- `h.section(markup, background="blue")`: a band on `blue`, `navy` or `violet`, its text in the
  dark background's colours, for the opening;
- `h.tiles([(value, label), ...])`: KPI tiles, in balanced rows (up to 4 in a row, 6 in 3 + 3);
- `h.image(png, alt=..., caption=None)`: a PNG chart put inside the page, shown at the size it
  was drawn, so its labels have the page's body size. Draw it at
  `seaborn_style.figure(width=h.CHART_WIDTH, height=600)` for the full width, or
  `seaborn_style.figure(width=h.HALF_CHART_WIDTH, height=400)` for one of two charts side by
  side in a `grid`. The PNG is a working file: deliver the HTML only;
- `h.table(rows, align=None)`: first row the header, every row with as many cells as it;
  `align` one per column, `"left"` for any not given, numbers right-aligned;
- `h.callout(markup, kind="highlight")`: `"highlight"` or `"light"`, at most one per screen;
- `<div class="grid">…</div>`: puts what it holds side by side, one column on a phone.

**Interactive charts**, only when the user asked for them: each chart is an HTML fragment
placed in `body` like any block, and plotly.js goes once in `head`; the page stays one file
(about 5 MB, plotly.js included).

Before delivering, run the check and deliver only when it says `one file`:

```sh
python "<dir of this SKILL.md>/scripts/check_html.py" "Pilot results.html"
```

It lists every font, stylesheet, picture, script or frame the page would load from another
file or address; fix the build script and rebuild, never edit the HTML by hand.

Then, only if you have `read_image` and a browser is already installed, take **one**
screenshot of the whole page and look at it (see "Looking at the result": at most 3 images).

## Other formats (Word, …)

Build the document with whatever the format calls for, in the house style above: DM Sans from
`assets/fonts/` (embedded when the format allows), every colour from `palette.json`
(backgrounds from its `backgrounds`), every size from `typography.json`. Give links an explicit
colour, the surrounding text's: the default in word processors is blue.

## PDF

You write the document as a short Python script that builds it with **`pdf_layout.py`**, this
skill's module (in `scripts/`), on reportlab. The module holds the look: the cover, the page
background, the page number, the type styles, tables, callouts, the closing
page. You write only the content, as a list of blocks (the *story*).

Every page setting the module uses (page size, margins, type spacing, table and callout
geometry, positions on the cover and closing pages, which backgrounds a page may use) is in
**`scripts/pdf_layout.json`**, and the module reads it at import (`d.LAYOUT`). Its colours are
palette keys, never hex, and its type is the slides': the fonts and the size of every element
the slides also have (titles, body, captions, tables…) are roles of
`../../resources/typography.json`, which the layout names by role. Change a setting there, for
every document, never by restyling blocks in a build script.

The module reads everything from the resources above: it takes each colour from `PALETTE` by its
key, draws each page's background gradient, and **embeds** DM Sans in the PDF, so it looks
the same on any machine. Never type a hex colour or load another font.

### Setup

Check `python -c "import reportlab, pymupdf"`; install what is missing (`pip install reportlab
pymupdf`, or `uv pip install ...` in a uv project) and say in one line that you did. pymupdf
runs the collision check before delivery. Charts also need
`seaborn`.

Import the module from the skill, by its absolute path; never copy it out, since it finds the
resources from its own place in the tree:

```python
import sys
from pathlib import Path

sys.path.insert(0, "<dir of this SKILL.md>/scripts")
import pdf_layout as d
```

### Step 1: Settle the content

- Work from what the person gave you (notes, data, a draft, an analysis). Don't invent figures,
  client names or claims; figures from data are computed and printed by the build script (see
  "Numbers come from the build script"). If something essential is missing (audience,
  purpose), ask once.
- **Internal or external?** External documents end with the closing page (`closing=True`).

### Step 2: Plan the document

- **One idea per section**, and the section titles alone should tell the story. Write a title as
  the takeaway ("Agents cut onboarding time by 40%"), not a topic label ("Onboarding").
- Standard shape: an executive summary first (an `intro()` line with the main finding, then the
  few points that support it), then one section per question, then next steps.
- Prefer a table for comparison data, a chart for a trend or a distribution, a callout for the
  one thing the reader must not miss. Never more than one callout per page.

### Step 3: Write the story

```python
story = [
    d.h1("Agents cut onboarding time by 40%"),
    d.intro("New analysts reached their first answer in five days instead of nine."),
    d.p("The pilot ran for <b>six weeks</b> with 42 analysts in risk, credit and operations."),
    d.bullets(["Faster first answer for new analysts", "Fewer escalations to senior staff"]),
    d.callout("<b>Recommendation.</b> Extend the pilot to the legal team in Q4."),
    d.h2("Results by team"),
    d.chart(Path("onboarding.png"), caption="Days to first answer, by team"),
    d.table(
        [["Team", "Before", "After"], ["Risk", "9 days", "5 days"], ["Credit", "7 days", "5 days"]],
        align=["left", "right", "right"],
    ),
]
d.build(
    Path("Pilot report.pdf"),
    story,
    title="Pilot report: agents for analyst onboarding",
    subtitle="Internal review · October 2026",
)
```

| Block | What it is |
|---|---|
| `h1(text)` | a section title: 23pt, with the slides' title rule under it |
| `h2(text)`, `h3(text)` | subsection headings: 15pt and 12pt bold |
| `intro(text)` | the lead line under a section title (14pt), at most two lines |
| `p(text)` | a body paragraph, 11pt |
| `bullets(items)`, `numbered(items)` | lists, one string per item, **without** a typed `•`, `-` or `1.` |
| `table(rows, col_widths=None, align=None)` | the template's table; the first row is the header and repeats on every page; every row has as many cells as it. ≤ 6 columns, short cell text; numbers right-aligned |
| `chart(png, caption=None, width=None)` | a chart PNG at the text width, proportions kept, caption under it |
| `callout(text, kind="highlight")` | a card with one short message: `"highlight"` (`primary` blue) for the key finding, `"light"` (outlined) for a note |
| `spacer(points)`, `page_break()` | spacing and a forced new page; rarely needed |

Text in `p`, `intro`, `bullets`, table cells and callouts is **reportlab markup**: `<b>`,
`<i>`, `<u><a href="https://...">link</a></u>`. A literal `&`, `<` or `>` in text you did not
write as markup must go through `d.escape(...)`, or the build fails. `title` and `subtitle`
are plain text.

`build(path, story, *, title, subtitle="", cover=None,
page_background=None, closing=False, contacts=())` adds the rest (`cover` and
`page_background` default to the layout's `default_cover` and `default_content`):

- **The cover**: the title (44pt, at most three lines, about 20 characters each), the
  rule and the subtitle (one line, e.g. audience · date). `cover` is one of
  `blue` (default), `navy`, `violet`; use another only if the person asks for a different look.
- **Content pages**: on `white` (default) or `tint`, the page number bottom left.
- **The closing page** (`closing=True`): "Thank you", on the cover's background. With
  `contacts=[...]` (one line each, markup, a link as `<u><a href="...">...</a></u>`) it also
  shows "Explore more" and the contacts, as on the deck's closing slide. Pass contacts only if
  the person gives them; never invent any.

A heading starts a new page by itself when too little of the page is left under it; don't
add page breaks to keep a heading with its text.

### Charts

Draw every chart with `seaborn_style.py` (copied, with `palette.json`,
`typography.json` and `fonts/`, next to the build script) gives it the same palette, font and
text sizes as the document. Draw a full-width chart at the text width,
`seaborn_style.figure(width=642, height=370)`: `d.chart(...)` then places it at its own size, so
its labels have the document's body size (a wider figure is scaled down, and its text with
it); for a half-height one, `height=240`. Save it with `seaborn_style.save(fig, out, name)` and
place the PNG with `d.chart(...)`. Never a chart from another library, or colours of your own.

### Writing

- Tone: confident and specific. Short paragraphs: three to five sentences.
- Sentence-case headings, no full stop at the end of a heading.
- Put the conclusion first, in each section and in the document.
- Name the file after the document, e.g. `Q3 Board Update.pdf`.

### Check before you deliver (required)

1. **Run the collision check** on the built PDF, and deliver only when it says
   `no collisions`:

   ```sh
   python "<dir of this SKILL.md>/scripts/check_pdf.py" "Pilot report.pdf"
   ```

   It reads where every glyph actually landed and exits with status 1, listing each one, if
   any text is printed on other text, on a chart, is crossed by a line, or runs past
   the margins or off the page. What each finding usually means:

   | Finding | Usual cause | Fix |
   |---|---|---|
   | text on text | a style or a `Paragraph` of your own with a leading smaller than its size; text drawn on the canvas yourself | use the blocks only; never build your own styles or draw on the canvas |
   | text on an image | a label placed over a chart | put it in the caption, or in the chart itself |
   | text crossed by a line | a flowable of your own in a table cell, wider than its column | plain text in cells, or a wider column |
   | text outside the margins / off the page | a flowable of your own sized past the text width | sizes from the blocks; `table` and `chart` already keep within the text width |

   The module itself prevents the collisions it can: a line with larger inline text grows to
   fit it, a numbered list makes room for its widest number, `table` scales column widths that
   add up to more than the text width, `chart` scales a picture to the text width and to the
   page, `spacer` ignores a negative height, and the cover makes a long title or subtitle
   smaller (to 60% at most). A cover title that does not fit even then stops the build with
   `cover title too long`: shorten it.
2. Only if you have `read_image`: render the pages you pick, at most 3 (see "Looking at the
   result"), with `pdftoppm -r 60 -png -f <n> -l <n> doc.pdf page` if poppler is installed, or
   with `pymupdf` (`page.get_pixmap(dpi=60).save(...)`). Without `read_image`, the collision
   check is the check: skip steps 2 and 3.
3. Look at those pages. Fix before delivering:
   - a heading or a lone line at the bottom of a page, a page nearly empty for no reason;
   - a table wider than the text, wrapped headers, cells broken mid-word: cut words, or fewer
     columns;
   - a chart with overlapping labels, or a legend covering data;
   - text that is hard to read against what is behind it;
   - anything the person asked for that is missing.

Fix problems in the build script and rebuild; never edit the PDF.
