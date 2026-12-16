# Design: Grading text, images, audio, video and PDFs with Gemini Decision 2

The presentation record for `post.md`. Together with `blog/RENDERING.md` and
`blog/DESIGN.md` it must be enough for a fresh agent to reproduce `index.html`.

## Intent

A how-to post about a third-party release, set in the shell of the 1.8.0 release post
(`autorubric-1-8-0-decision-models-and-media`) so the two read as a series. A reader
should get the news and the one-line setup in the first screen ("In short" box), then
find the example for their media kind by the rail. The page stays quiet: plain prose,
base code blocks, question and task headings, link cards. The author asked for the
"What is new" section to stop reading as a wall of text, so it carries one figure (the
Decision Index chart, annotated with the jump from Decision 1 to Decision 2) and the
facts that were listed in prose sit in three tables. A figure holds our measurement of both Gemini decision models against human labels. No decorative element of its own.

## Layout

Identical to the 1.8.0 post:

- `<article class="container post-layout">` holding, in DOM order,
  `<header class="post-head">`, `<nav class="toc">`, `<div class="post-body prose">`.
- Below 1100px one column in DOM order; post head padding `80px 0 40px`
  (`50px 0 32px` at ≤768px).
- From 1100px: grid `220px minmax(0, 1fr)`, `column-gap: 60px`, `align-items: start`;
  head column 2 row 1, body column 2 row 2, rail column 1 spanning rows 1–2,
  `position: sticky; top: 24px; margin-top: 80px`.
- `.post-body.prose { max-width: none; padding-bottom: 0 }`; direct children capped at
  `var(--measure)` (700px); `.wide`, `.code-block` and `.table-wrap` capped at 960px. `h2`/`h3`
  `scroll-margin-top: 24px`. `.post-layout` `padding-bottom: 80px`.
- Breakpoints: 1100px (rail), the shared 768px, and 599px for the chart's narrow
  layout and wrapping tables.

## Components

**Post head.** Eyebrow `<p class="eyebrow">` with the two tags (`decision-models`,
`gemini`), each an `<a>` to `/blog/tags/<tag>/`, flex row `gap: 8px 16px`.
`<h1>`: `Grading text, images, audio, video and PDFs <span class="accent">with Gemini
Decision 2</span>`; the span `display: block; color: var(--accent)`; `max-width:
800px`. No release line or version badge (this is not a release post). Then the base
`.dek` (the front matter's description) and `.post-meta`: `Delip Rao &middot; <time
datetime="2026-12-16T09:30:00-05:00">December 16, 2026</time>`.

**Contents rail.** As in the 1.8.0 post: `<nav class="toc"
aria-labelledby="toc-title">` → `<details open>` → `<summary>On this page</summary>`,
`<p class="toc-title" id="toc-title">On this page</p>`, `<ol>` of twelve links, one
per `h2` in order, link text = heading text verbatim ("In short" first). Bordered box
(`--bg-secondary`, radius 12px, padding `16px 20px`, `margin-bottom: 40px`) below
1100px; plain sticky list from 1100px. Links 0.9rem/1.5 `--text-secondary`, the
current one `--text-primary` with a 2px gold left border on a 1px `--border` rule.

**Heading ids.** `in-short`, `what-is-new-in-gemini-decision-2`,
`how-does-it-do-on-human-labelled-datasets`, `how-do-i-make-it-a-judge`, `grading-an-image`, `grading-audio`, `grading-a-video`,
`grading-a-pdf`, `several-kinds-in-one-submission`,
`using-it-as-the-first-stage-of-a-cascade`, `what-we-would-check-before-relying-on-it`,
`where-to-go-next` (lowercase, punctuation dropped, spaces to dashes).

**"In short" summary** (directive). `<section class="summary callout"
aria-labelledby="in-short">` before the first heading, holding `<h2
class="callout-title" id="in-short">In short</h2>`, the body's first paragraph and the
four-bullet `<ul>`, nothing else. The "We are excited…" paragraph follows outside the
box. Base `.callout` (tinted panel, label in the top border); the post adds children
16px apart and list `padding-left: 20px`. No side stripe.

**Code.** Eight blocks, all `python` (label `Python`). Each is `<div class="code-block
hl"><span class="code-label">Python</span><pre><code>…</code></pre></div>` with
Pygments spans (`HtmlFormatter(nowrap=True)`, trailing newline stripped). Label
`margin-bottom: 10px`. At ≤768px block padding `20px 16px`, copy button at
`top/right: 12px`. Long lines scroll inside the `<pre>`.

**Inline code.** Exactly the spans `post.md` sets in backticks.

**Decision Index figure** (directive; the paragraph after the directive is its
caption). `<figure class="di-figure">` (`margin-top: 32px`) holding a
`<div class="chart-frame">` (`--bg-secondary`, 1px `--border`, radius 12px, padding
`16px 12px 8px`), the `<figcaption>`, and `<details class="chart-data">` with summary
"The scores as a table" and a two-column `.table-wrap` table (Decision model, Decision
Index `.num`) of the same 21 rows.

- Data: Artificial Analysis Decision Index v2.1, the 21 decision models its chart showed
  on 2026-12-16 (of 34), in its order: GLiDE v1.3 79, Gemini Decision 2 79, SubQ Snap
  1.3 77, Drex Max v2 77, d1.3-ultra 76, Bison 31B 76, Solon 1.0 74, Decider v1.3 70,
  d1.2 69, Microsoft-Decision-1.1 68, Elephant 9B 66, Nemotron 3.5 Decision 66, Jev
  1.14 66, Gemini Decision 1 66, Decider Flash v1.3 64, Mercury Decide 62, Celeris-1.1
  Decision 62, Drex 2.0 62, Clef 60, GPT-6 Luna (Decisions) 60, Clef-Omni 58. Drawn by
  us as a static inline SVG from those numbers; no image is copied from the source.
- Form: ranked horizontal bars from 0, domain 0–100, gridlines `--bg-tertiary`, ticks
  and the axis title "Decision Index score" 11px `--text-secondary`. Bars 14px (12px
  narrow) with 4px rounded data ends, squared at the baseline. Context bars `#484f58`
  (`#6e7681` on hover); Gemini Decision 2 `#c98d0c`; Gemini Decision 1 `#3f8fe0`. Those
  two are the site's gold and blue one step darker: `#f0b429` and `#79c0ff` fail the
  dataviz validator's dark lightness band (OKLCH L 0.48–0.70) on `#161b22`; the
  darker pair passes every check (CVD ΔE 26.0, normal 28.9, contrast ≥3:1). Names and
  values of the two highlighted rows `--text-primary` 600; the rest `--text-secondary`.
- Annotation: a dashed `--text-primary` line at 66 from Decision 1's bar up to Decision
  2's bar; dotted leaders from both value labels to a bracket on the right joining the
  two rows; beside it "+13 points" (16px/700 `--text-primary`) over "Decision 1 to 2"
  (11.5px `--text-secondary`). Narrow layout: "+13" over "points".
- Two SVGs, one shown by CSS: `.di-wide` (viewBox 720 wide, names right-aligned in a
  190px column) above 599px; `.di-narrow` (viewBox 340 wide, each name 5px above its
  bar, ticks every 25) at ≤599px. Each has `role="img"`, its own `<title>` and
  `<desc>` (ids suffixed `-w`/`-n`); the hidden one is `display: none`.
- Hover: each row is a `<g>` with a native `<title>` ("Name: score") and a transparent
  hit rect the height of the row; hover lifts the row's text to `--text-primary`.

**Tables.** Three, written as Markdown tables in `post.md`, each
`<div class="table-wrap"><table>` with `<th scope="col">` headers and the first cell
of each row a `<th scope="row">`. The wrap is a framed card: 1px `--border`, radius
12px, `--bg-secondary`, `margin-top: 28px`; header row `--bg-tertiary`, 0.78rem
uppercase, letter-spacing 0.04em; no rule under the last row; row hover a 5% gold
wash. Links in cells take the cell's color with a dotted `--text-secondary` underline
(gold on hover). Above 599px tables keep the 1.8.0 post's rules (min-width 560px,
scrolling in the wrap); at ≤599px min-width 0, 0.84rem, cell padding `9px 10px`, so
nothing scrolls at 375px.

- Decision 1 vs Decision 2 (under "What is new"): the empty corner header is an sr-only
  "Property". A table whose header names "Gemini Decision 2" gets `class="compare"`,
  and that column's cells `class="new"`: header gold, cells `--text-primary` 600 on a
  6% gold wash. The limits table (under "How do I make it a judge?") has that header
  too and is lit the same way.
- Examples (end of "How do I make it a judge?"): links to the five example sections by
  their heading ids.
- Our labelled data: no longer a table (see *Agreement figure*). A `--:` alignment cell
  still makes a column `class="num"`, numeric cells `white-space: nowrap`, and a paragraph
  starting `\* ` still renders as `<p class="table-note">`; no table in the post uses
  them now.

**Agreement figure** (directive "dumbbell chart"; the paragraph after it is its caption).
`<figure class="di-figure ag-figure">` with the same `.chart-frame`, figcaption and a
`<details class="chart-data">` "The numbers as a table" (Dataset, Decision 1, Decision 2,
Change, 95% interval; `.num` columns). Data: our measurement in
`jev_experiments/results_gemini/`, each dataset's two accuracies and the paired change on
the items both models answered: RiceChem 79.6/77.7 (−2.0, −4.7 to +0.7), HealthBench
73.9/77.3 (+3.4, −0.2 to +7.1), ELLIPSE* 29.3/21.4 (−7.9, −9.9 to −5.9), FED turns
67.8/65.3 (−2.5, −6.2 to +1.2), FED dialogues 58.4/57.0 (−1.4, −9.0 to +6.3), HelpSteer2
45.4/60.7 (+15.3, +9.6 to +21.2), LFQA* 65.8/65.8 (0.0, −3.6 to +3.6), USR Topical-Chat
67.8/70.0 (+2.2, −1.4 to +5.6), USR PersonaChat 73.0/72.3 (−0.7, −4.0 to +2.7).

- Form: a dumbbell per dataset on a 20–80% axis (position, not length, so it need not
  start at 0); gridlines every 10 (every 20 narrow); axis title "% of items matching the
  human label". Decision 1 dot `#3f8fe0`, Decision 2 dot `#c98d0c` (the Decision Index
  figure's validated pair), r 6 with a 2px `--bg-secondary` ring so equal values stay
  visible (LFQA); a line joins them: 3px green `#3fb950` where Decision 2 is higher, 3px red `#f85149` where it is lower, 2px `#6e7681` where equal (author's request). The pair fails the validator's CVD check (deutan ΔE 2.2), so direction is never carried by color alone: the signed change on each row and the dots' order (blue to gold) carry it too. Legend top left ("Decision 1",
  "Decision 2"), "Change" header top right, the signed change right-aligned per row.
- Rows whose interval excludes zero (ELLIPSE, HelpSteer2): name and change
  `--text-primary` 600; the rest `--text-secondary`.
- Two SVGs as for the Decision Index figure: `.ag-wide` (viewBox 720, names right-aligned
  before x 170, plot 170–600) above 599px, `.ag-narrow` (viewBox 340, name above its
  dumbbell) at ≤599px; ids suffixed `-w`/`-n`; each row a `<g>` with a native `<title>`
  giving both values, the change and its interval, and a full-width hit rect.

**Where to go next.** `<ul class="next wide">`, seven cards, styled as in the 1.8.0
post: grid `repeat(auto-fit, minmax(280px, 1fr))`, gap 20px; each `<li>`
`--bg-secondary`, 1px border, radius 12px, padding `20px 24px`, 0.9rem/1.55
`--text-secondary`; link 1rem/600 `--text-primary`, gold on hover, its `::after`
covering the card; the trailing words follow inline. Each card holds exactly one
link (the post's list was written that way for this reason). External links open in
the same tab.

**Tags.** `<nav class="post-foot wide" aria-label="Tags">` with `<ul class="tags">`
of two `a.tag`; `margin-top: 60px`, `padding-top: 24px`, 1px top border.

**Money.** `\$0.10` in `post.md` is a plain `$0.10` in the page; KaTeX is not loaded.

**Head and structured data.** Filled from the front matter. `keywords` = the two
tags plus "Gemini Decision 2, gemini-decision-2, Gemini Decisions API, decision
models, AutoRubric 1.8.1, audio, video, PDF, confidence cascade"; `article:section` =
`decision-models`; one `article:tag` per tag. JSON-LD `@graph`: `BlogPosting`
(`@id` …`#article`, `wordCount` = prose words of the resolved body with code fences
and link URLs excluded (1783 at v1), `about` → the AutoRubric SoftwareApplication and a
SoftwareApplication "Gemini Decision 2" created by Google, `mentions` → Google and
Artificial Analysis), `SoftwareApplication` AutoRubric (`@id`
`https://autorubric.org/#software`, no version or release notes),
`BreadcrumbList`. No FAQPage node.

**Interface text added** (not in `post.md`): "On this page" (summary and rail title);
the agreement figure's title "Agreement with human labels, Gemini Decision 1 and
Decision 2, nine datasets", its description, legend ("Decision 1", "Decision 2"),
"Change", axis title "% of items matching the human label", "The numbers as a table" and
its headers; the Decision Index chart's text alternatives (title "Artificial Analysis Decision Index v2.1, decision
models"; description: bars highest first on 0–100, Decision 2 at 79 tied with GLiDE
v1.3 for the top score shown, Decision 1 at 66, 13 points lower, lowest 58), its
annotation ("+13 points", "Decision 1 to 2", "+13", "points"), axis title "Decision
Index score", "The scores as a table" and its headers "Decision model" and "Decision
Index"; the sr-only header "Property";
code label "Python"; button text "Copy", "Copied", "Copy failed" and `aria-label`
"Copy code"; `aria-label` "Tags". "In short" comes from the author's directive.

## Libraries

None. Pygments (the project's `uv` environment) at render time only. Fonts: Inter
400/500/600/700 and JetBrains Mono 400 from Google Fonts, as in the skeleton.

## Interactive elements

The 1.8.0 post's end-of-body script, unchanged (plus the shared footer's year script):

- **Copy buttons.** With `navigator.clipboard` in a secure context, each `.code-block`
  gets `<button class="copy-code">Copy</button>` and an sr-only `aria-live="polite"`
  status; click copies the code (final newline dropped), shows "Copied" for 2000ms.
  Without JavaScript there is no button.
- **Rail state.** `matchMedia('(min-width: 1100px)')` opens the `<details>` when it
  matches and closes it otherwise, re-synced on `change`. The HTML ships
  `<details open>`, so with JavaScript off the list is open at every width.
- **Current section.** On scroll (rAF-throttled) the last rail target whose top is
  ≤120px from the viewport top gets `aria-current="location"`. No motion.

## Social card

`card.html` → `card.png`, 1200×630, body `#0d1117`, system font stack, headless Chrome
at device scale 1 (about 42 KB). Built from the 1.8.0 card with its badge removed.

- Top left at (64, 56): "AutoRubric" wordmark, 40px/700, `#e6edf3`. No version badge.
- Headline at (64, 196), 780px wide, 92px/1.12/700, letter-spacing −2px: "Gemini
  Decision 2" in `#e6edf3`, then "as a rubric judge" in gold `#f0b429` on its own line
  (`display: block`, `margin-top: 16px`, `white-space: nowrap`).
- Motif at (868, 196), 268×320: the 1.8.0 card's four bars (268×62, 86px apart,
  radius 16px, `#21262d`, 2px `#30363d` border; grey `#8b949e` lines 12px high at
  widths 150, 110, 170, 90px; 28px gold dot 18px from the right).
- `og:image:alt`: "The AutoRubric wordmark, “Gemini Decision 2” in large type and “as
  a rubric judge” in gold, beside four stacked bars, each ending in a gold dot."

## Deviations

- The "In short" box title is an `<h2>` (the panel's label), so the rail can link it.
- Layout: a 220px sticky rail from 1100px and 960px blocks beside a 700px measure.
- KaTeX omitted (`math: false`; no TeX in the body).

## Render log

- v1 (2026-12-16): first render, in the 1.8.0 post's shell without its tables,
  release line and version badge.
- v1 (2026-12-16): re-rendered before publication for a `post.md` that links each
  claim to its source (Google's announcement, model page and Decisions API guide,
  Artificial Analysis, AutoRubric's docs and registry file). Links inside prose and
  list items are base `.prose a`; a link whose text is code wraps the `<code>`. The
  last link card is renamed to the cascade recipe's own title.
- v1 (2026-12-16): the `media` tag removed at the author's request; the post has two
  tags (`decision-models`, `gemini`) in the eyebrow, head and tag footer.
- v1 (2026-12-16): rewritten for AutoRubric 1.8.1, which lists Gemini Decision 2: the
  `capabilities=` block and its code are gone (eight code blocks, all `python`), and the
  JSON-LD keywords name AutoRubric 1.8.1.
- v1 (2026-12-16): dated 2026-12-16T09:30:00-05:00 (a time with its UTC offset), after
  the 1.8.1 release post's 09:00, so the index lists this post above it;
  `article:published_time`, `article:modified_time`, JSON-LD `datePublished`/`dateModified`
  and the `<time datetime>` carry the full value. No longer a draft.
- v1 (2026-12-16): at the author's request ("a wall of text"), "What is new" is split
  around an annotated Decision Index figure (data from Artificial Analysis), and three
  tables replace prose: Decision 1 vs Decision 2, the request limits, and the examples.
  The three-item list under "What is new" is gone (its facts are in the first table and
  the paragraph after it). Tables restyled as framed cards; the 1.8.0 post's table rules
  are kept rather than stripped.
- v1 (2026-12-16): a new section, "How does it do on our own labelled data?", after "What
  is new", with a seven-column table of our measurement of Gemini Decision 1 and 2 on nine
  human-labelled datasets (numbers from `jev_experiments/results_gemini/`), a table note,
  and a fourth "In short" bullet. The rail has twelve links.
- v1 (2026-12-16): the "In short" labels end in colons, not periods.
- v1 (2026-12-16): at the author's request the results section is shorter and framed
  around how strong Decision 1 already is; its table became the agreement figure (a
  dumbbell chart with the numbers in a `<details>` table), and the Gemini 3.8 Flash
  comparison is one sentence. The intro and "In short" bullet were reworded to match.
- v1 (2026-12-16): the datasets are public and labelled by others, so the section is now
  "How does it do on human-labelled datasets?" (id `how-does-it-do-on-human-labelled-datasets`)
  and no sentence calls them our own.
- v1 (2026-12-16): the agreement figure's connecting lines are green for a gain and red for a loss, at the author's request.
