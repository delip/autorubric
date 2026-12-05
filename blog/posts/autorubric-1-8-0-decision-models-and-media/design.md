# Design: AutoRubric 1.8.0 release (decision models and media)

The presentation record for `post.md`. Together with `blog/RENDERING.md` and
`blog/DESIGN.md` it must be enough for a fresh agent to reproduce `index.html`.

## Intent

A release post that reads as part of autorubric.org: dark GitHub palette, one gold
accent, Inter and JetBrains Mono. A reader should get the release in the first screen
(the "In this release" box), where the two changes of the release, more decision
models and audio, video and PDF grading, get one bullet each and equal standing. The
reader then finds the model name they need in the first table, or the judge that takes
their media in the kinds table.
The page is a reference a reader returns to, so it stays quiet: plain prose, base code
blocks, base tables, question headings an answer engine can lift. It has no figure and
no decorative element of its own.

The page reuses the 1.7.0 release post's shell (`autorubric-1-7-0-image-rubrics`): the
same post head, contents rail, summary box, code blocks, tables, link cards and tag
footer. It leaves out that post's comparison cards, verdict chips, callout, cost bars
and FAQ items, and their CSS.

## Layout

- The article is `<article class="container post-layout">` (base `.container`: 1200px
  max, 24px gutters). Inside it, in DOM order: `<header class="post-head">`,
  `<nav class="toc">`, `<div class="post-body prose">`.
- Below 1100px: one column, in DOM order. Post head padding `80px 0 40px`
  (`50px 0 32px` at ≤768px).
- From 1100px (`@media (min-width: 1100px)`): CSS grid,
  `grid-template-columns: 220px minmax(0, 1fr)`, `column-gap: 60px`,
  `align-items: start`. Head in column 2 row 1, body in column 2 row 2, the rail in
  column 1 spanning rows 1–2, `position: sticky; top: 24px; margin-top: 80px`.
- Measures inside `.post-body` (`.prose` with `max-width: none; padding-bottom: 0`):
  every direct child is capped at `var(--measure)` (700px). `.wide` (the link-card
  list, the tag footer), `.code-block` and `.table-wrap` are capped at 960px. All left
  aligned. `.post-layout` has `padding-bottom: 80px`.
- `h2` and `h3` in the body get `scroll-margin-top: 24px`.
- Only breakpoints: 1100px (rail) and the shared 768px.

## Components

**Post head.** Eyebrow `<p class="eyebrow">` lists the three tags (`release`,
`decision-models`, `media`), each an `<a>` to `/blog/tags/<tag>/`, as a flex row with
`gap: 8px 16px`. `<h1>`: `AutoRubric 1.8.0: <span class="accent">more decision models,
and judges that grade audio, video and PDFs</span>`; the span is `display: block;
color: var(--accent)`, at the base post-head size (2.25rem; 1.75rem ≤768px),
`max-width: 800px`. Then `<p class="release-line">` holding only
`<span class="version">v1.8.0</span>` (JetBrains Mono 0.82rem, gold text, padding
`4px 10px`, radius 8px, border 1px gold at 55%, background gold at 10%). There is no
"Released" date: the post has no `release_date` variable. Then the base `.dek` (the
front matter's description) and `.post-meta`: `Delip Rao &middot; <time
datetime="2026-12-04">December 4, 2026</time>`.

**Contents rail.** `<nav class="toc" aria-labelledby="toc-title">` holding
`<details open>` → `<summary>On this page</summary>`, `<p class="toc-title"
id="toc-title">On this page</p>`, `<ol>` of nine links, one per `h2` in order, link
text = the heading text verbatim ("In this release" first). Styles as in the 1.7.0
post: a bordered box (`--bg-secondary`, radius 12px, padding `16px 20px`) below
1100px, a plain sticky list from 1100px; links 0.9rem `--text-secondary`, the current
one (`[aria-current="location"]`) `--text-primary` with a 2px gold left border.

**Heading ids.** `in-this-release`, `how-do-i-choose-a-decision-model`,
`can-i-run-an-open-decision-model-myself`, `what-can-a-submission-hold-now`,
`which-judges-take-audio-video-and-pdfs`, `how-does-a-large-file-reach-an-llm-judge`,
`how-are-usage-and-cost-recorded`, `do-i-have-to-change-my-code-to-upgrade`,
`where-to-go-next`.

**"In this release" summary** (directive). `<section class="summary callout"
aria-labelledby="in-this-release">` before the first content heading, holding
`<h2 class="callout-title" id="in-this-release">In this release</h2>`, the body's
first paragraph and the two-bullet `<ul>`, and nothing else. The paragraph about
extras and the install command follow outside the box. The box is the base `.callout`
(the site's tinted panel, style notes §7.9) and its `h2` the base `.callout-title`,
the label set into the top border. The post adds only: children 16px apart, list
`padding-left: 20px`. No side stripe.

**Code.** Eight blocks, in the post's order: one `bash` (label `Shell`) and seven
`python` (label `Python`). Each is `<div class="code-block hl"><span
class="code-label">…</span><pre><code>…</code></pre></div>` with Pygments spans
(`HtmlFormatter(nowrap=True)`, trailing newline stripped). Label
`margin-bottom: 10px`. At ≤768px the block padding is `20px 16px` and the copy button
sits at `top/right: 12px`. Long lines scroll inside the `<pre>`.

**Inline code** stays base. Every model name, environment variable and parameter that
`post.md` sets in backticks is `<code>`; nothing else is.

**Tables.** Five, each `<div class="table-wrap"><table>` with `th scope="col"`
headers and the first cell of each row a `th scope="row"` (`--text-primary`, 500).
Code inside tables does not wrap. Tables in the body have `min-width: 600px`, so at
375px they scroll inside `.table-wrap`.
- Provider table (3 columns), uploads table (3 columns) and cost-source table
  (2 columns): plain.
- Kinds table (5 columns), LLM judges first and decision models after them: the "Any
  other LLM" and "An open decision model" rows each have one `<td colspan="4">`
  holding the row's sentence, as `post.md` writes it across empty cells.
  Its yes and no cells are the emoji ✅ and ❌, as `post.md` writes them, with no
  added text or `aria-label`.
- Usage table (directive): the three numeric columns are `th.num` / `td.num`,
  right-aligned with tabular figures (`.prose th.num, .prose td.num`). Dollar amounts,
  written `\$` in `post.md`, are plain `$` in the page.

**Where to go next.** `<ul class="next wide">`: grid `repeat(auto-fit,
minmax(280px, 1fr))`, gap 20px, no bullets. Each `<li>` is a card (`--bg-secondary`,
1px border, radius 12px, padding `20px 24px`, 0.9rem/1.55 `--text-secondary`). The
link text is 1rem/600 `--text-primary` (gold on hover), followed inline by the post's
trailing words (the comma kept). The link's `::after` covers the whole card, so the
card is the click target. Links are the URLs `post.md` gives (`{{ site.url }}` resolved; the upgrade notes are a GitHub URL), same tab.

**Tags.** `<nav class="post-foot wide" aria-label="Tags">` with the base
`<ul class="tags">` of three `a.tag` chips; `margin-top: 60px`, `padding-top: 24px`,
1px top border.

**Head and structured data.** Head as the skeleton, filled from the front matter;
`keywords` = the three tags plus "AutoRubric 1.8.0, decision models, OpenAI Decisions
API, Gemini Decisions API, Microsoft Decision 1.1, OpenRouter, System One,
d1-omni-600M, Jev, audio, video, PDF, LiteLLM"; one `article:tag` per tag;
`article:section` = `release`; `og:image:alt` and `twitter:image:alt` describe the
card. JSON-LD `@graph`: `BlogPosting` (`@id` …`#article`, `articleSection: "release"`,
`wordCount: 1483`, `about` → the SoftwareApplication, `mentions` → the
SoftwareApplication, LiteLLM, OpenAI, Google, Microsoft, OpenRouter, LiquidAI,
TypeSafe), `SoftwareApplication` (`@id` `https://autorubric.org/#software`,
AutoRubric, `softwareVersion` 1.8.0, url `https://autorubric.org/`,
`applicationCategory` DeveloperApplication, `releaseNotes` = this post),
`BreadcrumbList`. No FAQPage node: the question headings are sections, not a
question list. The word count is the body's prose words (code blocks and directives
excluded; table text included), counted on the resolved body.

**Math.** KaTeX is omitted (its link, two scripts and the auto-render call): the body
has no TeX, only `\$` dollar amounts.

**Interface text added** (not in `post.md`): "On this page" (summary and rail title);
"v1.8.0"; code labels "Shell" and "Python"; button text "Copy", "Copied", "Copy
failed" and its `aria-label` "Copy code"; the `aria-label` "Tags". The "In this
release" heading comes from the author's directive.

## Libraries

None. Pygments (the version in the project's `uv` environment) runs at render time
only. Fonts: Inter 400/500/600/700 and JetBrains Mono 400 from Google Fonts, as in
the skeleton.

## Interactive elements

One inline script at the end of `<body>` (plus the shared footer's year script), the
same script as the 1.7.0 post.

- **Copy buttons.** When `navigator.clipboard` exists and the context is secure, each
  `.code-block` gets a `<button class="copy-code">Copy</button>` and an sr-only
  `aria-live="polite"` status. Click copies the `<code>` text (final newline dropped),
  shows "Copied" for 2000ms, then "Copy". Without JavaScript there is no button; the
  code is selectable text.
- **Rail state.** `matchMedia('(min-width: 1100px)')`: the `<details>` is open when it
  matches and closed when it does not, re-synced on `change`. The HTML ships
  `<details open>`, so with JavaScript off the contents list is open at every width.
- **Current section.** On scroll (throttled with `requestAnimationFrame`), the last
  rail target whose top is ≤120px from the viewport top gets
  `aria-current="location"`; the first link is current at the top. Without JavaScript
  no link is marked.

## Social card

`card.html` → `card.png`, 1200×630, body `#0d1117`, system font stack, rendered with
headless Chrome at device scale 1 (about 39 KB). Sized to stay legible as a thumbnail
about 250px wide: few words, very large type, one motif, no small text.

- Top left at (64, 56): "AutoRubric" wordmark 40px/700 `#e6edf3`, then a 20px gap and a
  "v1.8.0" badge (mono 30px/700, `#0d1117` on solid gold `#f0b429`, padding `6px 16px`,
  radius 8px).
- Headline at (64, 196), 780px wide, 92px/1.12/700, letter-spacing −2px, two lines of
  equal size, one per change of the release: "Decision models" in `#e6edf3`, then
  "Audio, video, PDF" in gold on its own line (`display: block`, `margin-top: 16px`,
  `white-space: nowrap`).
- Motif at (868, 196), 268×320: four bars, 268×62, 86px apart from top to top, radius
  16px, `#21262d` with a 2px `#30363d` border. Each holds a grey `#8b949e` line (12px
  high, radius 6px, 22px from the left; widths 150, 110, 170 and 90px) and ends in a
  28px gold dot 18px from the right. The bars stand for judges and the dots for their
  verdicts; the card carries no provider names or logos.

## Deviations

- The "In this release" box title is an `<h2>` (the panel's label), so the summary is
  a named section the rail can link to.
- Layout: a 220px sticky contents rail from 1100px (a breakpoint of the post's own),
  and 960px blocks (code, tables, link cards) beside a 700px prose measure.
- KaTeX omitted (no math in the body).

## Render log

- v1 (2026-12-04): first render.
- v1 (2026-12-04): re-rendered before publication for a rewritten `post.md` that gives
  audio, video and PDF grading the same standing as the new decision models. New
  title, description and slug (`autorubric-1-8-0-decision-models-and-media`); two new
  sections and rail links; eight code blocks and five tables; the kinds table lists
  LLM judges first; five link cards; a two-line social card.
- v1 (2026-12-05): the two upgrade-notes links now go to the release's file in the
  repository (`upgrade-notes/1.8.0.md` on GitHub), not to the docs site.
- v1 (2026-12-05): the kinds table shows ✅ and ❌ in place of "yes" and "no".
- v1 (2026-12-05): the summary box is now the site's tinted panel with its title in the
  top border (base `.callout` / `.callout-title`); the gold left border is gone.
