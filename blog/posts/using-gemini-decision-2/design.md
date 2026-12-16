# Design: Grading text, images, audio, video and PDFs with Gemini Decision 2

The presentation record for `post.md`. Together with `blog/RENDERING.md` and
`blog/DESIGN.md` it must be enough for a fresh agent to reproduce `index.html`.

## Intent

A how-to post about a third-party release, set in the shell of the 1.8.0 release post
(`autorubric-1-8-0-decision-models-and-media`) so the two read as a series. A reader
should get the news and the one-line setup in the first screen ("In short" box), then
find the example for their media kind by the rail. The page stays quiet: plain prose,
base code blocks, question and task headings, link cards. No figures, no tables, no
decorative element of its own.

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
  `var(--measure)` (700px); `.wide` and `.code-block` capped at 960px. `h2`/`h3`
  `scroll-margin-top: 24px`. `.post-layout` `padding-bottom: 80px`.
- Breakpoints: 1100px (rail) and the shared 768px only.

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
`<p class="toc-title" id="toc-title">On this page</p>`, `<ol>` of eleven links, one
per `h2` in order, link text = heading text verbatim ("In short" first). Bordered box
(`--bg-secondary`, radius 12px, padding `16px 20px`, `margin-bottom: 40px`) below
1100px; plain sticky list from 1100px. Links 0.9rem/1.5 `--text-secondary`, the
current one `--text-primary` with a 2px gold left border on a 1px `--border` rule.

**Heading ids.** `in-short`, `what-is-new-in-gemini-decision-2`,
`how-do-i-make-it-a-judge`, `grading-an-image`, `grading-audio`, `grading-a-video`,
`grading-a-pdf`, `several-kinds-in-one-submission`,
`using-it-as-the-first-stage-of-a-cascade`, `what-we-would-check-before-relying-on-it`,
`where-to-go-next` (lowercase, punctuation dropped, spaces to dashes).

**"In short" summary** (directive). `<section class="summary callout"
aria-labelledby="in-short">` before the first heading, holding `<h2
class="callout-title" id="in-short">In short</h2>`, the body's first paragraph and the
three-bullet `<ul>`, nothing else. The "We are excited…" paragraph follows outside the
box. Base `.callout` (tinted panel, label in the top border); the post adds children
16px apart and list `padding-left: 20px`. No side stripe.

**Code.** Eight blocks, all `python` (label `Python`). Each is `<div class="code-block
hl"><span class="code-label">Python</span><pre><code>…</code></pre></div>` with
Pygments spans (`HtmlFormatter(nowrap=True)`, trailing newline stripped). Label
`margin-bottom: 10px`. At ≤768px block padding `20px 16px`, copy button at
`top/right: 12px`. Long lines scroll inside the `<pre>`.

**Inline code.** Exactly the spans `post.md` sets in backticks.

**Lists.** The three-item list under "What is new" is a plain prose `<ul>`.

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
and link URLs excluded (1183 at v1), `about` → the AutoRubric SoftwareApplication and a
SoftwareApplication "Gemini Decision 2" created by Google, `mentions` → Google and
Artificial Analysis), `SoftwareApplication` AutoRubric (`@id`
`https://autorubric.org/#software`, no version or release notes),
`BreadcrumbList`. No FAQPage node.

**Interface text added** (not in `post.md`): "On this page" (summary and rail title);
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
