# Design: AutoRubric 1.8.1 release (Gemini Decision 2)

The presentation record for `post.md`. Together with `blog/RENDERING.md` and
`blog/DESIGN.md` it must be enough for a fresh agent to reproduce `index.html`.

## Intent

A short patch-release post in the shell of the 1.8.0 release post
(`autorubric-1-8-0-decision-models-and-media`), so the release posts read as a
series. The "In this release" box gives the one change; the body says what it changes
and that no code change is needed, and hands the reader to the Gemini Decision 2 how-to
post. It came out before that post, so the blog index (newest first) lists it below: both
are dated 2026-12-16, this one at 09:00 and the how-to post at 09:30, UTC−05:00.

## Layout

As in the 1.8.0 post (see its `design.md`): `<article class="container
post-layout">` holding `<header class="post-head">`, `<nav class="toc">`, `<div
class="post-body prose">`; one column below 1100px; from 1100px a grid `220px
minmax(0, 1fr)`, `column-gap: 60px`, the rail sticky at `top: 24px`, `margin-top:
80px`. Body children capped at 700px; `.wide` and `.code-block` at 960px. Post head
padding `80px 0 40px` (`50px 0 32px` at ≤768px). Breakpoints 1100px and 768px only.

## Components

**Post head.** Eyebrow with the three tags (`release`, `decision-models`, `gemini`),
each an `<a>` to `/blog/tags/<tag>/`, flex row `gap: 8px 16px`. `<h1>`: `AutoRubric
1.8.1: <span class="accent">Gemini Decision 2</span>` (span `display: block`, gold).
Then `<p class="release-line"><span class="version">v1.8.1</span></p>` (JetBrains
Mono 0.82rem, gold text, padding `4px 10px`, radius 8px, 1px gold border at 55%,
background gold at 10%; the line `margin-bottom: 20px`). Then the base `.dek` (the
description) and `.post-meta`: `Delip Rao &middot; <time datetime="2026-12-16T09:00:00-05:00">December
16, 2026</time>`.

**Contents rail.** As in the 1.8.0 post: `<details open>` with `<summary>On this
page</summary>`, a `p.toc-title`, and an `<ol>` of four links, one per `h2`, text
verbatim: "In this release", "What does the new entry change?", "Do I have to change my
code to upgrade?", "Where to go next".

**Heading ids.** `in-this-release`, `what-does-the-new-entry-change`,
`do-i-have-to-change-my-code-to-upgrade`, `where-to-go-next`.

**"In this release" summary** (directive). `<section class="summary callout"
aria-labelledby="in-this-release">` holding `<h2 class="callout-title"
id="in-this-release">In this release</h2>` and the body's first paragraph only; the
install command follows outside the box. Base `.callout` tinted panel, children 16px
apart. No side stripe.

**Code.** Two blocks: one `bash` (label `Shell`), one `python` (label `Python`), each
`<div class="code-block hl"><span class="code-label">…</span><pre><code>…</code></pre></div>`
with Pygments spans (`HtmlFormatter(nowrap=True)`, trailing newline stripped).

**Money.** `\$0.10` in `post.md` is a plain `$0.10`; KaTeX is not loaded (`math: false`).

**Where to go next.** `<ul class="next wide">`, four link cards styled as in the 1.8.0
post (grid `repeat(auto-fit, minmax(280px, 1fr))`, gap 20px, `--bg-secondary`, 1px
border, radius 12px, padding `20px 24px`; the link's `::after` covers the card). One
link per card.

**Tags.** `<nav class="post-foot wide" aria-label="Tags">` with three `a.tag`.

**Head and structured data.** From the front matter; `keywords` = the three tags plus
"AutoRubric 1.8.1, Gemini Decision 2, gemini-decision-2, Gemini Decisions API, decision
models, decision-model registry, audio, video, PDF"; `article:section` = `release`.
JSON-LD `@graph`: `BlogPosting` (`wordCount` = prose words of the resolved body, code
fences and link URLs excluded: 391 at v1; `about` → AutoRubric and a SoftwareApplication
"Gemini Decision 2" by Google; `mentions` → Google, Artificial Analysis),
`SoftwareApplication` AutoRubric (`softwareVersion` 1.8.1, `releaseNotes` = this
post), `BreadcrumbList`.

**Interface text added**: "On this page"; code labels "Shell" and "Python"; "v1.8.1";
copy-button text "Copy", "Copied", "Copy failed", `aria-label` "Copy code";
`aria-label` "Tags". "In this release" comes from the directive.

## Libraries

None. Pygments at render time only. Inter and JetBrains Mono from Google Fonts.

## Interactive elements

The 1.8.0 post's end-of-body script, unchanged: copy buttons (only with
`navigator.clipboard` in a secure context), the rail open from 1100px and closed below
(shipped `<details open>`, so open everywhere without JavaScript), and the current
section marked with `aria-current="location"` on scroll.

## Social card

`card.html` → `card.png`, 1200×630 (about 31 KB), the 1.8.0 card with new words:
"AutoRubric" wordmark (40px/700) and a solid gold "v1.8.1" badge (mono 30px/700) at
(64, 56); headline at (64, 196), 92px/1.12/700, "Gemini" in `#e6edf3` and "Decision 2"
in gold on its own line; the four-bar motif at (868, 196) unchanged. `og:image:alt`:
"The AutoRubric wordmark, a v1.8.1 badge and “Gemini Decision 2” in large type, beside
four stacked bars, each ending in a gold dot."

## Deviations

- The "In this release" box title is an `<h2>` so the rail can link it.
- Layout: a 220px sticky rail from 1100px and 960px blocks beside a 700px measure.
- KaTeX omitted (`math: false`).
- The page keeps the 1.8.0 post's table CSS out (no tables).

## Render log

- v1 (2026-12-16): first render.
- v1 (2026-12-16): dated 2026-12-16T09:00:00-05:00 (a time with its UTC offset, so the index lists the
  1.8.1 release post below the Gemini Decision 2 how-to post: the release came first);
  `article:published_time`, `article:modified_time`, JSON-LD `datePublished`/`dateModified`
  and the `<time datetime>` carry the full value. No longer a draft.
