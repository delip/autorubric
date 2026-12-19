# Design: AutoRubric 1.9.2 release (MITNC-1.0 license)

The presentation record for `post.md`. Together with `blog/RENDERING.md` and
`blog/DESIGN.md` it must be enough for a fresh agent to reproduce `index.html`.

## Intent

A release post in the shell of the 1.8.1 release post
(`autorubric-1-8-1-gemini-decision-2`), so the release posts read as a series. The
"In this release" box says the license changed and the code did not. The body is prose
only: what the license says, why it was adopted, whether Anthropic's tools still work
with AutoRubric, and what stays the same. No chart, figure or widget.

## Layout

As in the 1.8.1 post (see its `design.md`): `<article class="container
post-layout">` holding `<header class="post-head">`, `<nav class="toc">`, `<div
class="post-body prose">`; one column below 1100px; from 1100px a grid `220px
minmax(0, 1fr)`, `column-gap: 60px`, the rail sticky at `top: 24px`, `margin-top:
80px`. Body children capped at 700px; `.wide` and `.code-block` at 960px. Post head
padding `80px 0 40px` (`50px 0 32px` at ≤768px). Breakpoints 1100px and 768px only.
The inline `<style>` is the 1.8.1 post's, unchanged.

## Components

**Post head.** Eyebrow with the three tags (`release`, `license`, `declauded`), each an `<a>` to
`/blog/tags/<tag>/`, flex row `gap: 8px 16px`. `<h1>`: `AutoRubric 1.9.2: <span
class="accent">a new license</span>` (span `display: block`, gold). Then `<p
class="release-line"><span class="version">v1.9.2</span></p>` (JetBrains Mono 0.82rem,
gold text, padding `4px 10px`, radius 8px, 1px gold border at 55%, background gold at
10%; the line `margin-bottom: 20px`). Then the base `.dek` (the description) and
`.post-meta`: `Delip Rao &middot; <time datetime="2026-12-19T15:00:00-05:00">December
19, 2026</time>`.

**Contents rail.** As in the 1.8.1 post: `<details open>` with `<summary>On this
page</summary>`, a `p.toc-title`, and an `<ol>` of seven links, one per `h2`, text
verbatim: "In this release", "What does the license say?", "Why did we adopt it?", "Can
I still use AutoRubric with Claude Code or Claude models?", "What stays the same?",
"The declauded badge", "Where to go next".

**Heading ids.** `in-this-release`, `what-does-the-license-say`, `why-did-we-adopt-it`,
`can-i-still-use-autorubric-with-claude-code-or-claude-models`, `what-stays-the-same`,
`the-declauded-badge`, `where-to-go-next`.

**"In this release" summary** (directive). `<section class="summary callout"
aria-labelledby="in-this-release">` holding `<h2 class="callout-title"
id="in-this-release">In this release</h2>` and the body's first paragraph only; the
install command follows outside the box. Base `.callout` tinted panel, children 16px
apart. No side stripe.

**Money.** `\$1.5 billion` in `post.md` is a plain `$1.5 billion`; KaTeX is not loaded (`math: false`).

**Code.** One `bash` block (label `Shell`): `<div class="code-block hl"><span
class="code-label">Shell</span><pre><code>…</code></pre></div>` with Pygments spans
(`HtmlFormatter(nowrap=True)`, trailing newline stripped).

**"What stays the same?" list.** A plain `<ul>` in the prose column, two items, each
starting with the item's bold lead-in as `<strong>`. `autorubric<1.9` is written
`autorubric&lt;1.9` inside `<code>`.

**The declauded badge.** The badge is not a file of this site. It is loaded from its
own repository, `delip/declauded`, at
`https://raw.githubusercontent.com/delip/declauded/main/declauded.svg` (94×20: a gold
tile with a struck-through starburst, then "declauded" in white on `#24292f`). In the
page it is `<p class="badge"><img src="<that URL>" alt="declauded" width="94"
height="20"></p>`, shown at twice its size by `.badge img { display: block; width:
188px; height: 40px; }`, with no figure and no caption. The Markdown snippet after it is
a `code-block` labelled `Markdown`, its text HTML-escaped with no Pygments spans.

**Where to go next.** `<ul class="next wide">`, three link cards styled as in the 1.8.1
post (grid `repeat(auto-fit, minmax(280px, 1fr))`, gap 20px, `--bg-secondary`, 1px
border, radius 12px, padding `20px 24px`; the link's `::after` covers the card). One
link per card.

**Tags.** `<nav class="post-foot wide" aria-label="Tags">` with three `a.tag`.

**Head and structured data.** From the front matter; `keywords` = the three tags plus
"AutoRubric 1.9.2, MITNC-1.0, MIT + NO CLAUDE License, software license,
source-available, Anthropic, Claude Code"; `article:section` = `release`. JSON-LD
`@graph`: `BlogPosting` (`wordCount` = prose words of the resolved body, code fences
and link URLs excluded: 755 at v1, 910 at v2; `about` → AutoRubric and a `CreativeWork` "MIT + NO
CLAUDE License (MITNC-1.0)" with `url` `https://github.com/the-shop/mitnc`; `mentions`
→ Anthropic), `SoftwareApplication` AutoRubric (`softwareVersion` 1.9.2, `license` =
the repository's `LICENSE` URL, `releaseNotes` = this post), `BreadcrumbList`.

**Interface text added**: "On this page"; code labels "Shell" and "Markdown"; "v1.9.2"; copy-button
text "Copy", "Copied", "Copy failed", `aria-label` "Copy code"; `aria-label` "Tags".
"In this release" comes from the directive.

## Libraries

None. Pygments at render time only. Inter and JetBrains Mono from Google Fonts.

## Interactive elements

The 1.8.1 post's end-of-body script, unchanged: copy buttons (only with
`navigator.clipboard` in a secure context), the rail open from 1100px and closed below
(shipped `<details open>`, so open everywhere without JavaScript), and the current
section marked with `aria-current="location"` on scroll.

## Social card

`card.html` → `card.png`, 1200×630 (about 40 KB), the 1.8.1 card with new words:
"AutoRubric" wordmark (40px/700) and a solid gold "v1.9.2" badge (mono 30px/700) at
(64, 56); headline at (64, 196), 92px/1.12/700, "New license" in `#e6edf3` and
"MITNC-1.0" in gold on its own line; the four-bar motif at (868, 196) unchanged. Below the headline, at (64, 452), the large declauded badge (`declauded-large.svg` from delip/declauded) is inlined as an `<svg class="declauded">` at 346×72, its clip path renamed `declauded-clip`.
`og:image:alt`: "The AutoRubric wordmark, a v1.9.2 badge and “New license MITNC-1.0” in large type above a declauded badge, beside four stacked bars, each ending in a gold dot."

## Deviations

- The "In this release" box title is an `<h2>` so the rail can link it.
- Layout: a 220px sticky rail from 1100px and 960px blocks beside a 700px measure.
- KaTeX omitted (`math: false`).

## Render log

- v1 (2026-12-19): first render.
- v2 (2026-12-19): two paragraphs added to the Claude Code section, on the site's `robots.txt` and on why it is not relied on; `updated` set, so `article:modified_time` and JSON-LD `dateModified` carry it; the upstream-code item removed from the "What stays the same?" list; a "The declauded badge" section added; Anthropic's announcement removed from "Where to go next"; the badge snippet and a new sentence point to the badge's own repository, delip/declauded; the badge image is loaded from delip/declauded, and the site's own copy is removed; `wordCount` 910.
- v3 (2026-12-19): retitled from 1.9.0 to 1.9.2, the first release under the license that is still published; the version badge, the card and `softwareVersion` follow; the card has a new URL, `card.png?v=2`, set by `image` in the front matter. The slug keeps `1-9-0` so that existing links work.
- v3 (2026-12-19): the social card gains the declauded badge below the headline; its URL is now `card.png?v=3`.
