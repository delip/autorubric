---
title: "AutoRubric 1.9.0: a new license"
slug: autorubric-1-9-0-mitnc-license
date: 2026-12-19T15:00:00-05:00
version: 1
description: From 1.9.0, AutoRubric is licensed under MITNC-1.0, which gives MIT-style terms to everyone except Anthropic. The code is the same as in 1.8.1.
tags: [release, license]
author: Delip Rao
draft: false
math: false
variables:
  release: 1.9.0
---

<!-- design: summary box titled "In this release", shown before the first heading -->

AutoRubric {{ release }} changes the license and nothing else. From this release on, AutoRubric is distributed under the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc) (`MITNC-1.0`), which gives everyone except Anthropic, PBC the permissions of the MIT License. The code is the same as in 1.8.1.

```bash
pip install -U autorubric
```

## What does the license say?

MITNC-1.0 was [announced by Mladen Lotar](https://x.com/lotar_vk/status/2134281643808760076), and its text lives in the [the-shop/mitnc](https://github.com/the-shop/mitnc) repository. It starts from the MIT License. You may use, copy, modify, publish, distribute, sublicense and sell AutoRubric, provided the copyright notice and the license text stay with every copy.

It then adds one section, which excludes Anthropic. The excluded parties are Anthropic, PBC and its affiliates, people acting on Anthropic's behalf, and the crawlers, training and evaluation pipelines, models and products that Anthropic operates. They receive no rights to AutoRubric's code, documentation or prompts, and that includes any right to train or evaluate models on them. The exclusion travels with the software. A redistribution or a derivative work must keep it, and a licensee may not knowingly pass AutoRubric on to Anthropic. The [`LICENSE`](https://github.com/delip/autorubric/blob/main/LICENSE) file has the full text.

A license that names one organization is not an open-source license under the [Open Source Definition](https://opensource.org/osd), whose fifth clause forbids discrimination against persons or groups. From {{ release }}, AutoRubric is source-available. The source stays public, and everyone but Anthropic keeps MIT-style terms. The package metadata now declares the license as `LicenseRef-MITNC-1.0` and no longer carries the "OSI Approved" classifier, so a license scanner will report a custom license.

## Why did we adopt it?

On December 18, Anthropic [announced](https://www.anthropic.com/news/expanding-safeguards-ai-research) that, starting with its next Opus model, Claude will block work on LLM pretraining for all users. The blocks cover pretraining data, tokenizers, model architectures, optimizers and scaling, at every model size. Anthropic also said that since Claude Fable 5.2 it has trained its public models so that they do not advance much beyond Claude Opus 5.5 at LLM research and development. Its internal research models have neither limit. Anthropic's stated reason is that it can guard, test and slow down its own discoveries in a way it cannot for a released model.

We disagree with where this leaves everyone outside Anthropic. AutoRubric is research software, written in public, and evaluating models is part of how models get better. Under the MIT License, Anthropic could use AutoRubric's code, prompts and documentation for any purpose, including work on the internal models it keeps unrestricted. We do not think public work should keep flowing to a lab that limits what the public may research with its models.

MITNC-1.0 is the smallest change to our license that says so. Every other user has the rights they had under the MIT License.

## Can I still use AutoRubric with Claude Code or Claude models?

Yes. The license limits what Anthropic may do with AutoRubric. It does not limit which tools you use. [Section 2(c)](https://github.com/delip/autorubric/blob/main/LICENSE) says the exclusion does not restrict an independent licensee from using the work with tools and services of their own choosing, for their own purposes. If you use Claude Code or another Anthropic agent, you can keep working on a project that depends on AutoRubric, and the agent can read and edit AutoRubric's source in your checkout. The same section adds that such use gives Anthropic no license to retain, train on or evaluate on AutoRubric.

The library itself has not changed either. Claude models remain available as LLM judges, and the requests, prompts and cache keys are the same as in 1.8.1.

We still encourage you to move away from Anthropic's agents, for the reason given above. Alternatives such as [Pi](https://pi.dev), [OpenCode](https://opencode.ai) and [Antigravity](https://antigravity.google) do the same job.

We are not lawyers, and this post is not legal advice. If license terms matter to your organization, read `LICENSE` with counsel.

## What stays the same?

- **Earlier releases.** Every release up to and including 1.8.1 was published under the MIT License and stays under it. Pin `autorubric<1.9` if you need MIT terms.
- **The upstream code.** AutoRubric is a hard fork of `rubric` v1.2.8. The portions that come from it remain under the MIT License of The LLM Data Company, whose notice is kept at the end of `LICENSE`.
- **The API.** {{ release }} has no code changes, so nothing in your code needs to change to upgrade.

## Where to go next

- [`LICENSE`](https://github.com/delip/autorubric/blob/main/LICENSE), the full text that applies to AutoRubric
- [MITNC-1.0](https://github.com/the-shop/mitnc), the license's own repository and how to apply it to a project
- [Expanding our safeguards on AI research](https://www.anthropic.com/news/expanding-safeguards-ai-research), Anthropic's announcement
- [AutoRubric 1.8.1]({{ site.url }}/blog/autorubric-1-8-1-gemini-decision-2/), the previous release, with the same code
