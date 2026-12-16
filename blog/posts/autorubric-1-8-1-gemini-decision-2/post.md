---
title: "AutoRubric 1.8.1: Gemini Decision 2"
slug: autorubric-1-8-1-gemini-decision-2
date: 2026-12-16T09:00:00-05:00
version: 1
description: AutoRubric 1.8.1 lists Gemini Decision 2, so it grades text, images, audio, video and PDFs with only its model name. No code changes are needed.
tags: [release, decision-models, gemini]
author: Delip Rao
draft: false
math: false
variables:
  release: 1.8.1
---

<!-- design: summary box titled "In this release", shown before the first heading -->

AutoRubric {{ release }} has one change. It adds [Gemini Decision 2](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/), which Google released on December 15, to AutoRubric's [list of decision models](https://github.com/delip/autorubric/blob/main/src/autorubric/data/decision_models.json). The model's name is `gemini/gemini-decision-2`, and with {{ release }} it grades images, audio, video and PDFs with no other setting.

```bash
pip install -U autorubric
```

## What does the new entry change?

Before AutoRubric sends a judge an image, an audio clip, a video or a PDF, it [checks that the judge accepts that kind]({{ site.url }}/docs/api/decision-models/#model-capabilities), and it reads a decision model's kinds from this list. AutoRubric 1.8.0 predates Gemini Decision 2, so it graded text with the model but refused media with a `ValueError` until the judge [declared the model's capabilities]({{ site.url }}/docs/cookbook/decision-models/#models-the-registry-does-not-list). In {{ release }} the list gives Gemini Decision 2 the same kinds as Gemini Decision 1 (images, audio, video and PDFs), with images sent as PNG or JPEG, so the judge needs only its name:

```python
from autorubric import DecisionModelConfig, Media
from autorubric.graders import CriterionGrader

judge = DecisionModelConfig(model="gemini/gemini-decision-2")
grader = CriterionGrader(judge_model_config=judge)
result = await rubric.grade(
    to_grade=["Recording of the support call: ", Media("call_0412.mp3")],
    grader=grader,
)
```

AutoRubric sends Gemini Decision 2 the same request it sends Gemini Decision 1, so the request needed no change. Costs are recorded as before, from the model's price in [LiteLLM's price map](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json), which lists it at \$0.10 per million input tokens.

[Grading text, images, audio, video and PDFs with Gemini Decision 2]({{ site.url }}/blog/using-gemini-decision-2/) shows the model with each kind of media and as the first stage of a confidence cascade.

## Do I have to change my code to upgrade?

No. Requests and cache keys for every other judge are unchanged. A judge that already declares `capabilities=` for Gemini Decision 2 keeps working, because a declared entry [takes the list's place]({{ site.url }}/docs/api/decision-models/#model-capabilities) for that judge. You can remove the declaration after upgrading.

If you ran a confidence cascade on Gemini Decision 1, re-tune its threshold before switching models. Google's [migration notes](https://aistudio.google.com/docs/decisions-api#calibration-migration) say Decision 2's probabilities differ from Decision 1's, and [`calibrate_escalation`]({{ site.url }}/docs/cookbook/decision-models/#offline-calibration-and-replay) refits a threshold from one labelled run of each judge.

## Where to go next

- [Grading text, images, audio, video and PDFs with Gemini Decision 2]({{ site.url }}/blog/using-gemini-decision-2/), worked examples for each kind of media
- [Decision-Model Judges]({{ site.url }}/docs/cookbook/decision-models/), the providers, framings and the confidence cascade
- [Model Capabilities]({{ site.url }}/docs/api/decision-models/#model-capabilities), what each listed decision model accepts
- [AutoRubric 1.8.0]({{ site.url }}/blog/autorubric-1-8-0-decision-models-and-media/), the release that added Gemini's Decisions API and audio, video and PDF grading
