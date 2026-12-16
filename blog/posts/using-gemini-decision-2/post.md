---
title: "Grading text, images, audio, video and PDFs with Gemini Decision 2"
slug: using-gemini-decision-2
date: 2026-12-16T09:30:00-05:00
version: 1
description: Google released Gemini Decision 2 on December 15. Here is how to use it as an AutoRubric judge for text, images, audio, video and PDFs.
tags: [decision-models, gemini]
author: Delip Rao
draft: false
math: false
variables:
  release: 1.8.1
---

<!-- design: summary box titled "In short", shown before the first heading -->

Google released [Gemini Decision 2](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) on December 15, 2026. It is the second model behind Gemini's [Decisions API](https://aistudio.google.com/docs/decisions-api), AutoRubric {{ release }} adds it to its [list of decision models](https://github.com/delip/autorubric/blob/main/src/autorubric/data/decision_models.json), so it works as a judge with nothing but its name.

- **What it is:** A decision model that [answers up to 1,000 typed questions](https://aistudio.google.com/docs/models/gemini-decision-2) about one input in a single pass and returns a probability for every answer. It writes no text.
- **What it takes:** [Text, images, audio, video and PDFs](https://aistudio.google.com/docs/models/gemini-decision-2), natively.
- **How to use it:** Install AutoRubric {{ release }} or later and name the judge's model `gemini/gemini-decision-2`. Text and every kind of media need no other setting.
- **How it did on our data:** On nine of our human-labelled datasets, Decision 2 matched the human labels about as often as Decision 1 on seven, clearly more often on one and clearly less often on one. It answered faster and cost slightly less.

We are excited about this release. Rubric grading is the kind of task a decision model is built for, and Decision 1 already [took audio, video and PDFs]({{ site.url }}/blog/autorubric-1-8-0-decision-models-and-media/#which-judges-take-audio-video-and-pdfs). If Decision 2's gains on [Google's benchmarks](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) and [Artificial Analysis's](https://artificialanalysis.ai/decision-models/gemini-decision-2) carry over to rubrics, a judge that reads a whole rubric against a recording [in under a fifth of a second](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) gets more accurate [at no extra cost](https://aistudio.google.com/docs/models/gemini-decision-2#pricing). We also graded nine of our own human-labelled datasets with both Gemini decision models, and found the picture there [more mixed](#how-does-it-do-on-our-own-labelled-data) than on the benchmarks.

## What is new in Gemini Decision 2?

Gemini Decision 1 opened the Decisions API [in November](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/). According to [Google's announcement](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/), Decision 2 is more accurate and faster at the same price, answering a request [in 120 to 170 ms](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) end to end. Google [reports](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) that more than 30 billion decisions have gone through the API since November, and that teams at YouTube and Google Shopping use it.

The independent measurement we know of comes from Artificial Analysis. On its [Decision Index](https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index), which [scores both accuracy and calibrated confidence](https://artificialanalysis.ai/methodology/decision-index), [Gemini Decision 2 scores 79](https://artificialanalysis.ai/decision-models/gemini-decision-2), up from 66 for [Gemini Decision 1](https://artificialanalysis.ai/decision-models/gemini-decision-1).

<!-- design: figure, a ranked bar chart of the Decision Index scores with the jump from Gemini Decision 1 to Decision 2 annotated; the paragraph below is its caption -->

Scores on the Artificial Analysis [Decision Index v2.1](https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index) for the 21 decision models its chart showed on December 16, 2026, of 34 it lists. Higher is better. Gemini Decision 2 (gold) shares the top score shown with GLiDE v1.3, 13 points above Gemini Decision 1 (blue).

[Its page there](https://artificialanalysis.ai/decision-models/gemini-decision-2) also notes that it costs more per task on the index than the median decision model, although its price per token is low.

Decision 2 also changes the answers a judge gets back, as Google's [model page](https://aistudio.google.com/docs/models/gemini-decision-2) and [migration notes](https://aistudio.google.com/docs/decisions-api#calibration-migration) describe.

| | Gemini Decision 1 | Gemini Decision 2 |
|---|---|---|
| Decision Index | [66](https://artificialanalysis.ai/decision-models/gemini-decision-1) | [79](https://artificialanalysis.ai/decision-models/gemini-decision-2) |
| Yes-or-no probability | [0.01 to 0.99](https://aistudio.google.com/docs/decisions-api#calibration-migration) | [0 to 1](https://aistudio.google.com/docs/decisions-api#calibration-migration) |
| Yes-or-no confidence | [0.5 to 0.99](https://aistudio.google.com/docs/decisions-api#calibration-migration) | [up to 1](https://aistudio.google.com/docs/decisions-api#calibration-migration) |
| Confidence of a score | [the most likely level's probability](https://aistudio.google.com/docs/decisions-api#calibration-migration) | [spread-aware](https://aistudio.google.com/docs/decisions-api#calibration-migration) |
| Price per million input tokens | [\$0.10](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) | [\$0.10](https://aistudio.google.com/docs/models/gemini-decision-2#pricing), output free |

AutoRubric [computes each vote's confidence]({{ site.url }}/docs/cookbook/decision-models/#confidence) from the probabilities, the same way for every provider, so the new confidence fields change nothing in AutoRubric's own. The probabilities themselves do change. A threshold tuned on Decision 1, such as a cascade's escalation threshold, should be tuned again, as Google's [migration notes](https://aistudio.google.com/docs/decisions-api#calibration-migration) advise for any thresholded logic.

## How does it do on our own labelled data?

We graded nine human-labelled datasets with Gemini Decision 1 and Gemini Decision 2 through AutoRubric {{ release }}. They are the datasets we use to test rubric judges. On two of them each rubric item is a yes-or-no check, and on the other seven people rated each response on a scale. Every criterion went to both models word for word, posed as in our earlier runs with other judges. Yes-or-no items were posed in AutoRubric's [default framing]({{ site.url }}/docs/cookbook/decision-models/#framings), and the rest as a choice among the possible answers. Running the whole set took about 6,200 requests per model. It cost \$0.63 with Decision 1 and \$0.60 with Decision 2, and Decision 2's median request took 0.12 s against Decision 1's 0.17 s.

Each number below is the share of rubric items on which the model's answer matched the human label. A label is the raters' majority for a yes-or-no item and their mean rating, rounded, for a scale. The change is Decision 2 minus Decision 1 on the items both answered, with a 95% interval from a bootstrap over the graded responses. For comparison, the last column is an LLM judge, Gemini 3.8 Flash, which we had already run on the same items.

| Dataset | What people rated | Decision 1 | Decision 2 | Change | 95% interval | Gemini 3.8 Flash |
|---|---|--:|--:|--:|--:|--:|
| [RiceChem](https://doi.org/10.1007/978-3-031-64302-6_12) | Chemistry answers | 79.6 | 77.7 | −2.0 | −4.7 to +0.7 | 76.1 |
| [HealthBench](https://arxiv.org/abs/2505.08775) | Health chatbot replies | 73.9 | 77.3 | +3.4 | −0.2 to +7.1 | 79.6 |
| [ELLIPSE](https://doi.org/10.1075/ijlcr.22026.cro)* | Learner essays | 29.3 | 21.4 | **−7.9** | **−9.9 to −5.9** | 29.8 |
| [FED](https://doi.org/10.18653/v1/2020.sigdial-1.28), turns | Dialogue turns | 67.8 | 65.3 | −2.5 | −6.2 to +1.2 | 65.2 |
| [FED](https://doi.org/10.18653/v1/2020.sigdial-1.28), dialogues | Whole dialogues | 58.4 | 57.0 | −1.4 | −9.0 to +6.3 | 60.5 |
| [HelpSteer2](https://doi.org/10.52202/079017-0047) | Assistant replies | 45.4 | 60.7 | **+15.3** | **+9.6 to +21.2** | 55.4 |
| [LFQA](https://aclanthology.org/2025.coling-main.588/)* | ELI5 answers | 65.8 | 65.8 | 0.0 | −3.6 to +3.6 | 67.4 |
| [USR](https://doi.org/10.18653/v1/2020.acl-main.64), Topical-Chat | Dialogue replies | 67.8 | 70.0 | +2.2 | −1.4 to +5.6 | 70.7 |
| [USR](https://doi.org/10.18653/v1/2020.acl-main.64), PersonaChat | Dialogue replies | 73.0 | 72.3 | −0.7 | −4.0 to +2.7 | 74.3 |

\* ELLIPSE's and LFQA's scale labels are longer than the [128 characters]({{ site.url }}/docs/cookbook/decision-models/#endpoints-limits-and-retries) Gemini allows for a choice option, so AutoRubric refuses to pose them as a choice. We graded those two with `ordinal_framing="score"`, which [Gemini takes up to 255 levels for]({{ site.url }}/docs/cookbook/decision-models/#endpoints-limits-and-retries).

Decision 2 was not more accurate than Decision 1 across the board. Its clearest gain was 15 points on HelpSteer2, where Decision 1 had been weakest. That brings it level with a baseline from our earlier study that always guesses each criterion's most common rating and scores 60% on this sample, so the gain says more about Decision 1's trouble with HelpSteer2 than about a strength of Decision 2. On ELLIPSE's essays it lost 8 points. On the other seven datasets the interval includes zero, and HealthBench's +3.4 is the nearest to a gain. Beside the LLM judge, Decision 2 was within 3.5 points on seven datasets, 5 points ahead on HelpSteer2 and 8 points behind on ELLIPSE.

So the 13 points Decision 2 gained on the Decision Index did not show up evenly in rubric grading on our data. We think the faster requests are the most dependable gain for now. Whether the accuracy improves depends on the rubric, and a labelled sample of your own is the way to find out.

## How do I make it a judge?

Install AutoRubric {{ release }} or later and set `GEMINI_API_KEY` (AutoRubric [falls back to]({{ site.url }}/docs/cookbook/decision-models/#gemini) `GOOGLE_API_KEY`). Google's [announcement](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/) tells existing users to update the model name, so that is the only change:

```python
from autorubric import DecisionModelConfig, Rubric
from autorubric.graders import CriterionGrader

rubric = Rubric.from_dict([
    {"name": "thesis", "weight": 10.0, "requirement": "The essay states a clear thesis"},
    {"name": "evidence", "weight": 10.0, "requirement": "The essay cites a study"},
    {"name": "insult", "weight": -5.0, "requirement": "The essay insults the reader"},
])

judge = DecisionModelConfig(model="gemini/gemini-decision-2")
grader = CriterionGrader(judge_model_config=judge)
result = await rubric.grade(to_grade=essay, grader=grader)
```

The whole rubric goes to the model in one request. Each criterion's vote carries the model's probabilities and a confidence, and `result.score` is the weighted score as for any other judge. Because one request holds the whole rubric, the model's request limits are limits on a rubric and its submission.

| Limit | Gemini Decision 2 | What it means for a rubric |
|---|---|---|
| Questions per request | [1,000](https://aistudio.google.com/docs/models/gemini-decision-2) | At most 1,000 criteria. AutoRubric [fails an item with more]({{ site.url }}/docs/cookbook/decision-models/#endpoints-limits-and-retries) without sending it. |
| Context | [262,144 tokens](https://aistudio.google.com/docs/models/gemini-decision-2) | Covers the submission, the guidelines and every criterion together. |
| Options per question | [2 to 255](https://aistudio.google.com/docs/models/gemini-decision-2) | A multi-choice criterion can have up to 255 options. |
| Media sent inline | [100 MB per request, 50 MB for PDFs](https://aistudio.google.com/docs/decisions-api) | A long video has to be shortened or split before grading. |

Before it sends an image, an audio clip, a video or a PDF, AutoRubric checks that the judge accepts that kind. Its [list of decision models](https://github.com/delip/autorubric/blob/main/src/autorubric/data/decision_models.json) gives Gemini Decision 2 the same capabilities as Decision 1 (images, audio, video and PDFs), so this `judge` grades all of them without further setup. On AutoRubric 1.8.0, which predates the model, the same check refuses media with a `ValueError` until you [declare the model's capabilities]({{ site.url }}/docs/cookbook/decision-models/#models-the-registry-does-not-list) yourself. Upgrading removes that step. The examples below use this `judge`, first with one kind of media at a time and then with two kinds in one submission.

| Kind | Example submission | What the rubric checks |
|---|---|---|
| Image | [A lab report with its chart](#grading-an-image) | Labelled axes, and a description that matches the chart |
| Audio | [A spoken answer in a language course](#grading-audio) | The language, the answer, and how clear the pronunciation is |
| Video | [A recorded titration](#grading-a-video) | Goggles first, acid into water, no spills |
| PDF | [A grant proposal](#grading-a-pdf) | A budget, a timeline and a plan for risks |
| Image and audio | [A support call with the customer's screenshot](#several-kinds-in-one-submission) | The call, with the screenshot in view |

## Grading an image

A submission is a list of strings and `Media` objects, in the order the judge should read them. Here a student's lab report includes the chart it describes.

```python
from autorubric import Media

rubric = Rubric.from_dict([
    {"name": "axes", "weight": 5.0, "requirement": "Both axes of the chart are labelled with units"},
    {"name": "trend", "weight": 10.0,
     "requirement": "The text describes the trend that the chart shows"},
])

report = [
    "Results. Reaction rate rose steadily with temperature up to 40 °C, then fell.\n",
    Media("reports/alice/rate_vs_temperature.png"),
]
result = await rubric.grade(to_grade=report, grader=CriterionGrader(judge_model_config=judge))
```

AutoRubric [sends images to Gemini as PNG or JPEG]({{ site.url }}/docs/cookbook/image-inputs/#step-5-check-the-formats-your-judges-accept), re-encoding a GIF, a WebP or a rotated photo first.

## Grading audio

A language course records each learner's spoken answer. One criterion is a yes-or-no question, and the other is an ordinal scale. With `ordinal_framing="score"` the model rates the scale directly, and AutoRubric [snaps the expected level]({{ site.url }}/docs/cookbook/decision-models/#framings) to the nearest option.

```python
from autorubric import Criterion, CriterionOption

rubric = Rubric([
    Criterion(name="spanish", weight=5.0, requirement="The speaker answers in Spanish"),
    Criterion(name="correct", weight=10.0, requirement="The answer names Lima as the capital of Peru"),
    Criterion(
        name="pronunciation",
        weight=5.0,
        requirement="How clear is the speaker's pronunciation?",
        scale_type="ordinal",
        options=[
            CriterionOption(label="Hard to follow", value=0.0),
            CriterionOption(label="Understandable with effort", value=0.5),
            CriterionOption(label="Clear throughout", value=1.0),
        ],
    ),
])

scoring_judge = DecisionModelConfig(
    model="gemini/gemini-decision-2",
    ordinal_framing="score",
)
answer = ["Question: ¿Cuál es la capital de Perú? Spoken answer: ", Media("answers/0042.mp3")]
result = await rubric.grade(to_grade=answer, grader=CriterionGrader(judge_model_config=scoring_judge))
```

An audio file is [identified by its extension]({{ site.url }}/docs/cookbook/media-inputs/#step-1-put-media-in-the-submission), here `.mp3`. Bytes in memory need their type, as in `Media(wav_bytes, media_type="audio/wav")`.

## Grading a video

Video lets a rubric ask about what someone did, not only what they wrote about it. This one checks a recorded lab procedure.

```python
rubric = Rubric.from_dict([
    {"name": "goggles", "weight": 10.0,
     "requirement": "The person puts on safety goggles before handling the acid"},
    {"name": "acid_to_water", "weight": 10.0,
     "requirement": "Acid is poured into water, not water into acid"},
    {"name": "spill", "weight": -10.0, "requirement": "Liquid is spilled on the bench"},
])

video = ["Recording of the titration procedure: ", Media("procedures/team_3.mp4")]
result = await rubric.grade(to_grade=video, grader=CriterionGrader(judge_model_config=judge))
```

## Grading a PDF

A PDF reaches the model as a document, so a rubric can ask about a whole grant proposal.

```python
rubric = Rubric.from_dict([
    {"name": "budget", "weight": 5.0, "requirement": "The proposal includes an itemized budget"},
    {"name": "timeline", "weight": 5.0, "requirement": "The timeline ends within 24 months"},
    {"name": "risks", "weight": 10.0,
     "requirement": "The proposal names at least one risk and how it would be handled"},
])

proposal = Media("proposals/2027-014.pdf")
result = await rubric.grade(to_grade=proposal, grader=CriterionGrader(judge_model_config=judge))
```

## Several kinds in one submission

One submission can mix kinds. A support team grades a call together with the screenshot the customer sent.

```python
ticket = [
    "Customer's screenshot: ", Media("tickets/8812/screenshot.png"),
    " Recording of the call: ", Media("tickets/8812/call.mp3"),
]
result = await rubric.grade(to_grade=ticket, grader=CriterionGrader(judge_model_config=judge))
```

AutoRubric [sends media to Gemini inside the request]({{ site.url }}/docs/cookbook/decision-models/#endpoints-limits-and-retries), so the whole submission has to fit [Google's limit for inline data](https://aistudio.google.com/docs/decisions-api) in the table above. In a [dataset file]({{ site.url }}/docs/cookbook/media-inputs/#step-6-keep-media-in-a-dataset-file), write an audio clip, a video or a PDF as `{"media": "<path>"}` and an image as `{"image": "<path>"}`, and `evaluate` grades the whole dataset with the same judge.

## Using it as the first stage of a cascade

A decision model is fast and cheap, and its probabilities say when it is unsure. In a [confidence cascade]({{ site.url }}/docs/cookbook/decision-models/#the-confidence-cascade), Gemini Decision 2 grades every criterion first and passes the ones it is unsure of to an LLM judge. The LLM must accept the same media kinds, which `gemini/gemini-2.5-flash` [does]({{ site.url }}/docs/cookbook/media-inputs/#step-5-know-which-judges-take-which-kinds).

```python
from autorubric import LLMConfig
from autorubric.graders import EscalationConfig

grader = CriterionGrader(
    judge_model_config=judge,
    escalation=EscalationConfig(
        judges=LLMConfig(model="gemini/gemini-2.5-flash"),
        threshold=0.7,
    ),
)
```

If you ran a cascade on Decision 1, do not carry its threshold over. Decision 2's [probabilities differ](https://aistudio.google.com/docs/decisions-api#calibration-migration), and a yes-or-no vote's confidence can now reach 1. [`calibrate_escalation`]({{ site.url }}/docs/cookbook/decision-models/#offline-calibration-and-replay) refits the threshold from one run of each judge on a labelled dataset (`calib` below), without any further API calls:

```python
from autorubric import calibrate_escalation, evaluate

dm_run = await evaluate(calib, CriterionGrader(judge_model_config=judge))
llm_run = await evaluate(calib, CriterionGrader(judge_model_config=LLMConfig(model="gemini/gemini-2.5-flash")))
best = calibrate_escalation(calib, dm_run, llm_run).best(tolerance=0.005)
print(best.threshold, best.escalation_rate)
```

## What we would check before relying on it

Benchmark scores describe the benchmark's tasks, and a rubric is a task of its own, as our own results above show. Before Gemini Decision 2 replaces a judge you trust, grade a few dozen labelled items with both and compare them with [`compute_metrics`]({{ site.url }}/docs/cookbook/judge-validation/). Google's [best practices](https://aistudio.google.com/docs/decisions-api#best-practices) for the API also say to treat input as untrusted, because user-supplied text can argue for its own classification. A submission can argue for its own grade the same way, with any judge, so test a rubric used for anything consequential against such submissions.

## Where to go next

- [Gemini Decision 2: A frontier decision model](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/), Google's announcement
- [Gemini Decision 2 model page](https://aistudio.google.com/docs/models/gemini-decision-2), its limits and prices
- [Gemini Decisions API guide](https://aistudio.google.com/docs/decisions-api), media formats, best practices and migration notes
- [Gemini Decision 2 on Artificial Analysis](https://artificialanalysis.ai/decision-models/gemini-decision-2), its Decision Index score, speed and cost
- [Decision-Model Judges]({{ site.url }}/docs/cookbook/decision-models/), providers, framings and the list of decision models
- [Grading Audio, Video and PDFs]({{ site.url }}/docs/cookbook/media-inputs/), `Media` in submissions and dataset files
- [Cheap First-Pass Grading with Jev and an LLM Fallback]({{ site.url }}/docs/cookbook/cascade-grading/), a cascade calibrated with `calibrate_escalation`
