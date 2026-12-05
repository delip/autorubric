---
title: "AutoRubric 1.8.0: more decision models, and judges that grade audio, video and PDFs"
slug: autorubric-1-8-0-decision-models-and-media
date: 2026-12-04
version: 1
description: AutoRubric 1.8.0 adds decision models from OpenAI, Gemini and Microsoft and open models. LLM judges and decision models now grade audio, video and PDFs.
tags: [release, decision-models, media]
author: Delip Rao
variables:
  release: 1.8.0
---

<!-- design: summary box titled "In this release", shown before the first heading -->

AutoRubric {{ release }} has two main changes.

- **More decision models.** A decision model grades a whole rubric in one request and returns a probability for every verdict. Until now AutoRubric reached them through TypeSafe's API, which serves Jev. The same `DecisionModelConfig` now also reaches OpenAI's, Gemini's and Microsoft's decision models, and open models that you run yourself.
- **Audio, video and PDFs, for both kinds of judge.** A submission can hold an audio clip, a video or a PDF as well as text and images. Until now a judge could be sent text and images only. An LLM judge is now sent each kind its model accepts, and so is a decision model. A file too large for one request is uploaded to the provider's files API.

The hosted decision models from OpenAI, Gemini and OpenRouter need no optional extra, and neither do audio, video and PDFs. To install every extra AutoRubric has, now and in later releases:

```bash
pip install -U "autorubric[all]"
```

## How do I choose a decision model?

The prefix of the model name says whose API the judge calls, as it does for an LLM judge.

| Model name | Decision model | API key read from |
|---|---|---|
| `jev-latest`, or `typesafe/jev-latest` | TypeSafe's Jev, as before | `TYPESAFE_API_KEY` |
| `openai/gpt-6-luna` | OpenAI Decisions API (backed by GPT-6-Luna) | `OPENAI_API_KEY` |
| `gemini/gemini-decision-1` | Gemini's Decisions API | `GEMINI_API_KEY`, else `GOOGLE_API_KEY` |
| `openrouter/microsoft/microsoft-decision-1.1` | Microsoft Decision 1.1, through OpenRouter | `OPENROUTER_API_KEY` |
| `systemone/<model>`, with `api_base` | an open model behind an HTTP server | none; `api_key` is optional |
| any name, with `backend=` | an open model in this process | none |

Changing the judge is a change to one string:

```python
from autorubric import DecisionModelConfig, Rubric
from autorubric.graders import CriterionGrader

rubric = Rubric.from_dict([
    {"name": "evidence", "weight": 10.0, "requirement": "The essay cites a study"},
    {"name": "insult", "weight": -5.0, "requirement": "The essay insults the reader"},
])

judge = DecisionModelConfig(model="openai/gpt-6-luna")  # or "gemini/gemini-decision-1"
grader = CriterionGrader(judge_model_config=judge)
result = await rubric.grade(to_grade=essay, grader=grader)
```

Each of these judges gets one request per item, and each vote carries its probabilities and a confidence that AutoRubric computes the same way for every provider. A judge from any of them can therefore sit in a mixed panel with LLM judges, or be the first stage of a confidence cascade that sends its low-confidence criteria to an LLM.

We have not yet measured how well the OpenAI, Gemini, Microsoft and LiquidAI decision models agree with human labels on our datasets, so this post makes no claim about their accuracy. Validate a judge on your own labelled data before you rely on it.

## Can I run an open decision model myself?

Yes, if the model answers System One requests: it takes a state and typed questions and returns probabilities. LiquidAI's `d1-omni-600M` is one such model. We support two ways to run it.

In this process, give the model as `backend`, a callable that takes the state and the questions and returns the answers:

```python
from system_one_server import d1_backend  # examples/system_one_server.py in the repository

local = DecisionModelConfig(
    model="LiquidAI/d1-omni-600M",
    backend=d1_backend("LiquidAI/d1-omni-600M"),
)
```

Behind an HTTP server, on your machine or elsewhere, name the model with the `systemone/` prefix and give the server's base URL:

```python
served = DecisionModelConfig(
    model="systemone/LiquidAI/d1-omni-600M",
    api_base="http://localhost:8000",
)
```

`examples/system_one_server.py` is a reference server written on Python's standard library. The request it answers is plain JSON, so any server that speaks the same protocol works. In our test, `d1-omni-600M` returned the same probabilities in process and behind this server, to within 0.001.

## What can a submission hold now?

`Media` is the class for everything in a submission that is not text: an image, an audio clip, a video or a PDF. `Image` is the same class under its earlier name, so existing code keeps working. A submission is a list of strings and `Media` objects, in the order the judge should read them.

```python
from autorubric import LLMConfig, Media

submission = [
    "Recording of the support call: ",
    Media("call_0412.mp3"),
    " Slides the agent shared: ",
    Media("deck.pdf"),
]
grader = CriterionGrader(judge_model_config=LLMConfig(model="gemini/gemini-2.5-flash"))
result = await rubric.grade(to_grade=submission, grader=grader)
```

A decision model is sent the same submission. Only the judge's configuration changes:

```python
grader = CriterionGrader(judge_model_config=DecisionModelConfig(model="gemini/gemini-decision-1"))
result = await rubric.grade(to_grade=submission, grader=grader)
```

In a dataset file, an audio clip, a video or a PDF is a `{"media": "<path>"}` object. Images stay `{"image": "<path>"}`, so existing dataset files load as before.

## Which judges take audio, video and PDFs?

| Judge | Images | Audio | Video | PDF |
|---|---|---|---|---|
| Gemini LLMs, such as `gemini/gemini-2.5-flash` | ✅ | ✅ | ✅ | ✅ |
| Claude LLMs, such as `anthropic/claude-haiku-4-5` | ✅ | ❌ | ❌ | ✅ |
| OpenAI chat LLMs, such as `openai/gpt-4.1-mini` | ✅ | ❌ | ❌ | ✅ |
| Any other LLM | as LiteLLM's model map lists, or as you declare | | | |
| `gemini/gemini-decision-1` | ✅ | ✅ | ✅ | ✅ |
| OpenAI Decisions API (backed by GPT-6-Luna) | ✅ | ❌ | ❌ | ❌ |
| `openrouter/microsoft/microsoft-decision-1.1` | ✅ | ❌ | ❌ | ❌ |
| Jev (`jev-1.14.0`, `jev-latest`) | ✅ | ❌ | ❌ | ❌ |
| An open decision model | as you declare with `capabilities=` | | | |

An LLM judge is sent a kind when LiteLLM's model map lists its model as accepting it. AutoRubric reads the map from memory, so the check sends no request. For a model the map does not list, such as one you serve yourself, declare what it takes:

```python
judge = LLMConfig(model="hosted_vllm/my-omni-model", audio=True, video=True)
```

Before any judge is called, the grader checks that every judge accepts every kind the item holds. If one does not, the grade raises an error that names the judge, and no request is sent. The check covers every judge of a panel and the escalation judges of a cascade, so a cascade can grade the support call when both of its stages take audio and PDFs.

Two limits apply to LLM judges. OpenAI's audio models, such as `gpt-audio-mini`, read audio but refuse the structured output a judge's call asks for, so they cannot be judges. For audio, use a Gemini model or a decision model. OpenAI-style APIs also carry audio only as wav or mp3, and AutoRubric does not convert a clip of another type.

We checked LLM judges with live requests to OpenAI, Anthropic and Gemini. In each test, the request that held the media was billed more input tokens than the same text alone, which shows that the file reached the model. Other routes, such as OpenRouter, Azure, Bedrock, Vertex AI and local servers, are sent the same request parts, and we have not checked them live.

## How does a large file reach an LLM judge?

A file of 10 MB or less is sent inside the request. A larger one is uploaded to the provider's files API, and the request refers to it by its file id. The same 10 MB bounds what one request carries in all, so when an item's media exceed it together, the largest files are uploaded until the rest fit. Images are always sent inside the request.

| Provider | Kinds it can be sent by upload | What happens to the upload |
|---|---|---|
| OpenAI (`openai/`) | PDF | expires after 24 hours |
| Anthropic (`anthropic/`) | PDF | expires after 24 hours |
| Gemini (`gemini/`) | PDF, audio, video | Gemini deletes it after 48 hours |
| Every other route, and a judge pointed at a server of your own | none | everything is sent inside the request |

A file is uploaded once per process for a provider and key, however many items, criteria and judges send it. Storing an upload is free on all three providers. The file's content is billed as input tokens in each request that refers to it, as it would be inside the request.

AutoRubric does not delete what it uploads. Until an upload expires, anyone with a key to the same OpenAI project or Anthropic workspace can read it. To keep every file inside the request, where the provider's own request limit applies, turn uploads off:

```python
judge = LLMConfig(model="anthropic/claude-haiku-4-5", upload_media_over_mb=None)
```

## How are usage and cost recorded?

The decision-model APIs report usage in different shapes, so AutoRubric reads each one's own usage object. Cost comes from a different place for each provider.

| Provider | Cost of a request |
|---|---|
| OpenRouter | the cost OpenRouter reports for the request |
| OpenAI | the tokens at the Decisions prices in LiteLLM's price map, with cached input tokens at their own prices |
| Gemini | the tokens at the model's prices in LiteLLM's price map |
| TypeSafe, and models you serve yourself | unknown until you set `input_cost_per_token` |

Gemini also reports its input tokens by modality, which AutoRubric records as `input_tokens_by_modality` on the report's token usage. Gemini counts a video's frames and a PDF's pages as image tokens.

To check the accounting we sent one request to each hosted API: the same two-sentence essay with the same three questions. The counts are each API's own.

<!-- design: usage table, numeric columns right-aligned -->

| Decision model | Input tokens | Cost of the request | Cost of 1,000 such requests |
|---|---|---|---|
| OpenAI Decisions API (backed by GPT-6-Luna) | 402 | \$0.0000402 | \$0.040 |
| `gemini/gemini-decision-1` | 247 | \$0.0000247 | \$0.025 |
| `openrouter/microsoft/microsoft-decision-1.1` | 126 | \$0.0000053 | \$0.005 |

These are prices in December 2026 for one small request. Token counts grow with the submission and the number of criteria.

## Do I have to change my code to upgrade?

In one case. A self-hosted model that speaks TypeSafe's wire format, and whose own id begins with `openai/`, `gemini/`, `openrouter/` or `systemone/`, used to be sent to your endpoint. That name now selects the other provider's API. Write the TypeSafe prefix in front of it: `typesafe/openai/my-model` sends `openai/my-model` to your endpoint, as before.

Requests and cache keys for Jev, and for LLM judges sent text and images, are unchanged. The [upgrade notes](https://github.com/delip/autorubric/blob/main/upgrade-notes/1.8.0.md) list the smaller changes.

## Where to go next

- [Grading Audio, Video and PDFs]({{ site.url }}/docs/cookbook/media-inputs/), `Media` in submissions and dataset files, with both kinds of judge
- [Audio, Video and PDFs in Prompts]({{ site.url }}/docs/api/llm/#audio-video-and-pdfs-in-prompts), how an LLM judge is sent each kind, and uploads
- [Decision-Model Judges]({{ site.url }}/docs/cookbook/decision-models/), the providers, framings, limits and the confidence cascade
- [Running an Open Decision Model]({{ site.url }}/docs/cookbook/open-decision-models/), `d1-omni-600M` in process and behind a server
- [Upgrade notes](https://github.com/delip/autorubric/blob/main/upgrade-notes/1.8.0.md), what changes when you move to {{ release }}
