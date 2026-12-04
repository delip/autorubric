# Decision-Model Judges

A decision model is a judge that answers typed questions with probabilities instead of generating text. AutoRubric supports TypeSafe's Jev, OpenAI's and Gemini's decision models, the models on OpenRouter's Decisions API such as Microsoft Decision 1.1, and open models that speak the System One protocol, run in your own process or behind an HTTP server. You can use one as a standalone judge, as a member of a mixed ensemble, or as the cheap first stage of a confidence cascade that sends only its uncertain criteria to an LLM.

Decision models are one of AutoRubric's two kinds of judges; the other is the [LLM judge](llm-judges.md). [Choosing a judge kind](llm-judges.md#choosing-a-judge-kind) compares them.

## What a decision model does

An LLM judge makes one call per criterion by default. A decision model grades an item with **one request for the whole rubric**:

- **Shared state, sent once.** The request's `state` holds the material to judge, and it is billed once per request: the submission, the prompt (`input`), a reference submission when the dataset has one, and the rubric's [guidelines](#rubric-guidelines-shared-context). A structured `{"thinking", "output"}` submission is sent as `thinking` and `output` fields instead of `submission`.
- **One typed question per criterion.** Each criterion becomes one question. The criterion's `requirement` and option labels are sent verbatim; only the structure around them depends on the [framing](#framings).
- **Probabilities, not text.** For each question the model returns a probability distribution over the answers. The vote records it as `probabilities`, derives a `confidence` from it, and has no explanation: `reason` is `None`.

Because the submission is sent once rather than once per criterion, a decision model costs far less per item than an LLM judge, and the gap grows with the number of criteria and the length of the submission.

An LLM judge can share this unit of work: `CriterionGrader(llm_calls="per_item")` makes it grade the whole rubric in one call too. The submission is sent once and each criterion is listed under the decision model's `c{idx}` id; a failed call fails every criterion while a missing or unusable answer fails only its own; and the call's usage and cost ride on the first result, as a decision model's do. With the unit of work, the ids, the failure scoping and the billing shared, comparing a decision model with a `per_item` LLM judge no longer also compares one request per item with one call per criterion. The two still differ in what the judge is shown: the LLM judge reads the per-criterion system prompts, any few-shot examples, and (by default) shuffled multi-choice options, where a decision model is asked typed questions with the options in the rubric's order. See [Grading a whole rubric in one call](llm-judges.md#grading-a-whole-rubric-in-one-call) for how it works.

Every grader still returns an `EnsembleEvaluationReport`, and scoring, `CannotAssessConfig`, length penalties, `evaluate()`/`EvalRunner` and `compute_metrics()` work unchanged.

## Installation

Which install you need depends on the provider:

| Judge | Install |
|---|---|
| TypeSafe (Jev), or a self-hosted endpoint reached through the TypeSafe SDK | `pip install 'autorubric[typesafe]'` |
| OpenAI, Gemini and OpenRouter decision models | `pip install autorubric` |
| An open model behind a System One server (`systemone/`) | `pip install autorubric` |
| An open model in this process (`backend=`) | `pip install autorubric`, plus whatever the model needs |

`pip install 'autorubric[all]'` installs every optional extra AutoRubric has, now and in later releases.

Constructing a `DecisionModelConfig` never needs the TypeSafe SDK. Building a grader with a TypeSafe judge does, and raises an `ImportError` naming the extra when it is missing.

## Configuration

```python
from autorubric import DecisionModelConfig

jev = DecisionModelConfig(
    model="jev-latest",             # api_key defaults to the TYPESAFE_API_KEY environment variable
    cache_enabled=True,             # reproducible re-runs (see below)
    input_cost_per_token=0.042e-6,  # your price per input token, in USD
)
```

Every field after `model` is keyword-only. Field names match `LLMConfig` wherever the concept is the same.

| Field | Default | Meaning |
|---|---|---|
| `model` | required | The model, optionally with its provider first: `"jev-latest"`, `"openai/gpt-6-luna"`, `"gemini/gemini-decision-1"`. See [Providers](#providers) |
| `api_key` | `None` | The API key; `None` reads the provider's environment variable (`TYPESAFE_API_KEY` for a model without a prefix). A missing or malformed key raises `ValueError` when the grader is built. The key is never recorded. |
| `api_base` | `None` | Base URL of the endpoint. `None` uses the provider's own. For a TypeSafe judge it reads `TYPESAFE_BASE_URL`, then falls back to `https://api.typesafe.ai`, and requests go to `{api_base}/v1/systemone`. |
| `timeout` | `60.0` | Per-request timeout in seconds |
| `max_retries` | `3` | Total attempts per request, the first included, as in `LLMConfig` |
| `max_parallel_requests` | `None` | Concurrent requests, shared by every decision-model config whose base URL has the same host |
| `cache_enabled` / `cache_dir` / `cache_ttl` | `False` / `".autorubric_cache"` / `None` | Disk response cache, as in `LLMConfig` |
| `extra_headers` | `{}` | Additional HTTP headers (not the ones the client sets itself, such as `Authorization`) |
| `binary_framing` | `"noul_framed"` | How binary criteria are posed |
| `ordinal_framing` | `"choice"` | How ordinal multi-choice criteria are posed |
| `decision_threshold` | `0.5` | P(MET) cut for the Noul framings |
| `input_cost_per_token` | `None` | Price in USD per input token. When set, it replaces any price AutoRubric would otherwise use (see [Cost](#cost)) |
| `capabilities` | `None` | What the model accepts, as a registry-shaped entry: `provider`, `images`, the optional flags `audio`, `video` and `pdf`, and with images any of the limits `image_formats`, `min_side_px`, `max_side_px`, `max_image_bytes`, `max_request_bytes`. When set it replaces the registry entry for this judge. Read only for content holding images or other media; see [Declaring a model's capabilities](../api/decision-models.md#declaring-a-models-capabilities) |
| `backend` | `None` | A callable that runs an open model in this process. See [An open model in this process](#an-open-model-in-this-process) |

`max_retries` and `max_parallel_requests` must be integers of at least 1. Numpy integers are accepted and stored as plain `int`; a `bool` or a float raises `ValueError`.

### Providers

The prefix of `model` says whose API the judge calls, as it does for an LLM judge. A model without one of these prefixes is a TypeSafe model, as it was before other providers existed.

| `model` | Example | API key read from | Content |
|---|---|---|---|
| no prefix, or `typesafe/` | `jev-latest` | `TYPESAFE_API_KEY` | text, images |
| `openai/` | `openai/gpt-6-luna` | `OPENAI_API_KEY` | text, images |
| `gemini/` | `gemini/gemini-decision-1` | `GEMINI_API_KEY`, else `GOOGLE_API_KEY` | text, images, audio, video, PDF |
| `openrouter/` | `openrouter/microsoft/microsoft-decision-1.1` | `OPENROUTER_API_KEY` | text, images |
| `systemone/`, with `api_base` | `systemone/LiquidAI/d1-omni-600M` | none; `api_key` is optional | what `capabilities` declares |
| any id, with `backend=` | `LiquidAI/d1-omni-600M` | none | what `capabilities` declares |

Every provider grades the same way: one request per item, the same framings, the same confidence, and the same reports. A judge of any provider can stand alone, sit in a [mixed ensemble](#mixed-ensembles), or be the first stage of a [cascade](#the-confidence-cascade).

#### TypeSafe

```python
from autorubric import DecisionModelConfig

jev = DecisionModelConfig(model="jev-latest")  # or "typesafe/jev-latest"
```

Nothing about TypeSafe judges has changed. A self-hosted endpoint that speaks TypeSafe's own wire format is still reached with a model id and `api_base`:

```python
import os

my_dm = DecisionModelConfig(
    model="my-org/rubric-dm-7b",
    api_base="https://xyz.endpoints.huggingface.cloud",
    api_key=os.environ["HF_TOKEN"],
)
```

Such a judge sends its requests through the TypeSafe SDK, which needs an API key and sends images as multipart bodies. For a server that takes plain JSON, use [`systemone/`](#an-open-model-behind-an-http-server). To send a TypeSafe-served model whose own id begins with another provider's name, write the TypeSafe prefix too: `"typesafe/openai/x"` sends `"openai/x"` to TypeSafe.

#### OpenAI

```python
luna = DecisionModelConfig(model="openai/gpt-6-luna")  # reads OPENAI_API_KEY
```

Requests go to `https://api.openai.com/v1/decisions`, or to `OPENAI_BASE_URL` when it is set. A binary criterion is sent as OpenAI's `predicate` question. A predicate has no field for describing its two outcomes, so under the default `"noul_framed"` framing the MET and UNMET definitions are written into the question's instructions.

#### Gemini

```python
gemini = DecisionModelConfig(model="gemini/gemini-decision-1")  # reads GEMINI_API_KEY
```

`GOOGLE_API_KEY` is read when `GEMINI_API_KEY` is not set. `gemini-decision-1` is the one decision model here that takes audio, video and PDFs as well as images (see [Audio, video and PDFs](image-inputs.md#audio-video-and-pdfs)).

#### OpenRouter

```python
microsoft = DecisionModelConfig(
    model="openrouter/microsoft/microsoft-decision-1.1"  # reads OPENROUTER_API_KEY
)
```

Everything after `openrouter/` is the model id OpenRouter lists. OpenRouter's Decisions endpoint is at `/api/alpha/decisions`, an alpha path that OpenRouter may change.

#### An open model in this process

An open model can judge when it answers System One requests: it takes a state and typed questions and returns probabilities. LiquidAI's `d1-omni-600M` is one. Give the model as `backend`, a callable that takes the state and the questions and returns the answers:

```python
from system_one_server import d1_backend  # examples/system_one_server.py in the repository

local = DecisionModelConfig(
    model="LiquidAI/d1-omni-600M",
    backend=d1_backend("LiquidAI/d1-omni-600M"),  # loads the model once, with transformers
    capabilities={"provider": "liquid", "images": True, "audio": True},
)
```

`d1_backend` needs `pip install "transformers>=5.15" torch torchvision pillow soundfile`. AutoRubric itself imports neither `torch` nor `transformers`.

A backend is called as `backend(state, questions)`. For an item that holds media it is also passed `assets=`, so a backend used only for text needs no such parameter. It returns `{"answers": {...}}`, optionally with `"usage": {"input_tokens": ..., "output_tokens": ...}`, in the shapes given under [The System One JSON protocol](#the-system-one-json-protocol). The result must be JSON-serializable, since the response cache stores it.

- A plain function runs in a worker thread, and a coroutine function is awaited.
- One call runs at a time unless `max_parallel_requests` allows more.
- `timeout` and `max_retries` do not apply. An exception from the backend fails that item's criteria.
- `backend` cannot be combined with `api_base`, `api_key`, `extra_headers` or a provider prefix; each raises `ValueError`.
- The callable takes no part in comparing configs, and an experiment's manifest records the judge's provider as `"local"` and never the callable.
- The response cache keys a backend's answers by `model`, so give two different models different ids.

#### An open model behind an HTTP server

The `systemone/` prefix names a server, on your machine or elsewhere, that answers System One requests in plain JSON. `api_base` is required and `api_key` is optional:

```python
served = DecisionModelConfig(
    model="systemone/LiquidAI/d1-omni-600M",
    api_base="http://localhost:8000",
)
remote = DecisionModelConfig(
    model="systemone/LiquidAI/d1-omni-600M",
    api_base="https://models.example.org",
    api_key="...",  # sent as a bearer token; no environment variable is read
)
```

`examples/system_one_server.py` in the repository is a reference server on the standard library. It serves `d1-omni-600M` with

```bash
python examples/system_one_server.py --model LiquidAI/d1-omni-600M --port 8000
```

and its `serve(backend)` function puts any backend behind the same endpoint.

#### The System One JSON protocol

A `systemone/` judge sends `POST {api_base}/v1/systemone` with this body. The model id is sent without the `systemone/` prefix, and `assets` is present only when the item holds media.

```json
{
  "model": "LiquidAI/d1-omni-600M",
  "state": {"input": "Describe the chart.", "submission": "Sales rose. <image:9f2c...>"},
  "questions": {
    "c0": {"type": "noul", "instructions": "...", "criteria": {"true": "...", "false": "..."}},
    "c1": {"type": "choice", "instructions": "...", "criteria": {"Poor": null, "Good": null}},
    "c2": {"type": "score", "instructions": "...", "criteria": ["Low", "Medium", "High"]}
  },
  "assets": {
    "<image:9f2c...>": {"type": "image", "format": "png", "data_base64": "iVBORw0..."}
  }
}
```

A bare yes/no question (`binary_framing="noul"`) has no `criteria`. A choice's `criteria` maps each option to its description, or to `null` when the rubric gives none. Each asset is keyed by the reference the state holds for it, `<kind:sha256>`, and has a `type` (`"image"`, `"audio"`, `"video"` or `"pdf"`), a `format` (the subtype of its media type: `"png"` or `"jpeg"` for an image, and for other media `"wav"`, `"mpeg"` for an MP3, `"mp4"`, `"pdf"` and so on) and its bytes in base64. This is the asset format OpenRouter's Decisions API uses.

The server answers with

```json
{
  "answers": {
    "c0": {"type": "noul", "noul": 0.91},
    "c1": {"type": "choice", "choice": "Good", "probabilities": {"Poor": 0.2, "Good": 0.8}},
    "c2": {"type": "score", "score": 1.7, "probabilities": {"0": 0.1, "1": 0.1, "2": 0.8}}
  },
  "usage": {"input_tokens": 412, "output_tokens": 0}
}
```

`noul` is the probability of yes, and a score's probabilities are keyed by level, counted from 0. A token count the server leaves out counts as 0. A backend receives the same `state`, `questions` and `assets` as arguments and returns the same answer object.

#### Models the registry does not list

AutoRubric's decision-model registry says what each listed model accepts beyond text. It lists the Jev models, `openai/gpt-6-luna`, `gemini/gemini-decision-1` and `openrouter/microsoft/microsoft-decision-1.1`. Any other model, an open model in particular, grades text without further setup, and raises `ValueError` for content that holds images or other media until you declare what it takes with `capabilities=`:

```python
served = DecisionModelConfig(
    model="systemone/LiquidAI/d1-omni-600M",
    api_base="http://localhost:8000",
    capabilities={"provider": "liquid", "images": True, "audio": True},
)
```

[Declaring a model's capabilities](../api/decision-models.md#declaring-a-models-capabilities) gives the entry's format.

#### Endpoints, limits and retries

A base URL must be an absolute http(s) URL with no query, fragment or credentials; anything else raises `ValueError` when the grader is built. Requests honour the environment's TLS and proxy settings (`SSL_CERT_FILE`, `HTTPS_PROXY` and the like). An experiment's manifest records the provider (for a judge that is not TypeSafe's) and the host of the base URL, never the key.

Each API sets its own limits:

| | TypeSafe | OpenAI | Gemini | OpenRouter (Microsoft Decision 1.1) |
|---|---|---|---|---|
| Questions per request | not documented | 400 | 1,000 | not documented |
| Score levels (`ordinal_framing="score"`) | 2 to 10 | 2 to 10 | 2 to 255 | 2 to 10 |
| Choice option labels | | | at most 128 characters | |
| Images | PNG, JPEG; sides 280 to 1568 px | PNG, JPEG | PNG, JPEG | PNG, JPEG; sides 280 to 1568 px |

A criterion its API cannot express, such as a 12-level score for OpenAI or an option label of 200 characters for Gemini, is left out of the request and fails alone as a `parse` error, and the other criteria are still asked. A rubric with more criteria than one request may hold questions is not sent at all, and every criterion of the item fails. Images are converted to PNG or JPEG and fitted into the side limits before they are sent ([Images](../api/decision-models.md#images)).

A request is tried again after a rate limit (429), a request timeout (408), a server error (500, 502, 503, 504), a connection failure or a timeout. `max_retries` is the total number of attempts. The wait doubles from half a second up to five seconds, or is the endpoint's `Retry-After` when it sends one.

### Framings

**Binary criteria** (`binary_framing`):

| Value | Question | Verdict | Can abstain |
|---|---|---|---|
| `"noul_framed"` (default) | Yes/no. The requirement is wrapped in a fixed sentence, and the yes/no outcomes carry the same MET/UNMET definitions as the LLM judge's system prompt (the negative-criterion definitions for negative weights). | P(MET) vs `decision_threshold` | No |
| `"noul"` | Yes/no whose instructions are the bare requirement | P(MET) vs `decision_threshold` | No |
| `"choice"` | A choice among `MET`, `UNMET` and `CANNOT_ASSESS`, with the definitions of `"noul_framed"` | the selected option | Yes (`CANNOT_ASSESS`) |

**The tie rule.** Above `decision_threshold` the verdict is MET and below it UNMET. At exactly the threshold the verdict is the worst case for the criterion's weight sign (UNMET for a positive weight, MET for a negative one), the same tie rule as ensemble aggregation.

**Multi-choice criteria.** Nominal criteria are always posed as a choice. For ordinal criteria, `ordinal_framing` picks:

| Value | Question | Verdict | Can abstain |
|---|---|---|---|
| `"choice"` (default) | A choice over the option labels, the NA option included. Needs at most 255 options (labels are always unique: `Criterion` refuses repeated ones). | the selected option | Yes (the NA option) |
| `"score"` | An ordered scale over the non-NA options (2 to 10 of them; up to 255 for Gemini) | the expected level `s`, snapped to `round(s)` and clamped to the scale | No: the NA option is not offered |

Python's `round` rounds half to even, so an expected level exactly halfway between two levels snaps to the even one. Options are always offered in the rubric's order: `shuffle_options` does not apply to decision models. A criterion its framing cannot express (more than 255 options for a choice, too few or too many levels for a score) is left out of the item's request and fails alone as a `parse` error; the other criteria are still asked.

### Confidence

AutoRubric computes each vote's confidence itself, from the probability `p` of the outcome the judge selected among the `K` it was offered:

```
confidence = clamp((K * p - 1) / (K - 1), 0, 1)
```

It is 1.0 when `p` is 1 and 0.0 at chance (`p = 1/K`) or below. For a Noul verdict at the default `decision_threshold=0.5` it equals `2 * |p - 0.5|`; for a choice it equals the confidence TypeSafe reports. The vendors define their own `confidence` fields in different ways, and AutoRubric does not read them. A selected outcome can have less than chance probability (a snapped Score level, or a Noul verdict under a threshold other than 0.5); its confidence is then 0.0. Computing confidence from the distribution gives every framing and every endpoint one number on one scale, which is what makes a single cascade threshold meaningful.

LLM votes have `probabilities=None` and `confidence=None`.

### Cost

Where a request's cost comes from depends on the provider:

| Provider | Cost of a request |
|---|---|
| TypeSafe | input tokens times `input_cost_per_token`; unknown without it |
| OpenAI | the tokens at the Decisions prices in LiteLLM's price map, with input tokens read from OpenAI's prompt cache and written to it at their own prices |
| Gemini | the tokens at the model's prices in LiteLLM's price map |
| OpenRouter | the cost OpenRouter reports for the request (`usage.cost`) |
| `systemone/` and `backend=` | input tokens times `input_cost_per_token`; unknown without it |

Setting `input_cost_per_token` replaces these for any provider: the cost is then every input token at that price. LiteLLM's price map is read from memory, with no request. A model it does not list has an unknown cost until you set the price.

When the cost is unknown, the decision model contributes nothing to a report's `completion_cost`: a standalone decision-model grader then reports `completion_cost=None`, and a cascade reports only its LLM part. For a model you serve yourself the price is your own compute, so set `input_cost_per_token` whenever cost matters. The request's usage and cost are recorded once per item.

Token usage is read from each API's own usage object into `TokenUsage`. For OpenAI, `cache_read_input_tokens` and `cache_creation_input_tokens` hold the input tokens read from and written to its prompt cache; both are part of `prompt_tokens`, not additions to it. Gemini also reports its input tokens by modality, which AutoRubric records as `input_tokens_by_modality`:

```python
from autorubric import Media

report = await rubric.grade(to_grade=[Media("talk.mp3"), "Transcript: ..."], grader=grader)
print(report.token_usage.input_tokens_by_modality)
# {'text': 412, 'audio': 800}
```

The counts add up to `prompt_tokens`. Gemini counts a video's frames and a PDF's pages as `image` tokens. For every other judge the field is `None`.

### Reproducibility

Decision-model answers are not bit-deterministic: repeating an identical request can return slightly different probabilities, so a verdict whose probability lies near `decision_threshold` can change between runs. With `cache_enabled=True`, re-running an experiment returns the stored answers, usage included. The cache key is the model, the resolved base URL, the state and the questions (and the provider, for a judge that is not TypeSafe's), plus the `judge_id` of any judge other than a lone `judge_model_config` judge, so that judges of one decision model keep their own answers. `decision_threshold` is not part of it, so changing the threshold re-reads cached answers instead of asking again. Failed requests are never cached.

## Standalone use

```python
from autorubric.graders import CriterionGrader

grader = CriterionGrader(judge_model_config=jev)
report = await rubric.grade(to_grade=submission, grader=grader, query=prompt)  # one request

vote = report.report[0].votes[0]
print(vote.verdict, vote.probabilities, vote.confidence, vote.reason)
# CriterionVerdict.MET {'MET': 0.83, 'UNMET': 0.17} 0.66 None
```

`probabilities` is keyed by verdict for binary criteria (`"MET"`, `"UNMET"`, and `"CANNOT_ASSESS"` for the `"choice"` framing), and by the original option index as a string (`"0"`, `"1"`, ...) for multi-choice criteria.

**Failures.** A failed request abstains every criterion of that item for that judge, and each records the `error`: `infrastructure` for rate-limit, timeout, connection and server errors, `parse` for a request the endpoint rejected. Authentication, payment, permission and not-found errors (401, 402, 403, 404: a revoked key, an account with no credits left, a model the API does not have, or a base URL that names no endpoint) fail every request alike, so the grade raises a `ValueError` naming the judge instead, as for a misconfigured [LLM judge](llm-judges.md#standalone-use); in a cascade this raises rather than escalating every criterion. Some APIs report these errors under another status, and they raise all the same: Gemini answers 400 for an invalid key, OpenRouter answers 400 for a model it does not have, and OpenAI answers 429 for an account that is out of quota. OpenRouter's 403 is the exception. It means moderation flagged the item, so that item abstains. An answer that is missing or of the wrong type, or that the model refused to give (OpenAI and OpenRouter can refuse one question), abstains only its own criterion, as a `parse` error. Under the default `CannotAssessStrategy.SKIP` abstentions are left out of the score. A failed request leaves the decision model with nothing judged on that item, so its `judge_scores` entry there is `None`. When no other judge answered either, the item has no score under any strategy: its report's `error` begins `Every criterion's judgment failed:`, and an `EvalRunner` run counts it as failed. A request that the endpoint answered, and billed, without a usable answer for any criterion fails the item the same way, and its cost still counts in the run's totals.

## Mixed ensembles

A decision model is one more `JudgeSpec` in `judges=[...]`:

```python
from autorubric import LLMConfig
from autorubric.graders import CriterionGrader, JudgeSpec

grader = CriterionGrader(
    judges=[
        JudgeSpec(jev, "jev"),
        JudgeSpec(DecisionModelConfig(model="openai/gpt-6-luna"), "luna"),
        JudgeSpec(LLMConfig(model="gemini/gemini-3-flash-preview"), "gemini"),
        JudgeSpec(LLMConfig(model="openai/gpt-5.6-luna"), "gpt"),
    ],
    aggregation="majority",
)
```

Decision models of different providers can sit in one panel. Votes are hard verdicts, aggregated like any ensemble's; probabilities are recorded, not fused. `final_reason` joins only the explanations that exist, so the decision model contributes none. A mixed ensemble is an ordinary full panel, so inter-judge agreement (`krippendorff_alpha`, `fleiss_kappa`) and per-judge metrics behave as for an all-LLM ensemble.

## The confidence cascade

A cascade lets the decision model judge every criterion and sends only the criteria it is unsure of to LLM judges:

```python
from autorubric import EscalationConfig, LLMConfig

grader = CriterionGrader(
    judge_model_config=jev,
    escalation=EscalationConfig(
        judges=LLMConfig(model="gemini/gemini-3-flash-preview"),  # or a list of JudgeSpec
        threshold=0.72,
        per_criterion={"factuality": 0.95},  # optional, by criterion name
    ),
    seed=7,
)
```

**Treat the cascade as a cost tool, not an accuracy booster.** It pays when the decision model is as accurate as the LLM on the criteria it is confident about, and the LLM is more accurate on the ones it defers. Then the cascade can match the LLM judge's accuracy for a fraction of its price. Whether both conditions hold depends on your data. [Measure them](#offline-calibration-and-replay) before you deploy one.

**Configuration rules.**

- The grader's one judge must be a decision model of any provider (`judge_model_config=DecisionModelConfig(...)`, or a single decision-model `JudgeSpec` in `judges`).
- Escalation judges must be LLMs. A bare `LLMConfig` becomes `[JudgeSpec(config, "escalation")]`; a list of `JudgeSpec` is aggregated with the grader's `aggregation`, `ordinal_aggregation` and `nominal_aggregation`.
- Thresholds lie in [0, 1]. `judge_id`s must be unique across the decision model and the escalation judges.
- `per_criterion` keys are criterion names; other and unnamed criteria use `threshold`. A name that matches no criterion of the rubrics being graded is warned about (once per `EvalRunner` run, or once per grader for direct `Rubric.grade` calls).

**What escalates.** A criterion is escalated when the decision model's vote:

- errored (any error category), or
- abstained (`CANNOT_ASSESS` or an NA option), or
- has a `confidence` below the criterion's threshold.

`threshold=0.0` escalates only errors and abstentions; `threshold=1.0` escalates everything short of certainty. The escalation judges vote only on the escalated criteria, each judge called as it would be in an otherwise identical non-cascade grader with the same `seed` and `judge_id`. Called per criterion (the default), a judge gets one call per escalated criterion, with that grader's prompt for it. Under [`llm_calls="per_item"`](llm-judges.md#grading-a-whole-rubric-in-one-call), a judge makes that grader's one full-rubric call for an item with any escalated criterion, none for an item with none, and keeps only the escalated criteria's results.

**What the report looks like.**

```python
for cr in report.report:
    if cr.escalated:
        votes = cr.votes or cr.multi_choice_votes  # binary / multi-choice
        dm_vote = next(v for v in votes if v.superseded)
        print(cr.criterion.name, dm_vote.confidence, cr.final_verdict, cr.final_reason)
```

- A kept criterion has the decision model's vote as its only vote.
- An escalated criterion has `escalated=True`. Its vote list starts with the decision model's vote, marked `superseded=True`, followed by the escalation judges' votes. Its final verdict and `final_reason` come from the escalation judges' votes alone.
- The superseded vote is recorded, never aggregated, and never used as a fallback. If every escalation vote abstains or fails, the criterion abstains and its `error` says why.
- `judge_scores` holds the decision model's own score over the whole rubric (its superseded verdicts included) and `None` for every escalation judge, which votes only on the escalated criteria. On an item where the decision model's request failed, every criterion escalates and its entry is `None` too; the item is then scored from the escalation judges' verdicts.
- When every criterion escalated and every escalation call failed, the item has no score and its report's `error` begins `Every criterion's judgment failed:`, even where the decision model judged every criterion (its `judge_scores` entry then keeps its score). An `EvalRunner` run counts the item as failed, and its cost still counts in the totals.

**Metrics on a cascade run.** `compute_metrics(result, dataset, per_judge=True)` measures:

- the decision model on every criterion, its superseded votes counting as its predictions;
- each escalation judge on the escalated subset only. Its `JudgeMetrics` has `coverage="escalated"` and `n_pairs` (the subset's size), its score-level fields are `None`, and `summary()` labels it "(escalated subset, N pairs)".

For inter-judge agreement, Fleiss' κ needs every judge to vote on a criterion, so it is `None` for a cascade: a cascade is not a panel. Krippendorff's α tolerates missing votes and keeps the superseded ones, so it measures agreement between the decision model and the LLM on the escalated criteria.

`escalation_stats(result, dataset)` summarizes a cascade run as an `EscalationPoint`:

| Field | Meaning |
|---|---|
| `escalation_rate` | Share of (item, criterion) pairs escalated |
| `dm_accuracy_kept` | Decision-model accuracy on the pairs it kept |
| `dm_accuracy_escalated` | Decision-model accuracy on the pairs it deferred for low confidence |
| `fallback_accuracy_escalated` | The escalation judges' accuracy on those same pairs |
| `metric` | The chosen metric over the whole run (default `criterion_accuracy`) |
| `cost_usd`, `compute_seconds` | Summed cost and grading time |

A cascade can only pay if `dm_accuracy_kept` is high and `fallback_accuracy_escalated` beats `dm_accuracy_escalated`. `escalation_stats` pools pairs, so it also works on datasets whose items have different rubrics. Accuracies are `None` when their subset has no labelled pairs. An abstention, or a verdict that stands in for a failed judge call, is no prediction: its pair counts in `escalation_rate` but in no accuracy.

## Offline calibration and replay

Choosing a threshold needs labelled data and no live cascade runs. Grade a labelled set once with the decision model alone and once with the LLM judge(s) alone, then sweep thresholds offline:

```python
from autorubric import calibrate_escalation, compute_metrics, evaluate, replay_escalation

SEED = 7
gemini = LLMConfig(model="gemini/gemini-3-flash-preview")
dm_grader = CriterionGrader(judge_model_config=jev)
llm_grader = CriterionGrader(judges=[JudgeSpec(gemini, "escalation")], seed=SEED)

calib, test = dataset.split_train_test(n_train=len(dataset) // 2, seed=42)
dm_calib = await evaluate(calib, dm_grader)
llm_calib = await evaluate(calib, llm_grader)

curve = calibrate_escalation(calib, dm_calib, llm_calib)  # no calls
best = curve.best(max_escalation_rate=0.5, tolerance=0.005)
print(curve.to_dataframe())

dm_test = await evaluate(test, dm_grader)
llm_test = await evaluate(test, llm_grader)
hybrid = replay_escalation(dm_test, llm_test, best)  # an EvalResult; no calls
print(compute_metrics(hybrid, test).summary())
```

- **`replay_escalation(dm_result, llm_result, escalation)`** builds, without a single call, the `EvalResult` a live cascade would have produced: each criterion keeps the decision model's recorded vote or is superseded by the LLM run's votes, by the live cascade's escalation rule. `escalation` is a threshold or an `EscalationPoint`. An item whose decision-model request failed escalates every criterion, as it does live; only an item whose decision-model grading raised stays failed. The result works with `compute_metrics`, `escalation_stats` and every other metric. Its cost and time are estimates, because the runs record LLM cost and time per item, not per criterion; how they are estimated depends on `llm_calls` (below). The length penalty is not re-applied.
- **`calibrate_escalation(dataset, dm_result, llm_result)`** replays the cascade at every threshold of a sweep (by default 0.00, 0.02, ..., 1.00) and returns an `EscalationCurve` of `EscalationPoint`s. `metric` picks what to optimize: the name of a `MetricsResult` attribute, or a function of the `MetricsResult`. With `per_criterion=True`, each named criterion with at least `min_pairs_per_criterion` labelled pairs gets a threshold of its own.
- **`EscalationCurve.best(max_escalation_rate=None, tolerance=0.0)`** returns the least-escalating point whose metric is within `tolerance` of the best metric under the escalation budget. `tolerance` is in the metric's units: `tolerance=0.005` trades up to half a point of accuracy for less escalation. With escalation judges called per criterion, less escalation means fewer LLM calls, so this is the "same accuracy for less money" choice. Under `llm_calls="per_item"`, it saves a call only for an item left with no escalated criterion at all, so compare the points' `cost_usd` before giving up accuracy for it.
- **`llm_calls`** tells `replay_escalation` and `calibrate_escalation` how the LLM run's judges were called: `"per_criterion"` (the default) or `"per_item"`, as its grader's `llm_calls`. The replay cannot read it from the runs, so pass it yourself. It sets only the cost and time estimates, never which criteria escalate or their verdicts. Called per criterion, an item's LLM cost and time are pro-rated by the share of its criteria that escalated. With `llm_calls="per_item"`, they count in full for an item with any escalated criterion and not at all for an item with none, since a live cascade makes an item's one full-rubric call only when something on it escalated.

**Exactness.** A replay equals the live cascade exactly when the LLM run was graded the way the cascade grades escalated criteria: the same escalation judges with the same `judge_id`s (`"escalation"` for a bare `LLMConfig`) and the same `seed`, plus the same LLM settings (`llm_calls`, `shuffle_options`, system prompts, few-shot settings, `auto_na_option`, aggregation). For a `per_item` cascade, grade the LLM run with `llm_calls="per_item"` and pass `llm_calls="per_item"` to the replay and the calibration. With another `seed` or `judge_id`, shuffled multi-choice options and few-shot examples differ, and the replay matches the cascade only in distribution. Deploy the cascade with the seed you calibrated with:

```python
grader = CriterionGrader(
    judge_model_config=jev,
    escalation=EscalationConfig(
        judges=gemini, threshold=best.threshold, per_criterion=best.per_criterion
    ),
    seed=SEED,
)
```

**Calibrate on held-out data.** Every point of a curve is measured on the pairs the threshold is chosen from, so the metric of the point `best` picks is optimistic. Measure the chosen point on held-out items, as above. Each point carries a `calibration_fingerprint` of its calibration items, and `replay_escalation` warns with a `UserWarning` when you replay a point on the items it was calibrated on. The check needs the runs' submissions, which runs loaded with `EvalResult.from_experiment` do not record; with those, keep the splits apart yourself.

**Calibration costs one full LLM grading** of the calibration items: the LLM run needs a vote on every criterion, whichever criteria a threshold would escalate. Calibrate on a sample of the items the cascade is meant to grade.

See the [cookbook recipe](cascade-grading.md) for the full workflow.

## What decision models cannot do

A decision model returns probabilities, not text, so some features stay LLM-only:

- **Few-shot examples.** `training_data` and `few_shot_config` go to LLM judges only. A grader whose judges are all decision models raises `ValueError` when given them; in a mixed ensemble or a cascade they reach the LLM judges and never the decision model.
- **Custom response formats.** `binary_response_format` and `multi_choice_response_format` describe a generated judgment, so combining either with any decision-model judge raises `ValueError`.
- **Meta-rubric evaluation and rubric improvement.** Their judges must write text, so `evaluate_rubric_standalone`, `evaluate_rubric_in_context`, `improve_rubric`, `ImprovementRunner` and the improvement building blocks raise `ValueError` when given a decision model as a judge, as the evaluation or revision LLM, or in the grader they validate with.
- **LLM-only settings.** `system_prompt`, `multi_choice_system_prompt`, `shuffle_options` and `llm_calls` apply to LLM judges only. A grader whose judges are all decision models warns (`UserWarning`) when one of them differs from its default (for `llm_calls`, when it is `"per_item"`), since no judge would use it.

A decision model's calibration channels are the rubric's guidelines and, in a cascade, the escalation threshold.

## Rubric guidelines: shared context

Guidelines are free text that applies to every criterion of a rubric: grading conventions, definitions, audience, scale anchors. Every judge kind sees them.

```python
from autorubric import Criterion, Rubric

rubric = Rubric(
    [
        Criterion(name="thesis", weight=3, requirement="States a clear, arguable thesis"),
        Criterion(name="evidence", weight=2, requirement="Supports claims with cited evidence"),
    ],
    guidelines=(
        "Writers are English-language learners in grades 8-12; judge against that level. "
        "'Cited' means any attribution, not formal citation style."
    ),
)
```

- **Decision models** receive them once per request as `state["guidelines"]`, billed once like the rest of the state, so they cost almost nothing. The framed questions (`"noul_framed"`, binary `"choice"`) add one sentence telling the model to apply them, with the criterion text governing; the bare `"noul"` framing and multi-choice questions see them only through the state.
- **LLM judges** receive them in a `<guidelines>` block at the start of every per-criterion prompt.

See [Rubric guidelines](../api/core-grading.md#rubric-guidelines) for the file format and the full rules.
