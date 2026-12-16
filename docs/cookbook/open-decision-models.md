# Running an Open Decision Model

Grade with an open decision model that runs on your own hardware, in your process or behind an HTTP server.

## The Scenario

A clinic wants to check its trainees' consultation notes against a rubric: does each note state a working diagnosis, give a follow-up plan, and record the history of the complaint? The notes cannot be sent to an outside API. You have a machine with a GPU, and LiquidAI publishes `d1-omni-600M`, an open decision model that answers typed questions with probabilities. You want AutoRubric to grade with that model, first inside your own script and then from a shared server that several people can use.

## What You'll Learn

- Running an open model in your process with `DecisionModelConfig(backend=...)`
- Serving the same model over HTTP and naming it with the `systemone/` prefix
- The JSON protocol a server must speak, so you can serve a different model
- Writing a backend of your own
- Declaring which media an open model takes with `capabilities=`
- How usage, cost and the response cache work for a model you run yourself

## The Solution

An open model can judge when it answers System One requests: it takes a state and typed questions and returns probabilities. A model that only generates text cannot be used this way. `d1-omni-600M` is one that can, and the repository's `examples/system_one_server.py` adapts it for both routes shown here. That file is in the repository, not in the installed package, so copy it or run from a checkout.

### Step 1: Install the Model's Requirements

```bash
pip install autorubric
pip install "transformers>=5.15" torch torchvision pillow soundfile
```

The second line is what `d1-omni-600M` needs. AutoRubric itself imports neither `torch` nor `transformers`, and neither route needs an AutoRubric extra. The first run downloads the model from Hugging Face.

### Step 2: Grade with the Model in Your Process

Give the model as `backend`, a callable that takes the state and the questions and returns the answers. `d1_backend` loads the model once and returns such a callable:

```python
from system_one_server import d1_backend  # examples/system_one_server.py

from autorubric import Criterion, CriterionOption, DecisionModelConfig, Rubric
from autorubric.graders import CriterionGrader

rubric = Rubric([
    Criterion(name="diagnosis", weight=10.0, requirement="The note states a working diagnosis"),
    Criterion(name="plan", weight=5.0, requirement="The note gives a follow-up plan"),
    Criterion(
        name="completeness",
        weight=5.0,
        requirement="How complete is the history of the presenting complaint?",
        scale_type="ordinal",
        options=[
            CriterionOption(label="Missing", value=0.0),
            CriterionOption(label="Partial", value=0.5),
            CriterionOption(label="Complete", value=1.0),
        ],
    ),
])

note = (
    "58-year-old with three days of productive cough and fever of 38.6 C. Crackles at the "
    "right base. Working diagnosis: community-acquired pneumonia. Start amoxicillin; "
    "review in 48 hours."
)

backend = d1_backend("LiquidAI/d1-omni-600M")  # loads the model once, with transformers
local = DecisionModelConfig(model="LiquidAI/d1-omni-600M", backend=backend)
grader = CriterionGrader(judge_model_config=local)

report = await rubric.grade(to_grade=note, grader=grader)
for criterion in report.report:
    vote = (criterion.votes or criterion.multi_choice_votes)[0]
    print(criterion.criterion.name, vote.probabilities, round(vote.confidence, 2))
print(report.token_usage.prompt_tokens, report.completion_cost)
```

One run on a laptop printed the following, with the probabilities rounded here. Probabilities differ between models and can vary between runs.

```
diagnosis {'MET': 1.0, 'UNMET': 0.0} 1.0
plan {'MET': 0.86, 'UNMET': 0.14} 0.73
completeness {'0': 0.01, '1': 0.1, '2': 0.82, '3': 0.08} 0.75
324 None
```

The whole rubric is one call of the backend. The votes have probabilities and a confidence and no explanation, as for [any decision model](decision-models.md). A multi-choice vote keys its probabilities by option index; index 3 here is the "Cannot assess / not applicable" option AutoRubric adds to a criterion that has none.

With `backend`, `model` is a label. It names the judge in the experiment's manifest and in the response cache key, and nothing is sent anywhere. How a backend is run:

- A plain function runs in a worker thread, so the event loop is not blocked. A coroutine function is awaited.
- One call runs at a time unless `max_parallel_requests` allows more. A model on one device gains nothing from concurrent calls.
- `timeout` and `max_retries` do not apply. An exception from the backend fails that item's criteria, with the exception as the error.
- `backend` cannot be combined with `api_base`, `api_key`, `extra_headers` or a provider prefix; each raises `ValueError` when the config is built.
- The callable takes no part in comparing configs. An experiment's manifest records the judge's provider as `"local"` with no host, and never the callable.

### Step 3: Serve the Model over HTTP

A server lets several scripts or people share one loaded model, on your machine or on another. The example file is also a server, written on the standard library:

```bash
python examples/system_one_server.py --model LiquidAI/d1-omni-600M --port 8000
```

It listens on `127.0.0.1` unless `--host` says otherwise, and `--api-key` makes it require that bearer token. Name the served model with the `systemone/` prefix and the server's base URL:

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
grader = CriterionGrader(judge_model_config=served)
```

`api_base` is required for a `systemone/` model, and leaving it out raises `ValueError` when the config is built. `api_key` is optional and is sent only when given. The same note graded through the server returned the probabilities of Step 2, since both routes hand the model the same request.

A served judge is an HTTP judge like the hosted ones. `timeout`, `max_retries` and `max_parallel_requests` apply, a request is retried after a rate limit, a server error or a connection failure, and the manifest records the provider as `"systemone"` with the server's host. A server that wants a key and gets none answers 401, which is a configuration error, so the grade raises instead of abstaining:

```
ValueError: Judge 'default' is misconfigured (DecisionModelRequestError), so every call it
makes fails: The System One server answered HTTP 401 for 'systemone/LiquidAI/d1-omni-600M':
Missing or invalid API key
```

The example's `serve(backend)` function puts any backend behind the same endpoint, including one you write in Step 5.

### Step 4: Know the Protocol

Any server that speaks this protocol works with `systemone/`. A judge sends `POST {api_base}/v1/systemone` with this body. The model id is sent without the `systemone/` prefix, and `assets` is present only when the item holds media.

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

Each criterion is one question, keyed `c0`, `c1` and so on in the rubric's order. A bare yes/no question (`binary_framing="noul"`) has no `criteria`. A choice's `criteria` maps each option to its description, or to `null` when the rubric gives none. Each asset is keyed by the reference the state holds for it, `<kind:sha256>`. It has a `type` (`"image"`, `"audio"`, `"video"` or `"pdf"`), a `format` and its bytes in base64. The format is the subtype of the media type: `"png"` or `"jpeg"` for an image, and for other media `"wav"`, `"mpeg"` for an MP3, `"mp4"`, `"pdf"` and so on. This is the asset format OpenRouter's Decisions API uses.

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

`noul` is the probability of yes, and a score's probabilities are keyed by level, counted from 0. A token count the server leaves out counts as 0. A status of 401, 402, 403 or 404 tells AutoRubric the judge is misconfigured and raises from the grade. A 400, 413 or 422 refuses that one request, and its criteria abstain.

### Step 5: Write a Backend of Your Own

A backend receives the same `state`, `questions` and `assets` as arguments and returns the same answer object. It is called as `backend(state, questions)`, and for an item that holds media it is also passed `assets=`, so a backend used only for text needs no such parameter. This one needs no model, which makes it useful for testing a pipeline:

```python
def always_yes(state, questions, *, assets=None):
    """Answers yes to every yes/no question and picks every choice's first option."""
    answers = {}
    for name, question in questions.items():
        if question["type"] == "noul":
            answers[name] = {"type": "noul", "noul": 0.9}
        else:
            first, *rest = question["criteria"]
            share = 0.1 / len(rest)
            answers[name] = {
                "type": "choice",
                "choice": first,
                "probabilities": {first: 0.9, **{option: share for option in rest}},
            }
    return {"answers": answers, "usage": {"input_tokens": 120, "output_tokens": 0}}


judge = DecisionModelConfig(model="always-yes", backend=always_yes)
```

The questions it receives for a binary and an ordinal criterion are

```json
{
  "c0": {
    "type": "noul",
    "instructions": "Determine whether this criterion is satisfied by the `submission`. Criterion: The note states a working diagnosis",
    "criteria": {
      "true": "The thing described in the criterion IS present in the submission",
      "false": "The thing described in the criterion IS NOT present in the submission"
    }
  },
  "c1": {
    "type": "choice",
    "instructions": "How complete is the history of the presenting complaint?",
    "criteria": {"Missing": null, "Partial": null, "Complete": null, "Cannot assess / not applicable": null}
  }
}
```

The result must be a mapping that JSON can hold, since the response cache stores it. `"usage"` is optional. A real model's own question schema may differ in small ways, and the adapter is where you bridge them: `d1_backend` gives each choice option its own label as a description, because that model does not take `null` there.

### Step 6: Declare the Media the Model Takes

AutoRubric's decision-model registry says what each listed model accepts beyond text. It lists the Jev models, the OpenAI Decisions API (backed by GPT-6-Luna), named `openai/gpt-6-luna`, `gemini/gemini-decision-1`, `gemini/gemini-decision-2` and `openrouter/microsoft/microsoft-decision-1.1`. Any other model, an open model in particular, grades text without further setup, and raises `ValueError` for content that holds images or other media:

```
ValueError: Judge 'default' uses decision model 'LiquidAI/d1-omni-600M', which is not in
autorubric's decision-model registry (autorubric/data/decision_models.json, inside the
installed package); add an entry saying whether it accepts images, or pass
DecisionModelConfig(capabilities=...)
```

Declare what the model takes with `capabilities=`. `d1-omni-600M` takes images and audio:

```python
from autorubric import Image

local = DecisionModelConfig(
    model="LiquidAI/d1-omni-600M",
    backend=backend,
    capabilities={"provider": "liquid", "images": True, "audio": True},
)
served = DecisionModelConfig(
    model="systemone/LiquidAI/d1-omni-600M",
    api_base="http://localhost:8000",
    capabilities={"provider": "liquid", "images": True, "audio": True},
)

report = await rubric.grade(
    to_grade=["Scanned note: ", Image("notes/0412.png")],
    grader=CriterionGrader(judge_model_config=local),
)
```

An image is sent as PNG or JPEG, converted when it is in another format. Add `min_side_px`, `max_side_px` or the byte limits to the entry if your model needs images fitted into them; a limit you leave out is not enforced. The flags `audio`, `video` and `pdf` each default to `False`, and an item holding a kind the entry does not allow raises before the model is called. [Declaring a model's capabilities](../api/decision-models.md#declaring-a-models-capabilities) gives the entry's format, and [Grading Audio, Video and PDFs](media-inputs.md) covers media in submissions. `d1-omni-600M` takes images or audio in one request, not both, and its adapter raises `ValueError` for a video or a PDF.

### Step 7: Track Usage, Set a Price, and Cache

Token usage is whatever the model reports in `usage`. In Step 2 that was 324 input tokens, and the scanned note of Step 6 took 753. No price is known for a model you run yourself, so `completion_cost` is `None` until you set one. If you account for your own compute per token, give the price:

```python
local = DecisionModelConfig(
    model="LiquidAI/d1-omni-600M",
    backend=backend,
    input_cost_per_token=0.01e-6,  # your own estimate, in USD
)
```

With that price the note of Step 2 cost `3.24e-06`: 324 input tokens at the price given. The same field prices a `systemone/` judge.

`cache_enabled=True` stores each answer on disk, as for every judge. A served model's cache key holds the model id and the server's base URL. A backend's key holds only `model`, because the callable cannot be compared. Give two different backends different `model` names when the cache is on, or one will be served the other's answers.

## Key Takeaways

- **Only models that answer System One requests** can judge this way: a state and typed questions in, probabilities out
- **`backend=`** runs the model in your process; `model` is then a label for the manifest and the cache
- **`systemone/<model>` with `api_base`** reaches the same model behind an HTTP server, local or remote, with an optional `api_key`
- **The protocol is plain JSON** at `POST {api_base}/v1/systemone`, with media as base64 assets keyed by their reference in the state
- **`capabilities=`** declares the media an unlisted model takes; without it the model grades text only
- **Cost is unknown** for a model you run yourself unless you set `input_cost_per_token`
- **Different backends need different `model` names** when the response cache is on

## Going Further

- [Decision-Model Judges](decision-models.md) - Framings, confidence, mixed ensembles and cascades, which work with an open model as with a hosted one
- [Grading Audio, Video and PDFs](media-inputs.md) - `Media` in submissions and dataset files
- [Cheap First-Pass Grading with Jev and an LLM Fallback](cascade-grading.md) - A decision model as the first stage, with an LLM for the criteria it is unsure of
- [API Reference: Decision Models](../api/decision-models.md) - `DecisionModelConfig`, the registry and capabilities

---

## Appendix: Complete Code

```python
"""Grade consultation notes with an open decision model, in process and over HTTP.

Needs examples/system_one_server.py from the AutoRubric repository on the import path, and
pip install "transformers>=5.15" torch torchvision pillow soundfile
"""

import asyncio
import threading

from system_one_server import d1_backend, serve

from autorubric import Criterion, CriterionOption, DecisionModelConfig, Rubric
from autorubric.graders import CriterionGrader

MODEL = "LiquidAI/d1-omni-600M"

rubric = Rubric([
    Criterion(name="diagnosis", weight=10.0, requirement="The note states a working diagnosis"),
    Criterion(name="plan", weight=5.0, requirement="The note gives a follow-up plan"),
    Criterion(
        name="completeness",
        weight=5.0,
        requirement="How complete is the history of the presenting complaint?",
        scale_type="ordinal",
        options=[
            CriterionOption(label="Missing", value=0.0),
            CriterionOption(label="Partial", value=0.5),
            CriterionOption(label="Complete", value=1.0),
        ],
    ),
])

NOTE = (
    "58-year-old with three days of productive cough and fever of 38.6 C. Crackles at the "
    "right base. Working diagnosis: community-acquired pneumonia. Start amoxicillin; "
    "review in 48 hours."
)


def show(title, report):
    print(title, "score", report.score, "tokens", report.token_usage.prompt_tokens)
    for criterion in report.report:
        vote = (criterion.votes or criterion.multi_choice_votes)[0]
        print("  ", criterion.criterion.name, vote.probabilities, round(vote.confidence, 2))


async def main():
    backend = d1_backend(MODEL)  # loads the model once

    # In this process
    local = DecisionModelConfig(model=MODEL, backend=backend)
    report = await rubric.grade(to_grade=NOTE, grader=CriterionGrader(judge_model_config=local))
    show("in process:", report)

    # Behind an HTTP server (here in a thread; normally its own process or machine)
    server = serve(backend, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    served = DecisionModelConfig(
        model=f"systemone/{MODEL}",
        api_base=f"http://127.0.0.1:{server.server_address[1]}",
    )
    report = await rubric.grade(to_grade=NOTE, grader=CriterionGrader(judge_model_config=served))
    show("served:", report)
    server.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
```
