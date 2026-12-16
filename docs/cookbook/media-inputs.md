# Grading Audio, Video and PDFs

Grade submissions that hold recordings, videos and PDF documents with a decision model or an LLM judge that takes them, and keep them in dataset files.

## The Scenario

Students in a research-methods course each record a one-minute talk about a survey they ran and hand in the slides as a PDF. Your rubric asks whether the talk states a numeric finding that is also on the slides, whether it ends with a recommendation, and whether the slides say how the data was collected. Two of the three criteria need the recording, and one needs the recording and the slides together. A transcript would lose what was shown, so you want the judge to receive the audio and the PDF as they are.

## What You'll Learn

- Building submissions from audio, video and PDFs with `Media`
- How a file's or a byte string's type is found
- Grading them with Gemini's decision model, and reading its usage by modality
- Grading them with an LLM judge, and when a file is uploaded to the provider instead of sent in the request
- Which judges take which kinds of media, and what happens with the others
- Writing media parts into a dataset file and loading it back

## The Solution

### Step 1: Put Media in the Submission

`Media` is the class for everything in a submission that is not text: an image, an audio clip, a video or a PDF. A submission is a string, a `Media`, or a list of strings and media read in order:

```python
from autorubric import Media

talk = Media("talks/maya/talk.wav")
slides = Media("talks/maya/slides.pdf")

submission = ["Recording of the talk: ", talk, " Slides: ", slides]

print(talk.kind, talk.media_type)      # audio audio/wav
print(slides.kind, slides.media_type)  # pdf application/pdf
```

`Image` is the same class under the name it had when it held images only, so `Media("chart.png")` and `Image("chart.png")` build the same object, and existing code keeps working. [Grading Submissions with Images](image-inputs.md) covers images.

`Media.kind` is `"image"`, `"audio"`, `"video"` or `"pdf"`, and `Media.media_type` is the full type, such as `"audio/mpeg"`. The type is found in this order:

1. The `media_type` argument, when it names an audio or video type or `"application/pdf"`. Nothing checks the bytes against it.
2. The bytes, when Pillow reads them as a PNG, JPEG, GIF or WebP image. An image is always recognised this way, whatever its file is called.
3. A file's extension, from a fixed table that is the same on every platform: `.wav`, `.mp3`, `.aiff`, `.aif`, `.aac`, `.ogg`, `.oga`, `.opus`, `.flac`, `.m4a`, `.mp4`, `.m4v`, `.mpeg`, `.mpg`, `.mov`, `.avi`, `.flv`, `.webm`, `.wmv`, `.3gp` and `.pdf`.

A file therefore needs no `media_type` when its extension says what it is. Give `media_type` for a file with an unusual extension. A compressed file such as `talk.wav.gz` is not recognised as the media its inner extension names, so decompress it first. Audio, video or PDF bytes held in memory always need the type:

```python
clip = Media(wav_bytes, media_type="audio/wav")
```

As with an image, `Media(path)` reads nothing when it is made. The file is read once per grade, before any judge is called, and a missing file raises from the grade instead of turning into a verdict. The query and the reference submission can hold media too.

### Step 2: Grade with a Decision Model That Takes Them

`gemini/gemini-decision-1` takes images, audio, video and PDFs, and so does `gemini/gemini-decision-2`. It needs no extra, only `GEMINI_API_KEY` (or `GOOGLE_API_KEY`):

```python
from autorubric import Criterion, DecisionModelConfig, Media, Rubric
from autorubric.graders import CriterionGrader

rubric = Rubric([
    Criterion(
        name="finding",
        weight=10.0,
        requirement="The spoken talk states a numeric finding that also appears on the slides",
    ),
    Criterion(name="recommendation", weight=5.0, requirement="The talk ends with a recommendation"),
    Criterion(name="method", weight=5.0, requirement="The slides say how the data was collected"),
])

grader = CriterionGrader(judge_model_config=DecisionModelConfig(model="gemini/gemini-decision-1"))
report = await rubric.grade(
    to_grade=submission,
    grader=grader,
    query="Present your survey's main finding in under a minute.",
)

for criterion in report.report:
    vote = criterion.votes[0]
    print(criterion.criterion.name, criterion.final_verdict.value, vote.probabilities)
```

One run, on a seven-second recording and a one-page PDF, printed the following. The probabilities are the model's, rounded here, and they vary between runs.

```
finding MET {'MET': 0.78, 'UNMET': 0.22}
recommendation MET {'MET': 0.95, 'UNMET': 0.05}
method UNMET {'MET': 0.37, 'UNMET': 0.63}
```

The whole rubric is one request, as for [any decision model](decision-models.md): the media are sent once, and each criterion is one typed question about them. Audio, video and PDFs are sent as their own bytes, never converted or resized. The model's state refers to each by kind and SHA-256, as `<audio:...>`, `<video:...>` or `<pdf:...>`, the way it refers to an image as `<image:...>`, so the text around a clip says which clip it is. Gemini receives media inline in the request, so an item's media together must fit the API's inline request limit. AutoRubric does not use Gemini's Files API.

### Step 3: Read the Usage by Modality

Gemini reports its input tokens by modality, and AutoRubric records them on the report's usage:

```python
usage = report.token_usage
print(usage.prompt_tokens, usage.input_tokens_by_modality, report.completion_cost)
# 1451 {'text': 686, 'image': 540, 'audio': 225} 0.0001451
```

The counts add up to `prompt_tokens`. Gemini counts a PDF's pages and a video's frames as `image` tokens, so there is no `pdf` or `video` entry: the 540 image tokens here are the one-page PDF. Adding a three-second screen recording to the same submission raised the request to 1,769 input tokens, `{'text': 800, 'image': 729, 'audio': 240}`, with the video's frames counted under `image`.

The cost is the tokens at the model's price in LiteLLM's price map, read from memory with no request. For every other judge `input_tokens_by_modality` is `None`. [Cost](decision-models.md#cost) says where each provider's cost comes from.

### Step 4: Grade with an LLM Judge

An LLM judge is sent the same submission, with the same `Media` objects. Nothing else in the code changes:

```python
from autorubric import LLMConfig

grader = CriterionGrader(judge_model_config=LLMConfig(model="gemini/gemini-2.5-flash"))
report = await rubric.grade(
    to_grade=submission,
    grader=grader,
    query="Present your survey's main finding in under a minute.",
)
```

Whether a model may be sent a kind is decided before any request. AutoRubric reads LiteLLM's model map, from memory, the way it does for images. Audio and video are confirmed by the model's `supports_audio_input` or `supports_video_input` flag, or by the kind appearing in its `supported_modalities`. A PDF is confirmed by `supports_pdf_input`. For a model the map does not list (one served through Ollama or vLLM, or a new route), declare what it takes:

```python
judge = LLMConfig(model="ollama/qwen3-omni", audio=True, video=True)
```

`audio`, `video` and `pdf` work as `images` does: `True` or `False` is your declaration and wins over the map, and `None`, the default, asks the map.

**How the media travel.** A file of 10 MB or less is sent inside the request. A larger one is uploaded to the provider's files API and the request refers to it by its file id. The same 10 MB bounds what one request carries: when its media exceed that together, the largest are uploaded until the rest fit. Images are always sent inside the request.

| Provider | Kinds it can be sent by upload | What happens to the upload |
|----------|--------------------------------|----------------------------|
| OpenAI (`openai/`) | PDF | expires after 24 hours |
| Anthropic (`anthropic/`) | PDF | expires after 24 hours |
| Gemini (`gemini/`) | PDF, audio, video | Gemini deletes it after 48 hours |
| Every other route, and any judge pointed at a server of your own (`api_base`) | none; everything is sent inside the request | |

One file is uploaded once per process for a provider and key, however many items, criteria and judges send it. A reply found in the response cache uploads nothing. `LLMConfig(upload_media_over_mb=...)` changes the size, and `None` never uploads:

```python
judge = LLMConfig(model="anthropic/claude-haiku-4-5", upload_media_over_mb=None)
```

!!! warning "Uploaded files stay with the provider until they expire"
    AutoRubric does not delete what it uploads. An uploaded file can be read by anyone with a key to the same OpenAI project or Anthropic workspace until it expires, and Anthropic's files API is not eligible for zero data retention. Gemini keeps at most 20 GB per project and frees nothing before 48 hours, so a run that uploads more than that in two days has uploads refused. Storage is free on all three; a file's content is billed as input tokens in each request that refers to it. Set `upload_media_over_mb=None` to keep everything inside the request, where the provider's own request limit applies.

Three limits are worth knowing before you choose a judge:

- **OpenAI's audio models cannot judge.** `gpt-audio-mini` and its siblings read audio, but they refuse the structured output a judge's call asks for, so a grade fails with OpenAI's error. For audio, use a Gemini model or a decision model.
- **OpenAI-style APIs carry audio as wav or mp3 only.** A clip of another type for such a judge raises from the grade before any request. Convert the clip; AutoRubric does not transcode.
- **Only OpenAI, Anthropic and Gemini's own API were checked with live requests.** Other routes (OpenRouter, Azure, Bedrock, Vertex AI, local servers) are sent the same parts without a live check on our side.

### Step 5: Know Which Judges Take Which Kinds

| Judge | Images | Audio | Video | PDF |
|-------|--------|-------|-------|-----|
| `gemini/gemini-decision-1`, `gemini/gemini-decision-2` | yes | yes | yes | yes |
| OpenAI Decisions API (backed by GPT-6-Luna), `openai/gpt-6-luna` | yes | no | no | no |
| `openrouter/microsoft/microsoft-decision-1.1` | yes | no | no | no |
| Jev (`jev-1.14.0`, `jev-latest`) | yes | no | no | no |
| An open model (`systemone/` or `backend=`) | as its `capabilities` declare | | | |
| Gemini LLMs, such as `gemini/gemini-2.5-flash` | yes | yes | yes | yes |
| Claude LLMs, such as `anthropic/claude-haiku-4-5` | yes | no | no | yes |
| OpenAI chat LLMs, such as `openai/gpt-4.1-mini` | yes | no | no | yes |
| Any other LLM | as LiteLLM's model map lists, or as you declare | | | |

Before any judge is called, the grader checks that every judge takes every kind the item holds. If one does not, the grade raises `ValueError` naming the judge, and no request is sent by any judge. The talk graded with OpenAI's decision model raises

```
ValueError: Judge 'default' uses 'openai/gpt-6-luna', which does not accept audio;
autorubric's decision-model registry does not say audio: true
```

and graded with an LLM that does not take audio it raises

```
ValueError: Judge 'default' uses LLM 'openai/gpt-4.1-mini', which LiteLLM does not list as
accepting audio; if it does, pass LLMConfig(audio=True)
```

The check covers every judge of a panel and the escalation judges of a cascade. A cascade can therefore grade the talk when its escalation LLM takes audio and PDFs, for example Gemini's decision model escalating to `gemini/gemini-2.5-flash`. Few-shot training items are checked when the grader is built.

An open model you run yourself takes the kinds you declare for it, for example `capabilities={"provider": "liquid", "images": True, "audio": True}`. [Running an Open Decision Model](open-decision-models.md) shows how.

### Step 6: Keep Media in a Dataset File

In a dataset file, audio, video and PDFs are `{"media": "<path>"}` objects, and a document is an array of strings and such objects. A `"media_type"` key is written beside the path when you gave one. Images stay `{"image": "<path>"}`, so existing dataset files are unchanged:

```json
{
  "name": "talks-v1",
  "prompt": "Present your survey's main finding in under a minute.",
  "rubric": [
    {"name": "finding", "weight": 10.0, "requirement": "The spoken talk states a numeric finding that also appears on the slides"},
    {"name": "recommendation", "weight": 5.0, "requirement": "The talk ends with a recommendation"},
    {"name": "method", "weight": 5.0, "requirement": "The slides say how the data was collected"}
  ],
  "items": [
    {
      "submission": [
        "Recording of the talk: ", {"media": "talks/maya/talk.wav"},
        " Slides: ", {"media": "talks/maya/slides.pdf"}
      ],
      "description": "maya",
      "ground_truth": ["MET", "MET", "MET"]
    },
    {
      "submission": [
        {"media": "talks/omar/recording.bin", "media_type": "audio/wav"},
        {"image": "talks/omar/title_slide.png"}
      ],
      "description": "omar"
    }
  ]
}
```

A relative path is resolved against the directory of the dataset file, as for images, and loading opens no file:

```python
from autorubric import Media, RubricDataset, evaluate

dataset = RubricDataset.from_file("talks.json")
dataset.add_item(
    submission=["Recording of the talk: ", Media("talks/lena/talk.mp3")],
    description="lena",
)
dataset.to_file("talks.json")

result = await evaluate(dataset, grader, max_concurrent_items=8, show_progress=False)
```

Media built from bytes have no path. `to_file` saves each beside the dataset file as `talks_images/<sha256>.<ext>`, with the extension of its type (`.wav` for `audio/wav`), and writes its `media_type` in the file.

!!! warning "Bound the number of items graded at once"
    Each item being graded holds its media in memory from the start of its grade until the grade finishes, and one video can be tens of megabytes. `EvalRunner` and `evaluate()` start every item at once unless `max_concurrent_items` is set, so set it for a dataset of recordings or videos, as in the call above. [Grading Submissions with Images](image-inputs.md#step-4-keep-images-in-a-dataset-file) gives the arithmetic.

## Key Takeaways

- **`Media`** holds an image, an audio clip, a video or a PDF; `Image` is the same class under its earlier name
- **The type** comes from `media_type` when given, else from an image's bytes, else from a fixed table of file extensions; bytes of audio, video or a PDF need `media_type`
- **`gemini/gemini-decision-1`** and **`gemini/gemini-decision-2`** take all four kinds in one request, sent as their own bytes
- **Usage by modality** is on `token_usage.input_tokens_by_modality`; Gemini counts PDF pages and video frames as image tokens
- **LLM judges take the kinds their model takes**, as LiteLLM's model map lists or `LLMConfig(audio=..., video=..., pdf=...)` declares
- **Files over 10 MB are uploaded** to OpenAI, Anthropic or Gemini and referred to by id; uploads expire and are not deleted by AutoRubric
- **A judge is refused** media it does not take before any request is sent
- **Dataset files** hold these as `{"media": "<path>"}` parts, with `"media_type"` when you gave one

## Going Further

- [Grading Submissions with Images](image-inputs.md) - Images with LLM judges and decision models
- [API Reference: LLM Infrastructure](../api/llm.md) - `LLMConfig` and its media declarations
- [Decision-Model Judges](decision-models.md) - Providers, framings, confidence and cost
- [Running an Open Decision Model](open-decision-models.md) - A model of your own that takes images or audio
- [API Reference: Core Grading](../api/core-grading.md#media) - `Media`, `Image` and `Content`

---

## Appendix: Complete Code

```python
"""Grade a recorded talk and its slides with Gemini's decision model.

Needs GEMINI_API_KEY (or GOOGLE_API_KEY), and talks/maya/talk.wav and talks/maya/slides.pdf.
"""

import asyncio

from autorubric import Criterion, DecisionModelConfig, Media, Rubric, RubricDataset, evaluate
from autorubric.graders import CriterionGrader

PROMPT = "Present your survey's main finding in under a minute."

rubric = Rubric([
    Criterion(
        name="finding",
        weight=10.0,
        requirement="The spoken talk states a numeric finding that also appears on the slides",
    ),
    Criterion(name="recommendation", weight=5.0, requirement="The talk ends with a recommendation"),
    Criterion(name="method", weight=5.0, requirement="The slides say how the data was collected"),
])


async def main():
    grader = CriterionGrader(
        judge_model_config=DecisionModelConfig(model="gemini/gemini-decision-1")
    )
    submission = [
        "Recording of the talk: ",
        Media("talks/maya/talk.wav"),
        " Slides: ",
        Media("talks/maya/slides.pdf"),
    ]

    # One item
    report = await rubric.grade(to_grade=submission, grader=grader, query=PROMPT)
    for criterion in report.report:
        vote = criterion.votes[0]
        print(criterion.criterion.name, criterion.final_verdict.value, vote.probabilities)
    usage = report.token_usage
    print(usage.prompt_tokens, usage.input_tokens_by_modality, report.completion_cost)

    # A dataset file that carries its media by path
    dataset = RubricDataset(prompt=PROMPT, rubric=rubric, name="talks-v1")
    dataset.add_item(submission=submission, description="maya")
    dataset.to_file("talks.json")

    result = await evaluate(
        RubricDataset.from_file("talks.json"),
        grader,
        max_concurrent_items=8,
        show_progress=False,
    )
    print(result.get_scores())


if __name__ == "__main__":
    asyncio.run(main())
```
