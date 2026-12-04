"""Live tests: real requests to OpenAI's, Gemini's and OpenRouter's Decisions APIs.

These tests send real requests and spend each account's credit: about twenty requests a
run, well under one US cent in all at the prices of December 2026. They run only when
pytest is given ``--live`` (``tests/conftest.py`` skips every test marked ``live``
without it) and the provider's key is set, in the environment or in the repository's
``.env``: ``OPENAI_API_KEY``, ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``),
``OPENROUTER_API_KEY``. A provider without a key is skipped, saying so. CI never passes
``--live``. To run them, with the account owner's go-ahead for each run::

    uv run pytest --live tests/decision/test_live_decision_providers.py

The response cache is off, so every run asks the API again. Assertions are on the shape
of what comes back and on the accounting, never on probabilities, which the model chooses.

What the tests prove, per provider:

1. ``test_a_mixed_rubric_is_judged``: one request grades a binary, a negative, an ordinal
   and a nominal criterion, under each framing, with a vote, probabilities and a
   confidence per criterion and no reason.
2. ``test_usage_is_what_the_api_reported``: the usage and cost on the report are the ones
   in the API's own response, read by the client with nothing lost: every token count the
   response states is accounted for (Gemini's per-modality counts add up to its total;
   OpenAI's cached and cache-write tokens never exceed its input tokens), and the cost is
   the provider's own figure (OpenRouter) or the tokens at LiteLLM's Decisions prices.
3. ``test_a_longer_submission_is_billed_more_at_the_same_rate``: a submission several
   times longer is billed more input tokens, and the cost per input token is the same
   for both requests, so the cost is linear in what the API counted.
4. ``test_an_image_is_judged_and_billed``: a submission holding an image is judged, and
   billed more input tokens than the same text alone (for Gemini, under the ``image``
   modality).
5. ``test_a_configuration_error_raises``: a model the API does not have raises from the
   grade as a configuration error, never abstaining.

Gemini only: ``test_audio_video_and_a_pdf_are_judged`` sends an audio clip, a short video
(made with ``ffmpeg``; skipped without it) and a PDF in one submission, and the usage
names each modality the API counted: text, audio and image (Gemini counts a video's
frames and a PDF's pages as image tokens).
"""

from __future__ import annotations

import asyncio
import io
import os
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

import litellm
import PIL.Image as pil_image
import pytest
from PIL import ImageDraw

from autorubric import DecisionModelConfig, Image, Media, Rubric
from autorubric.decision_providers import decision_client
from autorubric.graders import CriterionGrader
from autorubric.graders.criterion_grader import _is_judge_configuration_error

pytestmark = pytest.mark.live

MODELS = {
    "openai": ("openai/gpt-6-luna", ("OPENAI_API_KEY",)),
    "gemini": ("gemini/gemini-decision-1", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    "openrouter": ("openrouter/microsoft/microsoft-decision-1.1", ("OPENROUTER_API_KEY",)),
}

RUBRIC = Rubric.from_dict(
    [
        {"name": "evidence", "weight": 1.0, "requirement": "The essay cites a study."},
        {"name": "insult", "weight": -1.0, "requirement": "The essay insults the reader."},
        {
            "name": "clarity",
            "weight": 1.0,
            "requirement": "How clear is the essay's main claim?",
            "scale_type": "ordinal",
            "options": [
                {"label": "Unclear", "value": 0.0},
                {"label": "Mostly clear", "value": 0.5},
                {"label": "Clear", "value": 1.0},
            ],
        },
        {
            "name": "topic",
            "weight": 1.0,
            "requirement": "What is the essay about?",
            "scale_type": "nominal",
            "options": [{"label": "work", "value": 1.0}, {"label": "sports", "value": 0.0}],
        },
    ]
)
ESSAY = (
    "Remote work raises productivity. A 2023 Stanford study of 1,600 employees found "
    "that hybrid schedules cut attrition by a third without lowering output."
)


@pytest.fixture(params=sorted(MODELS))
def model(request: pytest.FixtureRequest) -> str:
    name, keys = MODELS[request.param]
    if not any(os.environ.get(key) for key in keys):
        pytest.skip(f"{' or '.join(keys)} is not set")
    return name


def judge(model: str, **kwargs: Any) -> DecisionModelConfig:
    return DecisionModelConfig(model=model, cache_enabled=False, **kwargs)


def grade(config: DecisionModelConfig, submission: Any, rubric: Rubric = RUBRIC) -> Any:
    grader = CriterionGrader(judge_model_config=config)
    return asyncio.run(rubric.grade(to_grade=submission, grader=grader))


def ask(config: DecisionModelConfig, submission: str) -> tuple[Any, dict[str, Any]]:
    """The client and the API's raw response to one predicate about ``submission``."""
    client = decision_client(config)
    rubric = Rubric.from_dict([{"name": "c", "weight": 1.0, "requirement": "It cites a study."}])
    questions, _ = client.pose(rubric.rubric, {"submission": submission})
    response = asyncio.run(client.ask({"submission": submission}, questions))
    return client, response


def chart(text: str) -> bytes:
    image = pil_image.new("RGB", (640, 400), "white")
    ImageDraw.Draw(image).text((40, 180), text, fill="black")
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


@pytest.mark.parametrize(
    "framing",
    [{}, {"binary_framing": "noul"}, {"binary_framing": "choice", "ordinal_framing": "score"}],
    ids=["default", "bare-noul", "choice-and-score"],
)
def test_a_mixed_rubric_is_judged(model: str, framing: dict[str, str]) -> None:
    report = grade(judge(model, **framing), ESSAY)
    assert report.error is None and report.score is not None
    evidence, insult, clarity, topic = report.report
    assert evidence.final_verdict is not None and insult.final_verdict is not None
    assert clarity.final_multi_choice_verdict is not None
    assert topic.final_multi_choice_verdict is not None
    for criterion in report.report:
        (vote,) = criterion.votes or criterion.multi_choice_votes
        assert vote.error is None and vote.reason is None
        assert vote.probabilities and 0.0 <= vote.confidence <= 1.0
        assert sum(vote.probabilities.values()) == pytest.approx(1.0, abs=0.05)
    assert report.token_usage.prompt_tokens > 0


def test_usage_is_what_the_api_reported(model: str) -> None:
    client, response = ask(judge(model), ESSAY)
    raw = response["usage"]
    usage, cost = client.token_usage(response), client.completion_cost(response)
    assert usage.prompt_tokens > 0
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    assert cost is not None and cost > 0
    provider = model.partition("/")[0]
    if provider == "openai":
        assert usage.prompt_tokens == raw["input_tokens"]
        assert usage.completion_tokens == raw["output_tokens"]
        details = raw.get("input_tokens_details") or {}
        cached = details.get("cached_tokens", 0)
        written = details.get("cache_write_tokens", 0)
        assert usage.cache_read_input_tokens == cached
        assert usage.cache_creation_input_tokens == written
        assert cached + written <= raw["input_tokens"]
        prices = litellm.model_cost["gpt-6-luna"]
        fresh = raw["input_tokens"] - cached - written
        assert cost == pytest.approx(
            fresh * prices["input_cost_per_token_decisions"]
            + cached * prices["cache_read_input_token_cost_decisions"]
            + written * prices["cache_creation_input_token_cost_decisions"]
            + raw["output_tokens"] * prices["output_cost_per_token_decisions"]
        )
    elif provider == "gemini":
        assert usage.prompt_tokens == raw["total_input_tokens"]
        assert usage.completion_tokens == raw.get("total_output_tokens", 0)
        assert usage.input_tokens_by_modality is not None
        assert sum(usage.input_tokens_by_modality.values()) == raw["total_input_tokens"]
        assert set(usage.input_tokens_by_modality) == {"text"}
        price = litellm.model_cost["gemini/gemini-decision-1"]["input_cost_per_token"]
        assert cost == pytest.approx(raw["total_input_tokens"] * price)
    else:
        assert usage.prompt_tokens == raw["input_tokens"]
        assert usage.completion_tokens == raw["output_tokens"]
        assert cost == pytest.approx(raw["cost"])


def test_a_longer_submission_is_billed_more_at_the_same_rate(model: str) -> None:
    client, short = ask(judge(model), ESSAY)
    _, long = ask(judge(model), " ".join([ESSAY] * 8))
    short_tokens = client.token_usage(short).prompt_tokens
    long_tokens = client.token_usage(long).prompt_tokens
    assert long_tokens > short_tokens + 150  # seven more copies of a 40-token essay
    if model.startswith("openai/"):
        return  # a repeated prefix may be billed at the cached rate
    assert client.completion_cost(long) / long_tokens == pytest.approx(
        client.completion_cost(short) / short_tokens, rel=0.02
    )


def test_an_image_is_judged_and_billed(model: str) -> None:
    rubric = Rubric.from_dict(
        [{"name": "total", "weight": 1.0, "requirement": "The receipt shows 42 apples."}]
    )
    text = grade(judge(model), "Here is my receipt:  Thanks.", rubric)
    image = grade(
        judge(model), ["Here is my receipt: ", Image(chart("TOTAL: 42 apples")), " Thanks."], rubric
    )
    assert image.error is None and image.report[0].final_verdict is not None
    assert image.token_usage.prompt_tokens > text.token_usage.prompt_tokens
    assert image.completion_cost > text.completion_cost
    if model.startswith("gemini/"):
        assert image.token_usage.input_tokens_by_modality["image"] > 0
        assert sum(image.token_usage.input_tokens_by_modality.values()) == (
            image.token_usage.prompt_tokens
        )


def test_a_configuration_error_raises(model: str) -> None:
    provider = model.partition("/")[0]
    with pytest.raises(ValueError) as raised:
        grade(judge(f"{provider}/no-such-decision-model-xyz"), ESSAY)
    assert _is_judge_configuration_error(raised.value)


def test_audio_video_and_a_pdf_are_judged(tmp_path: Path) -> None:
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        pytest.skip("GEMINI_API_KEY or GOOGLE_API_KEY is not set")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is not installed, so no video can be made")
    clip = tmp_path / "tone.wav"
    with wave.open(str(clip), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(b"".join(struct.pack("<h", 0) for _ in range(8000)))
    video = tmp_path / "red.mp4"
    subprocess.run(
        [ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=160x120:d=2:r=5"]
        + ["-pix_fmt", "yuv420p", str(video)],
        check=True,
    )
    page = pil_image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(page).text((20, 80), "Invoice total: 42 dollars", fill="black")
    buffer = io.BytesIO()
    page.save(buffer, "PDF")
    rubric = Rubric.from_dict(
        [
            {
                "name": "invoice",
                "weight": 1.0,
                "requirement": "The PDF is an invoice for 42 dollars.",
            },
            {
                "name": "speech",
                "weight": 1.0,
                "requirement": "The audio clip has a person speaking.",
            },
            {"name": "red", "weight": 1.0, "requirement": "The video shows a plain red frame."},
        ]
    )
    submission = [
        "Audio: ",
        Media(clip),
        " Video: ",
        Media(video),
        " Document: ",
        Media(buffer.getvalue(), media_type="application/pdf"),
    ]
    report = grade(judge("gemini/gemini-decision-1"), submission, rubric)
    assert report.error is None
    assert all(criterion.final_verdict is not None for criterion in report.report)
    by_modality = report.token_usage.input_tokens_by_modality
    # Gemini counts a video's frames, and a PDF's pages, as image tokens.
    assert {"text", "audio", "image"} <= set(by_modality)
    assert sum(by_modality.values()) == report.token_usage.prompt_tokens
