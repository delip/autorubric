"""Live tests: audio clips, videos and PDFs sent to real LLM judges.

These tests send real requests and spend each account's credit: about twenty requests a
run, a few US cents in all at the prices of December 2026. They also upload small files
to each provider's files API, which stay there until they expire (24 hours on OpenAI and
Anthropic, 48 on Gemini). They run only when pytest is given ``--live``
(``tests/conftest.py`` skips every test marked ``live`` without it) and the provider's key
is set, in the environment or in the repository's ``.env``. CI never passes ``--live``. To
run them, with the account owner's go-ahead for each run::

    uv run pytest --live tests/llm/test_live_llm_media.py

The response cache is off. No assertion is on a verdict, which the model chooses. What
shows that the media reached the model is the input-token count: a part of the wrong shape
can vanish from a request without an error, so each test checks that the request holding
the media was billed more input tokens than the same text alone.

What the tests prove:

1. ``test_media_sent_inside_the_request_reach_the_model``: per provider, each kind its
   model accepts is judged and counted.
2. ``test_uploaded_media_reach_the_model``: the same with ``upload_media_over_mb=0``, so
   each file is uploaded and referred to by id, and a second grade reuses the upload.
3. ``test_a_model_that_does_not_take_the_kind_is_refused_before_any_request``.
4. ``test_openai_hears_audio_but_cannot_judge_it``: OpenAI's audio models read the
   ``input_audio`` part a plain-text call sends them, and refuse the structured output a
   judge's call asks for, so the grade fails with their error rather than a verdict.
"""

from __future__ import annotations

import asyncio
import io
import math
import os
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

import PIL.Image as pil_image
import pytest
from PIL import ImageDraw

from autorubric import LLMConfig, Media, Rubric, llm_media
from autorubric.graders import CriterionGrader
from autorubric.graders.criterion_grader import _is_judge_configuration_error
from autorubric.llm import LLMClient

pytestmark = pytest.mark.live

KEYS = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}
# (model, kinds sent inside the request, kinds its files API can hold)
JUDGES = {
    "openai-pdf": ("openai/gpt-4.1-mini", ("pdf",), ("pdf",)),
    "anthropic": ("anthropic/claude-haiku-4-5", ("pdf",), ("pdf",)),
    "gemini": ("gemini/gemini-2.5-flash", ("pdf", "audio", "video"), ("pdf", "audio", "video")),
}
RUBRIC = Rubric.from_dict(
    [{"name": "present", "weight": 1.0, "requirement": "The submission includes an attachment."}]
)
TEXT = "Here is my attachment:  Thanks."


def pdf() -> Media:
    page = pil_image.new("RGB", (1240, 1754), "white")
    ImageDraw.Draw(page).text((100, 200), "INVOICE. Total due: 4,217 dollars.", fill="black")
    buffer = io.BytesIO()
    page.save(buffer, "PDF")
    return Media(buffer.getvalue(), media_type="application/pdf")


def audio() -> Media:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16000)
        clip.writeframes(
            b"".join(
                struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / 16000)))
                for i in range(32000)
            )
        )
    return Media(buffer.getvalue(), media_type="audio/wav")


def video(tmp_path: Path) -> Media:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed, so no test video can be made")
    target = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=5"]
        + ["-t", "2", "-pix_fmt", "yuv420p", str(target)],
        check=True,
    )
    return Media(target)


def media_of(kind: str, tmp_path: Path) -> Media:
    return {"pdf": pdf, "audio": audio}[kind]() if kind != "video" else video(tmp_path)


def config_for(name: str, **kwargs: Any) -> LLMConfig:
    model = JUDGES[name][0]
    keys = KEYS[model.partition("/")[0]]
    if not any(os.environ.get(key) for key in keys):
        pytest.skip(f"{' or '.join(keys)} is not set")
    return LLMConfig(model=model, max_tokens=300, **kwargs)


def grade(config: LLMConfig, submission: Any) -> Any:
    grader = CriterionGrader(judge_model_config=config)
    return asyncio.run(RUBRIC.grade(to_grade=submission, grader=grader))


def cases(which: int) -> list[Any]:
    return [
        pytest.param(name, kind, id=f"{name}-{kind}")
        for name, judge in JUDGES.items()
        for kind in judge[which]
    ]


@pytest.mark.parametrize(("name", "kind"), cases(1))
def test_media_sent_inside_the_request_reach_the_model(
    name: str, kind: str, tmp_path: Path
) -> None:
    config = config_for(name, upload_media_over_mb=None)
    text = grade(config, TEXT)
    report = grade(config, ["Here is my attachment: ", media_of(kind, tmp_path), " Thanks."])
    assert text.error is None and report.error is None
    assert report.report[0].final_verdict is not None
    assert report.token_usage.prompt_tokens > text.token_usage.prompt_tokens


@pytest.mark.parametrize(("name", "kind"), cases(2))
def test_uploaded_media_reach_the_model(name: str, kind: str, tmp_path: Path) -> None:
    config = config_for(name, upload_media_over_mb=0)
    text = grade(config, TEXT)
    submission = ["Here is my attachment: ", media_of(kind, tmp_path), " Thanks."]
    before = dict(llm_media._uploaded)
    report = grade(config, submission)
    uploaded = {key: value for key, value in llm_media._uploaded.items() if key not in before}
    assert report.error is None
    assert len(uploaded) == 1
    assert report.token_usage.prompt_tokens > text.token_usage.prompt_tokens
    again = grade(config, submission)
    assert again.error is None
    assert {key: llm_media._uploaded[key] for key in uploaded} == uploaded  # not uploaded twice


def test_a_model_that_does_not_take_the_kind_is_refused_before_any_request() -> None:
    config = config_for("openai-pdf")
    with pytest.raises(ValueError, match="accepting audio") as raised:
        grade(config, ["Listen: ", audio()])
    assert _is_judge_configuration_error(raised.value)


def test_openai_hears_audio_but_cannot_judge_it() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")
    config = LLMConfig(model="openai/gpt-audio-mini", max_tokens=300, audio=True)
    client = LLMClient(config)
    question = "Describe what you hear in one short sentence. "
    heard = asyncio.run(client.generate("Be brief.", [question, audio()], return_result=True))
    assert heard.content
    assert heard.usage is not None and heard.usage.prompt_tokens > 30  # the clip was counted
    report = grade(config, ["Listen: ", audio()])
    assert report.score is None and "response_format" in (report.error or "")
