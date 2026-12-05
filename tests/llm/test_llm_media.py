"""Audio clips, videos and PDFs sent to LLM judges.

No test here reaches a provider: LiteLLM's completion and files calls are replaced, and
Anthropic's upload is answered by an in-memory transport.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import litellm
import PIL.Image as pil_image
import pytest
from litellm.types.utils import ModelResponse

from autorubric import Criterion, LLMConfig, Media, Rubric, llm_media
from autorubric.eval import _llm_judge_entry
from autorubric.graders import CriterionGrader, JudgeSpec
from autorubric.llm import LLMClient, _litellm_accepts

KB = 1024
MP3 = Media(b"ID3" + b"\x00" * 64, media_type="audio/mpeg")
WAV = Media(b"RIFF" + b"\x00" * 64, media_type="audio/wav")
FLAC = Media(b"fLaC" + b"\x00" * 64, media_type="audio/flac")
MP4 = Media(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64, media_type="video/mp4")
PDF = Media(b"%PDF-1.4\n" + b"\x00" * 64, media_type="application/pdf")


def pdf_of(size: int, fill: bytes = b"a") -> Media:
    return Media(b"%PDF-1.4\n" + fill * size, media_type="application/pdf")


def png() -> Media:
    buffer = io.BytesIO()
    pil_image.new("RGB", (2, 2), "red").save(buffer, "PNG")
    return Media(buffer.getvalue())


def reply(content: str = "ok") -> ModelResponse:
    return ModelResponse(
        model="m",
        choices=[{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )


def met_reply(**_: Any) -> ModelResponse:
    return reply(json.dumps({"criterion_status": "MET", "explanation": "Fine."}))


@pytest.fixture(autouse=True)
def _providers_own_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    """No base URL from the environment, so each judge is taken to call its provider."""
    for names in llm_media._BASE_URL_VARIABLES.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _fresh_uploads() -> Iterator[None]:
    llm_media._uploaded.clear()
    llm_media._uploading.clear()
    yield
    llm_media._uploaded.clear()
    llm_media._uploading.clear()


@pytest.fixture
def provider() -> Iterator[AsyncMock]:
    with patch("litellm.acompletion", AsyncMock(side_effect=lambda **_: reply())) as sent:
        yield sent


@pytest.fixture
def files() -> Iterator[AsyncMock]:
    """LiteLLM's upload call, answering ``file-1``, ``file-2``, ... already processed."""
    count = iter(range(1, 1000))

    async def create(**_: Any) -> SimpleNamespace:
        return SimpleNamespace(id=f"file-{next(count)}", status="processed")

    with patch("litellm.acreate_file", AsyncMock(side_effect=create)) as created:
        yield created


def ask(config: LLMConfig, content: Any) -> None:
    asyncio.run(LLMClient(config).generate("System.", content))


def parts(sent: AsyncMock, call: int = -1) -> list[dict[str, Any]]:
    (message,) = [m for m in sent.call_args_list[call].kwargs["messages"] if m["role"] == "user"]
    return message["content"]


class TestTheModelMap:
    @pytest.mark.parametrize(
        ("kind", "entry", "accepts"),
        [
            ("pdf", {"supports_pdf_input": True}, True),
            ("pdf", {"supports_pdf_input": False}, False),
            ("pdf", {"supported_modalities": ["text", "pdf"]}, False),
            ("audio", {"supports_audio_input": True}, True),
            ("audio", {"supported_modalities": ["text", "audio"]}, True),
            ("audio", {"supports_audio_input": False, "supported_modalities": ["audio"]}, False),
            ("audio", {"supported_modalities": ["text", "image"]}, False),
            ("video", {"supports_video_input": True}, True),
            ("video", {"supported_modalities": ["text", "video"]}, True),
            ("video", {"supports_video_input": False, "supported_modalities": ["video"]}, False),
            ("video", {"supports_vision": True}, False),
            ("image", {"supports_vision": True}, True),
            ("image", {"supported_modalities": ["text", "image"]}, False),
        ],
    )
    def test_what_confirms_a_kind(self, kind: str, entry: dict[str, Any], accepts: bool) -> None:
        with patch.dict(litellm.model_cost, {"acme/m-1": {"litellm_provider": "acme", **entry}}):
            assert _litellm_accepts("acme/m-1", kind) is accepts

    def test_a_model_the_map_does_not_hold_is_not_confirmed(self) -> None:
        for kind in ("image", "audio", "video", "pdf"):
            assert _litellm_accepts("acme/unlisted-1", kind) is False

    def test_an_entry_that_does_not_say_leaves_the_bare_name_to_decide(self) -> None:
        entries = {
            "azure/acme-1": {"litellm_provider": "azure"},
            "acme-1": {"litellm_provider": "openai", "supports_pdf_input": True},
        }
        with patch.dict(litellm.model_cost, entries):
            assert _litellm_accepts("azure/acme-1", "pdf") is True

    def test_the_real_map(self) -> None:
        assert _litellm_accepts("gemini/gemini-2.5-flash", "video") is True
        assert _litellm_accepts("gemini/gemini-2.5-flash", "audio") is True
        assert _litellm_accepts("openai/gpt-4.1-mini", "pdf") is True
        assert _litellm_accepts("openai/gpt-4.1-mini", "audio") is False
        assert _litellm_accepts("anthropic/claude-haiku-4-5", "pdf") is True
        assert _litellm_accepts("anthropic/claude-haiku-4-5", "video") is False


class TestTheConfig:
    @pytest.mark.parametrize("flag", ["audio", "video", "pdf"])
    @pytest.mark.parametrize("value", [1, 0, "yes", "true"])
    def test_a_declaration_is_a_bool_or_none(self, flag: str, value: Any) -> None:
        with pytest.raises(ValueError, match=f"LLMConfig.{flag} must be None, True or False"):
            LLMConfig(model="m", **{flag: value})

    def test_the_upload_size_is_stored_as_a_plain_number(self) -> None:
        from fractions import Fraction

        stored = LLMConfig(model="m", upload_media_over_mb=Fraction(5, 2)).upload_media_over_mb
        assert type(stored) is float and stored == 2.5

    @pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), "10", True])
    def test_the_upload_size_is_a_number_or_none(self, value: Any) -> None:
        with pytest.raises(ValueError, match="upload_media_over_mb must be None or a number"):
            LLMConfig(model="m", upload_media_over_mb=value)

    def test_the_default_upload_size_is_not_written_to_yaml(self, tmp_path: Any) -> None:
        LLMConfig(model="m").to_yaml(tmp_path / "c.yaml")
        assert "upload_media_over_mb" not in (tmp_path / "c.yaml").read_text()

    def test_never_upload_survives_yaml(self, tmp_path: Any) -> None:
        config = LLMConfig(model="m", upload_media_over_mb=None, audio=True)
        config.to_yaml(tmp_path / "c.yaml")
        assert LLMConfig.from_yaml(tmp_path / "c.yaml") == config

    def test_the_manifest_records_only_what_is_set(self) -> None:
        plain = LLMConfig(model="m")
        entry = _llm_judge_entry(JudgeSpec(plain, judge_id="j"), "j", "m", plain)
        assert not {"audio", "video", "pdf", "upload_media_over_mb"} & set(entry)
        full = LLMConfig(model="m", audio=True, video=False, pdf=True, upload_media_over_mb=None)
        entry = _llm_judge_entry(JudgeSpec(full, judge_id="j"), "j", "m", full)
        assert entry["audio"] is True and entry["video"] is False and entry["pdf"] is True
        assert entry["upload_media_over_mb"] is None
        sized = LLMConfig(model="m", upload_media_over_mb=2.5)
        assert (
            _llm_judge_entry(JudgeSpec(sized, judge_id="j"), "j", "m", sized)[
                "upload_media_over_mb"
            ]
            == 2.5
        )


RUBRIC = Rubric([Criterion(name="clear", weight=1.0, requirement="The recording is clear")])


def grade(grader: CriterionGrader, content: Any) -> Any:
    return asyncio.run(RUBRIC.grade(to_grade=content, grader=grader))


class TestTheGraderRefusesBeforeAnyRequest:
    @pytest.fixture
    def judge(self) -> Iterator[AsyncMock]:
        with patch("litellm.acompletion", AsyncMock(side_effect=met_reply)) as sent:
            yield sent

    @pytest.mark.parametrize(
        ("media", "names", "flag"),
        [(MP3, "audio", "audio"), (MP4, "video", "video"), (PDF, "PDFs", "pdf")],
    )
    def test_a_model_not_known_to_take_the_kind(
        self, judge: AsyncMock, media: Media, names: str, flag: str
    ) -> None:
        grader = CriterionGrader(judge_model_config=LLMConfig(model="acme/unlisted-1"))
        message = (
            f"which LiteLLM does not list as accepting {names}; if it does, pass "
            f"LLMConfig({flag}=True)"
        )
        with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
            grade(grader, ["Here: ", media])
        judge.assert_not_called()

    def test_a_declared_no_wins_over_the_map(self, judge: AsyncMock) -> None:
        config = LLMConfig(model="gemini/gemini-2.5-flash", audio=False)
        with pytest.raises(ValueError, match=r"its LLMConfig\(audio=False\) says so"):
            grade(CriterionGrader(judge_model_config=config), ["Here: ", MP3])
        judge.assert_not_called()

    def test_a_declared_yes_is_sent_the_kind(self, judge: AsyncMock) -> None:
        config = LLMConfig(model="gemini/acme-unlisted", audio=True)
        report = grade(CriterionGrader(judge_model_config=config), ["Here: ", MP3])
        assert report.error is None
        assert [part["type"] for part in parts(judge)] == ["text", "file", "text"]

    def test_a_listed_model_is_sent_the_kind(self, judge: AsyncMock) -> None:
        grader = CriterionGrader(judge_model_config=LLMConfig(model="gemini/gemini-2.5-flash"))
        assert grade(grader, ["Here: ", MP4, PDF]).error is None
        assert judge.call_count == 1

    def test_one_judge_of_a_panel_refusing_stops_every_judge(self, judge: AsyncMock) -> None:
        grader = CriterionGrader(
            judges=[
                JudgeSpec(LLMConfig(model="gemini/gemini-2.5-flash"), judge_id="hears"),
                JudgeSpec(LLMConfig(model="openai/gpt-4.1-mini"), judge_id="deaf"),
            ]
        )
        with pytest.raises(ValueError, match="Judge 'deaf'.*accepting audio"):
            grade(grader, ["Here: ", MP3])
        judge.assert_not_called()

    def test_audio_that_openai_cannot_carry(self, judge: AsyncMock) -> None:
        config = LLMConfig(model="openai/gpt-audio-mini", audio=True)
        with pytest.raises(ValueError, match="audio/flac.*as wav or mp3 only"):
            grade(CriterionGrader(judge_model_config=config), ["Here: ", FLAC])
        judge.assert_not_called()

    def test_text_and_images_ask_nothing_new(self, judge: AsyncMock) -> None:
        grader = CriterionGrader(judge_model_config=LLMConfig(model="openai/gpt-4.1-mini"))
        assert grade(grader, ["Here: ", png()]).error is None
        assert grader._litellm_media_support is None


class TestHowEachKindIsWritten:
    def test_openai_reads_a_pdf_as_a_file_with_a_name(self, provider: AsyncMock) -> None:
        ask(LLMConfig(model="openai/gpt-4.1-mini"), ["See ", PDF, " now"])
        text, file, more = parts(provider)
        assert text == {"type": "text", "text": "See "} and more["text"] == " now"
        assert file == {
            "type": "file",
            "file": {"file_data": PDF._data_url, "filename": "document.pdf"},
        }

    @pytest.mark.parametrize(("clip", "name"), [(MP3, "mp3"), (WAV, "wav")])
    def test_openai_hears_audio_as_input_audio(
        self, provider: AsyncMock, clip: Media, name: str
    ) -> None:
        ask(LLMConfig(model="openai/gpt-audio-mini"), [clip])
        assert parts(provider) == [
            {
                "type": "input_audio",
                "input_audio": {"data": clip._data_url.partition(",")[2], "format": name},
            }
        ]

    @pytest.mark.parametrize("model", ["gemini/gemini-2.5-flash", "anthropic/claude-haiku-4-5"])
    @pytest.mark.parametrize("media", [MP3, MP4, PDF])
    def test_other_providers_get_a_file_part_naming_the_type(
        self, provider: AsyncMock, model: str, media: Media
    ) -> None:
        ask(LLMConfig(model=model), [media])
        assert parts(provider) == [
            {"type": "file", "file": {"file_data": media._data_url, "format": media.media_type}}
        ]

    def test_no_provider_is_sent_input_audio_but_openai_style_ones(
        self, provider: AsyncMock
    ) -> None:
        for model in ("anthropic/claude-haiku-4-5", "gemini/gemini-2.5-flash", "bedrock/acme"):
            ask(LLMConfig(model=model), [MP3])
            assert parts(provider)[0]["type"] == "file"

    def test_an_image_beside_other_media_is_written_as_before(self, provider: AsyncMock) -> None:
        image = png()
        ask(LLMConfig(model="gemini/gemini-2.5-flash"), [image, MP3])
        first, second = parts(provider)
        assert first == {"type": "image_url", "image_url": {"url": image._data_url}}
        assert second["type"] == "file"

    def test_text_is_sent_as_a_string(self, provider: AsyncMock) -> None:
        ask(LLMConfig(model="gemini/gemini-2.5-flash"), "Just text")
        assert parts(provider) == "Just text"


class TestUploads:
    def test_a_file_over_the_size_is_uploaded_and_named_by_id(
        self, provider: AsyncMock, files: AsyncMock
    ) -> None:
        big = pdf_of(4 * KB)
        ask(LLMConfig(model="openai/gpt-4.1-mini", upload_media_over_mb=2 / 1024), ["See ", big])
        sent = files.call_args.kwargs
        assert sent["purpose"] == "user_data" and sent["custom_llm_provider"] == "openai"
        assert sent["expires_after"] == {"anchor": "created_at", "seconds": 86400}
        assert sent["file"] == ("document.pdf", big.read_bytes(), "application/pdf")
        assert parts(provider)[1] == {
            "type": "file",
            "file": {"file_id": "file-1", "format": "application/pdf"},
        }

    def test_a_file_under_the_size_stays_in_the_request(
        self, provider: AsyncMock, files: AsyncMock
    ) -> None:
        ask(LLMConfig(model="openai/gpt-4.1-mini"), ["See ", PDF])
        files.assert_not_called()

    def test_files_that_exceed_the_size_together(
        self, provider: AsyncMock, files: AsyncMock
    ) -> None:
        small, middle, large = pdf_of(1 * KB, b"a"), pdf_of(2 * KB, b"b"), pdf_of(3 * KB, b"c")
        config = LLMConfig(model="gemini/gemini-2.5-flash", upload_media_over_mb=3.5 / 1024)
        ask(config, [small, middle, large])
        # The largest goes first; what is left (about 3 KB) then fits.
        assert [call.kwargs["file"][1] for call in files.call_args_list] == [large.read_bytes()]
        assert ["file_id" in part["file"] for part in parts(provider)] == [False, False, True]

    def test_none_never_uploads(self, provider: AsyncMock, files: AsyncMock) -> None:
        config = LLMConfig(model="gemini/gemini-2.5-flash", upload_media_over_mb=None)
        ask(config, [pdf_of(64 * KB)])
        files.assert_not_called()
        assert "file_data" in parts(provider)[0]["file"]

    @pytest.mark.parametrize("model", ["bedrock/anthropic.claude-acme", "vertex_ai/gemini-acme"])
    def test_a_provider_with_no_upload_path(
        self, provider: AsyncMock, files: AsyncMock, model: str
    ) -> None:
        ask(LLMConfig(model=model, upload_media_over_mb=1 / 1024), [pdf_of(8 * KB)])
        files.assert_not_called()

    def test_openai_audio_is_never_uploaded(self, provider: AsyncMock, files: AsyncMock) -> None:
        clip = Media(b"ID3" + b"\x00" * 8 * KB, media_type="audio/mpeg")
        ask(LLMConfig(model="openai/gpt-audio-mini", upload_media_over_mb=1 / 1024), [clip])
        files.assert_not_called()
        assert parts(provider)[0]["type"] == "input_audio"

    def test_images_are_never_uploaded_but_count(
        self, provider: AsyncMock, files: AsyncMock
    ) -> None:
        image, document = png(), pdf_of(1 * KB)
        over = (len(document.read_bytes()) + 10) / (1024 * 1024)
        ask(
            LLMConfig(model="gemini/gemini-2.5-flash", upload_media_over_mb=over), [image, document]
        )
        assert files.call_count == 1  # the PDF fits alone, but not beside the image
        assert parts(provider)[0]["type"] == "image_url"

    def test_one_file_is_uploaded_once(self, provider: AsyncMock, files: AsyncMock) -> None:
        config = LLMConfig(model="gemini/gemini-2.5-flash", upload_media_over_mb=1 / 1024)
        big = pdf_of(4 * KB)

        async def many() -> None:
            client = LLMClient(config)
            await asyncio.gather(*(client.generate("S", [f"{i} ", big]) for i in range(5)))

        asyncio.run(many())
        ask(config, ["again ", big])
        assert files.call_count == 1
        assert all(
            part["file"]["file_id"] == "file-1"
            for part in (parts(provider, i)[1] for i in range(6))
        )

    def test_another_key_uploads_its_own_copy(self, provider: AsyncMock, files: AsyncMock) -> None:
        big = pdf_of(4 * KB)
        for key in ("key-a", "key-b"):
            config = LLMConfig(model="openai/gpt-4.1-mini", upload_media_over_mb=0, api_key=key)
            ask(config, [big])
        assert [call.kwargs["api_key"] for call in files.call_args_list] == ["key-a", "key-b"]

    def test_an_upload_near_its_expiry_is_made_again(
        self, provider: AsyncMock, files: AsyncMock
    ) -> None:
        config = LLMConfig(model="openai/gpt-4.1-mini", upload_media_over_mb=0)
        big = pdf_of(4 * KB)
        with patch("autorubric.llm_media.time.time", return_value=1_000_000.0):
            ask(config, [big])
        with patch("autorubric.llm_media.time.time", return_value=1_000_000.0 + 22 * 3600):
            ask(config, [big])
        assert files.call_count == 1
        with patch("autorubric.llm_media.time.time", return_value=1_000_000.0 + 23 * 3600 + 1):
            ask(config, [big])
        assert files.call_count == 2

    def test_a_file_the_provider_no_longer_has_is_uploaded_again(self, files: AsyncMock) -> None:
        gone = litellm.NotFoundError(
            message="No such File object: file-1", model="m", llm_provider="openai"
        )
        answers = iter([gone, reply()])

        async def complete(**_: Any) -> ModelResponse:
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        with patch("litellm.acompletion", AsyncMock(side_effect=complete)) as sent:
            ask(LLMConfig(model="openai/gpt-4.1-mini", upload_media_over_mb=0), [pdf_of(KB)])
        assert files.call_count == 2
        assert parts(sent)[0]["file"]["file_id"] == "file-2"

    def test_an_error_that_names_no_uploaded_file_is_raised(self, files: AsyncMock) -> None:
        missing = litellm.NotFoundError(message="No such model", model="m", llm_provider="openai")
        with patch("litellm.acompletion", AsyncMock(side_effect=missing)):
            with pytest.raises(litellm.NotFoundError):
                ask(LLMConfig(model="openai/gpt-4.1-mini", upload_media_over_mb=0), [pdf_of(KB)])
        assert files.call_count == 1

    def test_gemini_is_waited_for(self, provider: AsyncMock) -> None:
        async def create(**_: Any) -> SimpleNamespace:
            return SimpleNamespace(id="https://g/v1beta/files/abc", status="uploaded")

        states = iter(["uploaded", "processed"])

        async def retrieve(**_: Any) -> SimpleNamespace:
            return SimpleNamespace(status=next(states))

        with (
            patch("litellm.acreate_file", AsyncMock(side_effect=create)) as created,
            patch("litellm.afile_retrieve", AsyncMock(side_effect=retrieve)) as retrieved,
            patch("autorubric.llm_media.asyncio.sleep", AsyncMock()),
        ):
            ask(LLMConfig(model="gemini/gemini-2.5-flash", upload_media_over_mb=0), [MP4])
        assert "expires_after" not in created.call_args.kwargs
        assert retrieved.call_count == 2
        assert parts(provider)[0]["file"] == {
            "file_id": "https://g/v1beta/files/abc",
            "format": "video/mp4",
        }

    @pytest.mark.parametrize(
        ("model", "variable"),
        [
            ("openai/gpt-4.1-mini", None),
            ("anthropic/claude-haiku-4-5", None),
            ("openai/gpt-4.1-mini", "OPENAI_BASE_URL"),
            ("anthropic/claude-haiku-4-5", "ANTHROPIC_BASE_URL"),
        ],
    )
    def test_a_server_of_the_callers_own_is_never_uploaded_to(
        self,
        provider: AsyncMock,
        files: AsyncMock,
        monkeypatch: pytest.MonkeyPatch,
        model: str,
        variable: str | None,
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
        base = "http://localhost:8000/v1"
        if variable is None:
            config = LLMConfig(model=model, upload_media_over_mb=0, api_base=base, pdf=True)
        else:
            monkeypatch.setenv(variable, base)
            config = LLMConfig(model=model, upload_media_over_mb=0, pdf=True)
        with patch.object(llm_media, "_upload_to_anthropic", AsyncMock()) as anthropic:
            ask(config, [pdf_of(4 * KB)])
        files.assert_not_called()
        anthropic.assert_not_called()
        assert "file_data" in parts(provider)[0]["file"]

    def test_a_rate_limited_upload_is_tried_again(self, provider: AsyncMock) -> None:
        busy = litellm.RateLimitError(message="slow down", model="m", llm_provider="openai")
        answers = iter([busy, SimpleNamespace(id="file-9", status="processed")])

        async def create(**_: Any) -> SimpleNamespace:
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        config = LLMConfig(model="openai/gpt-4.1-mini", upload_media_over_mb=0, retry_min_wait=0)
        with patch("litellm.acreate_file", AsyncMock(side_effect=create)) as created:
            ask(config, [pdf_of(KB)])
        assert created.call_count == 2
        assert parts(provider)[0]["file"]["file_id"] == "file-9"

    @pytest.mark.parametrize(
        ("states", "error"),
        [(["error"], litellm.BadRequestError), (["uploaded"] * 400, litellm.Timeout)],
    )
    def test_a_file_gemini_cannot_process(
        self, provider: AsyncMock, states: list[str], error: type
    ) -> None:
        async def create(**_: Any) -> SimpleNamespace:
            return SimpleNamespace(id="https://g/v1beta/files/abc", status="uploaded")

        remaining = iter(states)
        clock = iter(range(0, 100_000, 5))

        async def retrieve(**_: Any) -> SimpleNamespace:
            return SimpleNamespace(status=next(remaining))

        config = LLMConfig(model="gemini/gemini-2.5-flash", upload_media_over_mb=0, max_retries=1)
        with (
            patch("litellm.acreate_file", AsyncMock(side_effect=create)),
            patch("litellm.afile_retrieve", AsyncMock(side_effect=retrieve)),
            patch("autorubric.llm_media.asyncio.sleep", AsyncMock()),
            patch("autorubric.llm_media.time.time", side_effect=lambda: next(clock)),
        ):
            with pytest.raises(error):
                ask(config, [MP4])
        provider.assert_not_called()

    def test_a_cached_reply_uploads_nothing(
        self, provider: AsyncMock, files: AsyncMock, tmp_path: Any
    ) -> None:
        big = pdf_of(4 * KB)
        common = {"model": "openai/gpt-4.1-mini", "cache_enabled": True, "cache_dir": tmp_path}
        ask(LLMConfig(upload_media_over_mb=None, **common), [big])
        ask(LLMConfig(upload_media_over_mb=0, **common), [big])
        files.assert_not_called()  # the reply to the request that held it is reused
        assert provider.call_count == 1


class TestAnthropicUploads:
    @pytest.fixture
    def anthropic(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[httpx.Request]]:
        seen: list[httpx.Request] = []
        self.status = 200

        def answer(request: httpx.Request) -> httpx.Response:
            request.read()
            seen.append(request)
            if self.status != 200:
                return httpx.Response(self.status, json={"error": {"message": "no"}})
            return httpx.Response(200, json={"id": "file_abc", "expires_at": "soon"})

        monkeypatch.setattr(llm_media, "_anthropic_transport", httpx.MockTransport(answer))
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
        yield seen

    def test_the_upload_carries_the_expiry_and_the_key(
        self, provider: AsyncMock, anthropic: list[httpx.Request]
    ) -> None:
        big = pdf_of(4 * KB)
        ask(LLMConfig(model="anthropic/claude-haiku-4-5", upload_media_over_mb=0), [big])
        (request,) = anthropic
        assert str(request.url) == "https://api.anthropic.com/v1/files"
        assert request.headers["x-api-key"] == "test-anthropic-key"
        assert "anthropic-version" in request.headers
        body = request.content
        assert b'name="expires_in_seconds"\r\n\r\n86400' in body and big.read_bytes() in body
        assert parts(provider)[0] == {
            "type": "file",
            "file": {"file_id": "file_abc", "format": "application/pdf"},
        }

    @pytest.mark.parametrize(
        ("status", "error"),
        [
            (401, litellm.AuthenticationError),
            (403, litellm.PermissionDeniedError),
            (413, litellm.BadRequestError),
            (500, litellm.InternalServerError),
        ],
    )
    def test_a_refused_upload_raises_what_a_refused_request_does(
        self, provider: AsyncMock, anthropic: list[httpx.Request], status: int, error: type
    ) -> None:
        self.status = status
        with pytest.raises(error):
            ask(LLMConfig(model="anthropic/claude-haiku-4-5", upload_media_over_mb=0), [PDF])
        provider.assert_not_called()

    def test_without_a_key_nothing_is_uploaded(
        self, provider: AsyncMock, anthropic: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        ask(LLMConfig(model="anthropic/claude-haiku-4-5", upload_media_over_mb=0), [PDF])
        assert anthropic == []
        assert "file_data" in parts(provider)[0]["file"]

    def test_a_base_url_on_the_providers_own_host_is_its_api(
        self, provider: AsyncMock, anthropic: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
        ask(LLMConfig(model="anthropic/claude-haiku-4-5", upload_media_over_mb=0), [PDF])
        assert len(anthropic) == 1


class TestWhatDoesNotChange:
    def test_a_text_request_is_as_it_was(self, provider: AsyncMock) -> None:
        ask(LLMConfig(model="openai/gpt-4.1-mini", prompt_caching=False), "Hello")
        assert provider.call_args.kwargs["messages"] == [
            {"role": "system", "content": "System."},
            {"role": "user", "content": "Hello"},
        ]
