"""``Media``: images, audio, video and PDFs as submission content.

``Image`` is the same class under its earlier name. What an image is and does is covered
by ``tests/test_content.py`` and is unchanged; these tests cover the other three kinds,
how a decision model's state refers to them, which judges may be sent them, and how a
dataset file holds them.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import json
import pickle
import tomllib
from pathlib import Path
from typing import Any

import PIL.Image as pil_image
import pytest

import autorubric
from autorubric import DecisionModelConfig, Image, LLMConfig, Media, Rubric
from autorubric.content import (
    _content_digest,
    _content_preview,
    _content_text,
    _media_kinds,
    _normalize_content,
)
from autorubric.dataset import RubricDataset
from autorubric.decision import _checked_capabilities, build_state, state_images
from autorubric.graders import CriterionGrader

REPO = Path(__file__).parent.parent
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 24
PDF = b"%PDF-1.4\n%%EOF\n"
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 16


def png(color: str = "white") -> bytes:
    buffer = io.BytesIO()
    pil_image.new("RGB", (32, 32), color).save(buffer, "PNG")
    return buffer.getvalue()


RUBRIC = Rubric.from_dict([{"name": "c", "weight": 1.0, "requirement": "It is clear."}])


class TestTheOneClass:
    def test_image_is_media_under_its_earlier_name(self) -> None:
        assert Image is Media and autorubric.Media is autorubric.Image
        assert "Media" in autorubric.__all__ and "Image" in autorubric.__all__

    def test_an_image_needs_no_media_type_and_is_what_it_was(self) -> None:
        image = Media(png())
        assert (image.kind, image.media_type) == ("image", "image/png")
        assert repr(image).startswith("Image(") and image == Image(png())

    @pytest.mark.parametrize(
        ("data", "media_type", "kind"),
        [
            (WAV, "audio/wav", "audio"),
            (MP4, "video/mp4", "video"),
            (PDF, "application/pdf", "pdf"),
            (WAV, " Audio/WAV ", "audio"),
        ],
    )
    def test_bytes_of_another_kind_are_given_their_type(
        self, data: bytes, media_type: str, kind: str
    ) -> None:
        media = Media(data, media_type=media_type)
        assert media.kind == kind and media.media_type == media_type.strip().lower()
        assert media.read_bytes() == data
        assert media.digest == hashlib.sha256(data).hexdigest()
        assert repr(media).startswith("Media(")

    @pytest.mark.parametrize(
        ("name", "media_type", "kind"),
        [
            ("talk.wav", "audio/wav", "audio"),
            ("talk.mp3", "audio/mpeg", "audio"),
            ("demo.mp4", "video/mp4", "video"),
            ("paper.pdf", "application/pdf", "pdf"),
            ("PAPER.PDF", "application/pdf", "pdf"),
        ],
    )
    def test_a_file_is_recognised_by_its_extension(
        self, name: str, media_type: str, kind: str, tmp_path: Path
    ) -> None:
        path = tmp_path / name
        path.write_bytes(b"not inspected")
        media = Media(path)
        assert (media.kind, media.media_type) == (kind, media_type)

    def test_an_image_file_is_recognised_by_its_content_whatever_its_name(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "scan.pdf"
        path.write_bytes(png())
        assert Media(path).kind == "image"

    def test_a_declared_type_beats_the_extension(self, tmp_path: Path) -> None:
        path = tmp_path / "clip.bin"
        path.write_bytes(WAV)
        assert Media(path, media_type="audio/wav").media_type == "audio/wav"

    def test_no_file_is_read_to_build_one(self, tmp_path: Path) -> None:
        media = Media(tmp_path / "missing.wav")
        assert media._kind_hint == "audio"
        with pytest.raises(FileNotFoundError):
            media.kind  # noqa: B018 - what it is comes from the file's content first

    def test_bytes_that_are_no_image_need_a_type(self) -> None:
        with pytest.raises(ValueError):
            Media(WAV)

    @pytest.mark.parametrize("media_type", ["text/plain", "audio", "audio/", "application/json"])
    def test_a_type_that_is_no_media_is_refused(self, media_type: str) -> None:
        with pytest.raises(ValueError, match="media_type must be"):
            Media(WAV, media_type=media_type)

    def test_a_type_that_is_not_a_string_is_refused(self) -> None:
        with pytest.raises(TypeError, match="media_type must be a string"):
            Media(WAV, media_type=3)  # type: ignore[arg-type]

    def test_equality_takes_the_declared_type_into_account(self) -> None:
        assert Media(WAV, media_type="audio/wav") == Media(WAV, media_type="audio/wav")
        assert Media(WAV, media_type="audio/wav") != Media(WAV, media_type="audio/x-aiff")
        assert len({Media(WAV, media_type="audio/wav"), Media(WAV, media_type="audio/wav")}) == 1

    def test_pickles_and_copies_keep_the_type(self, tmp_path: Path) -> None:
        clip = Media(WAV, media_type="audio/wav")
        restored = pickle.loads(pickle.dumps(clip))
        assert restored == clip and restored.media_type == "audio/wav"
        assert copy.deepcopy(clip) is clip
        path = tmp_path / "a.pdf"
        path.write_bytes(PDF)
        assert pickle.loads(pickle.dumps(Media(path))).kind == "pdf"


class TestMediaInContent:
    def document(self) -> tuple[Any, Media, Media]:
        clip, paper = Media(WAV, media_type="audio/wav"), Media(PDF, media_type="application/pdf")
        return ["Talk: ", clip, " Slides: ", paper], clip, paper

    def test_a_document_holds_any_kind(self) -> None:
        document, clip, paper = self.document()
        assert _normalize_content(document) == ("Talk: ", clip, " Slides: ", paper)
        assert _media_kinds(document) == {"audio", "pdf"}
        assert _media_kinds("text") == set() and _media_kinds([Image(png())]) == {"image"}

    def test_text_counts_no_media(self) -> None:
        document, _, _ = self.document()
        assert _content_text(document) == "Talk: \n Slides: \n"

    def test_previews_name_the_kind(self, tmp_path: Path) -> None:
        path = tmp_path / "talk.mp3"
        path.write_bytes(b"x")
        preview = _content_preview([Media(path), Media(PDF, media_type="application/pdf")])
        assert "[audio: talk.mp3]" in preview and f"[pdf: {len(PDF)} bytes]" in preview
        assert _content_preview([Image(png())]).startswith("[image: ")

    def test_the_digest_tells_kinds_of_the_same_bytes_apart_from_text(self) -> None:
        document, _, _ = self.document()
        assert _content_digest(document) == _content_digest(list(document))
        assert _content_digest(document) != _content_digest(_content_text(document))

    def test_a_decision_models_state_refers_to_each_by_kind(self) -> None:
        document, clip, paper = self.document()
        state = build_state(document)
        assert state == {"submission": f"Talk: <audio:{clip.digest}> Slides: <pdf:{paper.digest}>"}
        assert state_images(document) == {
            f"<audio:{clip.digest}>": clip,
            f"<pdf:{paper.digest}>": paper,
        }

    def test_an_images_reference_is_unchanged(self) -> None:
        image = Image(png())
        assert build_state([image]) == {"submission": f"<image:{image.digest}>"}


class TestWhichJudgesTakeMedia:
    def grade(self, config: Any, submission: Any) -> Any:
        grader = CriterionGrader(judge_model_config=config)
        return asyncio.run(RUBRIC.grade(to_grade=submission, grader=grader))

    def backend(self, seen: list[Any]) -> Any:
        def run(state: Any, questions: Any, **kwargs: Any) -> Any:
            seen.append(kwargs.get("assets"))
            return {"answers": {"c0": {"type": "noul", "noul": 0.9}}, "usage": {}}

        return run

    def test_an_llm_judge_not_known_to_take_a_kind_is_never_sent_it(self) -> None:
        config = LLMConfig(model="acme/unlisted-1", images=True)
        for media, names in (
            (Media(WAV, media_type="audio/wav"), "audio"),
            (Media(MP4, media_type="video/mp4"), "video"),
            (Media(PDF, media_type="application/pdf"), "PDFs"),
        ):
            with pytest.raises(ValueError, match=f"does not list as accepting {names}"):
                self.grade(config, ["See: ", media])

    def test_a_decision_model_declared_to_take_a_kind_is_sent_it(self) -> None:
        seen: list[Any] = []
        config = DecisionModelConfig(
            model="d1",
            backend=self.backend(seen),
            capabilities={"provider": "local", "images": False, "audio": True, "pdf": True},
        )
        clip = Media(WAV, media_type="audio/wav")
        report = self.grade(config, ["Talk: ", clip, Media(PDF, media_type="application/pdf")])
        assert report.error is None
        assert [(a["type"], a["format"]) for a in seen[0].values()] == [
            ("audio", "wav"),
            ("pdf", "pdf"),
        ]
        assert f"<audio:{clip.digest}>" in seen[0]

    @pytest.mark.parametrize(
        ("capabilities", "media", "named"),
        [
            ({"provider": "local", "images": True}, Media(WAV, media_type="audio/wav"), "audio"),
            (
                {"provider": "local", "images": True, "audio": True},
                Media(MP4, media_type="video/mp4"),
                "video",
            ),
            (
                {"provider": "local", "images": False, "audio": True},
                Image(png()),
                "images",
            ),
        ],
    )
    def test_a_kind_the_model_does_not_take_is_refused_before_any_call(
        self, capabilities: dict[str, Any], media: Media, named: str
    ) -> None:
        seen: list[Any] = []
        config = DecisionModelConfig(
            model="d1", backend=self.backend(seen), capabilities=capabilities
        )
        with pytest.raises(ValueError, match=named):
            self.grade(config, [media])
        assert seen == []

    @pytest.mark.parametrize(
        "model", ["openai/gpt-6-luna", "openrouter/microsoft/microsoft-decision-1.1"]
    )
    def test_an_api_that_takes_images_only_is_refused_other_kinds(
        self, model: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        with pytest.raises(ValueError, match="audio"):
            self.grade(DecisionModelConfig(model=model), [Media(WAV, media_type="audio/wav")])

    def test_text_asks_nothing(self) -> None:
        seen: list[Any] = []
        report = self.grade(DecisionModelConfig(model="d1", backend=self.backend(seen)), "text")
        assert report.error is None and seen == [None]


class TestCapabilities:
    def check(self, entry: Any) -> dict[str, Any]:
        return _checked_capabilities(entry, lambda problem: ValueError(problem))

    def test_image_limits_are_optional(self) -> None:
        assert self.check({"provider": "acme", "images": True}) == {
            "provider": "acme",
            "images": True,
        }
        partial = {"provider": "acme", "images": True, "max_side_px": 1024}
        assert self.check(partial) == partial

    def test_media_flags_are_booleans(self) -> None:
        entry = {"provider": "acme", "images": False, "audio": True, "video": False, "pdf": True}
        assert self.check(entry) == entry
        with pytest.raises(ValueError, match='"audio" must be true or false'):
            self.check({"provider": "acme", "images": False, "audio": "yes"})

    def test_the_packaged_entries(self) -> None:
        from autorubric import decision_model_capabilities as capabilities

        for model in ("gemini/gemini-decision-1", "gemini/gemini-decision-2"):
            gemini = capabilities(model)
            assert gemini is not None
            assert gemini["provider"] == "gemini"
            assert all(gemini[flag] for flag in ("images", "audio", "video", "pdf"))
            assert gemini["image_formats"] == ("png", "jpeg")
        openai = capabilities("openai/gpt-6-luna")
        assert openai is not None and openai["images"] and not openai.get("audio", False)
        microsoft = capabilities("openrouter/microsoft/microsoft-decision-1.1")
        assert microsoft is not None
        assert (microsoft["min_side_px"], microsoft["max_side_px"]) == (280, 1568)
        assert capabilities("gpt-6-luna") is None  # a bare id is TypeSafe's


class TestDatasetFiles:
    def dataset(self, submission: Any) -> RubricDataset:
        dataset = RubricDataset(prompt="Summarise the talk.", rubric=RUBRIC)
        dataset.add_item(submission=submission, description="talk")
        return dataset

    def test_media_round_trip_through_a_file(self, tmp_path: Path) -> None:
        clip = tmp_path / "talk.wav"
        clip.write_bytes(WAV)
        figure = tmp_path / "figure.png"
        figure.write_bytes(png())
        dataset = self.dataset(["Talk: ", Media(clip), " Figure: ", Image(figure)])
        target = tmp_path / "data.json"
        dataset.to_file(target)
        stored = json.loads(target.read_text())["items"][0]["submission"]
        assert stored == ["Talk: ", {"media": "talk.wav"}, " Figure: ", {"image": "figure.png"}]
        loaded = RubricDataset.from_file(target).items[0].submission
        assert list(loaded) == ["Talk: ", Media(clip), " Figure: ", Image(figure)]

    def test_a_declared_type_is_written_and_read_back(self, tmp_path: Path) -> None:
        clip = tmp_path / "talk.bin"
        clip.write_bytes(WAV)
        dataset = self.dataset([Media(clip, media_type="audio/wav")])
        target = tmp_path / "data.json"
        dataset.to_file(target)
        stored = json.loads(target.read_text())["items"][0]["submission"]
        assert stored == [{"media": "talk.bin", "media_type": "audio/wav"}]
        (loaded,) = RubricDataset.from_file(target).items[0].submission
        assert loaded.media_type == "audio/wav" and loaded.kind == "audio"

    def test_media_held_as_bytes_are_saved_beside_the_file(self, tmp_path: Path) -> None:
        dataset = self.dataset([Media(PDF, media_type="application/pdf")])
        target = tmp_path / "data.json"
        dataset.to_file(target)
        stored = json.loads(target.read_text())["items"][0]["submission"][0]
        assert stored["media"].startswith("data_images/") and stored["media"].endswith(".pdf")
        assert (tmp_path / stored["media"]).read_bytes() == PDF
        assert RubricDataset.from_file(target).items[0].submission[0].kind == "pdf"

    def test_an_object_with_other_keys_is_not_media(self) -> None:
        text = json.dumps(
            {
                "prompt": "p",
                "rubric": [{"name": "c", "weight": 1.0, "requirement": "r"}],
                "items": [
                    {"submission": "s", "description": "d", "extra": {"media": "a.wav", "x": 1}}
                ],
            }
        )
        assert RubricDataset.from_json(text).items[0].submission == "s"


class TestTheAllExtra:
    def test_all_installs_every_other_extra(self) -> None:
        extras = tomllib.loads((REPO / "pyproject.toml").read_text())["project"][
            "optional-dependencies"
        ]
        named = {
            requirement.partition("[")[2].rstrip("]")
            for requirement in extras["all"]
            if requirement.startswith("autorubric[")
        }
        assert named == set(extras) - {"all"}
