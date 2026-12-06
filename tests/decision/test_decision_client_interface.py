"""The interface between ``CriterionGrader`` and a decision-model judge's client.

``_DecisionClient`` is what the grader needs of a client, whichever API serves the model:
pose the rubric, prepare the item's images, send one request, and read its answers, usage
and cost. ``DecisionModelClient`` is its System One implementation. These tests pin three
things:

- ``_question_spec`` describes each question in no API's own types, and says exactly what
  the System One question (``build_question``) sends.
- The grader grades through the interface alone: a client that implements it without the
  TypeSafe SDK's question, answer or response types grades an item end to end.
- ``DecisionModelClient`` implements the interface with the helpers it always used.

Nothing reaches the network (``conftest.py``).
"""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import PIL.Image as pil_image
import pytest

from autorubric import (
    Criterion,
    CriterionOption,
    CriterionVerdict,
    DecisionModelConfig,
    Image,
    TokenUsage,
)
from autorubric.decision import (
    DecisionModelClient,
    _DecisionClient,
    _question_spec,
    build_question,
    build_questions,
    build_state,
    question_id,
)
from autorubric.graders import CriterionGrader
from autorubric.prompts import (
    CANNOT_ASSESS_DEFINITION,
    MET_DEFINITION,
    NEGATIVE_MET_DEFINITION,
    NEGATIVE_UNMET_DEFINITION,
    UNMET_DEFINITION,
)
from autorubric.types import CANONICAL_NA_OPTION

API_KEY = "ts-test-key-never-persisted-7f3c"
SUBMISSION = "Plants use light to turn water and carbon dioxide into sugar."

LIGHT = Criterion(name="light", weight=5.0, requirement="Mentions light")
MYTH = Criterion(name="myth", weight=-3.0, requirement="Claims plants eat soil")
CLARITY = Criterion(
    name="clarity",
    weight=2.0,
    requirement="How clear is the explanation?",
    scale_type="ordinal",
    options=[
        CriterionOption(label="Unclear", value=0.0),
        CriterionOption(label="Mostly clear", value=0.6),
        CriterionOption(label="Very clear", value=1.0),
    ],
)
TONE = Criterion(
    name="tone",
    weight=1.0,
    requirement="Which tone?",
    scale_type="nominal",
    options=[
        CriterionOption(label="Formal", value=1.0),
        CriterionOption(label="Casual", value=0.5),
        CriterionOption(label="NA", value=0.0, na=True),
    ],
)
RUBRIC = [LIGHT, MYTH, CLARITY]

IMAGE_CAPABILITIES = {
    "provider": "test",
    "images": True,
    "image_formats": ["png", "jpeg"],
    "min_side_px": 1,
    "max_side_px": 4096,
    "max_image_bytes": 1_000_000,
    "max_request_bytes": 2_000_000,
}


def dm(**overrides: Any) -> DecisionModelConfig:
    fields: dict[str, Any] = {"model": "jev-latest", "api_key": API_KEY, **overrides}
    return DecisionModelConfig(**fields)


def png(color: str = "red") -> bytes:
    buffer = io.BytesIO()
    pil_image.new("RGB", (32, 32), color).save(buffer, "PNG")
    return buffer.getvalue()


# =============================================================================
# The question spec
# =============================================================================

STATES = [
    build_state(SUBMISSION),
    build_state(SUBMISSION, query="Explain photosynthesis.", guidelines="Be strict."),
    build_state(SUBMISSION, reference_submission="Photosynthesis uses light."),
    build_state("<thinking>plan</thinking><output>Plants use light.</output>"),
]


class TestQuestionSpec:
    @pytest.mark.parametrize("binary_framing", ["noul", "noul_framed", "choice"])
    @pytest.mark.parametrize("ordinal_framing", ["choice", "score"])
    @pytest.mark.parametrize("criterion", [LIGHT, MYTH, CLARITY, TONE], ids=lambda c: c.name)
    @pytest.mark.parametrize("state", STATES, ids=["plain", "guided", "reference", "structured"])
    def test_the_spec_is_what_the_system_one_question_sends(
        self, binary_framing, ordinal_framing, criterion, state
    ):
        config = dm(binary_framing=binary_framing, ordinal_framing=ordinal_framing)
        spec = _question_spec(criterion, config, state)
        sent = build_question(criterion, config, state).model_dump(mode="json")
        # The System One question leaves out criteria it does not have; the spec says None.
        assert {**sent, "criteria": sent.get("criteria")} == spec

    def test_a_spec_is_plain_data(self):
        spec = _question_spec(CLARITY, dm(ordinal_framing="score"), STATES[0])
        assert type(spec) is dict
        assert spec == {
            "type": "score",
            "instructions": "How clear is the explanation?",
            "criteria": ["Unclear", "Mostly clear", "Very clear"],
        }

    def test_a_bare_noul_has_no_criteria(self):
        spec = _question_spec(LIGHT, dm(binary_framing="noul"), STATES[0])
        assert spec == {"type": "noul", "instructions": "Mentions light", "criteria": None}

    @pytest.mark.parametrize(
        ("criterion", "met", "unmet"),
        [
            (LIGHT, MET_DEFINITION, UNMET_DEFINITION),
            (MYTH, NEGATIVE_MET_DEFINITION, NEGATIVE_UNMET_DEFINITION),
        ],
        ids=["positive", "negative"],
    )
    def test_a_framed_noul_defines_both_outcomes(self, criterion, met, unmet):
        spec = _question_spec(criterion, dm(), STATES[0])
        assert spec["type"] == "noul"
        assert spec["criteria"] == {"true": met, "false": unmet}
        assert spec["instructions"].endswith("Criterion: " + criterion.requirement)

    def test_a_binary_choice_offers_the_three_verdicts_in_order(self):
        spec = _question_spec(LIGHT, dm(binary_framing="choice"), STATES[0])
        assert list(spec["criteria"].items()) == [
            ("MET", MET_DEFINITION),
            ("UNMET", UNMET_DEFINITION),
            ("CANNOT_ASSESS", CANNOT_ASSESS_DEFINITION),
        ]

    def test_a_multi_choice_spec_keeps_option_order_and_has_no_descriptions(self):
        spec = _question_spec(TONE, dm(), STATES[0])
        assert list(spec["criteria"].items()) == [("Formal", None), ("Casual", None), ("NA", None)]

    def test_a_criterion_no_question_expresses_raises_from_the_spec(self):
        one_level = CLARITY.model_copy(update={"options": CLARITY.options[:1]})
        with pytest.raises(ValueError, match="1 non-NA levels"):
            _question_spec(one_level, dm(ordinal_framing="score"), STATES[0])


# =============================================================================
# The grader grades through the interface alone
# =============================================================================


class ScriptedClient(_DecisionClient):
    """A client of an imaginary API with its own question, asset and response forms.

    Its questions are tuples, its assets byte strings and its response a plain dict, none
    of them a TypeSafe SDK type, so a grader that grades with it depends on nothing but
    ``_DecisionClient``.
    """

    def __init__(self, config: DecisionModelConfig, reply: dict[str, Any]) -> None:
        super().__init__(config)
        self.reply = reply
        self.unposable: set[int] = set()
        self.error: Exception | None = None
        self.cannot_send_images: Exception | None = None
        self.calls: list[str] = []
        self.requests: list[dict[str, Any]] = []

    @property
    def host(self) -> str | None:
        return "scripted.test"

    def pose(
        self, rubric: Sequence[Criterion], state: Mapping[str, object]
    ) -> tuple[dict[str, Any], dict[int, ValueError]]:
        self.calls.append("pose")
        questions: dict[str, Any] = {}
        errors: dict[int, ValueError] = {}
        for index, criterion in enumerate(rubric):
            if index in self.unposable:
                errors[index] = ValueError(f"cannot pose {criterion.name}")
            else:
                questions[question_id(index)] = ("question", criterion.requirement)
        return questions, errors

    def check_sends_images(self) -> None:
        self.calls.append("check_sends_images")
        if self.cannot_send_images is not None:
            raise self.cannot_send_images

    def prepare_assets(
        self, images: Mapping[str, Image], *, envelope: Mapping[str, Any]
    ) -> dict[str, Any]:
        self.calls.append("prepare_assets")
        self.envelope = envelope
        return {reference: image.read_bytes() for reference, image in images.items()}

    def assets_size(self, assets: Mapping[str, Any]) -> int:
        self.calls.append("assets_size")
        return sum(len(data) for data in assets.values())

    async def ask(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        assets: Mapping[str, Any] | None = None,
        envelope: Mapping[str, Any] | None = None,
    ) -> Any:
        self.calls.append("ask")
        self.requests.append(
            {"state": state, "questions": questions, "assets": assets, "envelope": envelope}
        )
        if self.error is not None:
            raise self.error
        return self.reply

    def answers(self, response: Any) -> Mapping[str, Any]:
        return {key: SimpleNamespace(**answer) for key, answer in response["answers"].items()}

    @staticmethod
    def token_usage(response: Any) -> TokenUsage:
        tokens = response["tokens"]
        return TokenUsage(prompt_tokens=tokens, completion_tokens=0, total_tokens=tokens)

    def completion_cost(self, response: Any) -> float | None:
        return response["tokens"] * 1e-6


REPLY = {
    "tokens": 500,
    "answers": {
        "c0": {"type": "noul", "noul": 0.9},
        "c1": {"type": "noul", "noul": 0.2},
        "c2": {
            "type": "choice",
            "choice": "Mostly clear",
            # The grader guarantees every multi-choice criterion an NA option, offered last.
            "probabilities": {
                "Unclear": 0.1,
                "Mostly clear": 0.7,
                "Very clear": 0.1,
                CANONICAL_NA_OPTION.label: 0.1,
            },
        },
    },
}


def scripted_grader(reply: dict[str, Any] = REPLY, **config: Any) -> tuple[Any, ScriptedClient]:
    """A grader whose one decision-model judge is served by a ``ScriptedClient``."""
    grader = CriterionGrader(judge_model_config=dm(**config))
    (judge_id,) = grader._decision_clients
    grader._decision_clients[judge_id].close()
    client = ScriptedClient(grader._decision_clients[judge_id].config, reply)
    grader._decision_clients[judge_id] = client
    return grader, client


class TestTheGraderUsesOnlyTheInterface:
    @pytest.mark.asyncio
    async def test_an_item_is_graded_from_the_clients_answers(self):
        grader, client = scripted_grader()
        report = await grader.grade(to_grade=SUBMISSION, rubric=RUBRIC)

        assert client.calls == ["pose", "ask"]
        light, myth, clarity = report.report
        assert light.final_verdict is CriterionVerdict.MET
        assert myth.final_verdict is CriterionVerdict.UNMET
        assert clarity.final_multi_choice_verdict.selected_label == "Mostly clear"
        assert light.votes[0].probabilities == {"MET": 0.9, "UNMET": pytest.approx(0.1)}
        assert light.votes[0].confidence == pytest.approx(0.8)
        assert light.votes[0].reason is None

    @pytest.mark.asyncio
    async def test_the_request_holds_the_state_and_the_clients_own_questions(self):
        grader, client = scripted_grader()
        await grader.grade(to_grade=SUBMISSION, rubric=RUBRIC, query="Explain photosynthesis.")

        (request,) = client.requests
        assert request["state"] == {"input": "Explain photosynthesis.", "submission": SUBMISSION}
        assert request["questions"] == {
            "c0": ("question", "Mentions light"),
            "c1": ("question", "Claims plants eat soil"),
            "c2": ("question", "How clear is the explanation?"),
        }
        assert request["assets"] is None and request["envelope"] is None

    @pytest.mark.asyncio
    async def test_usage_and_cost_are_the_clients_and_counted_once(self):
        grader, _ = scripted_grader()
        report = await grader.grade(to_grade=SUBMISSION, rubric=RUBRIC)
        assert report.token_usage == TokenUsage(
            prompt_tokens=500, completion_tokens=0, total_tokens=500
        )
        assert report.completion_cost == pytest.approx(500e-6)

    @pytest.mark.asyncio
    async def test_a_criterion_the_client_cannot_pose_fails_alone(self):
        grader, client = scripted_grader()
        client.unposable = {1}
        report = await grader.grade(to_grade=SUBMISSION, rubric=RUBRIC)

        assert set(client.requests[0]["questions"]) == {"c0", "c2"}
        light, myth, clarity = report.report
        assert light.final_verdict is CriterionVerdict.MET
        assert myth.votes[0].error is not None and "cannot pose myth" in myth.votes[0].error
        assert clarity.final_multi_choice_verdict.selected_label == "Mostly clear"

    @pytest.mark.asyncio
    async def test_no_request_is_made_when_nothing_can_be_posed(self):
        grader, client = scripted_grader()
        client.unposable = {0, 1, 2}
        report = await grader.grade(to_grade=SUBMISSION, rubric=RUBRIC)
        assert client.calls == ["pose"]
        assert report.score is None and report.error is not None

    @pytest.mark.asyncio
    async def test_a_failed_request_fails_every_criterion_posed(self):
        grader, client = scripted_grader()
        client.error = TimeoutError("the endpoint did not answer")
        report = await grader.grade(to_grade=SUBMISSION, rubric=RUBRIC)
        assert report.score is None
        assert report.error is not None and "did not answer" in report.error
        assert client.calls == ["pose", "ask"]  # asked once, never criterion by criterion

    @pytest.mark.asyncio
    async def test_an_answer_the_client_did_not_return_fails_its_criterion(self):
        reply = {"tokens": 10, "answers": {"c0": REPLY["answers"]["c0"]}}
        grader, _ = scripted_grader(reply)
        report = await grader.grade(to_grade=SUBMISSION, rubric=[LIGHT, MYTH])
        light, myth = report.report
        assert light.final_verdict is CriterionVerdict.MET
        assert "no answer" in myth.votes[0].error


class TestImagesGoThroughTheInterface:
    @pytest.mark.asyncio
    async def test_images_are_prepared_measured_and_sent_as_the_clients_assets(self):
        grader, client = scripted_grader(capabilities=IMAGE_CAPABILITIES)
        image = Image(png())
        await grader.grade(to_grade=[SUBMISSION, image], rubric=[LIGHT, MYTH, CLARITY])

        assert client.calls == [
            "check_sends_images",
            "pose",
            "prepare_assets",
            "assets_size",
            "ask",
        ]
        (request,) = client.requests
        reference = f"<image:{image.digest}>"
        assert request["assets"] == {reference: image.read_bytes()}
        envelope = dict(request["envelope"])
        assert {**envelope, "image_formats": list(envelope["image_formats"])} == IMAGE_CAPABILITIES
        assert client.envelope is request["envelope"]
        assert reference in request["state"]["submission"]

    @pytest.mark.asyncio
    async def test_a_client_that_cannot_send_images_is_refused_before_any_request(self):
        grader, client = scripted_grader(capabilities=IMAGE_CAPABILITIES)
        client.cannot_send_images = ImportError("this client sends no images")
        with pytest.raises(ImportError, match="sends no images"):
            await grader.grade(to_grade=[SUBMISSION, Image(png())], rubric=RUBRIC)
        assert client.calls == ["check_sends_images"]

    @pytest.mark.asyncio
    async def test_assets_over_the_request_limit_raise_and_nothing_is_sent(self):
        capabilities = {**IMAGE_CAPABILITIES, "max_image_bytes": 10, "max_request_bytes": 10}
        grader, client = scripted_grader(capabilities=capabilities)
        with pytest.raises(ValueError, match="over the 10-byte limit"):
            await grader.grade(to_grade=[SUBMISSION, Image(png())], rubric=RUBRIC)
        assert "ask" not in client.calls

    @pytest.mark.asyncio
    async def test_text_never_asks_whether_images_can_be_sent(self):
        grader, client = scripted_grader()
        client.cannot_send_images = ImportError("this client sends no images")
        await grader.grade(to_grade=SUBMISSION, rubric=RUBRIC)
        assert "check_sends_images" not in client.calls


# =============================================================================
# The System One client implements the interface
# =============================================================================


class TestSystemOneClient:
    def test_it_is_a_decision_client(self, tmp_path):
        with DecisionModelClient(dm(cache_dir=tmp_path)) as client:
            assert isinstance(client, _DecisionClient)

    def test_the_interface_cannot_be_instantiated_on_its_own(self):
        with pytest.raises(TypeError, match="abstract"):
            _DecisionClient(dm())  # type: ignore[abstract]

    def test_pose_builds_the_system_one_questions_of_its_config(self):
        config = dm(binary_framing="choice", ordinal_framing="score")
        state = build_state(SUBMISSION)
        with DecisionModelClient(config) as client:
            assert client.pose(RUBRIC, state) == build_questions(RUBRIC, config, state)

    @pytest.mark.asyncio
    async def test_ask_sends_one_system_one_request(self, fake_sdk, sdk_response):
        fake_sdk.response = sdk_response({"c0": {"type": "noul", "noul": 0.75}})
        state = build_state(SUBMISSION)
        with DecisionModelClient(dm()) as client:
            questions, _ = client.pose([LIGHT], state)
            response = await client.ask(state, questions)

            ((sent_state, sent_questions, extra),) = fake_sdk.calls
            assert sent_state == state and sent_questions == questions
            assert "assets" not in extra
            assert client.answers(response) is response.answers
            assert client.answers(response)["c0"].noul == 0.75
            assert client.token_usage(response) == TokenUsage(
                prompt_tokens=1234, completion_tokens=7, total_tokens=1241
            )

    def test_assets_size_is_the_fitted_bytes(self):
        images = {"<image:a>": Image(png("red")), "<image:b>": Image(png("blue"))}
        with DecisionModelClient(dm()) as client:
            assets = client.prepare_assets(images, envelope=IMAGE_CAPABILITIES)
            assert client.assets_size(assets) == sum(len(asset.data) for asset in assets.values())
            assert client.assets_size({}) == 0

    def test_check_sends_images_passes_with_an_sdk_that_has_images(self):
        with DecisionModelClient(dm()) as client:
            client.check_sends_images()

    def test_check_sends_images_refuses_an_sdk_without_images(self, monkeypatch):
        import typesafe_sdk

        with DecisionModelClient(dm()) as client:
            monkeypatch.delattr(typesafe_sdk, "Image")
            with pytest.raises(ImportError, match="0.7.5"):
                client.check_sends_images()

    def test_the_cache_is_opened_at_construction_only_when_enabled(self, tmp_path):
        with DecisionModelClient(dm(cache_dir=tmp_path / "off")) as client:
            assert client._cache is None
        assert not (tmp_path / "off").exists()
        with DecisionModelClient(dm(cache_dir=tmp_path / "on", cache_enabled=True)) as client:
            assert client._cache is not None
        assert client._cache is None  # closed on exit
