"""Decision-model clients of APIs other than TypeSafe's SDK.

OpenAI's, Gemini's and OpenRouter's Decisions APIs, a System One server (``systemone/``)
and a model run in this process (``backend=``): the request each sends, the answers, usage
and cost each reads, how each routes failures, and that ``CriterionGrader`` grades through
any of them. No test here reaches the network: every HTTP client is given an
``httpx.MockTransport``. The responses of ``recorded_providers.json`` are real ones,
recorded from each API.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import litellm
import PIL.Image as pil_image
import pytest

from autorubric import DecisionModelConfig, Image, LLMConfig, Media, Rubric
from autorubric import decision_providers as providers
from autorubric.decision import (
    DecisionModelClient,
    _provider,
    _split_model,
    answer_to_report,
    build_state,
)
from autorubric.decision_providers import (
    _GeminiClient,
    _HttpDecisionClient,
    _LocalDecisionClient,
    _OpenAIClient,
    _OpenRouterClient,
    _SystemOneServerClient,
    decision_client,
)
from autorubric.eval import _serialize_grader_config
from autorubric.graders import CriterionGrader, JudgeSpec
from autorubric.graders.criterion_grader import _is_judge_configuration_error
from autorubric.llm import (
    DecisionModelRequestError,
    _is_configuration_error,
    classify_grading_error,
)
from autorubric.prompts import (
    CANNOT_ASSESS_DEFINITION,
    MET_DEFINITION,
    NEGATIVE_MET_DEFINITION,
    NEGATIVE_UNMET_DEFINITION,
    UNMET_DEFINITION,
)
from autorubric.types import CANONICAL_NA_OPTION, Criterion, CriterionVerdict, TokenUsage

RECORDED = json.loads((Path(__file__).parent / "recorded_providers.json").read_text())

PROVIDER_ENV = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
)

HOSTED = {
    "openai": "openai/gpt-6-luna",
    "gemini": "gemini/gemini-decision-1",
    "openrouter": "openrouter/microsoft/microsoft-decision-1.1",
}
URLS = {
    "openai": "https://api.openai.com/v1/decisions",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/decisions",
    "openrouter": "https://openrouter.ai/api/alpha/decisions",
    "systemone": "http://models.test:8000/v1/systemone",
}
NA = CANONICAL_NA_OPTION.label


def config_for(provider: str, **kwargs: Any) -> DecisionModelConfig:
    if provider == "systemone":
        kwargs.setdefault("api_base", "http://models.test:8000")
        return DecisionModelConfig(model="systemone/acme/d1", **kwargs)
    return DecisionModelConfig(model=HOSTED[provider], **kwargs)


RUBRIC = Rubric.from_dict(
    [
        {"name": "evidence", "weight": 1.0, "requirement": "The essay cites evidence."},
        {"name": "flat", "weight": -1.0, "requirement": "The essay says the earth is flat."},
        {
            "name": "quality",
            "weight": 1.0,
            "requirement": "Quality of the argument.",
            "scale_type": "ordinal",
            "options": [
                {"label": "Poor", "value": 0.0},
                {"label": "Fair", "value": 0.5},
                {"label": "Good", "value": 1.0},
            ],
        },
        {
            "name": "topic",
            "weight": 1.0,
            "requirement": "Main topic.",
            "scale_type": "nominal",
            "options": [{"label": "work", "value": 1.0}, {"label": "sports", "value": 0.0}],
        },
    ]
)
ESSAY = "Remote work raises productivity; two studies are cited."


def png(width: int = 320, height: int = 300, color: str = "white") -> bytes:
    buffer = io.BytesIO()
    pil_image.new("RGB", (width, height), color).save(buffer, "PNG")
    return buffer.getvalue()


# ---------------------------------------------------------------------------------------
# A scripted endpoint behind httpx.MockTransport
# ---------------------------------------------------------------------------------------


def _system_one_answers(questions: dict[str, Any]) -> dict[str, Any]:
    """Valid System One answers to ``questions``: yes at 0.9, the first option at 0.8."""
    answers: dict[str, Any] = {}
    for qid, question in questions.items():
        if question["type"] == "noul":
            answers[qid] = {"type": "noul", "noul": 0.9}
        elif question["type"] == "choice":
            keys = list(question["criteria"])
            rest = 0.2 / (len(keys) - 1)
            answers[qid] = {
                "type": "choice",
                "choice": keys[0],
                "probabilities": {key: (0.8 if i == 0 else rest) for i, key in enumerate(keys)},
            }
        else:
            levels = len(question["criteria"])
            rest = 0.2 / (levels - 1)
            answers[qid] = {
                "type": "score",
                "score": float(levels - 1) * 0.8 + sum(rest * i for i in range(levels - 1)),
                "probabilities": {
                    str(i): (0.8 if i == levels - 1 else rest) for i in range(levels)
                },
            }
    return answers


def answer(provider: str, request: dict[str, Any]) -> dict[str, Any]:
    """A valid response of ``provider``'s API to ``request``, in its own schema."""
    if provider in ("systemone", "openrouter", "local"):
        usage: dict[str, Any] = {"input_tokens": 100, "output_tokens": 2}
        if provider == "openrouter":
            usage["cost"] = 4.2e-06
        return {"answers": _system_one_answers(request["questions"]), "usage": usage}
    if provider == "gemini":
        questions = {
            qid: {
                **question,
                "criteria": question.get("criteria")
                if question["type"] != "noul"
                else question.get("criteria"),
            }
            for qid, question in request["questions"].items()
        }
        return {
            "answers": _system_one_answers(questions),
            "usage": {
                "total_tokens": 100,
                "total_input_tokens": 100,
                "input_tokens_by_modality": [{"modality": "text", "tokens": 100}],
                "total_output_tokens": 0,
            },
        }
    answers = []
    for question in request["questions"]:
        name = question["name"]
        if question["type"] == "predicate":
            answers.append({"type": "predicate", "name": name, "probability": 0.9})
        elif question["type"] == "choice":
            values = [choice["value"] for choice in question["choices"]]
            rest = 0.2 / (len(values) - 1)
            answers.append(
                {
                    "type": "choice",
                    "name": name,
                    "choice": values[0],
                    "probabilities": [
                        {"value": value, "probability": 0.8 if i == 0 else rest}
                        for i, value in enumerate(values)
                    ],
                    "confidence": 0.7,
                }
            )
        else:
            labels = [level["label"] for level in question["levels"]]
            rest = 0.2 / (len(labels) - 1)
            answers.append(
                {
                    "type": "score",
                    "name": name,
                    "score": float(len(labels) - 1) * 0.8
                    + sum(rest * i for i in range(len(labels) - 1)),
                    "probabilities": [
                        {
                            "value": i,
                            "label": label,
                            "probability": 0.8 if i == len(labels) - 1 else rest,
                        }
                        for i, label in enumerate(labels)
                    ],
                }
            )
    return {
        "model": request["model"],
        "answers": answers,
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 0,
            "total_tokens": 100,
        },
    }


class Endpoint:
    """Records each request and answers it: by ``replies`` in order (the last one repeats),
    else with a valid response of the API the request was sent to."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[Any] = []

    def reply(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
        self.replies.append((status, body, headers or {}))

    def fail(self, error: Exception) -> None:
        self.replies.append(error)

    def body(self, index: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[index].content)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.replies:
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            if isinstance(reply, Exception):
                raise reply
            status, body, headers = reply
            return httpx.Response(status, json=body, headers=headers)
        provider = next(name for name, url in URLS.items() if str(request.url) == url)
        return httpx.Response(200, json=answer(provider, json.loads(request.content)))


@pytest.fixture(autouse=True)
def _provider_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """No provider key or URL from the developer's environment; test keys instead."""
    for name in PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> Endpoint:
    endpoint = Endpoint()
    monkeypatch.setattr(_HttpDecisionClient, "_transport", httpx.MockTransport(endpoint.handle))
    return endpoint


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The waits before retries, which are recorded instead of slept."""
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(providers, "_sleep", sleep)
    return slept


@pytest.fixture
def prices(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiteLLM's price map, reduced to the two entries the cost tests read."""
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            "gpt-6-luna": {
                "input_cost_per_token": 9e-07,
                "input_cost_per_token_decisions": 1e-07,
                "input_cost_per_token_above_272k_tokens_decisions": 2e-07,
                "cache_read_input_token_cost_decisions": 1e-08,
                "cache_creation_input_token_cost_decisions": 1.25e-07,
                "output_cost_per_token": 5e-07,
                "output_cost_per_token_decisions": 0.0,
            },
            "gemini/gemini-decision-1": {
                "input_cost_per_token": 1e-07,
                "output_cost_per_token": 0.0,
            },
        },
    )


def votes(criterion: Any) -> list[Any]:
    """A criterion report's votes, binary or multi-choice."""
    return criterion.votes or criterion.multi_choice_votes


def grade(
    grader: CriterionGrader, to_grade: Any = ESSAY, rubric: Rubric = RUBRIC, **kw: Any
) -> Any:
    return asyncio.run(rubric.grade(to_grade=to_grade, grader=grader, **kw))


# ---------------------------------------------------------------------------------------
# Which client a config names
# ---------------------------------------------------------------------------------------


class TestProviderSelection:
    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("jev-latest", ("typesafe", "jev-latest")),
            ("typesafe/jev-1.14.0", ("typesafe", "jev-1.14.0")),
            ("my-org/rubric-dm-7b", ("typesafe", "my-org/rubric-dm-7b")),
            ("typesafe/openai/x", ("typesafe", "openai/x")),
            ("openai/gpt-6-luna", ("openai", "gpt-6-luna")),
            ("gemini/gemini-decision-1", ("gemini", "gemini-decision-1")),
            (
                "openrouter/microsoft/microsoft-decision-1.1",
                ("openrouter", "microsoft/microsoft-decision-1.1"),
            ),
            ("systemone/LiquidAI/d1-omni-600M", ("systemone", "LiquidAI/d1-omni-600M")),
        ],
    )
    def test_a_known_prefix_names_the_provider(self, model: str, expected: tuple[str, str]) -> None:
        assert _split_model(model) == expected

    @pytest.mark.parametrize(
        ("provider", "client_type"),
        [
            ("openai", _OpenAIClient),
            ("gemini", _GeminiClient),
            ("openrouter", _OpenRouterClient),
            ("systemone", _SystemOneServerClient),
        ],
    )
    def test_the_prefix_selects_the_client(self, provider: str, client_type: type) -> None:
        client = decision_client(config_for(provider))
        assert type(client) is client_type
        assert client.provider == provider == _provider(client.config)

    def test_a_model_without_a_prefix_gets_the_typesafe_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test")
        for model in ("jev-latest", "typesafe/jev-latest", "my-org/rubric-dm-7b"):
            assert type(decision_client(DecisionModelConfig(model=model))) is DecisionModelClient

    def test_a_backend_selects_the_in_process_client(self) -> None:
        config = DecisionModelConfig(model="LiquidAI/d1-omni-600M", backend=lambda s, q: {})
        client = decision_client(config)
        assert type(client) is _LocalDecisionClient
        assert _provider(config) == "local" and client.host is None

    def test_the_grader_builds_each_judge_its_api_client(self) -> None:
        grader = CriterionGrader(
            judges=[JudgeSpec(config_for(p), p) for p in ("openai", "gemini", "openrouter")]
        )
        assert {jid: type(c) for jid, c in grader._decision_clients.items()} == {
            "openai": _OpenAIClient,
            "gemini": _GeminiClient,
            "openrouter": _OpenRouterClient,
        }


class TestConfigValidation:
    def test_a_system_one_server_needs_its_base_url(self) -> None:
        with pytest.raises(ValueError, match="api_base must give its base URL"):
            DecisionModelConfig(model="systemone/acme/d1")

    def test_a_provider_prefix_needs_a_model(self) -> None:
        with pytest.raises(ValueError, match="names no model after its provider prefix"):
            DecisionModelConfig(model="openai/")

    def test_a_backend_must_be_callable(self) -> None:
        with pytest.raises(ValueError, match="backend must be a callable"):
            DecisionModelConfig(model="d1", backend="not callable")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("kwargs", "named"),
        [
            ({"api_base": "http://localhost:8000"}, "api_base"),
            ({"api_key": "k"}, "api_key"),
            ({"extra_headers": {"X-A": "b"}}, "extra_headers"),
        ],
    )
    def test_a_backend_takes_no_endpoint_settings(self, kwargs: dict[str, Any], named: str) -> None:
        with pytest.raises(ValueError, match=f"cannot be combined with {named}"):
            DecisionModelConfig(model="d1", backend=lambda s, q: {}, **kwargs)

    def test_a_backend_takes_no_provider_prefix(self) -> None:
        with pytest.raises(ValueError, match='"openai/" provider prefix'):
            DecisionModelConfig(model="openai/gpt-6-luna", backend=lambda s, q: {})

    def test_the_backend_is_not_part_of_config_equality(self) -> None:
        assert DecisionModelConfig(model="d1", backend=len) == DecisionModelConfig(
            model="d1", backend=print
        )


# ---------------------------------------------------------------------------------------
# Credentials, base URLs and headers
# ---------------------------------------------------------------------------------------


class TestCredentials:
    @pytest.mark.parametrize(
        ("provider", "env"),
        [
            ("openai", "OPENAI_API_KEY"),
            ("gemini", "GEMINI_API_KEY or GOOGLE_API_KEY"),
            ("openrouter", "OPENROUTER_API_KEY"),
        ],
    )
    def test_a_missing_key_fails_the_graders_construction(
        self, provider: str, env: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in PROVIDER_ENV:
            monkeypatch.delenv(name, raising=False)
        with pytest.raises(ValueError, match="No API key for decision model") as raised:
            CriterionGrader(judge_model_config=config_for(provider))
        assert env in str(raised.value)

    def test_gemini_reads_google_api_key_when_gemini_api_key_is_unset(
        self, endpoint: Endpoint, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY")
        monkeypatch.setenv("GOOGLE_API_KEY", "from-google\n")
        grade(CriterionGrader(judge_model_config=config_for("gemini")))
        assert endpoint.requests[0].headers["x-goog-api-key"] == "from-google"
        assert "authorization" not in endpoint.requests[0].headers

    @pytest.mark.parametrize("provider", ["openai", "openrouter"])
    def test_the_key_is_sent_as_a_bearer_token(self, provider: str, endpoint: Endpoint) -> None:
        grade(CriterionGrader(judge_model_config=config_for(provider, api_key=" explicit-key ")))
        assert endpoint.requests[0].headers["authorization"] == "Bearer explicit-key"

    def test_a_key_with_a_line_break_is_refused_without_repeating_it(self) -> None:
        with pytest.raises(ValueError, match="printable ASCII") as raised:
            decision_client(config_for("openai", api_key="sk-secret\nvalue"))
        assert "sk-secret" not in str(raised.value)

    def test_a_system_one_server_needs_no_key_and_sends_one_when_given(
        self, endpoint: Endpoint
    ) -> None:
        grade(CriterionGrader(judge_model_config=config_for("systemone")))
        assert "authorization" not in endpoint.requests[0].headers
        grade(CriterionGrader(judge_model_config=config_for("systemone", api_key="hf_x")))
        assert endpoint.requests[1].headers["authorization"] == "Bearer hf_x"


class TestBaseUrlsAndHeaders:
    @pytest.mark.parametrize("provider", ["openai", "gemini", "openrouter", "systemone"])
    def test_requests_go_to_the_apis_endpoint(self, provider: str, endpoint: Endpoint) -> None:
        grader = CriterionGrader(judge_model_config=config_for(provider))
        grade(grader)
        assert str(endpoint.requests[0].url) == URLS[provider]
        assert endpoint.requests[0].method == "POST"
        assert endpoint.requests[0].headers["content-type"] == "application/json"

    def test_api_base_replaces_the_default(self, endpoint: Endpoint) -> None:
        endpoint.reply(200, answer("openai", {"model": "m", "questions": []}))
        client = decision_client(config_for("openai", api_base="https://proxy.test/v1/"))
        assert client.base_url == "https://proxy.test/v1" and client.host == "proxy.test"

    def test_openai_reads_openai_base_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.test:8443/v1")
        assert decision_client(config_for("openai")).host == "gateway.test:8443"

    @pytest.mark.parametrize(
        "url", ["localhost:8000", "http://user:pw@host", "http://host?x=1", "http://ho st"]
    )
    def test_an_unusable_base_url_fails_construction(self, url: str) -> None:
        with pytest.raises(ValueError, match="api_base"):
            decision_client(DecisionModelConfig(model="systemone/m", api_base=url))

    def test_extra_headers_are_sent(self, endpoint: Endpoint) -> None:
        config = config_for("openrouter", extra_headers={"HTTP-Referer": "https://app.test"})
        grade(CriterionGrader(judge_model_config=config))
        assert endpoint.requests[0].headers["http-referer"] == "https://app.test"

    @pytest.mark.parametrize(
        ("provider", "header"),
        [("openai", "Authorization"), ("gemini", "X-Goog-Api-Key"), ("openai", "content-type")],
    )
    def test_a_header_the_client_sets_cannot_be_given(self, provider: str, header: str) -> None:
        with pytest.raises(ValueError, match="sets that header itself"):
            decision_client(config_for(provider, extra_headers={header: "x"}))

    def test_an_unsendable_header_is_refused_without_its_value(self) -> None:
        with pytest.raises(ValueError, match="not a header HTTP can send") as raised:
            decision_client(config_for("openai", extra_headers={"X-Token": "secret\n"}))
        assert "secret" not in str(raised.value)


# ---------------------------------------------------------------------------------------
# The request each API is sent
# ---------------------------------------------------------------------------------------

FRAMED = (
    "Determine whether this criterion is satisfied by the `submission`. "
    "Criterion: The essay cites evidence."
)


class TestSystemOneShapedRequests:
    @pytest.mark.parametrize("provider", ["openrouter", "systemone"])
    def test_the_body_is_the_system_one_schema(self, provider: str, endpoint: Endpoint) -> None:
        grade(CriterionGrader(judge_model_config=config_for(provider)), query="Write an essay.")
        body = endpoint.body()
        assert list(body) == ["model", "state", "questions"]
        assert body["model"] == _split_model(config_for(provider).model)[1]
        assert body["state"] == {"input": "Write an essay.", "submission": ESSAY}
        assert body["questions"] == {
            "c0": {
                "type": "noul",
                "instructions": FRAMED,
                "criteria": {"true": MET_DEFINITION, "false": UNMET_DEFINITION},
            },
            "c1": {
                "type": "noul",
                "instructions": FRAMED.replace(
                    "The essay cites evidence.", "The essay says the earth is flat."
                ),
                "criteria": {"true": NEGATIVE_MET_DEFINITION, "false": NEGATIVE_UNMET_DEFINITION},
            },
            "c2": {
                "type": "choice",
                "instructions": "Quality of the argument.",
                "criteria": {"Poor": None, "Fair": None, "Good": None, NA: None},
            },
            "c3": {
                "type": "choice",
                "instructions": "Main topic.",
                "criteria": {"work": None, "sports": None, NA: None},
            },
        }

    def test_a_bare_noul_sends_no_criteria_and_a_score_sends_its_levels(
        self, endpoint: Endpoint
    ) -> None:
        config = config_for("openrouter", binary_framing="noul", ordinal_framing="score")
        grade(CriterionGrader(judge_model_config=config))
        questions = endpoint.body()["questions"]
        assert questions["c0"] == {"type": "noul", "instructions": "The essay cites evidence."}
        assert questions["c2"] == {
            "type": "score",
            "instructions": "Quality of the argument.",
            "criteria": ["Poor", "Fair", "Good"],
        }


class TestOpenAIRequests:
    def test_the_state_is_one_json_part_and_questions_are_a_named_list(
        self, endpoint: Endpoint
    ) -> None:
        grade(CriterionGrader(judge_model_config=config_for("openai")))
        body = endpoint.body()
        assert list(body) == ["model", "input", "questions"]
        assert body["model"] == "gpt-6-luna"
        assert body["input"] == [
            {"role": "user", "content": [{"type": "input_json", "data": {"submission": ESSAY}}]}
        ]
        assert [(q["type"], q["name"]) for q in body["questions"]] == [
            ("predicate", "c0"),
            ("predicate", "c1"),
            ("choice", "c2"),
            ("choice", "c3"),
        ]

    def test_a_framed_predicate_states_the_outcomes_in_its_instructions(
        self, endpoint: Endpoint
    ) -> None:
        grade(CriterionGrader(judge_model_config=config_for("openai")))
        positive, negative = endpoint.body()["questions"][:2]
        assert positive == {
            "type": "predicate",
            "name": "c0",
            "instructions": (
                "Determine whether this criterion is satisfied by the `submission`. "
                f"Answer true if: {MET_DEFINITION}. Answer false if: {UNMET_DEFINITION}. "
                "Criterion: The essay cites evidence."
            ),
        }
        assert f"Answer true if: {NEGATIVE_MET_DEFINITION}." in negative["instructions"]
        assert negative["instructions"].endswith("Criterion: The essay says the earth is flat.")

    def test_a_bare_predicate_is_the_requirement_alone(self, endpoint: Endpoint) -> None:
        grade(CriterionGrader(judge_model_config=config_for("openai", binary_framing="noul")))
        assert endpoint.body()["questions"][0] == {
            "type": "predicate",
            "name": "c0",
            "instructions": "The essay cites evidence.",
        }

    def test_choices_carry_descriptions_only_when_they_have_one(self, endpoint: Endpoint) -> None:
        config = config_for("openai", binary_framing="choice", ordinal_framing="score")
        grade(CriterionGrader(judge_model_config=config))
        binary, _, ordinal, nominal = endpoint.body()["questions"]
        assert binary["type"] == "choice" and binary["instructions"] == FRAMED
        assert binary["choices"] == [
            {"value": "MET", "description": MET_DEFINITION},
            {"value": "UNMET", "description": UNMET_DEFINITION},
            {"value": "CANNOT_ASSESS", "description": CANNOT_ASSESS_DEFINITION},
        ]
        assert ordinal == {
            "type": "score",
            "name": "c2",
            "instructions": "Quality of the argument.",
            "levels": [{"label": "Poor"}, {"label": "Fair"}, {"label": "Good"}],
        }
        assert nominal["choices"] == [{"value": "work"}, {"value": "sports"}, {"value": NA}]


class TestGeminiRequests:
    def test_gemini_decision_2_is_sent_media_without_declared_capabilities(
        self, endpoint: Endpoint
    ) -> None:
        clip = Media(b"ID3 not really an mp3", media_type="audio/mpeg")
        config = DecisionModelConfig(model="gemini/gemini-decision-2")
        grade(CriterionGrader(judge_model_config=config), ["Spoken answer: ", clip])
        body = endpoint.body()
        assert body["model"] == "gemini-decision-2"
        assert body["input"][2] == {
            "type": "audio",
            "data": base64.b64encode(b"ID3 not really an mp3").decode(),
            "mime_type": "audio/mpeg",
        }

    def test_the_input_is_the_state_as_json_text_and_questions_are_a_map(
        self, endpoint: Endpoint
    ) -> None:
        grade(CriterionGrader(judge_model_config=config_for("gemini")), query="Écris.")
        body = endpoint.body()
        assert list(body) == ["model", "input", "questions"]
        assert body["model"] == "gemini-decision-1"
        assert body["input"] == json.dumps(
            {"input": "Écris.", "submission": ESSAY}, ensure_ascii=False
        )
        assert body["questions"]["c0"] == {
            "type": "noul",
            "instructions": FRAMED,
            "criteria": {"true_description": MET_DEFINITION, "false_description": UNMET_DEFINITION},
        }
        assert body["questions"]["c3"] == {
            "type": "choice",
            "instructions": "Main topic.",
            "criteria": {"work": "", "sports": "", NA: ""},
        }

    def test_a_bare_noul_sends_no_criteria_and_a_score_a_list(self, endpoint: Endpoint) -> None:
        config = config_for("gemini", binary_framing="noul", ordinal_framing="score")
        grade(CriterionGrader(judge_model_config=config))
        questions = endpoint.body()["questions"]
        assert questions["c0"] == {"type": "noul", "instructions": "The essay cites evidence."}
        assert questions["c2"]["criteria"] == ["Poor", "Fair", "Good"]


# ---------------------------------------------------------------------------------------
# Limits each API sets on questions
# ---------------------------------------------------------------------------------------


def _scale(levels: int) -> Criterion:
    return Criterion(
        name="scale",
        weight=1.0,
        requirement="Rate it.",
        scale_type="ordinal",
        options=[{"label": f"L{i}", "value": i / (levels - 1)} for i in range(levels)],
    )


class TestQuestionLimits:
    def test_gemini_takes_a_score_of_more_than_ten_levels(self, endpoint: Endpoint) -> None:
        rubric = Rubric([_scale(12)])
        config = config_for("gemini", ordinal_framing="score")
        report = grade(
            CriterionGrader(judge_model_config=config, auto_na_option=False), rubric=rubric
        )
        assert len(endpoint.body()["questions"]["c0"]["criteria"]) == 12
        assert report.error is None
        assert (
            report.report[0].final_multi_choice_verdict.selected_label == "L10"
        )  # the expected level, 9.8, snapped

    @pytest.mark.parametrize("provider", ["openai", "openrouter", "systemone"])
    def test_other_apis_fail_such_a_criterion_alone(
        self, provider: str, endpoint: Endpoint
    ) -> None:
        rubric = Rubric([_scale(12), Criterion(name="b", weight=1.0, requirement="It is true.")])
        config = config_for(provider, ordinal_framing="score")
        report = grade(
            CriterionGrader(judge_model_config=config, auto_na_option=False), rubric=rubric
        )
        assert "12 non-NA levels" in votes(report.report[0])[0].error
        assert report.report[1].final_verdict is CriterionVerdict.MET
        assert len(endpoint.requests) == 1

    def test_gemini_refuses_a_choice_option_over_128_characters(self, endpoint: Endpoint) -> None:
        long = "x" * 129
        rubric = Rubric(
            [
                Criterion(
                    name="long",
                    weight=1.0,
                    requirement="Pick.",
                    scale_type="nominal",
                    options=[{"label": long, "value": 1.0}, {"label": "b", "value": 0.0}],
                ),
                Criterion(name="b", weight=1.0, requirement="It is true."),
            ]
        )
        report = grade(CriterionGrader(judge_model_config=config_for("gemini")), rubric=rubric)
        assert "at most 128 characters" in votes(report.report[0])[0].error
        assert list(endpoint.body()["questions"]) == ["c1"]

    def test_a_rubric_over_the_apis_question_limit_sends_nothing(
        self, endpoint: Endpoint, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_OpenAIClient, "max_questions", 3)
        report = grade(CriterionGrader(judge_model_config=config_for("openai")))
        assert endpoint.requests == []
        assert report.score is None
        assert "holds at most 3" in report.error

    def test_the_documented_limits(self) -> None:
        assert _OpenAIClient.max_questions == 400 and _GeminiClient.max_questions == 1000
        assert _OpenRouterClient.max_questions is None


# ---------------------------------------------------------------------------------------
# Answers, from each API's real responses
# ---------------------------------------------------------------------------------------

BINARY = Criterion(name="evidence", weight=1.0, requirement="The essay cites evidence.")
CONCLUSION = Criterion(name="conclusion", weight=1.0, requirement="Is there a conclusion?")
EVIDENCE_QUALITY = Criterion(
    name="quality",
    weight=1.0,
    requirement="Quality of evidence.",
    scale_type="ordinal",
    options=[
        {"label": "Poor", "value": 0.0},
        {"label": "Fair", "value": 0.33},
        {"label": "Good", "value": 0.67},
        {"label": "Excellent", "value": 1.0},
    ],
)


class TestRecordedAnswers:
    """Each API's recorded response to one request of three questions: a yes/no question
    (c0), a choice among the binary verdicts (c1) and a four-level score (c2)."""

    @pytest.mark.parametrize("provider", ["openai", "gemini", "openrouter"])
    def test_every_kind_of_answer_maps_to_its_report(self, provider: str) -> None:
        body = RECORDED[f"{provider}_ok"]["body"]
        noul = config_for(provider, binary_framing="noul")
        choice = config_for(provider, binary_framing="choice", ordinal_framing="score")
        answers = decision_client(noul).answers(body)

        yes = answer_to_report(BINARY, 0, answers, noul)
        assert yes.verdict is CriterionVerdict.MET
        assert yes.probabilities["MET"] == pytest.approx(1 - yes.probabilities["UNMET"])
        assert yes.probabilities["MET"] > 0.9 and yes.reason is None

        verdict = answer_to_report(CONCLUSION, 1, answers, choice)
        assert verdict.verdict is CriterionVerdict.UNMET
        assert set(verdict.probabilities) == {"MET", "UNMET", "CANNOT_ASSESS"}
        assert verdict.probabilities["UNMET"] > 0.9

        score = answer_to_report(EVIDENCE_QUALITY, 2, answers, choice)
        assert set(score.probabilities) == {"0", "1", "2", "3"}
        assert sum(score.probabilities.values()) == pytest.approx(1.0, abs=0.02)
        expected = round(sum(int(level) * p for level, p in score.probabilities.items()))
        assert score.multi_choice_verdict.selected_index == expected
        assert 0.0 <= score.confidence <= 1.0

    def test_the_vendors_own_confidence_is_not_used(self) -> None:
        body = RECORDED["openai_ok"]["body"]
        choice = config_for("openai", binary_framing="choice", ordinal_framing="score")
        score = answer_to_report(EVIDENCE_QUALITY, 2, decision_client(choice).answers(body), choice)
        # OpenAI reports 0.69 for its most probable level; the snapped level is level 0,
        # whose support over four outcomes is (4 * 0.7 - 1) / 3.
        assert score.confidence == pytest.approx((4 * 0.7 - 1) / 3)

    def test_a_refusal_fails_its_criterion_alone(self, endpoint: Endpoint) -> None:
        body = answer("openai", {"model": "gpt-6-luna", "questions": []})
        body["answers"] = [
            {"type": "refusal", "name": "c0"},
            {"type": "predicate", "name": "c1", "probability": 0.1},
        ]
        endpoint.reply(200, body)
        rubric = Rubric(RUBRIC.rubric[:2])
        report = grade(CriterionGrader(judge_model_config=config_for("openai")), rubric=rubric)
        assert "expected a noul answer, got 'refusal'" in votes(report.report[0])[0].error
        assert report.report[0].final_verdict is CriterionVerdict.CANNOT_ASSESS
        assert report.report[1].final_verdict is CriterionVerdict.UNMET

    @pytest.mark.parametrize("provider", ["openai", "gemini", "openrouter", "systemone"])
    def test_a_response_without_answers_is_a_parse_failure(
        self, provider: str, endpoint: Endpoint
    ) -> None:
        endpoint.reply(200, {"usage": {}})
        report = grade(CriterionGrader(judge_model_config=config_for(provider)))
        assert report.score is None
        assert "has no answers" in report.error


# ---------------------------------------------------------------------------------------
# Usage and cost
# ---------------------------------------------------------------------------------------


class TestUsageAndCost:
    def test_openai_usage_and_cost_from_litellms_decisions_prices(self, prices: None) -> None:
        client = decision_client(config_for("openai"))
        body = RECORDED["openai_ok"]["body"]
        assert client.token_usage(body) == TokenUsage(
            prompt_tokens=402, completion_tokens=0, total_tokens=402
        )
        assert client.completion_cost(body) == pytest.approx(402 * 1e-07)

    def test_openai_cached_tokens_are_priced_at_their_own_rates(self, prices: None) -> None:
        client = decision_client(config_for("openai"))
        body = {
            "answers": [],
            "usage": {
                "input_tokens": 7354,
                "input_tokens_details": {"cached_tokens": 7000, "cache_write_tokens": 204},
                "output_tokens": 0,
            },
        }
        usage = client.token_usage(body)
        assert (usage.prompt_tokens, usage.cache_read_input_tokens) == (7354, 7000)
        assert usage.cache_creation_input_tokens == 204
        assert client.completion_cost(body) == pytest.approx(
            150 * 1e-07 + 7000 * 1e-08 + 204 * 1.25e-07
        )

    def test_openai_large_requests_use_the_higher_tier(self, prices: None) -> None:
        client = decision_client(config_for("openai"))
        body = {"answers": [], "usage": {"input_tokens": 300_000, "output_tokens": 0}}
        assert client.completion_cost(body) == pytest.approx(300_000 * 2e-07)

    def test_gemini_usage_by_modality_and_cost(self, prices: None) -> None:
        client = decision_client(config_for("gemini"))
        body = {
            "answers": {},
            "usage": {
                "total_tokens": 2582,
                "total_input_tokens": 2582,
                "input_tokens_by_modality": [
                    {"modality": "TEXT", "tokens": 406},
                    {"modality": "image", "tokens": 2176},
                ],
                "total_output_tokens": 0,
            },
        }
        usage = client.token_usage(body)
        assert usage.prompt_tokens == usage.total_tokens == 2582
        assert usage.input_tokens_by_modality == {"text": 406, "image": 2176}
        assert client.completion_cost(body) == pytest.approx(2582 * 1e-07)
        recorded = client.token_usage(RECORDED["gemini_ok"]["body"])
        assert recorded.prompt_tokens == 247
        assert recorded.input_tokens_by_modality == {"text": 247}

    def test_openrouter_reports_its_own_cost(self) -> None:
        client = decision_client(config_for("openrouter"))
        body = RECORDED["openrouter_ok"]["body"]
        assert client.token_usage(body) == TokenUsage(
            prompt_tokens=126, completion_tokens=3, total_tokens=129
        )
        assert client.completion_cost(body) == pytest.approx(5.292e-06)

    @pytest.mark.parametrize("provider", ["openai", "gemini", "openrouter", "systemone"])
    def test_a_configured_price_replaces_every_other(self, provider: str, prices: None) -> None:
        client = decision_client(config_for(provider, input_cost_per_token=1e-06))
        body = (
            RECORDED[f"{provider}_ok"]["body"]
            if provider != "systemone"
            else {
                "answers": {},
                "usage": {"input_tokens": 50, "output_tokens": 0},
            }
        )
        assert client.completion_cost(body) == pytest.approx(
            client.token_usage(body).prompt_tokens * 1e-06
        )

    @pytest.mark.parametrize("provider", ["openai", "gemini"])
    def test_a_model_litellm_does_not_price_has_no_cost(
        self, provider: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "model_cost", {})
        client = decision_client(config_for(provider))
        assert client.completion_cost(RECORDED[f"{provider}_ok"]["body"]) is None

    def test_a_self_served_model_has_no_cost_without_a_price(self) -> None:
        client = decision_client(config_for("systemone"))
        body = {"answers": {}, "usage": {"input_tokens": 50, "output_tokens": 0}}
        assert client.token_usage(body).total_tokens == 50
        assert client.completion_cost(body) is None

    def test_the_grade_reports_the_requests_usage_and_cost_once(
        self, endpoint: Endpoint, prices: None
    ) -> None:
        report = grade(CriterionGrader(judge_model_config=config_for("gemini")))
        assert report.token_usage.prompt_tokens == 100
        assert report.token_usage.input_tokens_by_modality == {"text": 100}
        assert report.completion_cost == pytest.approx(100 * 1e-07)

    def test_usage_by_modality_adds_by_modality(self) -> None:
        a = TokenUsage(
            prompt_tokens=3, total_tokens=3, input_tokens_by_modality={"text": 1, "image": 2}
        )
        b = TokenUsage(prompt_tokens=5, total_tokens=5, input_tokens_by_modality={"text": 5})
        assert (a + b).input_tokens_by_modality == {"text": 6, "image": 2}
        assert (a + TokenUsage()).input_tokens_by_modality == {"text": 1, "image": 2}
        assert (TokenUsage() + TokenUsage()).input_tokens_by_modality is None


# ---------------------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------------------


class TestConfigurationErrorsRaise:
    @pytest.mark.parametrize(
        "recorded",
        [
            "openai_bad_key",
            "openai_bad_model",
            "gemini_bad_key",
            "gemini_bad_model",
            "openrouter_bad_key",
            "openrouter_bad_model",
        ],
    )
    def test_a_recorded_configuration_error_raises_from_the_grade(
        self, recorded: str, endpoint: Endpoint, waits: list[float]
    ) -> None:
        provider = recorded.partition("_")[0]
        endpoint.reply(RECORDED[recorded]["status"], RECORDED[recorded]["body"])
        grader = CriterionGrader(judge_model_config=config_for(provider))
        with pytest.raises(ValueError) as raised:
            grade(grader)
        cause = raised.value.__cause__
        assert isinstance(cause, DecisionModelRequestError) and cause.configuration
        assert cause.status == RECORDED[recorded]["status"]
        assert _is_configuration_error(cause) and _is_judge_configuration_error(raised.value)
        assert len(endpoint.requests) == 1 and waits == []

    @pytest.mark.parametrize("status", [401, 402, 403, 404])
    def test_these_statuses_are_configuration_errors(self, status: int, endpoint: Endpoint) -> None:
        endpoint.reply(status, {"error": {"message": "no"}})
        with pytest.raises(ValueError):
            grade(CriterionGrader(judge_model_config=config_for("systemone")))

    def test_openai_out_of_quota_is_a_configuration_error_not_retried(
        self, endpoint: Endpoint, waits: list[float]
    ) -> None:
        endpoint.reply(429, {"error": {"message": "quota", "code": "insufficient_quota"}})
        with pytest.raises(ValueError):
            grade(CriterionGrader(judge_model_config=config_for("openai")))
        assert len(endpoint.requests) == 1 and waits == []

    def test_openrouters_403_is_about_the_item(self, endpoint: Endpoint) -> None:
        endpoint.reply(403, {"error": {"message": "flagged by moderation", "code": 403}})
        report = grade(CriterionGrader(judge_model_config=config_for("openrouter")))
        assert report.score is None and "HTTP 403" in report.error


class TestItemFailuresAbstain:
    @pytest.mark.parametrize(
        "recorded", ["openai_bad_request", "gemini_bad_request", "openrouter_bad_request"]
    )
    def test_a_recorded_bad_request_fails_the_item_as_parse(
        self, recorded: str, endpoint: Endpoint
    ) -> None:
        provider = recorded.partition("_")[0]
        endpoint.reply(RECORDED[recorded]["status"], RECORDED[recorded]["body"])
        report = grade(CriterionGrader(judge_model_config=config_for(provider)))
        assert report.score is None
        assert "HTTP 400" in report.error
        assert all(c.final_verdict is CriterionVerdict.CANNOT_ASSESS for c in report.report[:2])

    @pytest.mark.parametrize(
        ("status", "category"), [(400, "parse"), (413, "parse"), (422, "parse")]
    )
    def test_a_refused_request_is_a_parse_failure(self, status: int, category: str) -> None:
        client = decision_client(config_for("gemini"))
        error = client._status_error(httpx.Response(status, json={"error": {"message": "x"}}))
        assert classify_grading_error(error) == category and not _is_configuration_error(error)

    def test_a_safety_block_abstains(self, endpoint: Endpoint) -> None:
        endpoint.reply(400, {"error": {"message": "Blocked for safety.", "code": "safety"}})
        report = grade(CriterionGrader(judge_model_config=config_for("gemini")))
        assert report.score is None and "Blocked for safety." in report.error

    def test_an_answer_that_is_not_json_is_a_parse_failure(self, endpoint: Endpoint) -> None:
        endpoint.reply(200, "<html>gateway</html>")
        report = grade(CriterionGrader(judge_model_config=config_for("openai")))
        assert "something other than a JSON object" in report.error


class TestRetries:
    @pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
    def test_a_transient_status_is_retried(
        self, status: int, endpoint: Endpoint, waits: list[float]
    ) -> None:
        endpoint.reply(status, {"error": {"message": "busy"}})
        endpoint.reply(200, answer("systemone", {"questions": {}}))
        client = decision_client(config_for("systemone"))
        asyncio.run(client.ask({"submission": "x"}, {}))
        assert len(endpoint.requests) == 2 and waits == [0.5]

    def test_retry_after_sets_the_wait(self, endpoint: Endpoint, waits: list[float]) -> None:
        endpoint.reply(429, {"error": {"message": "slow"}}, {"Retry-After": "7"})
        endpoint.reply(200, answer("systemone", {"questions": {}}))
        asyncio.run(decision_client(config_for("systemone")).ask({"submission": "x"}, {}))
        assert waits == [7.0]

    def test_a_retry_after_past_the_budget_fails_at_once(
        self, endpoint: Endpoint, waits: list[float]
    ) -> None:
        endpoint.reply(429, {"error": {"message": "slow"}}, {"Retry-After": "100000"})
        client = decision_client(config_for("systemone", timeout=1.0, max_retries=3))
        with pytest.raises(DecisionModelRequestError) as raised:
            asyncio.run(client.ask({"submission": "x"}, {}))
        assert raised.value.status == 429 and not raised.value.configuration
        assert classify_grading_error(raised.value) == "infrastructure"
        assert len(endpoint.requests) == 1 and waits == []

    def test_attempts_stop_at_max_retries_with_exponential_backoff(
        self, endpoint: Endpoint, waits: list[float]
    ) -> None:
        endpoint.reply(503, {"error": {"message": "down"}})
        client = decision_client(config_for("systemone", max_retries=4))
        with pytest.raises(DecisionModelRequestError):
            asyncio.run(client.ask({"submission": "x"}, {}))
        assert len(endpoint.requests) == 4 and waits == [0.5, 1.0, 2.0]

    def test_a_connection_failure_is_retried_then_infrastructure(
        self, endpoint: Endpoint, waits: list[float]
    ) -> None:
        endpoint.fail(httpx.ConnectError("refused"))
        report = grade(CriterionGrader(judge_model_config=config_for("openai", max_retries=2)))
        assert len(endpoint.requests) == 2 and waits == [0.5]
        assert report.score is None and "ConnectError" in report.error

    def test_a_timeout_then_success(self, endpoint: Endpoint, waits: list[float]) -> None:
        endpoint.fail(httpx.ReadTimeout("slow"))
        endpoint.reply(200, answer("systemone", {"questions": {}}))
        asyncio.run(decision_client(config_for("systemone")).ask({"submission": "x"}, {}))
        assert len(endpoint.requests) == 2

    def test_an_error_never_shows_the_key(self, endpoint: Endpoint) -> None:
        endpoint.reply(500, {"error": {"message": "boom"}})
        client = decision_client(config_for("openai", api_key="sk-very-secret", max_retries=1))
        with pytest.raises(DecisionModelRequestError) as raised:
            asyncio.run(client.ask({"submission": "x"}, {}))
        assert "sk-very-secret" not in str(raised.value)
        assert "The OpenAI Decisions API answered HTTP 500" in str(raised.value)


# ---------------------------------------------------------------------------------------
# Grading end to end, the cache and the manifest
# ---------------------------------------------------------------------------------------


class TestGrading:
    @pytest.mark.parametrize("provider", ["openai", "gemini", "openrouter", "systemone"])
    @pytest.mark.parametrize(
        "framing",
        [{}, {"binary_framing": "noul"}, {"binary_framing": "choice", "ordinal_framing": "score"}],
    )
    def test_one_request_grades_the_whole_rubric(
        self, provider: str, framing: dict[str, str], endpoint: Endpoint
    ) -> None:
        report = grade(CriterionGrader(judge_model_config=config_for(provider, **framing)))
        assert len(endpoint.requests) == 1 and report.error is None
        evidence, flat, quality, topic = report.report
        assert evidence.final_verdict is CriterionVerdict.MET
        assert flat.final_verdict is CriterionVerdict.MET
        expected = "Good" if framing.get("ordinal_framing") == "score" else "Poor"
        assert quality.final_multi_choice_verdict.selected_label == expected
        assert topic.final_multi_choice_verdict.selected_label == "work"
        for criterion in report.report:
            vote = votes(criterion)[0]
            assert vote.reason is None and vote.confidence is not None
            assert vote.probabilities and vote.error is None

    def test_a_mixed_panel_of_three_apis(self, endpoint: Endpoint) -> None:
        judges = [JudgeSpec(config_for(p), p) for p in ("openai", "gemini", "openrouter")]
        report = grade(CriterionGrader(judges=judges))
        assert sorted(str(r.url) for r in endpoint.requests) == sorted(
            URLS[p] for p in ("openai", "gemini", "openrouter")
        )
        assert set(report.judge_scores) == {"openai", "gemini", "openrouter"}
        assert all(len(votes(criterion)) == 3 for criterion in report.report)

    def test_a_cascade_takes_a_hosted_decision_model_first(self, endpoint: Endpoint) -> None:
        from autorubric.graders import EscalationConfig

        grader = CriterionGrader(
            judge_model_config=config_for("openai"),
            escalation=EscalationConfig(
                judges=LLMConfig(model="openai/gpt-5.6-luna"), threshold=0.0
            ),
        )
        report = grade(grader)
        assert len(endpoint.requests) == 1
        assert not any(criterion.escalated for criterion in report.report)

    def test_guidelines_and_reference_reach_the_state(self, endpoint: Endpoint) -> None:
        rubric = Rubric(RUBRIC.rubric[:1], guidelines="Be strict.")
        grade(
            CriterionGrader(judge_model_config=config_for("openai")),
            rubric=rubric,
            reference_submission="A model essay.",
        )
        data = endpoint.body()["input"][0]["content"][0]["data"]
        assert list(data) == ["guidelines", "reference_submission", "submission"]
        instructions = endpoint.body()["questions"][0]["instructions"]
        assert "Apply the `guidelines`" in instructions and "`reference_submission`" in instructions
        assert instructions.index("Answer true if") < instructions.index("Criterion: ")


class TestResponseCache:
    @pytest.mark.parametrize("provider", ["openai", "gemini", "openrouter", "systemone"])
    def test_a_repeated_request_is_served_from_the_cache_with_its_usage(
        self, provider: str, endpoint: Endpoint, tmp_path: Path, prices: None
    ) -> None:
        config = config_for(provider, cache_enabled=True, cache_dir=tmp_path)
        first = grade(CriterionGrader(judge_model_config=config))
        second = grade(CriterionGrader(judge_model_config=config))
        assert len(endpoint.requests) == 1
        assert second.token_usage == first.token_usage
        assert second.completion_cost == first.completion_cost
        assert second.score == first.score

    def test_judges_of_one_model_keep_their_own_answers(
        self, endpoint: Endpoint, tmp_path: Path
    ) -> None:
        config = config_for("openrouter", cache_enabled=True, cache_dir=tmp_path)
        grade(CriterionGrader(judges=[JudgeSpec(config, "a"), JudgeSpec(config, "b")]))
        assert len(endpoint.requests) == 2

    def test_keys_differ_by_provider_model_endpoint_and_request(self) -> None:
        state = {"submission": "x"}
        clients = [
            decision_client(config_for("openrouter")),
            decision_client(config_for("systemone")),
            decision_client(
                DecisionModelConfig(model="systemone/acme/d1", api_base="http://b.test")
            ),
            decision_client(
                DecisionModelConfig(model="systemone/acme/d2", api_base="http://b.test")
            ),
        ]
        keys = {client._cache_key(state, {}, None, None) for client in clients}
        keys.add(clients[0]._cache_key({"submission": "y"}, {}, None, None))
        assert len(keys) == 5

    def test_a_failed_request_is_not_cached(self, endpoint: Endpoint, tmp_path: Path) -> None:
        config = config_for("gemini", cache_enabled=True, cache_dir=tmp_path)
        endpoint.reply(400, {"error": {"message": "bad"}})
        endpoint.reply(200, answer("gemini", {"questions": {}}))
        client = decision_client(config)
        with pytest.raises(DecisionModelRequestError):
            asyncio.run(client.ask({"submission": "x"}, {}))
        asyncio.run(client.ask({"submission": "x"}, {}))
        assert len(endpoint.requests) == 2

    def test_an_unreadable_entry_is_a_miss(self, endpoint: Endpoint, tmp_path: Path) -> None:
        client = decision_client(config_for("systemone", cache_enabled=True, cache_dir=tmp_path))
        client._ensure_cache().set(client._cache_key({"submission": "x"}, {}, None, None), "{")
        asyncio.run(client.ask({"submission": "x"}, {}))
        assert len(endpoint.requests) == 1


class TestManifest:
    @pytest.mark.parametrize(
        ("provider", "host"),
        [
            ("openai", "api.openai.com"),
            ("gemini", "generativelanguage.googleapis.com"),
            ("openrouter", "openrouter.ai"),
            ("systemone", "models.test:8000"),
        ],
    )
    def test_a_judge_of_another_api_records_its_provider(self, provider: str, host: str) -> None:
        config = config_for(provider, api_key="never-recorded")
        entry = _serialize_grader_config(CriterionGrader(judge_model_config=config))["judges"][0]
        assert entry["provider"] == provider and entry["api_base_host"] == host
        assert entry["model"] == config.model and entry["judge_kind"] == "decision_model"
        assert "never-recorded" not in json.dumps(entry)

    def test_a_backend_records_local_and_no_host(self) -> None:
        config = DecisionModelConfig(model="d1", backend=lambda s, q: {})
        entry = _serialize_grader_config(CriterionGrader(judge_model_config=config))["judges"][0]
        assert entry["provider"] == "local" and entry["api_base_host"] is None
        assert "backend" not in entry

    def test_a_typesafe_judge_records_no_provider(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test")
        for model in ("jev-latest", "typesafe/jev-latest"):
            grader = CriterionGrader(judge_model_config=DecisionModelConfig(model=model))
            assert "provider" not in _serialize_grader_config(grader)["judges"][0]


# ---------------------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------------------


class TestImages:
    def submission(self) -> tuple[list[Any], str, bytes]:
        data = png()
        image = Image(data)
        return ["Receipt: ", image, " Thanks."], f"<image:{image.digest}>", data

    @pytest.mark.parametrize("provider", ["openrouter", "systemone"])
    def test_system_one_assets_are_keyed_by_reference(
        self, provider: str, endpoint: Endpoint
    ) -> None:
        submission, reference, data = self.submission()
        grade(
            CriterionGrader(judge_model_config=config_for(provider, **self.capable(provider))),
            submission,
        )
        body = endpoint.body()
        assert body["state"] == {"submission": f"Receipt: {reference} Thanks."}
        assert body["assets"] == {
            reference: {
                "type": "image",
                "format": "png",
                "data_base64": base64.b64encode(data).decode(),
            }
        }

    @staticmethod
    def capable(provider: str) -> dict[str, Any]:
        if provider != "systemone":
            return {}
        return {"capabilities": {"provider": "acme", "images": True}}

    def test_openai_labels_each_image_by_its_reference(self, endpoint: Endpoint) -> None:
        submission, reference, data = self.submission()
        grade(CriterionGrader(judge_model_config=config_for("openai")), submission)
        content = endpoint.body()["input"][0]["content"]
        assert content == [
            {"type": "input_json", "data": {"submission": f"Receipt: {reference} Thanks."}},
            {"type": "input_text", "text": reference},
            {
                "type": "input_image",
                "image_url": "data:image/png;base64," + base64.b64encode(data).decode(),
            },
        ]

    def test_gemini_labels_each_image_by_its_reference(self, endpoint: Endpoint) -> None:
        submission, reference, data = self.submission()
        grade(CriterionGrader(judge_model_config=config_for("gemini")), submission)
        assert endpoint.body()["input"] == [
            {"type": "text", "text": json.dumps({"submission": f"Receipt: {reference} Thanks."})},
            {"type": "text", "text": reference},
            {"type": "image", "data": base64.b64encode(data).decode(), "mime_type": "image/png"},
        ]

    def test_an_image_is_fitted_into_the_models_envelope(self, endpoint: Endpoint) -> None:
        small = Image(png(100, 60))
        grade(CriterionGrader(judge_model_config=config_for("openrouter")), [small])
        asset = next(iter(endpoint.body()["assets"].values()))
        fitted = pil_image.open(io.BytesIO(base64.b64decode(asset["data_base64"])))
        assert min(fitted.size) >= 280 and max(fitted.size) <= 1568

    def test_a_model_without_limits_is_sent_the_image_as_it_is(self, endpoint: Endpoint) -> None:
        data = png(100, 60)
        grade(CriterionGrader(judge_model_config=config_for("openai")), [Image(data)])
        url = endpoint.body()["input"][0]["content"][2]["image_url"]
        assert base64.b64decode(url.partition(",")[2]) == data

    def test_a_webp_is_sent_as_a_png(self, endpoint: Endpoint) -> None:
        buffer = io.BytesIO()
        pil_image.new("RGB", (300, 300), "red").save(buffer, "WEBP")
        grade(CriterionGrader(judge_model_config=config_for("gemini")), [Image(buffer.getvalue())])
        assert endpoint.body()["input"][2]["mime_type"] == "image/png"

    def test_the_cache_key_names_the_images_not_their_bytes(self, tmp_path: Path) -> None:
        client = decision_client(config_for("openrouter"))
        envelope = {"images": True, "min_side_px": 280, "max_side_px": 1568}
        a = client.prepare_assets({"<image:a>": Image(png())}, envelope=envelope)
        b = client.prepare_assets({"<image:b>": Image(png(color="red"))}, envelope=envelope)
        state = {"submission": "x"}
        assert client._cache_key(state, {}, a, envelope) != client._cache_key(
            state, {}, b, envelope
        )
        assert client._cache_key(state, {}, a, envelope) != client._cache_key(state, {}, None, None)
        other = {**envelope, "max_side_px": 1024}
        assert client._cache_key(state, {}, a, envelope) != client._cache_key(state, {}, a, other)

    def test_an_unlisted_model_is_refused_before_any_request(self, endpoint: Endpoint) -> None:
        grader = CriterionGrader(judge_model_config=DecisionModelConfig(model="openai/gpt-7-x"))
        with pytest.raises(ValueError, match="not in autorubric's decision-model registry"):
            grade(grader, [Image(png())])
        assert endpoint.requests == []


# ---------------------------------------------------------------------------------------
# A model run in this process
# ---------------------------------------------------------------------------------------


class TestBackend:
    def backend(self, calls: list[Any]) -> Callable[..., Any]:
        def run(state: Any, questions: Any, **kwargs: Any) -> Any:
            calls.append((state, questions, kwargs))
            return answer("local", {"questions": questions})

        return run

    def test_the_backend_gets_the_state_and_system_one_questions(self) -> None:
        calls: list[Any] = []
        config = DecisionModelConfig(model="d1", backend=self.backend(calls))
        report = grade(CriterionGrader(judge_model_config=config))
        ((state, questions, kwargs),) = calls
        assert state == {"submission": ESSAY} and kwargs == {}
        assert questions["c0"]["criteria"] == {"true": MET_DEFINITION, "false": UNMET_DEFINITION}
        assert questions["c3"]["criteria"] == {"work": None, "sports": None, NA: None}
        assert report.error is None and report.token_usage.prompt_tokens == 100
        assert report.completion_cost is None

    def test_assets_are_passed_only_with_media(self) -> None:
        calls: list[Any] = []
        config = DecisionModelConfig(
            model="d1",
            backend=self.backend(calls),
            capabilities={"provider": "local", "images": True},
        )
        data = png()
        grade(CriterionGrader(judge_model_config=config), [Image(data), "caption"])
        assets = calls[0][2]["assets"]
        ((reference, asset),) = assets.items()
        assert reference in calls[0][0]["submission"]
        assert asset == {
            "type": "image",
            "format": "png",
            "data_base64": base64.b64encode(data).decode(),
        }

    def test_a_coroutine_backend_is_awaited(self) -> None:
        async def run(state: Any, questions: Any) -> Any:
            return answer("local", {"questions": questions})

        report = grade(
            CriterionGrader(judge_model_config=DecisionModelConfig(model="d1", backend=run))
        )
        assert report.error is None

    def test_one_call_runs_at_a_time_by_default(self) -> None:
        running, most = 0, 0

        async def run(state: Any, questions: Any) -> Any:
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.01)
            running -= 1
            return answer("local", {"questions": questions})

        async def many(config: DecisionModelConfig) -> None:
            grader = CriterionGrader(judge_model_config=config)
            await asyncio.gather(*(RUBRIC.grade(to_grade=f"{i}", grader=grader) for i in range(4)))

        asyncio.run(many(DecisionModelConfig(model="d1", backend=run)))
        assert most == 1
        asyncio.run(many(DecisionModelConfig(model="d1", backend=run, max_parallel_requests=3)))
        assert most == 3

    def test_a_backend_that_raises_fails_the_item(self) -> None:
        def run(state: Any, questions: Any) -> Any:
            raise RuntimeError("out of memory")

        report = grade(
            CriterionGrader(judge_model_config=DecisionModelConfig(model="d1", backend=run))
        )
        assert report.score is None and "out of memory" in report.error

    @pytest.mark.parametrize("result", [None, [], {"usage": {}}, {"answers": {"c0": object()}}])
    def test_an_unusable_result_is_a_parse_failure(self, result: Any) -> None:
        config = DecisionModelConfig(model="d1", backend=lambda s, q: result)
        report = grade(CriterionGrader(judge_model_config=config))
        assert report.score is None and report.error is not None

    def test_results_are_cached(self, tmp_path: Path) -> None:
        calls: list[Any] = []
        config = DecisionModelConfig(
            model="d1", backend=self.backend(calls), cache_enabled=True, cache_dir=tmp_path
        )
        grade(CriterionGrader(judge_model_config=config))
        grade(CriterionGrader(judge_model_config=config))
        assert len(calls) == 1

    def test_state_helper_matches_what_the_backend_sees(self) -> None:
        calls: list[Any] = []
        config = DecisionModelConfig(model="d1", backend=self.backend(calls))
        grade(CriterionGrader(judge_model_config=config), query="Q", reference_submission="R")
        assert calls[0][0] == build_state(ESSAY, query="Q", reference_submission="R")
