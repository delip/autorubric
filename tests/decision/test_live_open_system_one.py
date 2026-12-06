"""Live tests: an open System One model, run in this process and behind an HTTP server.

The model is LiquidAI's ``d1-omni-600M``, loaded with ``transformers`` by
``examples/system_one_server.py``. Nothing here costs money, but the first run downloads
the model (about 1.5 GB) and every run loads it, so the tests run only when pytest is
given ``--live`` and the model's requirements are installed
(``pip install "transformers>=5.15" torch torchvision pillow soundfile``); otherwise they
are skipped, saying which is missing::

    uv run pytest --live tests/decision/test_live_open_system_one.py

What the tests prove:

1. ``test_the_model_grades_in_process``: given as ``DecisionModelConfig(backend=...)``,
   the model grades a binary, a negative, an ordinal and a nominal criterion in one call,
   under each framing, and reports the input tokens it read.
2. ``test_the_served_model_gives_the_same_answers``: the same model behind the example's
   HTTP server, named ``systemone/...`` with ``api_base``, gives the same verdicts and the
   same probabilities as in process, so the two routes send the model the same request.
3. ``test_an_image_reaches_the_model_by_both_routes``: a submission holding an image is
   judged in process and over HTTP, with more input tokens than the same text alone.
4. ``test_a_server_that_wants_a_key_refuses_a_request_without_one``: the server's 401 is a
   configuration error, raised from the grade.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import PIL.Image as pil_image
import pytest
from PIL import ImageDraw

from autorubric import DecisionModelConfig, Image, Rubric
from autorubric.graders import CriterionGrader
from autorubric.graders.criterion_grader import _is_judge_configuration_error

pytestmark = pytest.mark.live

MODEL = "LiquidAI/d1-omni-600M"
CAPABILITIES = {"provider": "liquid", "images": True, "audio": True}
EXAMPLE = Path(__file__).parent.parent.parent / "examples" / "system_one_server.py"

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
FRAMINGS = [
    {},
    {"binary_framing": "noul"},
    {"binary_framing": "choice", "ordinal_framing": "score"},
]


@pytest.fixture(scope="module")
def example() -> Any:
    spec = importlib.util.spec_from_file_location("system_one_server", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def backend(example: Any) -> Any:
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torch")
    if tuple(int(part) for part in transformers.__version__.split(".")[:2]) < (5, 15):
        pytest.skip(f"{MODEL} needs transformers >= 5.15, found {transformers.__version__}")
    return example.d1_backend(MODEL)


@pytest.fixture(scope="module")
def server(example: Any, backend: Any) -> Iterator[str]:
    httpd = example.serve(backend, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def in_process(backend: Any, **kwargs: Any) -> DecisionModelConfig:
    return DecisionModelConfig(model=MODEL, backend=backend, capabilities=CAPABILITIES, **kwargs)


def served(base_url: str, **kwargs: Any) -> DecisionModelConfig:
    return DecisionModelConfig(
        model=f"systemone/{MODEL}", api_base=base_url, capabilities=CAPABILITIES, **kwargs
    )


def grade(config: DecisionModelConfig, submission: Any, rubric: Rubric = RUBRIC) -> Any:
    grader = CriterionGrader(judge_model_config=config)
    return asyncio.run(rubric.grade(to_grade=submission, grader=grader))


def votes(report: Any) -> list[Any]:
    return [(c.votes or c.multi_choice_votes)[0] for c in report.report]


@pytest.mark.parametrize("framing", FRAMINGS, ids=["default", "bare-noul", "choice-and-score"])
def test_the_model_grades_in_process(backend: Any, framing: dict[str, str]) -> None:
    report = grade(in_process(backend, **framing), ESSAY)
    assert report.error is None and report.score is not None
    for vote in votes(report):
        assert vote.error is None and vote.reason is None
        assert vote.probabilities and 0.0 <= vote.confidence <= 1.0
        assert sum(vote.probabilities.values()) == pytest.approx(1.0, abs=0.05)
    assert report.token_usage.prompt_tokens > 0
    assert report.completion_cost is None


@pytest.mark.parametrize("framing", FRAMINGS, ids=["default", "bare-noul", "choice-and-score"])
def test_the_served_model_gives_the_same_answers(
    backend: Any, server: str, framing: dict[str, str]
) -> None:
    local = grade(in_process(backend, **framing), ESSAY)
    remote = grade(served(server, **framing), ESSAY)
    assert remote.error is None
    assert remote.token_usage.prompt_tokens == local.token_usage.prompt_tokens
    for here, there in zip(votes(local), votes(remote), strict=True):
        assert set(there.probabilities) == set(here.probabilities)
        for outcome, probability in here.probabilities.items():
            assert there.probabilities[outcome] == pytest.approx(probability, abs=1e-3)
    assert remote.score == pytest.approx(local.score)


def test_an_image_reaches_the_model_by_both_routes(backend: Any, server: str) -> None:
    receipt = pil_image.new("RGB", (448, 320), "white")
    ImageDraw.Draw(receipt).text((40, 150), "TOTAL: 42 apples", fill="black")
    buffer = io.BytesIO()
    receipt.save(buffer, "PNG")
    rubric = Rubric.from_dict(
        [{"name": "total", "weight": 1.0, "requirement": "The receipt shows 42 apples."}]
    )
    document = ["Here is my receipt: ", Image(buffer.getvalue()), " Thanks."]
    text = grade(in_process(backend), "Here is my receipt:  Thanks.", rubric)
    local = grade(in_process(backend), document, rubric)
    remote = grade(served(server), document, rubric)
    assert local.error is None and remote.error is None
    assert local.token_usage.prompt_tokens > text.token_usage.prompt_tokens
    assert remote.token_usage.prompt_tokens == local.token_usage.prompt_tokens
    assert votes(remote)[0].probabilities["MET"] == pytest.approx(
        votes(local)[0].probabilities["MET"], abs=1e-3
    )


def test_a_server_that_wants_a_key_refuses_a_request_without_one(
    example: Any, backend: Any
) -> None:
    httpd = example.serve(backend, port=0, api_key="expected")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with pytest.raises(ValueError) as raised:
            grade(served(base_url), ESSAY)
        assert _is_judge_configuration_error(raised.value)
        assert grade(served(base_url, api_key="expected"), ESSAY).error is None
    finally:
        httpd.shutdown()
        httpd.server_close()
