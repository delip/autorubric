"""The multi-choice system prompt a grader sends follows the NA options the call offers.

With ``auto_na_option=False`` a criterion may have no NA option. Its judge is then sent a
prompt that names no abstain option, where releases up to 1.9.2 sent one describing an
option the judge could not select. Under the default ``auto_na_option=True`` every criterion
has an NA option and the prompt is unchanged.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from autorubric import Criterion, CriterionOption, DataItem, Rubric, RubricDataset, TokenUsage
from autorubric.graders import CriterionGrader
from autorubric.llm import GenerateResult, LLMConfig
from autorubric.prompts import (
    GRADER_SYSTEM_PROMPT_DEFAULT,
    MULTI_CHOICE_FEW_SHOT_ADDITION,
    MULTI_CHOICE_SYSTEM_PROMPT,
    MULTI_CHOICE_SYSTEM_PROMPT_NO_NA,
    MULTI_CHOICE_SYSTEM_PROMPT_SOME_NA,
    build_rubric_system_prompt,
)
from autorubric.types import (
    CriterionJudgment,
    CriterionVerdict,
    MultiChoiceJudgment,
    RubricJudgment,
)

LLM_CLIENT = "autorubric.graders.criterion_grader.LLMClient"
LLM = LLMConfig(model="test-model")

FORCED = Criterion(
    name="register",
    weight=1.0,
    requirement="Which register best describes the answer?",
    scale_type="nominal",
    options=[
        CriterionOption(label="Formal", value=1.0),
        CriterionOption(label="Conversational", value=0.5),
        CriterionOption(label="Slang", value=0.0),
    ],
)
WITH_NA = Criterion(
    name="specificity",
    weight=1.0,
    requirement="How specific are the instructions?",
    scale_type="ordinal",
    options=[
        CriterionOption(label="Vague", value=0.0),
        CriterionOption(label="Specific", value=1.0),
        CriterionOption(label="Insufficient data", value=0.0, na=True),
    ],
)
BINARY = Criterion(name="boiling_point", weight=1.0, requirement="States the boiling point")


class RecordingLLM:
    """Stand-in for ``LLMClient`` that records each call's system prompt and keywords."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self, system_prompt: str, user_prompt: Any, response_format: Any = None, **kwargs: Any
    ) -> GenerateResult:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt, **kwargs})
        parsed: Any
        if response_format is RubricJudgment:
            n = str(user_prompt).count("<rubric_criterion ")
            parsed = RubricJudgment.model_validate(
                {
                    "judgments": [
                        {
                            "criterion_id": f"c{i}",
                            "criterion_status": "MET",
                            "selected_option": 1,
                            "explanation": "x",
                        }
                        for i in range(n)
                    ]
                }
            )
        elif response_format is MultiChoiceJudgment:
            parsed = MultiChoiceJudgment(selected_option=1, explanation="first")
        else:
            parsed = CriterionJudgment(criterion_status=CriterionVerdict.MET, explanation="x")
        return GenerateResult(
            content="{}",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            cost=0.0,
            parsed=parsed,
        )


def grader(fake: RecordingLLM, **kwargs: Any) -> CriterionGrader:
    with patch(LLM_CLIENT, return_value=fake):
        return CriterionGrader(judge_model_config=LLM, seed=7, **kwargs)


async def calls(rubric: list[Criterion], **kwargs: Any) -> list[dict[str, Any]]:
    fake = RecordingLLM()
    await grader(fake, **kwargs).judge("The answer.", rubric)
    return fake.calls


def by_question(recorded: list[dict[str, Any]], criterion: Criterion) -> dict[str, Any]:
    (call,) = [c for c in recorded if criterion.requirement in str(c["user_prompt"])]
    return call


class TestPerCriterionCalls:
    @pytest.mark.asyncio
    async def test_default_grader_sends_the_unchanged_prompt(self) -> None:
        (call,) = await calls([FORCED])
        assert call["system_prompt"] == MULTI_CHOICE_SYSTEM_PROMPT
        assert "earlier_system_prompt" not in call

    @pytest.mark.asyncio
    async def test_forced_choice_criterion_is_told_of_no_abstain_option(self) -> None:
        (call,) = await calls([FORCED], auto_na_option=False)
        assert call["system_prompt"] == MULTI_CHOICE_SYSTEM_PROMPT_NO_NA
        assert "cannot assess" not in call["system_prompt"]
        assert "cannot assess" not in str(call["user_prompt"])

    @pytest.mark.asyncio
    async def test_replies_cached_under_the_earlier_prompt_are_still_looked_up(self) -> None:
        (call,) = await calls([FORCED], auto_na_option=False)
        assert call["earlier_system_prompt"] == MULTI_CHOICE_SYSTEM_PROMPT

    @pytest.mark.asyncio
    async def test_author_na_option_keeps_the_unchanged_prompt(self) -> None:
        (call,) = await calls([WITH_NA], auto_na_option=False)
        assert call["system_prompt"] == MULTI_CHOICE_SYSTEM_PROMPT
        assert "earlier_system_prompt" not in call

    @pytest.mark.asyncio
    async def test_each_criterion_gets_the_prompt_for_its_own_options(self) -> None:
        recorded = await calls([FORCED, WITH_NA, BINARY], auto_na_option=False)
        assert by_question(recorded, FORCED)["system_prompt"] == MULTI_CHOICE_SYSTEM_PROMPT_NO_NA
        assert by_question(recorded, WITH_NA)["system_prompt"] == MULTI_CHOICE_SYSTEM_PROMPT
        assert by_question(recorded, BINARY)["system_prompt"] == GRADER_SYSTEM_PROMPT_DEFAULT

    @pytest.mark.asyncio
    async def test_shuffling_does_not_change_the_prompt(self) -> None:
        for shuffle in (True, False):
            (call,) = await calls([FORCED], auto_na_option=False, shuffle_options=shuffle)
            assert call["system_prompt"] == MULTI_CHOICE_SYSTEM_PROMPT_NO_NA

    @pytest.mark.asyncio
    async def test_custom_prompt_is_sent_as_given(self) -> None:
        (call,) = await calls(
            [FORCED], auto_na_option=False, multi_choice_system_prompt="Pick one option."
        )
        assert call["system_prompt"] == "Pick one option."
        assert "earlier_system_prompt" not in call

    @pytest.mark.asyncio
    async def test_few_shot_addition_follows_the_variant(self) -> None:
        dataset = RubricDataset(
            prompt="Answer.",
            rubric=Rubric([FORCED]),
            items=[
                DataItem(submission=f"Example {i}", description=f"e{i}", ground_truth=[label])
                for i, label in enumerate(["Formal", "Slang", "Conversational"])
            ],
        )
        (call,) = await calls([FORCED], auto_na_option=False, training_data=dataset)
        assert call["system_prompt"] == (
            MULTI_CHOICE_SYSTEM_PROMPT_NO_NA + MULTI_CHOICE_FEW_SHOT_ADDITION
        )
        assert call["earlier_system_prompt"] == (
            MULTI_CHOICE_SYSTEM_PROMPT + MULTI_CHOICE_FEW_SHOT_ADDITION
        )


class TestPerItemCalls:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("rubric", "guide"),
        [
            ([FORCED], MULTI_CHOICE_SYSTEM_PROMPT_NO_NA),
            ([FORCED, BINARY], MULTI_CHOICE_SYSTEM_PROMPT_NO_NA),
            ([WITH_NA, BINARY], MULTI_CHOICE_SYSTEM_PROMPT),
            ([FORCED, WITH_NA], MULTI_CHOICE_SYSTEM_PROMPT_SOME_NA),
        ],
    )
    async def test_the_guide_follows_the_na_options_of_the_rubric(
        self, rubric: list[Criterion], guide: str
    ) -> None:
        (call,) = await calls(rubric, auto_na_option=False, llm_calls="per_item")
        binary = GRADER_SYSTEM_PROMPT_DEFAULT if BINARY in rubric else None
        assert call["system_prompt"] == build_rubric_system_prompt(binary, guide)
        if guide == MULTI_CHOICE_SYSTEM_PROMPT:
            assert "earlier_system_prompt" not in call
        else:
            assert call["earlier_system_prompt"] == build_rubric_system_prompt(
                binary, MULTI_CHOICE_SYSTEM_PROMPT
            )

    @pytest.mark.asyncio
    async def test_default_grader_embeds_the_unchanged_guide(self) -> None:
        (call,) = await calls([FORCED, WITH_NA], llm_calls="per_item")
        assert call["system_prompt"] == build_rubric_system_prompt(None, MULTI_CHOICE_SYSTEM_PROMPT)
        assert "earlier_system_prompt" not in call
