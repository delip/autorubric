"""A criterion's ``aggregation`` override and the grader's multi-choice aggregation settings
name a strategy of the criterion's scale type, and an NA option needs no ``value``.

Before, ``Criterion.aggregation`` took any string: an unknown ordinal strategy was aggregated
as ``mean`` and an unknown nominal one raised ``UnboundLocalError`` when votes were aggregated.
"""

from typing import Any, get_args

import pytest

from autorubric import (
    Criterion,
    CriterionOption,
    LLMConfig,
    NominalAggregation,
    OrdinalAggregation,
    Rubric,
)
from autorubric.graders import CriterionGrader
from autorubric.types import MultiChoiceJudgeVote, ScaleType

OPTIONS = [{"label": "a", "value": 0.0}, {"label": "b", "value": 1.0}]


def _criterion(**fields) -> dict:
    return {"name": "c", "requirement": "r", "weight": 1.0, **fields}


def _votes() -> list[MultiChoiceJudgeVote]:
    return [
        MultiChoiceJudgeVote(
            judge_id=f"j{i}", selected_index=i, selected_label=label, value=float(i), reason=""
        )
        for i, label in enumerate(["a", "b"])
    ]


def _multi_choice(scale_type: ScaleType) -> Criterion:
    return Criterion(
        requirement="r",
        scale_type=scale_type,
        options=[CriterionOption.model_validate(o) for o in OPTIONS],
    )


class TestCriterionAggregationOverride:
    @pytest.mark.parametrize("scale_type", ["ordinal", "nominal"])
    def test_an_unknown_strategy_is_refused(self, scale_type):
        with pytest.raises(ValueError, match="not_a_strategy"):
            Rubric.from_dict(
                [_criterion(scale_type=scale_type, options=OPTIONS, aggregation="not_a_strategy")]
            )

    @pytest.mark.parametrize(
        ("scale_type", "aggregation"),
        [("nominal", "median"), ("nominal", "mean"), ("ordinal", "weighted_mode")],
    )
    def test_a_strategy_of_the_other_scale_type_is_refused(self, scale_type, aggregation):
        with pytest.raises(
            ValueError, match=f"{scale_type}.*{aggregation}|{aggregation}.*{scale_type}"
        ):
            Rubric.from_dict(
                [_criterion(scale_type=scale_type, options=OPTIONS, aggregation=aggregation)]
            )

    @pytest.mark.parametrize(
        ("scale_type", "aggregation"),
        [("ordinal", a) for a in get_args(OrdinalAggregation)]
        + [("nominal", a) for a in get_args(NominalAggregation)],
    )
    def test_every_strategy_of_the_scale_type_loads(self, scale_type, aggregation):
        rubric = Rubric.from_dict(
            [_criterion(scale_type=scale_type, options=OPTIONS, aggregation=aggregation)]
        )
        assert rubric.rubric[0].aggregation == aggregation

    def test_the_error_lists_the_strategies_of_the_scale_type(self):
        with pytest.raises(ValueError) as excinfo:
            Criterion(
                requirement="r",
                scale_type="nominal",
                options=[CriterionOption.model_validate(o) for o in OPTIONS],
                aggregation="median",
            )
        for strategy in get_args(NominalAggregation):
            assert strategy in str(excinfo.value)

    def test_no_override_loads(self):
        assert Rubric.from_dict([_criterion(options=OPTIONS)]).rubric[0].aggregation is None

    @pytest.mark.parametrize("aggregation", ["majority", "mean", "anything"])
    def test_a_binary_criterion_still_ignores_it(self, aggregation):
        """Binary criteria never read the field, so rubric files that set it keep loading."""
        rubric = Rubric.from_dict([_criterion(aggregation=aggregation)])
        assert rubric.rubric[0].aggregation == aggregation


class TestGraderAggregationSettings:
    @pytest.fixture
    def grader(self):
        return CriterionGrader(judge_model_config=LLMConfig(model="openai/gpt-4"))

    def test_an_unknown_ordinal_strategy_is_not_aggregated_as_mean(self, grader):
        with pytest.raises(ValueError, match="not_a_strategy"):
            grader._aggregate_ordinal_votes(_votes(), _multi_choice("ordinal"), "not_a_strategy")

    def test_an_unknown_nominal_strategy_raises_a_value_error(self, grader):
        with pytest.raises(ValueError, match="median"):
            grader._aggregate_nominal_votes(_votes(), _multi_choice("nominal"), "median")

    @pytest.mark.parametrize(
        ("setting", "value"),
        [
            ("ordinal_aggregation", "not_a_strategy"),
            ("ordinal_aggregation", "weighted_mode"),
            ("nominal_aggregation", "not_a_strategy"),
            ("nominal_aggregation", "median"),
        ],
    )
    def test_the_grader_refuses_an_unknown_setting_when_built(self, setting, value):
        with pytest.raises(ValueError, match=f"{setting} must be one of"):
            settings: dict[str, Any] = {setting: value}
            CriterionGrader(judge_model_config=LLMConfig(model="openai/gpt-4"), **settings)


class TestNaOptionWithoutAValue:
    def test_the_documented_na_option_loads(self):
        rubric = Rubric.from_dict(
            [
                _criterion(
                    options=[
                        {"label": "None", "value": 0.0},
                        {"label": "All claims", "value": 1.0},
                        {"label": "NA - No references provided", "na": True},
                    ]
                )
            ]
        )
        options = rubric.rubric[0].options
        assert options is not None
        assert options[2].na is True
        assert options[2].value == 0.0

    def test_an_na_option_keeps_a_given_value(self):
        assert (
            CriterionOption.model_validate({"label": "NA", "value": 0.5, "na": True}).value == 0.5
        )

    @pytest.mark.parametrize("option", [{"label": "x"}, {"label": "x", "na": False}])
    def test_a_scored_option_still_needs_a_value(self, option):
        with pytest.raises(ValueError, match="value"):
            CriterionOption.model_validate(option)

    def test_a_scored_option_without_a_value_fails_in_a_rubric(self):
        with pytest.raises(ValueError, match="value"):
            Rubric.from_dict([_criterion(options=[{"label": "a"}, {"label": "b", "value": 1.0}])])
