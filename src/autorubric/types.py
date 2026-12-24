"""Type definitions for rubrics and evaluation components."""

import numbers
import operator
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal, Self, TypedDict, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    ValidationError,
    model_validator,
)

from autorubric.content import Content

CountFn = Callable[[str], int]


def _as_int(value: object) -> int | None:
    """``value`` as a plain ``int`` if it is an integer, else None.

    Any ``numbers.Integral`` counts (numpy integers too, through ``operator.index``), never
    a ``bool``.
    """
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return operator.index(value)
    return None


def _setstate_with_field_defaults(self: BaseModel, state: dict[Any, Any]) -> None:
    """``__setstate__`` of a model that has gained defaulted fields since an earlier release.

    Pydantic restores a pickle's field values exactly as they were stored, so an object
    pickled before a field existed would have no value for it and reading the field would
    raise ``AttributeError``. This gives each defaulted field the pickle lacks its default,
    as validation does: the field reads its default, is not in ``model_fields_set``, and the
    object equals the same object validated today. A model that gains a defaulted field
    sets ``__setstate__ = _setstate_with_field_defaults``.
    """
    values = state.get("__dict__", {})
    absent = {
        name: field.get_default(call_default_factory=True)
        for name, field in type(self).model_fields.items()
        if name not in values and not field.is_required()
    }
    if absent:
        state = {**state, "__dict__": {**values, **absent}}
    BaseModel.__setstate__(self, state)


# ============================================================================
# Token Usage and Cost Tracking
# ============================================================================


@dataclass
class TokenUsage:
    """Token usage statistics from LLM API calls.

    Attributes:
        prompt_tokens: Number of tokens in the prompt/input.
        completion_tokens: Number of tokens in the completion/output.
        total_tokens: Total tokens (prompt + completion).
        cache_creation_input_tokens: Tokens written to the provider's prompt cache.
        cache_read_input_tokens: Tokens read from the provider's prompt cache.
        input_tokens_by_modality: Input tokens by the kind of input they came from, e.g.
            ``{"text": 406, "image": 2176}``, for an API that reports them (Gemini's
            Decisions API; its keys are the API's own modality names, lowercased). They are
            a breakdown of ``prompt_tokens``, not an addition to it. ``None`` (default)
            when the API reports none. Adding two usages adds them by modality.

    Example:
        >>> usage = TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
        >>> print(f"Total tokens: {usage.total_tokens}")
        Total tokens: 150
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # Anthropic prompt caching fields
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    input_tokens_by_modality: dict[str, int] | None = None

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """Add two TokenUsage objects together."""
        if not isinstance(other, TokenUsage):
            return NotImplemented
        by_modality: dict[str, int] | None = None
        if self.input_tokens_by_modality is not None or other.input_tokens_by_modality is not None:
            by_modality = dict(self.input_tokens_by_modality or {})
            for modality, tokens in (other.input_tokens_by_modality or {}).items():
                by_modality[modality] = by_modality.get(modality, 0) + tokens
        return TokenUsage(
            input_tokens_by_modality=by_modality,
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cache_creation_input_tokens=self.cache_creation_input_tokens
            + other.cache_creation_input_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
        )

    def __radd__(self, other: "TokenUsage | int") -> "TokenUsage":
        """Support sum() by handling 0 + TokenUsage."""
        if other == 0:
            return self
        if isinstance(other, TokenUsage):
            return self.__add__(other)
        return NotImplemented


class ThinkingOutputDict(TypedDict, total=False):
    """Dict format for submissions with separate thinking and output sections.

    Both fields are optional to allow partial submissions or gradual construction.
    When used with length penalty, missing fields are treated as empty strings.
    """

    thinking: str
    output: str


ToGradeInput = Content | ThinkingOutputDict
"""Union type for to_grade parameter.

Accepts submission ``Content`` (a string, an ``Image``, or a sequence of strings and images)
or a dict with thinking/output keys, whose sections are text.
"""

PenaltyType = Literal["ALL", "OUTPUT_ONLY", "THINKING_ONLY"]
"""Type for penalty_type field: specifies which sections to count for length penalty."""


class LengthPenalty(BaseModel):
    """Configuration for applying length-based penalties during grading.

    The penalty is computed as:
    - 0 if count <= free_budget
    - penalty_at_cap if count >= max_cap
    - penalty_at_cap * ((count - free_budget) / (max_cap - free_budget)) ** exponent otherwise

    By default, the penalty is subtracted from the final score (which is normalized to 0-1).
    For training use cases with raw scores, use absolute penalty values (e.g., 50.0).

    Attributes:
        free_budget: Number of tokens/words allowed before any penalty applies.
        max_cap: Number of tokens/words at which the maximum penalty is applied.
        penalty_at_cap: Maximum penalty value (always subtracted from score). For normalized
            scores, use fractional values like 0.5 (lose up to 50% of score). For training
            with raw scores, use absolute values like 50.0 (subtract up to 50 points).
        exponent: Controls the penalty curve steepness. Higher = more lenient near free_budget.
        count_fn: Function to count tokens/words in text. If None, uses whitespace word count.
            For accurate token counting, pass a tokenizer-based function like:
            `lambda text: len(tokenizer.encode(text))`
        penalty_type: Which text to count for penalty calculation:
            - "ALL": Count both thinking and output tokens (default)
            - "OUTPUT_ONLY": Count only output tokens (useful for RL training)
            - "THINKING_ONLY": Count only thinking tokens

    Example:
        >>> # Default: word-based counting with sensible defaults for normalized scores
        >>> penalty = LengthPenalty()
        >>>
        >>> # For training with raw (unnormalized) scores - absolute penalty values
        >>> penalty = LengthPenalty(
        ...     free_budget=8000,
        ...     max_cap=10000,
        ...     penalty_at_cap=50.0,  # Subtract up to 50 points from raw score
        ...     exponent=1.6,
        ... )
        >>>
        >>> # Custom tokenizer-based counting (e.g., with HuggingFace)
        >>> from transformers import AutoTokenizer
        >>> tokenizer = AutoTokenizer.from_pretrained("gpt2")
        >>> penalty = LengthPenalty(
        ...     free_budget=8000,
        ...     max_cap=10000,
        ...     count_fn=lambda text: len(tokenizer.encode(text))
        ... )
        >>>
        >>> # Only penalize output tokens (allow long thinking)
        >>> penalty = LengthPenalty(
        ...     free_budget=8000,
        ...     penalty_type="OUTPUT_ONLY",
        ... )
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    free_budget: int = 6000
    max_cap: int = 8000
    penalty_at_cap: float = 0.5
    exponent: float = 1.6
    count_fn: CountFn | None = None
    penalty_type: PenaltyType = "ALL"


ScaleType = Literal["ordinal", "nominal"]
"""Scale type for multi-choice criteria.

- ordinal: Options have inherent order (e.g., 1-4 satisfaction scale)
- nominal: Options are unordered categories (e.g., "too few", "too many", "just right")
"""

OrdinalAggregation = Literal["mean", "median", "weighted_mean", "mode", "min", "max"]
"""Aggregation strategy for ordinal multi-choice criteria.

Central tendency:

- mean: Average of score values across judges, snapped to the nearest option
- median: Median of score values, snapped to the nearest option
- weighted_mean: Weighted average by judge weight, snapped to the nearest option
- mode: Most common selection

Conservative / permissive (the ordinal analogs of binary ``unanimous`` / ``any``):

- min: The option with the lowest value any judge selected (conservative).
- max: The option with the highest value any judge selected (permissive).

``min``/``max`` are gentle robust extremes: they return the lowest/highest option a
judge actually selected, not a "reset to worst on any dissent". Example: selections
{0.67, 0.67, 1.0} give min -> the 0.67 option, max -> the 1.0 option.

Tie-breaking: a ``mode`` count tie and a ``mean``/``median``/``weighted_mean`` snap tie
(value equidistant from two options) resolve to the **score-minimizing tied option by
weight sign** (lowest value for weight ≥ 0, highest for weight < 0; lowest index on a
value tie) via ``Criterion.worst_option_among`` — deterministic, independent of judge
order. ``min``/``max`` value ties already resolve to the lowest index.
"""

NominalAggregation = Literal["mode", "weighted_mode", "unanimous"]
"""Aggregation strategy for nominal multi-choice criteria.

- mode: Most common selection (majority vote)
- weighted_mode: Weight votes by judge weight
- unanimous: All judges must select the same option. On disagreement, abstain by
  selecting the criterion's NA option (verdict ``na=True``, excluded from scoring
  under the SKIP strategy); if the criterion has no NA option, fall back to ``mode``
  and emit a warning.

Tie-breaking: a ``mode`` count tie or a ``weighted_mode`` equal-weight tie resolves to
the **score-minimizing tied option by weight sign** (lowest value for weight ≥ 0,
highest for weight < 0; lowest index on a value tie) via
``Criterion.worst_option_among`` — deterministic, independent of judge order.
"""


class CriterionOption(BaseModel):
    """A single option in a multi-choice criterion.

    Attributes:
        label: Display text shown to the LLM judge.
        value: Score value (0.0-1.0) when this option is selected. Required for a scored
            option. An NA option's value is not used in scoring, so an NA option validated
            from a mapping (a rubric file, ``Rubric.from_dict``) may leave it out, and it is
            then 0.0.
        na: If True, this option indicates "not applicable" and is treated like
            CANNOT_ASSESS (excluded from scoring).

    Example:
        >>> # Ordinal scale with explicit values
        >>> options = [
        ...     CriterionOption(label="Very dissatisfied", value=0.0),
        ...     CriterionOption(label="Dissatisfied", value=0.33),
        ...     CriterionOption(label="Satisfied", value=0.67),
        ...     CriterionOption(label="Very satisfied", value=1.0),
        ... ]
        >>>
        >>> # Option with NA
        >>> na_option = CriterionOption(label="N/A - No claims made", value=0.0, na=True)
    """

    model_config = ConfigDict(frozen=True)

    label: str
    value: float
    na: bool = False

    @model_validator(mode="before")
    @classmethod
    def _default_na_value(cls, data: Any) -> Any:
        """Give an NA option written without a ``value`` the value 0.0 (unused for NA)."""
        if isinstance(data, Mapping) and data.get("na") is True and "value" not in data:
            return {**data, "value": 0.0}
        return data

    @model_validator(mode="after")
    def validate_value_range(self) -> "CriterionOption":
        """Validate that non-NA options have values in [0, 1]."""
        if not self.na and not (0.0 <= self.value <= 1.0):
            raise ValueError(f"Option value must be in [0, 1], got {self.value}")
        return self


def _normalized_label(label: str) -> str:
    """An option label as labels are compared: ignoring case and surrounding whitespace."""
    return label.strip().lower()


# Canonical abstain option auto-injected into multi-choice criteria that lack an NA
# option (see ``Criterion.with_guaranteed_na_option`` and ``CriterionGrader.auto_na_option``).
# It is the structural analog of binary ``CriterionVerdict.CANNOT_ASSESS``: ``na=True`` so it
# flows through the ``CannotAssessStrategy`` abstain path (excluded under SKIP), and
# ``value=0.0`` (unused for NA, since ``na=True`` excludes it from scoring).
CANONICAL_NA_OPTION = CriterionOption(
    label="Cannot assess / not applicable",
    value=0.0,
    na=True,
)


class Criterion(BaseModel):
    """A single evaluation criterion with a weight and requirement description.

    Supports both binary (MET/UNMET) and multi-choice criteria. If `options` is None,
    the criterion is binary. If `options` is provided, the criterion is multi-choice.

    Attributes:
        weight: Scoring weight. Positive for desired traits, negative for errors/penalties.
            Defaults to 10.0 for uniform weighting when not specified.
        requirement: Description of what the criterion evaluates.
        name: Optional short identifier for the criterion (e.g., "clarity", "accuracy").
            Useful for referencing criteria in reports and debugging.
        options: List of options for multi-choice criteria. If None, criterion is binary.
            At least two must be non-NA, and no two may have the same label (compared
            ignoring case and surrounding whitespace, as ``find_option_by_label`` reads
            labels). Without an NA option, no option may have the label of
            ``CANONICAL_NA_OPTION``, the NA option ``with_guaranteed_na_option`` adds.
        scale_type: For multi-choice, indicates if options are ordinal (ordered) or
            nominal (unordered categories). Affects aggregation strategy selection.
        aggregation: For a multi-choice criterion, overrides the grader's
            ``ordinal_aggregation`` or ``nominal_aggregation`` (whichever matches
            ``scale_type``) with an ``OrdinalAggregation`` or ``NominalAggregation`` value.
            A multi-choice criterion with any other value, or with a strategy of the other
            scale type (``"median"`` on a nominal criterion), raises ``ValueError``.
            If None, the grader's setting applies. Ignored, and not checked, for binary
            criteria, which always use the grader's ``aggregation``.

    Example:
        >>> # Binary criterion (existing behavior)
        >>> binary = Criterion(
        ...     name="accuracy",
        ...     weight=10.0,
        ...     requirement="The response is factually accurate"
        ... )
        >>>
        >>> # Multi-choice ordinal criterion
        >>> ordinal = Criterion(
        ...     name="satisfaction",
        ...     weight=10.0,
        ...     requirement="How satisfied would you be?",
        ...     options=[
        ...         CriterionOption(label="1", value=0.0),
        ...         CriterionOption(label="2", value=0.33),
        ...         CriterionOption(label="3", value=0.67),
        ...         CriterionOption(label="4", value=1.0),
        ...     ],
        ...     scale_type="ordinal",
        ... )
    """

    model_config = ConfigDict(frozen=True)

    weight: float = 10.0
    requirement: str
    name: str | None = None
    # Multi-choice support
    options: list[CriterionOption] | None = None
    scale_type: ScaleType = "ordinal"
    aggregation: str | None = None  # Per-criterion override

    @property
    def is_binary(self) -> bool:
        """Check if this is a binary (MET/UNMET) criterion."""
        return self.options is None

    @property
    def is_multi_choice(self) -> bool:
        """Check if this is a multi-choice criterion."""
        return self.options is not None

    def get_option_value(self, index: int) -> float:
        """Get the score value for an option by index.

        Args:
            index: Zero-based index of the option.

        Returns:
            The score value for the option.

        Raises:
            ValueError: If this is a binary criterion or index is out of range.
        """
        if self.options is None:
            raise ValueError("Binary criterion has no options")
        if index < 0 or index >= len(self.options):
            raise ValueError(f"Option index {index} out of range [0, {len(self.options)})")
        return self.options[index].value

    def find_option_by_label(self, label: str) -> int:
        """Find option index by label (case-insensitive, whitespace-normalized).

        Used for resolving ground truth labels to indices for metrics computation. A label
        names one option: ``Criterion`` refuses two options whose labels compare equal this
        way, and a scored option labelled as the NA option
        :meth:`with_guaranteed_na_option` adds to a criterion without one.

        Args:
            label: The label to search for.

        Returns:
            Zero-based index of the matching option.

        Raises:
            ValueError: If this is a binary criterion or label not found.
        """
        if self.options is None:
            raise ValueError("Binary criterion has no options")
        normalized_label = _normalized_label(label)
        for i, opt in enumerate(self.options):
            if _normalized_label(opt.label) == normalized_label:
                return i
        available = [opt.label for opt in self.options]
        raise ValueError(f"Label '{label}' not found. Available: {available}")

    @property
    def na_option_index(self) -> int | None:
        """Index of the first NA option, or ``None`` if there is none.

        Returns ``None`` for binary criteria (no options). This is the single
        source for the recurring "find the (first) NA option" lookup used by the
        grader's error/abstain path and the ensemble aggregation NA-abstain paths.
        """
        return next((i for i, opt in enumerate(self.options or []) if opt.na), None)

    def worst_option_among(self, candidate_indices: Iterable[int]) -> int:
        """Return the score-minimizing option index among ``candidate_indices``.

        Weight-sign aware: for non-negative weight the worst option has the lowest
        ``value``; for negative weight it has the highest ``value`` (a high value on a
        negative-weight criterion subtracts more from the score). Value ties resolve to
        the **lowest index**, independent of the order of ``candidate_indices``.

        This is the canonical tie-break shared by ensemble vote aggregation
        (``mode``/``weighted_mode`` count/weight ties and ``mean``/``median`` snap ties,
        in ``criterion_grader.py``) and :meth:`worst_scored_option`, so scoring, the
        grader's ``unknown``-error path, and aggregation tie-breaking cannot drift.

        Args:
            candidate_indices: Indices into ``self.options`` to choose among.

        Returns:
            The score-minimizing index (lowest ``value`` for weight ≥ 0, highest for
            weight < 0; lowest index on a value tie).

        Raises:
            ValueError: If this is a binary criterion (no options) or
                ``candidate_indices`` is empty.
        """
        if self.options is None:
            raise ValueError("Binary criterion has no scored options")
        candidates = list(candidate_indices)
        if not candidates:
            raise ValueError("No candidate options to choose among")
        options = self.options
        if self.weight < 0:
            # Highest value is worst; on a value tie prefer the lowest index (-i maximal).
            return max(candidates, key=lambda i: (options[i].value, -i))
        # Lowest value is worst; on a value tie prefer the lowest index.
        return min(candidates, key=lambda i: (options[i].value, i))

    def worst_scored_option(self) -> tuple[int, CriterionOption]:
        """Return (index, option) of the score-minimizing scored (non-NA) option.

        Weight-sign aware: for non-negative weight, returns the option with the
        lowest ``value``; for negative weight, returns the option with the
        highest ``value`` (the worst case flips because a high ``value`` on a
        negative-weight criterion subtracts more from the score). NA options
        are excluded — this returns the score-minimizing *scored* option, the
        analog of binary UNMET (for positive weight) or MET (for negative
        weight).

        Ties resolve to the lowest index (delegates to
        :meth:`worst_option_among` over the non-NA indices).

        Shared by the grader's ``unknown``-error worst-case path
        (``criterion_grader.py``) and the metrics' ``na_mode="as_unmet"`` remap
        (``metrics/_helpers.py``) so the two layers cannot drift.

        Returns:
            Tuple of ``(index, CriterionOption)`` for the score-minimizing
            non-NA option.

        Raises:
            ValueError: If this is a binary criterion or has no non-NA option.
                The ``Criterion`` validator guarantees ≥2 non-NA options for
                multi-choice criteria, so the no-non-NA case is defensive.
        """
        if self.options is None:
            raise ValueError("Binary criterion has no scored options")
        scored = [i for i, opt in enumerate(self.options) if not opt.na]
        if not scored:
            raise ValueError("Criterion has no non-NA option")
        idx = self.worst_option_among(scored)
        return idx, self.options[idx]

    def with_guaranteed_na_option(self) -> "Criterion":
        """Return a multi-choice criterion guaranteed to expose an NA/abstain option.

        Gives the judge a first-class "cannot assess" channel analogous to binary
        ``CriterionVerdict.CANNOT_ASSESS``. If the criterion already has an
        NA option (author intent), returns ``self`` unchanged. Otherwise returns a
        copy with a single :data:`CANONICAL_NA_OPTION` **appended at the end**
        (highest index) so existing option indices ``0..N-1`` stay stable for
        ground-truth alignment, shuffle-order mapping, and
        :meth:`worst_scored_option`.

        This is a pure function of the criterion (no RNG, no external state), so the
        grader and the metrics layer can both reconstruct the identical effective
        option set without drifting.

        A criterion with no NA option and a scored option labelled as
        :data:`CANONICAL_NA_OPTION` (as :meth:`find_option_by_label` compares labels) is
        refused: beside it the appended option's label would name two options, so a judge's
        choice of the appended option, recorded under its label, would be read back as the
        scored one. Validation refuses such a criterion when it is built; this refuses one
        built without validation (``model_copy``, ``model_construct``).

        Returns:
            ``self`` when an NA option is already present, else a new ``Criterion``
            with the canonical NA option appended.

        Raises:
            ValueError: If this is a binary criterion (no options), or if it has no NA
                option and a scored option has the canonical NA option's label.
        """
        if self.options is None:
            raise ValueError("Binary criterion has no options")
        if self.na_option_index is not None:
            return self
        self._check_canonical_na_label()
        return self.model_copy(update={"options": [*self.options, CANONICAL_NA_OPTION]})

    def _check_canonical_na_label(self) -> None:
        """Refuse a scored option labelled as the NA option a criterion without one gets.

        :meth:`with_guaranteed_na_option` appends :data:`CANONICAL_NA_OPTION` to a
        multi-choice criterion with no NA option, and every label reader resolves labels
        among the options shown with it appended, whichever way the labels were produced.
        Beside a scored option with its label, that label would name two options.

        Raises:
            ValueError: If the criterion has no NA option and a scored option has the
                canonical NA option's label.
        """
        if self.options is None or self.na_option_index is not None:
            return
        na_label = _normalized_label(CANONICAL_NA_OPTION.label)
        for i, opt in enumerate(self.options):
            if _normalized_label(opt.label) == na_label:
                name = f"Criterion '{self.name}'" if self.name else "A criterion"
                raise ValueError(
                    f"{name} has no NA option, so an NA option labelled "
                    f"'{CANONICAL_NA_OPTION.label}' is added to the options a judge is shown "
                    f"and labels are read against, but its scored option {i + 1} "
                    f"('{opt.label}') already has that label, so the label would name two "
                    "options. Rename that option, or mark it na=True if it is the "
                    "criterion's abstain option."
                )

    @model_validator(mode="after")
    def validate_options(self) -> "Criterion":
        """Validate multi-choice options if present."""
        if self.options is not None:
            if len(self.options) < 2:
                raise ValueError("Multi-choice criterion must have at least 2 options")
            # Ensure at least 2 non-NA options
            non_na = [o for o in self.options if not o.na]
            if len(non_na) < 2:
                raise ValueError("Must have at least 2 non-NA options")
            # A label names one option: find_option_by_label returns the first match, so a
            # label shared by two options would read the second as the first.
            first_with: dict[str, int] = {}
            for i, opt in enumerate(self.options):
                earlier = first_with.setdefault(_normalized_label(opt.label), i)
                if earlier != i:
                    raise ValueError(
                        f"Options {earlier + 1} and {i + 1} have the same label "
                        f"('{self.options[earlier].label}' and '{opt.label}'; labels are "
                        "compared ignoring case and surrounding whitespace). Give each option "
                        "its own label."
                    )
            self._check_canonical_na_label()
            self._check_aggregation()
        return self

    def _check_aggregation(self) -> None:
        """Refuse an ``aggregation`` override that is not a strategy of ``scale_type``.

        Multi-choice only: binary criteria never read the field.
        """
        if self.aggregation is None:
            return
        strategies = get_args(
            OrdinalAggregation if self.scale_type == "ordinal" else NominalAggregation
        )
        if self.aggregation not in strategies:
            raise ValueError(
                f"aggregation must be one of {strategies} for a criterion with "
                f"scale_type='{self.scale_type}'; got {self.aggregation!r}"
            )


class CriterionVerdict(str, Enum):
    """Status of a criterion evaluation.

    - MET: The criterion is satisfied by the submission
    - UNMET: The criterion is not satisfied by the submission
    - CANNOT_ASSESS: Insufficient evidence to make a determination
    """

    MET = "MET"
    UNMET = "UNMET"
    CANNOT_ASSESS = "CANNOT_ASSESS"


def _binary_worst_verdict(weight: float) -> CriterionVerdict:
    """The score-minimizing binary verdict for a criterion of the given weight.

    Positive (or zero) weight → UNMET (earns 0 instead of the weight); negative weight →
    MET (subtracts the full penalty). Single source of the "binary worst case" — shared by
    the grader's ``unknown``-error synthesis path, majority/weighted tie-breaking, and a
    decision model's answer exactly at its ``decision_threshold``. Binary analog of
    ``Criterion.worst_scored_option`` / ``worst_option_among``.
    """
    return CriterionVerdict.MET if weight < 0 else CriterionVerdict.UNMET


class CannotAssessStrategy(str, Enum):
    """Strategy for handling CANNOT_ASSESS (binary) / NA (multi-choice) in scoring.

    Applied uniformly to binary CANNOT_ASSESS and multi-choice NA by the shared
    ``scoring.score_reports`` core.

    - SKIP: Exclude the criterion from scoring entirely (both numerator and denominator)
    - ZERO: Treat as 0 contribution (same as UNMET for positive criteria)
    - PARTIAL: Treat as partial credit (configurable fraction, positive weight only)
    - FAIL: Treat as worst case, weight-sign aware. Binary: UNMET for positive, MET
      for negative. Multi-choice: the score-minimizing scored option via
      ``Criterion.worst_scored_option()`` (lowest value for positive weight, highest
      for negative) — the same canonical worst case as the grader's unknown-error path.
    """

    SKIP = "skip"
    ZERO = "zero"
    PARTIAL = "partial"
    FAIL = "fail"


class CannotAssessConfig(BaseModel):
    """Configuration for handling CANNOT_ASSESS verdicts.

    Attributes:
        strategy: How to handle CANNOT_ASSESS verdicts in score calculation.
            Default is SKIP, which excludes unassessable criteria from scoring.
        partial_credit: Fraction of weight to award when strategy is PARTIAL.
            Must be between 0.0 and 1.0. Default is 0.5.

    Example:
        >>> # Default: skip unassessable criteria
        >>> config = CannotAssessConfig()
        >>>
        >>> # Be conservative: treat cannot-assess as failure
        >>> config = CannotAssessConfig(strategy=CannotAssessStrategy.FAIL)
        >>>
        >>> # Give partial credit
        >>> config = CannotAssessConfig(
        ...     strategy=CannotAssessStrategy.PARTIAL,
        ...     partial_credit=0.3
        ... )
    """

    model_config = ConfigDict(frozen=True)

    strategy: CannotAssessStrategy = CannotAssessStrategy.SKIP
    partial_credit: float = 0.5


# ============================================================================
# Multi-Choice Verdict Types
# ============================================================================


class MultiChoiceVerdict(BaseModel):
    """Verdict for a multi-choice criterion evaluation.

    Stores both index (stable, for metrics computation) and label (readable, for reports).
    This design enables future metrics like kappa, accuracy, and confusion matrices.

    Attributes:
        selected_index: Zero-based index of the selected option. STABLE for metrics.
            ``None`` for a genuine abstain synthesized on an infrastructure/parse failure
            when the criterion has no NA option (forced-choice, ``auto_na_option=False``):
            the verdict is ``na=True`` but no real option was selected, so it never
            contradicts itself by pointing ``na=True`` at a scored option.
        selected_label: Label text of the selected option. READABLE for reports.
            ``None`` in the same no-option-selected abstain case as ``selected_index``.
        value: Score contribution of the selected option (0.0-1.0).
        na: True if the selected option is marked as NA (not applicable).

    Example:
        >>> verdict = MultiChoiceVerdict(
        ...     selected_index=2,
        ...     selected_label="Satisfied",
        ...     value=0.67,
        ...     na=False
        ... )
    """

    model_config = ConfigDict(frozen=True)

    selected_index: int | None = None
    selected_label: str | None = None
    value: float
    na: bool = False


class AggregatedMultiChoiceVerdict(MultiChoiceVerdict):
    """Extended verdict for ensemble aggregation results.

    Stores both discrete (snapped to nearest option) and continuous (actual mean/median)
    results to support different metrics:
    - Discrete (selected_index, value): for exact accuracy, kappa
    - Continuous (aggregated_value): for RMSE, MAE on scores

    Attributes:
        aggregated_value: Continuous aggregated value before snapping to nearest option.
            For ordinal scales with mean/median aggregation, this may differ from `value`.
            For nominal scales with mode aggregation, this equals `value`.

    Example:
        >>> # Mean of [0.0, 0.33, 0.67] = 0.33, snapped to option 1
        >>> verdict = AggregatedMultiChoiceVerdict(
        ...     selected_index=1,
        ...     selected_label="Dissatisfied",
        ...     value=0.33,        # Value of snapped option
        ...     aggregated_value=0.33,  # Actual mean
        ...     na=False
        ... )
    """

    aggregated_value: float


class MultiChoiceJudgeVote(BaseModel):
    """Individual judge's vote for a multi-choice criterion (ensemble mode).

    Preserves full vote details for per-judge metrics and inter-judge agreement analysis
    (Krippendorff's alpha, Fleiss' kappa, per-judge accuracy).

    Attributes:
        judge_id: Identifier for the judge (e.g., "gpt-4", "claude-sonnet").
        selected_index: Zero-based index of selected option. STABLE for metrics.
            ``None`` for a genuine abstain synthesized on a judge-call failure when the
            criterion has no NA option (forced-choice); otherwise identifies the option.
        selected_label: Label of selected option. READABLE for reports. ``None`` in the
            same no-option-selected abstain case as ``selected_index``.
        value: Score value of selected option.
        reason: Judge's brief justification for the selection (the conclusion distilled
            from ``reasoning`` when thinking is enabled). ``None`` means the judge gives no
            explanation (a judge that returns probabilities instead of text); an LLM judge
            always sets a string, possibly empty.
        weight: Judge's voting weight (default 1.0).
        na: True if selected option is NA.
        shuffle_order: Permutation used when presenting options to the judge.
        error: Set (with a category prefix) when this vote's verdict was synthesized
            because the judge call failed. None for genuine votes. Mirrors
            ``JudgeVote.error`` for multi-choice criteria.
        reasoning: The judge's verbose extended-thinking deliberation trace (populated
            only when thinking is enabled; None otherwise). ``reason`` is the conclusion
            distilled from it. Mirrors ``JudgeVote.reasoning`` for multi-choice criteria.
        probabilities: The judge's probability for each option it was offered, when the
            judge returns a distribution (a decision model); ``None`` for LLM judges. Keys
            are ``str(i)`` for option index ``i`` in the rubric's original option order
            (never a shuffled order); an option the judge was not offered is absent, not
            ``0.0``. Same scheme as ``CriterionReport.probabilities``.
        confidence: The judge's support for the option it selected, in [0, 1]:
            ``clamp((K * p - 1) / (K - 1), 0, 1)``, where ``K`` is the number of options
            offered and ``p`` is the selected option's probability. ``0.0`` means no support
            beyond chance, ``1.0`` certainty. ``None`` for LLM judges.
        superseded: True when this vote was recorded but not aggregated: a vote judged
            insufficient (e.g. a decision model's low-confidence vote on a criterion that
            was escalated to other judges) whose criterion's final verdict comes from the
            other votes. It is kept for diagnostics and excluded from ``agreement``.
    """

    model_config = ConfigDict(frozen=True)

    judge_id: str
    selected_index: int | None
    selected_label: str | None
    value: float
    reason: str | None
    weight: float = 1.0
    na: bool = False
    shuffle_order: list[int] | None = None
    error: str | None = None
    reasoning: str | None = None
    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    superseded: bool = False

    # A vote pickled before its newer fields existed restores them at their defaults.
    __setstate__ = _setstate_with_field_defaults

    @property
    def is_error(self) -> bool:
        """Whether this vote's verdict was synthesized due to a judge-call failure.

        Use this instead of inspecting ``reason`` to distinguish error-induced
        votes from genuine judgments.
        """
        return self.error is not None


class CriterionReport(Criterion):
    """A criterion with its evaluation result.

    Supports both binary (MET/UNMET/CANNOT_ASSESS) and multi-choice verdicts.
    For binary criteria, use `verdict`. For multi-choice, use `multi_choice_verdict`.

    Attributes:
        verdict: Binary verdict (MET/UNMET/CANNOT_ASSESS). None for multi-choice criteria.
        multi_choice_verdict: Multi-choice verdict with selected option. None for binary.
        reason: The judge's brief, final justification for the verdict. When thinking is
            enabled this is the concise conclusion the judge *distilled from* its
            ``reasoning`` deliberation trace below; when thinking is disabled ``reasoning``
            is None and ``reason`` stands alone. ``None`` means the judge gives no
            explanation (a judge that returns probabilities instead of text); an LLM judge
            always sets a string, possibly empty. An LLM judgment whose explanation is
            null is a ``parse`` failure, not a verdict, unless the judgment also carries
            ``affected_criteria``: the appended ``[Affects: ...]`` tag then makes the
            stored reason the string ``"None [Affects: ...]"`` and the verdict stands, as
            it always has.
        shuffle_order: Permutation used when presenting multi-choice options to the LLM.
            Maps shuffled position → original index. None for binary criteria or when
            shuffle_options is disabled.
        error: Set when this verdict was synthesized because the judge call failed,
            rather than produced by a genuine judgment. The string is prefixed with the
            failure category (``"infrastructure: ..."``, ``"parse: ..."``, or
            ``"unknown: ..."``). None for genuine verdicts. See ``is_error``.
        reasoning: The judge's verbose extended-thinking *deliberation trace* — the
            chain of thought produced before settling on ``verdict``/``reason`` (the
            provider's ``reasoning_content`` channel). Populated only when thinking is
            enabled; None otherwise. ``reason`` is the conclusion distilled from this.
        probabilities: The judge's probability for each outcome it was offered, when the
            judge returns a distribution (a decision model); ``None`` for LLM judges. Keys
            are strings so the report persists as JSON: for binary criteria the verdict
            values (``"MET"``, ``"UNMET"``, and ``"CANNOT_ASSESS"`` when that outcome was
            offered); for multi-choice criteria ``str(i)`` for option index ``i`` in the
            rubric's original option order (never a shuffled order). An outcome the judge
            was not offered is absent, not ``0.0``.
        confidence: The judge's support for the outcome it selected, in [0, 1]:
            ``clamp((K * p - 1) / (K - 1), 0, 1)``, where ``K`` is the number of outcomes
            offered and ``p`` is the selected outcome's probability. ``0.0`` means no
            support beyond chance, ``1.0`` certainty. ``None`` for LLM judges.
    """

    verdict: CriterionVerdict | None = None
    multi_choice_verdict: MultiChoiceVerdict | AggregatedMultiChoiceVerdict | None = None
    reason: str | None
    shuffle_order: list[int] | None = None
    error: str | None = None
    reasoning: str | None = None
    probabilities: dict[str, float] | None = None
    confidence: float | None = None

    # A report pickled before its newer fields existed restores them at their defaults.
    __setstate__ = _setstate_with_field_defaults

    @property
    def score_value(self) -> float:
        """Get the score contribution (0-1) for this criterion.

        For binary criteria: 1.0 if MET, 0.0 otherwise.
        For multi-choice: the value of the selected option.
        """
        if self.verdict is not None:
            return 1.0 if self.verdict == CriterionVerdict.MET else 0.0
        if self.multi_choice_verdict is not None:
            return self.multi_choice_verdict.value
        return 0.0

    @property
    def is_na(self) -> bool:
        """Check if this criterion was marked NA or CANNOT_ASSESS.

        Returns True for:
        - Binary criteria with CANNOT_ASSESS verdict
        - Multi-choice criteria with NA option selected
        """
        if self.verdict == CriterionVerdict.CANNOT_ASSESS:
            return True
        if self.multi_choice_verdict is not None:
            return self.multi_choice_verdict.na
        return False

    @property
    def is_error(self) -> bool:
        """Whether this verdict was synthesized due to a judge-call failure.

        Use this instead of inspecting ``reason`` to distinguish error-induced
        verdicts from genuine judgments.
        """
        return self.error is not None


class EvaluationReport(BaseModel):
    """Final evaluation result with score and per-criterion reports.

    For training use cases, set normalize=False in the grader to get raw weighted sums
    instead of normalized 0-1 scores.

    Attributes:
        score: The final score (0-1 if normalized, raw weighted sum otherwise).
            ``None`` when there is no score: grading FAILED (an error report, which
            includes an item whose every criterion's judgment failed), or no criterion is
            left to score (under
            the SKIP strategy, every criterion abstained). Consumers must skip ``None``.
        raw_score: The unnormalized weighted sum. ``None`` exactly when ``score`` is.
        llm_raw_score: The original score returned by the LLM (same as raw_score).
        report: Per-criterion breakdown with verdicts and explanations.
        cannot_assess_count: Number of criteria with CANNOT_ASSESS verdict.
        error: Optional error message if grading failed (e.g., JSON parse error, or
            "Every criterion's judgment failed: ..."). When set, score/raw_score are
            ``None`` (a failure has no score — a fabricated 0.0 is indistinguishable from
            a real catastrophic score). Training pipelines should filter these out.
        token_usage: Aggregated token usage across all LLM calls made during grading.
            For CriterionGrader, this is the sum across all criterion evaluations.
        completion_cost: Total cost in USD for all LLM calls made during grading.
            Calculated using LiteLLM's completion_cost() function.

    Example:
        >>> result = await rubric.grade(to_grade=response, grader=grader)
        >>> print(f"Score: {result.score:.2f}")
        >>> if result.cannot_assess_count:
        ...     print(f"Could not assess {result.cannot_assess_count} criteria")
        >>> if result.token_usage:
        ...     print(f"Tokens: {result.token_usage.total_tokens}")
        >>> if result.completion_cost:
        ...     print(f"Cost: ${result.completion_cost:.6f}")
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    score: float | None
    raw_score: float | None = None
    llm_raw_score: float | None = None
    report: list[CriterionReport] | None = None
    cannot_assess_count: int = 0
    error: str | None = None
    token_usage: TokenUsage | None = None
    completion_cost: float | None = None


# ============================================================================
# Structured Output Types for LLM Responses
# ============================================================================


class CriterionJudgment(BaseModel):
    """Structured LLM output for single criterion evaluation.

    Used with LiteLLM's response_format parameter to ensure
    type-safe, validated responses from the judge LLM.

    Note: This is separate from CriterionReport because:
    - CriterionReport includes 'weight' and 'requirement' fields that come
      from the rubric, not from the LLM
    - The LLM only outputs the judgment (status + explanation)

    ``explanation`` is the judge's brief, final justification. ``reasoning`` is the
    verbose extended-thinking deliberation trace behind it (populated only when thinking
    is enabled): when present, ``explanation`` is the concise conclusion the judge
    distilled from ``reasoning``.
    """

    model_config = ConfigDict(frozen=True)

    criterion_status: CriterionVerdict = Field(
        description=(
            "Whether the criterion is satisfied (MET), not satisfied (UNMET), "
            "or cannot be determined (CANNOT_ASSESS)"
        )
    )
    explanation: str = Field(
        description=(
            "Brief explanation of why the criterion is or isn't met, or why it cannot be assessed"
        )
    )
    reasoning: str | None = Field(
        default=None,
        description=(
            "Extended thinking/reasoning trace from the LLM (populated when thinking is enabled)"
        ),
    )


class MultiChoiceJudgment(BaseModel):
    """Structured LLM output for multi-choice criterion evaluation.

    Used with LiteLLM's response_format parameter to ensure type-safe,
    validated responses from the judge LLM for multi-choice criteria.

    Note: The LLM uses 1-indexed option numbers for human readability.
    The grader converts to 0-indexed internally.

    Attributes:
        selected_option: 1-indexed number of the selected option (1, 2, 3, etc.)
        explanation: Brief explanation of why this option was selected. When thinking is
            enabled this is the concise conclusion distilled from ``reasoning``.
        reasoning: Verbose extended-thinking deliberation trace (populated only when
            thinking is enabled; None otherwise). ``explanation`` is distilled from it.
    """

    model_config = ConfigDict(frozen=True)

    selected_option: int = Field(description="The number of your chosen option (1, 2, 3, etc.)")
    explanation: str = Field(
        description="Brief explanation of why this option best describes the submission"
    )
    reasoning: str | None = Field(
        default=None,
        description=(
            "Extended thinking/reasoning trace from the LLM (populated when thinking is enabled)"
        ),
    )


# The response format of ``CriterionGrader(llm_calls="per_item")``, in which an LLM judge
# answers for every criterion of an item in one call. The docstrings and field descriptions
# of these two models are part of the JSON schema the provider is sent, so they are written
# for the judge; the notes for readers are these comments.
#
# An entry's ``criterion_id`` is the id its criterion is listed under in the call
# (``c{criterion_idx}``, a decision model's question id). A binary criterion's entry sets
# ``criterion_status`` and a multi-choice criterion's entry sets ``selected_option``
# (1-indexed, in the order the call showed the options); the grader ignores the other
# field. The defaults let an entry leave that field out where decoding is not constrained
# by the schema; a strict schema lists every field either way. ``reasoning`` is the call's
# extended-thinking trace (populated only when thinking is enabled), at the top level only:
# ``LLMClient.generate`` injects it there, and the provider schema leaves it out.


class RubricCriterionJudgment(BaseModel):
    """One criterion's judgment in an LLM judge's single-call answer."""

    model_config = ConfigDict(frozen=True)

    criterion_id: str = Field(description="The criterion's id, e.g. c0")
    criterion_status: CriterionVerdict | None = Field(
        default=None, description="A binary criterion's verdict; null for a multi-choice one"
    )
    selected_option: int | None = Field(
        default=None, description="A multi-choice criterion's option number; null for a binary one"
    )
    explanation: str = Field(description="Brief explanation of the judgment")


def _validation_message(exc: ValidationError) -> str:
    """A ``ValidationError`` condensed to one line: ``"loc: msg"`` per error, ``"; "``-joined.

    An error on the whole value (an empty ``loc``) is just its message.
    """
    return "; ".join(
        f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" if err["loc"] else err["msg"]
        for err in exc.errors(include_url=False)
    )


class RubricJudgment(BaseModel):
    """An LLM judge's answer for every criterion of an item, in one call."""

    model_config = ConfigDict(frozen=True)

    judgments: list[RubricCriterionJudgment] = Field(description="One judgment per criterion")
    reasoning: str | None = Field(
        default=None,
        description=(
            "Extended thinking/reasoning trace from the LLM (populated when thinking is enabled)"
        ),
    )
    # The unusable entries, as (criterion_id, error); see ``_keep_usable_entries``.
    _unusable: list[tuple[str, str]] = PrivateAttr(default_factory=list)

    @model_validator(mode="wrap")
    @classmethod
    def _keep_usable_entries(cls, data: Any, handler: ModelWrapValidatorHandler[Self]) -> Self:
        """Validate each entry of ``judgments`` on its own, so one cannot fail the answer.

        ``judgments`` keeps the valid entries, in order. An invalid entry whose
        ``criterion_id`` is a string is recorded in ``_unusable`` as ``(criterion_id,
        error)``, so that its criterion alone fails; one without a readable id is dropped,
        and its criterion counts as unanswered. An answer that is not an object, or whose
        ``judgments`` is missing or not a list, fails validation as a whole, and an
        instance validates as it is, ``_unusable`` included. ``_unusable`` pickles with the
        instance, so a cached answer maps exactly as the original did.
        """
        if not isinstance(data, dict) or not isinstance(data.get("judgments"), list):
            return handler(data)
        usable: list[RubricCriterionJudgment] = []
        unusable: list[tuple[str, str]] = []
        for entry in data["judgments"]:
            try:
                usable.append(RubricCriterionJudgment.model_validate(entry))
            except ValidationError as exc:
                criterion_id = entry.get("criterion_id") if isinstance(entry, dict) else None
                if isinstance(criterion_id, str):
                    unusable.append((criterion_id, _validation_message(exc)))
        judgment = handler({**data, "judgments": usable})
        # ``frozen`` covers fields only, so the private attribute can be set.
        judgment._unusable = unusable
        return judgment


# ============================================================================
# Ensemble Grading Types
# ============================================================================

AggregationStrategy = Literal["majority", "weighted", "unanimous", "any"]
"""Strategy for aggregating votes from multiple judges (binary criteria).

- majority: Head count of MET vs UNMET votes; the larger count wins
- weighted: Weighted vote based on judge weights
- unanimous: All non-abstaining judges must vote MET
- any: Any judge voting MET results in MET

Only MET and UNMET votes count: CANNOT_ASSESS votes (including failed judge calls) are set
aside first, and a criterion whose votes all abstain is CANNOT_ASSESS.

Tie-breaking (``majority`` head-count tie or ``weighted`` equal-weight tie) resolves to
the **score-minimizing verdict by weight sign**: UNMET for weight ≥ 0 (earns 0), MET for
weight < 0 (applies the full penalty) — the binary analog of
``Criterion.worst_scored_option``. ``unanimous``/``any`` are thresholds, not ties.
"""

LLMCalls = Literal["per_criterion", "per_item"]
"""How ``CriterionGrader`` calls each LLM judge for an item (its ``llm_calls``).

- per_criterion: One call per criterion (the default).
- per_item: One call for the whole rubric: the submission and its context are sent once,
  every criterion is listed under its id (``c0``, ``c1``, ...), and the answer holds one
  judgment per criterion (``RubricJudgment``).

A cascade's escalation judges are called the same way, only where the decision model
escalated: per_item makes one full-rubric call for an item with any escalated criterion.
``replay_escalation`` and ``calibrate_escalation`` take it to know how an LLM run was
called, which sets how they estimate a cascade's cost and time from that run's.

A decision-model judge always makes one request per item, whatever this is. The name counts
LLM calls per item; it is unrelated to ``compute_metrics(per_item_metrics=...)`` and to
per-item rubrics.
"""


class JudgeVote(BaseModel):
    """A single judge's vote on a criterion.

    Attributes:
        judge_id: Identifier for the judge (e.g., "gpt-4", "claude-sonnet").
        verdict: The judge's verdict (MET/UNMET).
        reason: The judge's brief justification for the verdict (the conclusion distilled
            from ``reasoning`` when thinking is enabled). ``None`` means the judge gives no
            explanation (a judge that returns probabilities instead of text); an LLM judge
            always sets a string, possibly empty.
        weight: Judge's voting weight (default 1.0).
        error: Set (with a category prefix) when this vote's verdict was synthesized
            because the judge call failed. None for genuine votes.
        reasoning: The judge's verbose extended-thinking deliberation trace (populated
            only when thinking is enabled; None otherwise). ``reason`` is the conclusion
            distilled from it. Carried from this judge's ``CriterionReport.reasoning``.
        probabilities: The judge's probability for each verdict it was offered, keyed by
            verdict value (``"MET"``, ``"UNMET"``, and ``"CANNOT_ASSESS"`` when offered),
            when the judge returns a distribution (a decision model); ``None`` for LLM
            judges. Same scheme as ``CriterionReport.probabilities``.
        confidence: The judge's support for the verdict it selected, in [0, 1]:
            ``clamp((K * p - 1) / (K - 1), 0, 1)``, where ``K`` is the number of verdicts
            offered and ``p`` is the selected verdict's probability. ``None`` for LLM
            judges.
        superseded: True when this vote was recorded but not aggregated: a vote judged
            insufficient (e.g. a decision model's low-confidence vote on a criterion that
            was escalated to other judges) whose criterion's final verdict comes from the
            other votes. It is kept for diagnostics and excluded from ``agreement``.
    """

    model_config = ConfigDict(frozen=True)

    judge_id: str
    verdict: CriterionVerdict
    reason: str | None
    weight: float = 1.0
    error: str | None = None
    reasoning: str | None = None
    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    superseded: bool = False

    # A vote pickled before its newer fields existed restores them at their defaults.
    __setstate__ = _setstate_with_field_defaults

    @property
    def is_error(self) -> bool:
        """Whether this vote's verdict was synthesized due to a judge-call failure.

        Use this instead of inspecting ``reason`` to distinguish error-induced
        votes from genuine judgments.
        """
        return self.error is not None


class EnsembleCriterionReport(BaseModel):
    """A criterion report with ensemble voting details.

    Supports both binary and multi-choice criteria:
    - Binary: Use `final_verdict` and `votes` (list of JudgeVote)
    - Multi-choice: Use `final_multi_choice_verdict` and `multi_choice_votes`

    Attributes:
        criterion: The criterion being evaluated.
        final_verdict: Aggregated binary verdict from all judges. None for multi-choice.
        final_reason: Combined reasoning from judges: each aggregated (non-``superseded``)
            vote's reason rendered as ``"judge_id: reason"``, joined with ``" | "``, so an
            escalated criterion's comes from the escalation judges alone. Votes whose
            ``reason`` is ``None`` (the judge gives no explanation) are skipped. ``None``
            only when no aggregated vote carried a reason. The fixed reasons are kept
            whatever the votes' reasons: ``"No votes"`` (an empty vote list) and, for binary
            criteria, ``"All judges could not assess"`` (every aggregated vote
            ``CANNOT_ASSESS``).
        votes: Individual binary votes from each judge. Empty for multi-choice.
        agreement: Proportion of the aggregated (non-``superseded``) votes agreeing with
            the final verdict (0-1).
        final_multi_choice_verdict: Aggregated multi-choice verdict. None for binary.
        multi_choice_votes: Individual multi-choice votes. Empty for binary.
        error: Set (with a category prefix) when the final verdict was driven entirely by
            judge-call failures (every aggregated, non-``superseded`` vote errored). None
            when at least one genuine judgment was aggregated. See ``is_error``.
        escalated: True when this criterion was escalated: the vote first cast on it (a
            decision model's) was judged insufficient because it errored, abstained, or its
            ``confidence`` fell below the escalation threshold. That vote stays in the vote
            list with ``superseded=True`` and the final verdict is aggregated from the
            escalation judges' votes alone, even when every one of them failed. False
            otherwise, including every report of a grader that does not escalate.
    """

    model_config = ConfigDict(frozen=True)

    criterion: Criterion
    final_verdict: CriterionVerdict | None
    final_reason: str | None
    votes: list[JudgeVote] = Field(default_factory=list)
    agreement: float = 0.0
    # Multi-choice support
    final_multi_choice_verdict: AggregatedMultiChoiceVerdict | None = None
    multi_choice_votes: list[MultiChoiceJudgeVote] = Field(default_factory=list)
    error: str | None = None
    escalated: bool = False

    # A report pickled before its newer fields existed restores them at their defaults.
    __setstate__ = _setstate_with_field_defaults

    @model_validator(mode="after")
    def _compute_agreement(self) -> "EnsembleCriterionReport":
        """Compute ``agreement`` from the votes when it was not supplied (default 0.0).

        Only aggregated votes count: ``superseded`` votes are recorded but did not produce
        the final verdict, so they are excluded.

        Frozen model, so the assignment goes through ``object.__setattr__``. Idempotent:
        a genuine 0.0 (total disagreement) recomputes to 0.0, and a supplied non-zero
        value is left untouched — preserving the prior ``__post_init__`` semantics.
        """
        if self.agreement == 0.0:
            votes = [v for v in self.votes if not v.superseded]
            mc_votes = [v for v in self.multi_choice_votes if not v.superseded]
            if votes:
                agreeing = sum(1 for v in votes if v.verdict == self.final_verdict)
                object.__setattr__(self, "agreement", agreeing / len(votes))
            elif mc_votes and self.final_multi_choice_verdict:
                # For multi-choice, count votes matching the final selected index.
                final_idx = self.final_multi_choice_verdict.selected_index
                if final_idx is None:
                    # Genuine abstain with no option selected (forced-choice error, no NA
                    # option): agreement is the fraction of votes that likewise abstained.
                    agreeing = sum(1 for v in mc_votes if v.selected_index is None)
                else:
                    agreeing = sum(1 for v in mc_votes if v.selected_index == final_idx)
                object.__setattr__(self, "agreement", agreeing / len(mc_votes))
        return self

    @property
    def score_value(self) -> float:
        """Get the score contribution (0-1) for this criterion."""
        if self.final_verdict is not None:
            return 1.0 if self.final_verdict == CriterionVerdict.MET else 0.0
        if self.final_multi_choice_verdict is not None:
            return self.final_multi_choice_verdict.value
        return 0.0

    @property
    def is_na(self) -> bool:
        """Check if this criterion was marked NA or CANNOT_ASSESS."""
        if self.final_verdict == CriterionVerdict.CANNOT_ASSESS:
            return True
        if self.final_multi_choice_verdict is not None:
            return self.final_multi_choice_verdict.na
        return False

    @property
    def is_error(self) -> bool:
        """Whether the final verdict was driven entirely by judge-call failures."""
        return self.error is not None


class EnsembleEvaluationReport(BaseModel):
    """Evaluation report with ensemble voting details.

    Extends EvaluationReport with per-judge breakdown and agreement metrics.

    Attributes:
        score: The final aggregated score (0-1 if normalized). ``None`` when there is no
            score: grading FAILED (an error report: no judge results, or every criterion's
            judgment failed), or no criterion is left to score (under the SKIP strategy,
            every final verdict abstains).
        raw_score: The unnormalized weighted sum. ``None`` exactly when ``score`` is.
        llm_raw_score: Same as raw_score (for compatibility with EvaluationReport).
        report: Per-criterion breakdown with ensemble voting details.
        judge_scores: Each judge's own score over the whole rubric (from its own verdicts),
            keyed by ``judge_id``. ``None`` when that judge's whole-rubric score is
            undefined: by role, a judge that votes only on some criteria (e.g. an
            escalation judge) is ``None`` on every item, even an item where it happened to
            vote on every criterion, so the entry's meaning never depends on the item; and
            on an item where every vote of the judge failed (it judged nothing) or none of
            its verdicts is left to score.
        mean_agreement: Average agreement across all criteria, or None when there
            are no criteria to agree on (empty rubric) / agreement was not measured.
        cannot_assess_count: Number of criteria with CANNOT_ASSESS final verdict.
        token_usage: Total token usage across all judges.
        completion_cost: Total cost across all judges.
        error: Error message if grading failed: no judge results, or "Every criterion's
            judgment failed: ..." when each criterion's verdict stands in for failed calls
            (each keeps its own error). When set, ``score``, ``raw_score`` and
            ``llm_raw_score`` are ``None``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    score: float | None
    raw_score: float | None = None
    llm_raw_score: float | None = None
    report: list[EnsembleCriterionReport] | None = None
    judge_scores: dict[str, float | None] = Field(default_factory=dict)
    mean_agreement: float | None = None
    cannot_assess_count: int = 0
    token_usage: TokenUsage | None = None
    completion_cost: float | None = None
    error: str | None = None


# ============================================================================
# Few-Shot Configuration Types
# ============================================================================


@dataclass
class FewShotExample:
    """A single few-shot example for criterion evaluation.

    Attributes:
        submission: The content that was evaluated: text (plain or JSON-serialized), an
            ``Image``, or a document of text and images (``Content``).
        verdict: The ground truth verdict for this criterion.
        reason: Optional explanation for why the verdict was assigned. ``CriterionGrader``
            takes it from the training item's ``DataItem.ground_truth_reasons`` for this
            criterion (None when the item has none) and shows it in the prompt only when
            ``FewShotConfig.include_reason`` is True.

    Example:
        >>> example = FewShotExample(
        ...     submission="The Industrial Revolution began in Britain...",
        ...     verdict=CriterionVerdict.MET,
        ...     reason="Correctly identifies Britain as origin"
        ... )
    """

    submission: Content
    verdict: CriterionVerdict
    reason: str | None = None


@dataclass
class FewShotConfig:
    """Configuration for few-shot example selection.

    Under ``CriterionGrader(llm_calls="per_item")``, where an LLM judge grades an item's whole
    rubric in one call, an example is a whole training item, shown once per call and labelled
    on every criterion it has a label for, and ``n_examples`` and ``balance_verdicts`` apply
    to those items (see each attribute).

    Attributes:
        n_examples: Total number of examples to include per criterion, an integer >= 1
            (fewer are shown when fewer training items are eligible). Under
            ``llm_calls="per_item"``, the number of examples per call: whole training items,
            each labelled on every criterion.
        balance_verdicts: If True, attempt to balance examples across label classes — verdicts
            (MET/UNMET/CANNOT_ASSESS) for binary criteria, option indices for multi-choice
            criteria. If False, randomly sample without balancing. (The name is historical; the
            balancing logic is class-agnostic and applies to both criterion types.) Under
            ``llm_calls="per_item"``, balancing each criterion's labels is impossible when
            every example is shared by all criteria, so True means greedy label coverage
            instead: each pick is the item showing the most (criterion, label) pairs that no
            picked item shows yet, the earlier in the seeded order on a tie, never an item
            whose submission was picked already; once no item adds a pair, the remaining
            slots are filled in the seeded order. The selection is deterministic for a seed
            and judge. False takes the first items of the seeded order.
        include_reason: If True, each example shows its training item's written reason for
            the criterion, from ``DataItem.ground_truth_reasons``, after its verdict or
            selected option. An example whose item has no reason for that criterion (the
            entry or the whole list is None) is shown without one, so with no reasons in the
            training data the prompts are the same as with False. Reasons never change which
            examples are selected.
        seed: Random seed for reproducible sampling: None or an integer. When None,
            ``CriterionGrader`` uses its own ``seed``.

    Raises:
        ValueError: On construction (and on ``dataclasses.replace``) if ``n_examples`` is
            not an integer >= 1, ``balance_verdicts`` or ``include_reason`` is not a
            ``bool``, or ``seed`` is neither None nor an integer. Any integer type counts
            (numpy integers too) and is stored as a plain ``int``; a ``bool`` is never taken
            for an integer. ``CriterionGrader`` checks its config again, so a field set
            after construction is refused there. The grader's own ``seed``, which fills an
            unset ``seed``, is not checked here.

    Example:
        >>> config = FewShotConfig(
        ...     n_examples=3,
        ...     balance_verdicts=True,
        ...     seed=42
        ... )
    """

    n_examples: int = 3
    balance_verdicts: bool = True
    include_reason: bool = False
    seed: int | None = None

    def __post_init__(self) -> None:
        """Validate the configuration, storing integer fields as plain ``int``.

        Raises:
            ValueError: If ``n_examples`` is not an integer >= 1, ``seed`` is neither None
                nor an integer, or ``balance_verdicts`` or ``include_reason`` is not a bool
                (``bool`` is never taken for an integer).
        """
        name = type(self).__name__
        n_examples = _as_int(self.n_examples)
        if n_examples is None or n_examples < 1:
            raise ValueError(f"{name}.n_examples must be an integer >= 1; got {self.n_examples!r}")
        self.n_examples = n_examples
        for flag in ("balance_verdicts", "include_reason"):
            value = getattr(self, flag)
            if not isinstance(value, bool):
                raise ValueError(f"{name}.{flag} must be True or False; got {value!r}")
        if self.seed is not None:
            seed = _as_int(self.seed)
            if seed is None:
                raise ValueError(f"{name}.seed must be None or an integer; got {self.seed!r}")
            self.seed = seed
