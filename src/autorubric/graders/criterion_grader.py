"""Unified criterion-based grader with compositional few-shot and ensemble support."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import itertools
import logging
import math
import numbers
import random
import warnings
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, get_args, overload

from pydantic import BaseModel

from autorubric import llm_media
from autorubric.content import (
    Content,
    _content_digest,
    _content_identity,
    _has_images,
    _images,
    _is_content,
    _load_content,
    _load_content_async,
    _media_kinds,
    _normalize_content,
    _Normalized,
)
from autorubric.decision import (
    _CONFIGURATION_ERROR_NOTE,
    _REGISTRY_IN_PACKAGE,
    _TYPESAFE_PROVIDER,
    DecisionModelConfig,
    _configuration_error,
    _DecisionClient,
    _describe,
    _is_real_number,
    _judge_capabilities,
    _provider,
    answer_to_report,
    build_state,
    question_id,
    state_images,
)
from autorubric.decision_providers import decision_client
from autorubric.graders.base import Grader, _caller_stacklevel
from autorubric.llm import (
    GenerateResult,
    LLMClient,
    LLMConfig,
    _caches_prompts,
    _is_configuration_error,
    _is_payment_required,
    _litellm_accepts,
    _litellm_supports_vision,
    _prefix_reaches_cache_minimum,
    classify_grading_error,
)
from autorubric.prompts import (
    FEW_SHOT_SYSTEM_PROMPT_ADDITION,
    GRADER_SYSTEM_PROMPT_DEFAULT,
    MULTI_CHOICE_FEW_SHOT_ADDITION,
    MULTI_CHOICE_SYSTEM_PROMPT,
    _binary_criterion_block,
    _few_shot_prefix,
    _format_few_shot_examples,
    _format_multi_choice_examples,
    _format_rubric_examples,
    _multi_choice_criterion_block,
    _multi_choice_few_shot_prefix,
    _pre_1_7_few_shot_user_prompt,
    _pre_1_7_rubric_user_prompt,
    _pre_1_7_system_prompt,
    _pre_1_7_user_prompt,
    _rubric_examples_prefix,
    _shared_user_content,
    build_few_shot_user_prompt,
    build_multi_choice_few_shot_user_prompt,
    build_multi_choice_user_prompt,
    build_rubric_system_prompt,
    build_rubric_user_prompt,
    build_user_prompt,
    multi_choice_system_prompt,
)
from autorubric.scoring import _every_judgment_failed, score_reports
from autorubric.types import (
    AggregatedMultiChoiceVerdict,
    AggregationStrategy,
    CannotAssessConfig,
    Criterion,
    CriterionJudgment,
    CriterionReport,
    CriterionVerdict,
    EnsembleCriterionReport,
    EnsembleEvaluationReport,
    FewShotConfig,
    FewShotExample,
    JudgeVote,
    LengthPenalty,
    LLMCalls,
    MultiChoiceJudgeVote,
    MultiChoiceJudgment,
    MultiChoiceVerdict,
    NominalAggregation,
    OrdinalAggregation,
    RubricCriterionJudgment,
    RubricJudgment,
    TokenUsage,
    _as_int,
    _binary_worst_verdict,
)
from autorubric.utils import _normalize_guidelines

if TYPE_CHECKING:
    from autorubric.dataset import DataItem, RubricDataset

logger = logging.getLogger(__name__)


def _derive_shuffle_rng(
    master_seed: int,
    item_key: str,
    criterion_idx: int,
    judge_id: str,
) -> random.Random:
    """Derive a deterministic, concurrency-safe RNG for option shuffling.

    Produces a unique random.Random instance for each combination of
    master seed, item content, criterion, and judge.
    """
    key = f"{master_seed}:{item_key}:{criterion_idx}:{judge_id}"
    derived = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) % (2**31)
    return random.Random(derived)


# Sentinel used in the item-key slot of ``_derive_shuffle_rng`` for few-shot example
# selection. Few-shot examples are a fixed property of the judge, not of the item being
# graded, so the per-call item content is intentionally not part of the key. Called per
# criterion, a judge draws examples for each criterion, keyed on the criterion's index; under
# ``llm_calls="per_item"`` it draws whole training items once, with ``-1`` in the criterion
# slot for the whole rubric.
FEW_SHOT_DOMAIN = "few_shot"

# The judge_id a grader built with ``judge_model_config`` gives its one judge. That judge's
# LLM client keeps the plain response-cache key; every other LLM judge caches under its
# judge_id, so judges polling one model keep their own answers (see ``LLMClient``).
_SINGLE_JUDGE_ID = "default"


def _ground_truth_reason(item: DataItem, criterion_idx: int) -> str | None:
    """A training item's written reason for its ground truth on a criterion, if it has one.

    The reason rides along with the few-shot example drawn from the item; it never
    affects which items are drawn.
    """
    reasons = item.ground_truth_reasons
    return reasons[criterion_idx] if reasons is not None else None


def _earlier_system_prompt(system_prompt: str, earlier: str) -> dict[str, str]:
    """The ``earlier_system_prompt`` argument of ``LLMClient.generate``, if one is needed.

    ``earlier`` is the system prompt releases up to 1.9.2 sent for the call. It is passed
    only when it differs from ``system_prompt``, so that replies they cached are still read.
    """
    return {} if earlier == system_prompt else {"earlier_system_prompt": earlier}


def _count(n: int, noun: str) -> str:
    """``n`` and ``noun``, plural unless ``n`` is 1."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _binary_label(label: CriterionVerdict | str) -> CriterionVerdict | None:
    """A binary criterion's training label as its verdict, or ``None`` if it names none.

    A label is a ``CriterionVerdict`` or its value (``"MET"``), as ``resolve_ground_truth``
    reads it. A label that names no verdict (``"yes"``) cannot label a few-shot example.
    """
    try:
        return CriterionVerdict(label)
    except ValueError:
        return None


def _posed_question(criterion: Criterion) -> tuple[object, ...]:
    """The question an LLM judge is asked about a criterion, which its labels answer.

    Two criteria pose the same question when a ground-truth label of one is a label of the
    other, so a few-shot example of one is an example of the other. That is what the judge
    is shown and what a label names: the criterion's kind and requirement; for a binary
    criterion its criterion type (a negative weight asks whether the submission makes an
    error, which changes what MET means); for a multi-choice criterion its options, each
    option's label and NA flag, in order, since a label is resolved to an option's position.
    Pass the criterion as the judge is shown it (``CriterionGrader._effective_criterion``).
    The weight's magnitude, the name, option values, ``scale_type`` and ``aggregation`` are
    not shown to the judge and do not change what a label means, so they are left out.
    """
    if criterion.options is None:
        return ("binary", criterion.requirement, criterion.weight < 0)
    options = tuple((option.label, option.na) for option in criterion.options)
    return ("multi_choice", criterion.requirement, options)


def _why_examples_do_not_apply(
    question: tuple[object, ...], training_question: tuple[object, ...] | None
) -> str:
    """Why a graded criterion's question is not the training criterion's, for a warning.

    Args:
        question: The graded criterion's ``_posed_question``.
        training_question: The training rubric's criterion's at the same index, or ``None``
            when the training rubric has none there.
    """
    if training_question is None:
        return "the training rubric has no criterion at its index"
    kind, requirement, rest = question
    training_kind, training_requirement, training_rest = training_question
    if kind != training_kind:
        return (
            f"it is {str(kind).replace('_', '-')} and the training rubric's criterion at "
            f"its index is {str(training_kind).replace('_', '-')}"
        )
    differences = []
    if requirement != training_requirement:
        differences.append("requirement")
    if rest != training_rest:
        differences.append("criterion type" if kind == "binary" else "options")
    what = " and ".join(differences)
    return f"it differs from the training rubric's criterion at its index in its {what}"


_ESCALATION_NAMES_CHECKED: ContextVar[bool] = ContextVar("_ESCALATION_NAMES_CHECKED", default=False)
"""True while a batch (``EvalRunner.run``, ``fill_ground_truth``) grades a dataset's items.
The batch checked the cascade's ``EscalationConfig.per_criterion`` names against the union
of its items' rubrics before grading (``_escalation_names_checked``), so
``CriterionGrader.judge`` skips its per-rubric check: with per-item rubrics a name absent
from one item's rubric may be in another's."""


def _escalation_names_checked(
    grader: Grader, dataset: RubricDataset
) -> contextlib.AbstractContextManager[None]:
    """Check a cascade's ``per_criterion`` names once for a batch grading ``dataset``'s items.

    Thresholds are looked up by criterion name, and with per-item rubrics a name absent from
    one item's rubric can be in another's, so a batch checks the names once, against every
    item's rubric (``get_item_rubric``), and warns about the names no item's rubric has.
    Wrap the batch's grading in ``with _escalation_names_checked(grader, dataset):``. The
    check runs when this is called, so that its warning names the code that asked for
    grading (a ``contextlib`` frame is not autorubric's); the context returned sets
    ``_ESCALATION_NAMES_CHECKED`` for the grading inside it, tasks started there included,
    so that ``CriterionGrader.judge`` skips its per-rubric check. A grader that is not a
    ``CriterionGrader`` is neither checked nor flagged.

    Args:
        grader: The batch's grader.
        dataset: The dataset whose items the batch grades.

    Returns:
        The context to grade the items in.
    """
    if not isinstance(grader, CriterionGrader):
        return contextlib.nullcontext()
    grader._check_escalation_names(
        (dataset.get_item_rubric(idx).rubric for idx in range(len(dataset))),
        "any item's rubric",
    )
    return _escalation_names_marked_checked()


@contextlib.contextmanager
def _escalation_names_marked_checked() -> Iterator[None]:
    """Set ``_ESCALATION_NAMES_CHECKED`` for the body of the ``with`` statement."""
    token = _ESCALATION_NAMES_CHECKED.set(True)
    try:
        yield
    finally:
        _ESCALATION_NAMES_CHECKED.reset(token)


def _combine_errors(errors: list[str | None]) -> str | None:
    """Combine per-judge error strings into an ensemble-level error.

    Returns a combined message only when *every* contributing judge errored (so the
    final verdict was driven entirely by failures). Returns None if any judge produced
    a genuine judgment, or if there were no contributing judges.
    """
    if not errors or any(e is None for e in errors):
        return None
    return " | ".join(e for e in errors if e is not None)


def _aggregate_error(votes: Sequence[JudgeVote | MultiChoiceJudgeVote]) -> str | None:
    """Ensemble error string for a list of votes (see ``_combine_errors``).

    Single source of truth for the ensemble-level ``error`` across both the binary
    (``JudgeVote``) and multi-choice (``MultiChoiceJudgeVote``) aggregation paths.
    """
    return _combine_errors([v.error for v in votes])


def _join_vote_reasons(votes: Sequence[JudgeVote | MultiChoiceJudgeVote]) -> str | None:
    """Ensemble ``final_reason`` for a list of votes: ``"judge_id: reason"`` per vote,
    joined with ``" | "``.

    Votes whose ``reason`` is ``None`` (the judge gives no explanation) are skipped by an
    identity check, not a truthiness check, so an LLM vote with an empty explanation still
    renders as ``"judge_id: "``. ``None`` when no vote carried a reason. Single source for
    both the binary and multi-choice aggregation paths.
    """
    reasons = [f"{v.judge_id}: {v.reason}" for v in votes if v.reason is not None]
    return " | ".join(reasons) if reasons else None


def _inject_affected_criteria(reason: str | None, judgment: object) -> str | None:
    """Append an [Affects: #i, #j] tag when the judgment carries non-empty affected_criteria.

    Shared by the binary and multi-choice success paths so the structured-output
    affected_criteria convention (used by meta-rubric evaluation) behaves identically
    for both criterion types.
    """
    affected = getattr(judgment, "affected_criteria", None)
    if affected:
        tag = ", ".join(f"#{i}" for i in affected)
        reason = f"{reason} [Affects: {tag}]"
    return reason


def _require_llm_reason(reason: str | None) -> str:
    """Return an LLM judgment's tagged reason, rejecting a null one.

    ``reason`` is the judgment's ``explanation`` after ``_inject_affected_criteria``. An
    LLM judge always explains its verdict, so its reason is a string, possibly empty;
    ``reason is None`` is reserved for judges that return probabilities instead of text.
    A null explanation (possible only with a custom response format that makes the field
    optional) is therefore a malformed judgment. It raises ``ValueError``, which
    ``classify_grading_error`` routes as ``parse``, exactly as the report's own validation
    did while ``reason`` was a plain ``str``. Like that validation, the check applies to
    the reason as stored, after tagging: a tagged null explanation is the string
    ``"None [Affects: ...]"`` and is accepted, as it always was.

    Shared by the binary and multi-choice success paths. Each calls it only after reading
    the judgment's required fields (its verdict field and ``explanation``), so a judgment
    that lacks one of them still fails on the missing field (an ``unknown`` error), as it
    did when the report's own validation made this check.

    Raises:
        ValueError: If ``reason`` is ``None``.
    """
    if reason is None:
        raise ValueError("LLM judgment has no explanation (explanation is null)")
    return reason


def _top_tied_keys(scores: Mapping[int, float]) -> list[int]:
    """Option indices tied for the maximum score (vote count or summed judge weight).

    Used to surface mode/weighted_mode tie candidates for resolution via
    ``Criterion.worst_option_among``. A clear winner yields a single-element list.
    """
    top = max(scores.values())
    return [i for i, s in scores.items() if s == top]


def _check_judge_weight(weight: object, judge_id: object) -> None:
    """Refuse a judge weight that is not a positive, finite real number (no ``bool``).

    Aggregation sums judge weights (``weighted``, ``weighted_mean``, ``weighted_mode``)
    and compares their sums with zero (``unanimous``, ``any``), so a zero, negative or
    non-finite weight would silently change verdicts: a zero-weight UNMET vote could not
    block ``unanimous``, and weights of +1 and -1 could cancel out.

    Raises:
        ValueError: If ``weight`` is not a positive, finite number.
    """
    if (
        isinstance(weight, bool)
        or not isinstance(weight, numbers.Real)
        or not math.isfinite(weight)
        or weight <= 0
    ):
        raise ValueError(
            f"Judge {judge_id!r} has weight {weight!r}; a judge weight must be a positive, "
            "finite number"
        )


def _check_llm_calls(llm_calls: object) -> None:
    """Refuse an ``llm_calls`` value that is not one of ``LLMCalls``.

    The one check of ``CriterionGrader`` and of an offline cascade replay and calibration
    (``autorubric.escalation.replay_escalation`` and ``calibrate_escalation``), so all three
    accept the same values and refuse others with the same message.

    Raises:
        ValueError: If ``llm_calls`` is neither ``"per_criterion"`` nor ``"per_item"``.
    """
    if llm_calls not in get_args(LLMCalls):
        raise ValueError(f"llm_calls must be one of {get_args(LLMCalls)}; got {llm_calls!r}")


def _check_multi_choice_aggregation(name: str, strategy: object, strategies: Any) -> None:
    """Refuse a multi-choice aggregation ``strategy`` that is not one of ``strategies``.

    ``strategies`` is ``OrdinalAggregation`` or ``NominalAggregation``, and ``name`` is what
    the message calls the value. The one check of the grader's ``ordinal_aggregation`` and
    ``nominal_aggregation`` settings and of the strategy each aggregation applies, so an
    unknown strategy is never aggregated as another one.

    Raises:
        ValueError: If ``strategy`` is not one of the strategies.
    """
    if strategy not in get_args(strategies):
        raise ValueError(f"{name} must be one of {get_args(strategies)}; got {strategy!r}")


@dataclass
class JudgeSpec:
    """Specification for a single judge in an ensemble.

    ``judge_model_config`` is the preferred keyword for the judge's configuration, and the
    positional form is unchanged. ``llm_config=`` keeps working without a warning: it is
    the name of the stored dataclass field, which is deliberately not renamed so that
    ``dataclasses.fields``/``asdict``/``replace``, the ``repr``, equality and pickles stay
    exactly as they were. ``dataclasses.replace`` therefore takes ``llm_config=``, and
    passing both ``judge_model_config=`` and ``llm_config=`` raises ``ValueError``.

    The configuration decides the judge's kind: an ``LLMConfig`` makes an LLM judge, which
    is asked about each criterion in its own call (or about every criterion of an item in
    one call, when the grader's ``llm_calls`` is ``"per_item"``), and a
    ``DecisionModelConfig`` makes a decision-model judge, which is asked about every
    criterion of an item in one request. Both kinds mix freely in one ensemble.

    Attributes:
        llm_config: The judge's model configuration, an ``LLMConfig`` or a
            ``DecisionModelConfig`` (the stored field; also readable and writable as the
            ``judge_model_config`` property).
        judge_id: Unique identifier for this judge (e.g., "gpt-4", "claude-sonnet").
        weight: Voting weight for weighted aggregation (default 1.0); a positive, finite
            number.

    Example:
        >>> gemini = LLMConfig(model="gemini/gemini-3-flash-preview")
        >>> JudgeSpec(judge_model_config=gemini, judge_id="gemini")
        >>> JudgeSpec(gemini, "gemini", weight=2.0)  # positional form
        >>> JudgeSpec(DecisionModelConfig(model="jev-latest"), "jev")  # a decision model
    """

    llm_config: LLMConfig | DecisionModelConfig
    judge_id: str
    weight: float = 1.0

    # ``@dataclass`` keeps an ``__init__`` defined in the class body instead of generating
    # one, while ``fields()``, ``repr``, ``__eq__``, ``__match_args__`` and ``replace()``
    # are still derived from the three fields above. The overloads are the two accepted
    # call shapes; the sentinel defaults tell a missing argument from an explicit ``None``.
    @overload
    def __init__(
        self,
        llm_config: LLMConfig | DecisionModelConfig,
        judge_id: str,
        weight: float = 1.0,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        judge_model_config: LLMConfig | DecisionModelConfig,
        judge_id: str,
        weight: float = 1.0,
    ) -> None: ...

    def __init__(
        self,
        llm_config: Any = dataclasses.MISSING,
        judge_id: Any = dataclasses.MISSING,
        weight: float = 1.0,
        *,
        judge_model_config: Any = dataclasses.MISSING,
    ) -> None:
        """Initialize from ``judge_model_config`` (or its stored-field name ``llm_config``).

        Args:
            llm_config: The judge's model configuration, positionally or by the stored
                field name. Mutually exclusive with ``judge_model_config``.
            judge_id: Unique identifier for this judge.
            weight: Voting weight for weighted aggregation (default 1.0); a positive,
                finite number.
            judge_model_config: The judge's model configuration (preferred keyword).

        Raises:
            ValueError: If both ``judge_model_config`` and ``llm_config`` are passed, or if
                ``weight`` is not a positive, finite number.
            TypeError: If the configuration or ``judge_id`` is missing.
        """
        if judge_model_config is not dataclasses.MISSING:
            if llm_config is not dataclasses.MISSING:
                raise ValueError(
                    "Pass only one of judge_model_config and llm_config "
                    "(llm_config is the stored field name of judge_model_config)"
                )
            llm_config = judge_model_config
        missing = []
        if llm_config is dataclasses.MISSING:
            missing.append("'judge_model_config' (or its alias 'llm_config')")
        if judge_id is dataclasses.MISSING:
            missing.append("'judge_id'")
        if missing:
            # Mirror Python's own wording; a lone judge_id is exactly the positional
            # argument the generated dataclass __init__ used to report.
            kind = "positional argument" if missing == ["'judge_id'"] else "argument"
            plural = "s" if len(missing) > 1 else ""
            raise TypeError(
                f"JudgeSpec.__init__() missing {len(missing)} required {kind}{plural}: "
                + " and ".join(missing)
            )
        _check_judge_weight(weight, judge_id)
        self.llm_config = llm_config
        self.judge_id = judge_id
        self.weight = weight

    @property
    def judge_model_config(self) -> LLMConfig | DecisionModelConfig:
        """The judge's model configuration (read/write alias of the ``llm_config`` field)."""
        return self.llm_config

    @judge_model_config.setter
    def judge_model_config(self, value: LLMConfig | DecisionModelConfig) -> None:
        self.llm_config = value


def _repeated_judge_ids(judges: Iterable[JudgeSpec]) -> list[str]:
    """The ``judge_id``s that more than one of ``judges`` has, each once, sorted."""
    counts = Counter(judge.judge_id for judge in judges)
    return sorted(judge_id for judge_id, count in counts.items() if count > 1)


@dataclass(frozen=True)
class EscalationConfig:
    """Configuration of a confidence cascade: which LLM judges take over, and when.

    Passed as ``CriterionGrader(escalation=...)`` to a grader whose one judge is a decision
    model. The decision model answers every criterion of an item, in its one request per
    item; a criterion is **escalated** when its vote errored, abstained (``CANNOT_ASSESS``
    or an NA option), or has a ``confidence`` below the criterion's threshold
    (``threshold_for``). The escalation judges vote on the escalated criteria only, and
    only their votes decide such a criterion's verdict (aggregated with the grader's
    ``aggregation`` / ``ordinal_aggregation`` / ``nominal_aggregation``); the decision
    model's vote is kept with ``superseded=True`` and never used as a fallback. An
    escalation judge is called as the grader's ``llm_calls`` says: by default once per
    escalated criterion, about that criterion alone; under ``llm_calls="per_item"`` once
    per item with any escalated criterion, about the whole rubric, keeping its judgments
    of the escalated criteria only. Either way each call is the one the judge would make
    in the same grader without the cascade.

    Validated at construction (``dataclasses.replace`` validates again) and frozen: its
    fields cannot be reassigned. The ``judges`` list and the ``per_criterion`` dict can
    still be changed in place, so a grader validates and keeps its own copy
    (``dataclasses.replace``) when it is built; later changes to the config do not reach
    it.

    Attributes:
        judges: The escalation judges, LLM judges only, in order. A bare ``LLMConfig``
            given to the constructor becomes ``[JudgeSpec(config, "escalation")]``. To
            compare a cascade with a separate LLM run judge for judge (the same prompts,
            option shuffles and few-shot examples included), grade that run with these
            judges (``judges=escalation.judges``, their ``judge_id``s included) and the
            cascade's ``seed``, ``llm_calls`` and other LLM settings (``replay_escalation``
            lists them).
        threshold: A criterion is escalated when the decision model's confidence is below
            it, in [0, 1]. ``0.0`` escalates only errors and abstentions; ``1.0`` everything
            short of certainty.
        per_criterion: Thresholds for particular criteria, keyed by criterion name (each
            in [0, 1]); other criteria, and unnamed ones, use ``threshold``. A grader
            checks the names against the rubrics it grades and warns about names that
            match no criterion.

    Example:
        >>> jev = DecisionModelConfig(model="jev-latest")
        >>> grader = CriterionGrader(
        ...     judge_model_config=jev,
        ...     escalation=EscalationConfig(
        ...         judges=LLMConfig(model="gemini/gemini-3-flash-preview"),
        ...         threshold=0.72,
        ...         per_criterion={"factuality": 0.95},
        ...     ),
        ... )
    """

    judges: list[JudgeSpec]
    threshold: float
    per_criterion: Mapping[str, float] | None = None

    # ``@dataclass`` keeps an ``__init__`` defined in the class body; ``fields()``, ``repr``,
    # ``__eq__`` and ``replace()`` still come from the three fields above. The constructor
    # takes ``judges`` in a wider form than the stored field, which always holds the list.
    def __init__(
        self,
        judges: LLMConfig | Sequence[JudgeSpec],
        threshold: float,
        per_criterion: Mapping[str, float] | None = None,
    ) -> None:
        """Validate and store the configuration.

        Args:
            judges: One LLM judge as a bare ``LLMConfig`` (its ``judge_id`` is
                ``"escalation"``), or a non-empty list of ``JudgeSpec`` of LLM judges.
            threshold: The confidence threshold, in [0, 1].
            per_criterion: Thresholds by criterion name, each in [0, 1]. Copied.

        Raises:
            ValueError: If ``judges`` is empty, holds anything but ``JudgeSpec``, or names
                a decision model; if ``threshold`` or a ``per_criterion`` threshold is not a
                number in [0, 1]; or if ``per_criterion`` is not a mapping from criterion
                names (strings).
        """
        name = type(self).__name__
        if isinstance(judges, LLMConfig):
            specs = [JudgeSpec(judge_model_config=judges, judge_id="escalation")]
        elif isinstance(judges, DecisionModelConfig):
            raise ValueError(
                f"{name}.judges must be LLM judges, not a decision model "
                "(DecisionModelConfig): they judge the criteria the decision model escalates"
            )
        elif isinstance(judges, (list, tuple)):
            specs = list(judges)
        else:
            raise ValueError(
                f"{name}.judges must be an LLMConfig or a list of JudgeSpec; "
                f"got {type(judges).__name__}"
            )
        if not specs:
            raise ValueError(f"{name}.judges must name at least one judge")
        for i, spec in enumerate(specs):
            if not isinstance(spec, JudgeSpec):
                raise ValueError(
                    f"{name}.judges[{i}] must be a JudgeSpec; got {type(spec).__name__} "
                    "(a single judge can be passed as a bare LLMConfig, not in a list)"
                )
        ids = [s.judge_id for s in specs if isinstance(s.llm_config, DecisionModelConfig)]
        if ids:
            raise ValueError(
                f"{name}.judges must be LLM judges, not decision models: "
                f"{', '.join(map(repr, ids))} {'is a' if len(ids) == 1 else 'are'} "
                "DecisionModelConfig; escalation judges judge the criteria the decision model "
                "escalates"
            )
        per_criterion = _check_thresholds(
            threshold,
            per_criterion,
            threshold_name=f"{name}.threshold",
            per_criterion_name=f"{name}.per_criterion",
        )
        # Frozen: the generated __setattr__ refuses assignment, so store past it.
        object.__setattr__(self, "judges", specs)
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "per_criterion", per_criterion)

    def threshold_for(self, criterion: Criterion) -> float:
        """The confidence threshold below which ``criterion`` is escalated.

        Its ``per_criterion`` threshold, looked up by the criterion's name, else
        ``threshold``; an unnamed criterion always gets ``threshold``.
        """
        return _threshold_for(criterion, self.threshold, self.per_criterion)


def _check_thresholds(
    threshold: float,
    per_criterion: Mapping[str, float] | None,
    *,
    threshold_name: str,
    per_criterion_name: str,
) -> dict[str, float] | None:
    """Validate a cascade's escalation thresholds; return the per-criterion ones as a copy.

    The one check of ``EscalationConfig`` and of an offline cascade replay
    (``autorubric.escalation.replay_escalation``), so both accept exactly the same
    thresholds.

    Args:
        threshold: The global threshold, which must be a real number in [0, 1] (no ``bool``;
            NaN fails the range).
        per_criterion: ``None``, or a mapping from criterion names (``str``) to thresholds,
            each a real number in [0, 1].
        threshold_name: How error messages name ``threshold``.
        per_criterion_name: How error messages name ``per_criterion``.

    Returns:
        ``per_criterion`` copied into a ``dict``, or ``None``.

    Raises:
        ValueError: If a threshold is not a real number in [0, 1], or if ``per_criterion``
            is not a mapping from criterion names.
    """
    if not (_is_real_number(threshold) and 0 <= threshold <= 1):
        raise ValueError(f"{threshold_name} must be a number in [0, 1]; got {threshold!r}")
    if per_criterion is None:
        return None
    if not isinstance(per_criterion, Mapping):
        raise ValueError(
            f"{per_criterion_name} must map criterion names to thresholds; "
            f"got {type(per_criterion).__name__}"
        )
    for key, value in per_criterion.items():
        if not isinstance(key, str):
            raise ValueError(f"{per_criterion_name} keys are criterion names (str); got {key!r}")
        if not (_is_real_number(value) and 0 <= value <= 1):
            raise ValueError(
                f"{per_criterion_name}[{key!r}] must be a number in [0, 1]; got {value!r}"
            )
    return dict(per_criterion)


def _threshold_for(
    criterion: Criterion, threshold: float, per_criterion: Mapping[str, float] | None
) -> float:
    """The confidence threshold below which a cascade escalates ``criterion``.

    Its ``per_criterion`` threshold, looked up by the criterion's name, else ``threshold``;
    an unnamed criterion always gets ``threshold``. The one lookup of
    ``EscalationConfig.threshold_for`` and of an offline cascade replay
    (``autorubric.escalation.replay_escalation``), so both escalate the same criteria.
    """
    if per_criterion is not None and criterion.name is not None:
        return per_criterion.get(criterion.name, threshold)
    return threshold


def _warn_unknown_threshold_names(
    per_criterion: Mapping[str, float] | None,
    rubrics: Iterable[Iterable[Criterion]],
    *,
    source: str,
    where: str,
) -> bool:
    """Warn about per-criterion thresholds whose names match no criterion of ``rubrics``.

    Thresholds are looked up by criterion name (``_threshold_for``), so such a name sets no
    threshold; it is most likely a typo or a stale name. The warning is a ``UserWarning``
    attributed to the code that called autorubric. The one check of a live cascade
    (``CriterionGrader._check_escalation_names``) and of an offline cascade replay
    (``autorubric.escalation.replay_escalation``).

    Args:
        per_criterion: The thresholds by criterion name, if any.
        rubrics: The criteria the names are checked against, as one or more rubrics.
        source: What ``per_criterion`` is, for the message (e.g.
            ``"EscalationConfig.per_criterion"``).
        where: What ``rubrics`` are, for the message (e.g. "the rubric being graded").

    Returns:
        Whether it warned. It never does without per-criterion thresholds.
    """
    if not per_criterion:
        return False
    names = {criterion.name for criterion in itertools.chain.from_iterable(rubrics)}
    unknown = [name for name in per_criterion if name not in names]
    if not unknown:
        return False
    warnings.warn(
        f"{source} names {', '.join(map(repr, unknown))} match no criterion of {where}; "
        "thresholds are looked up by criterion name, so these have no effect",
        UserWarning,
        stacklevel=_caller_stacklevel(),
    )
    return True


@dataclass
class CriterionResult:
    """Result from evaluating a single criterion by a single judge.

    ``usage`` and ``cost`` belong to the call that produced the result. An LLM judge called
    per criterion (the grader's default ``llm_calls``) makes one call per criterion, so each
    result carries its own. A decision-model judge makes one request per item, and an LLM
    judge under ``llm_calls="per_item"`` one call per item; that request's or call's usage
    and cost ride on the judge's first result for the item (for a cascade's escalation
    judge, which keeps results for the escalated criteria only, the first escalated
    criterion's), and its other results carry ``None``, so
    ``JudgeCriterionResults.total_usage``/``total_cost`` are the per-item totals however
    the judge was called. ``cost`` is ``None`` when it is unknown.
    """

    report: CriterionReport
    usage: TokenUsage | None = None
    cost: float | None = None


@dataclass
class JudgeCriterionResults:
    """All criterion results from a single judge, one entry per criterion, in rubric order.

    ``role`` is the judge's part in grading the item. A ``"primary"`` judge (every judge of
    a grader without a cascade, and a cascade's decision model) judges every criterion, so
    each entry is a result. An ``"escalation"`` judge of a cascade has a result only at the
    criteria the decision model escalated (under ``llm_calls="per_item"`` its one call
    answers every criterion, and only the escalated criteria's answers are kept) and holds
    ``None`` at the others; its list is full-length all the same, so every judge's entries
    line up by criterion index. ``reports``, ``total_usage`` and ``total_cost`` cover the
    judge's results; the totals count each of the judge's calls or requests once, whether
    it made one per criterion or one per item (see ``CriterionResult``).
    """

    judge_id: str
    weight: float
    criterion_results: list[CriterionResult | None] = field(default_factory=list)
    role: Literal["primary", "escalation"] = "primary"

    @property
    def reports(self) -> list[CriterionReport]:
        return [r.report for r in self.criterion_results if r is not None]

    @property
    def total_usage(self) -> TokenUsage | None:
        usages = [r.usage for r in self.criterion_results if r is not None and r.usage is not None]
        return sum(usages, TokenUsage()) if usages else None

    @property
    def total_cost(self) -> float | None:
        costs = [r.cost for r in self.criterion_results if r is not None and r.cost is not None]
        return sum(costs) if costs else None


def _escalates(report: CriterionReport, threshold: float) -> bool:
    """Whether a cascade escalates the criterion its decision model judged in ``report``.

    It does when the judgment failed (any ``error`` category), when the decision model
    abstained (``CANNOT_ASSESS``, or an NA option), and when its ``confidence`` is below
    ``threshold``. A failed judgment has no confidence; nor, therefore, can it clear the
    threshold. The one rule of the live cascade (``CriterionGrader.judge``) and of an
    offline replay (``autorubric.escalation.replay_escalation``).
    """
    return (
        report.is_error
        or report.is_na
        or report.confidence is None
        or report.confidence < threshold
    )


_T = TypeVar("_T")


async def _gather_or_cancel(*aws: Awaitable[_T]) -> list[_T]:
    """``asyncio.gather`` that cancels the awaitables still running when one of them raises.

    A grade that raises (a judge's configuration error, see ``_failed_judgment_result``) has
    no use for its other calls, so they are cancelled instead of being left to run, and
    bill, after it has failed. What raises is the first exception, as with
    ``asyncio.gather``; ``asyncio.TaskGroup`` would raise an exception group instead.
    """
    tasks = [asyncio.ensure_future(aw) for aw in aws]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        raise


def _is_judge_configuration_error(exc: BaseException) -> bool:
    """Whether ``exc`` is an error a grade raises for a judge's configuration error.

    It is either the ``ValueError`` ``_failed_judgment_result`` raises, chained from the
    provider's exception, or an error marked by ``_configuration_error`` (its
    ``_CONFIGURATION_ERROR_NOTE``): a decision model that does not accept images or whose
    capabilities neither the registry nor its config declares (``_image_capabilities``),
    an LLM judge not known to accept images (``_llm_image_refusal``), or an SDK too old to
    send images. Callers
    that keep going past an item that failed to grade (``fill_ground_truth``) can thus tell
    it from such a failure: it fails every item alike.
    """
    if _CONFIGURATION_ERROR_NOTE in getattr(exc, "__notes__", ()):
        return True
    return isinstance(exc, ValueError) and _is_configuration_error(exc.__cause__)


_CAPABILITY_FLAGS = {"image": "images", "audio": "audio", "video": "video", "pdf": "pdf"}
"""The capability flag that says a decision model accepts each kind of media."""

_KIND_NAMES = {"image": "images", "audio": "audio", "video": "video", "pdf": "PDFs"}
"""How messages name each kind of media."""


def _image_capabilities(judge: JudgeSpec, kinds: Iterable[str] = ("image",)) -> Mapping[str, Any]:
    """The images decision-model judge ``judge``'s model accepts: its capabilities.

    Read by the one lookup, ``_judge_capabilities``: the judge's
    ``DecisionModelConfig.capabilities`` when set, else autorubric's decision-model
    registry entry for its model (``decision_model_capabilities``). Only for content
    holding images; text never needs an entry.

    Args:
        judge: The decision-model judge.
        kinds: The kinds of media (``Media.kind``) the model must accept: its entry's
            ``images`` flag for ``"image"``, and its ``audio``, ``video`` and ``pdf`` flags
            (absent means it does not) for the others.

    Raises:
        ValueError: Marked as a configuration error (``_configuration_error``), naming the
            judge and its model, if neither ``capabilities`` nor the registry lists the
            model, or the entry says it does not accept one of ``kinds``.
    """
    config = cast(DecisionModelConfig, judge.llm_config)
    model = config.model
    capabilities = _judge_capabilities(config)
    if capabilities is None:
        # The wording for images alone is the one this check has always had.
        asked = (
            "whether it accepts images"
            if set(kinds) <= {"image"}
            else "which media it accepts (images, audio, video, pdf)"
        )
        raise _configuration_error(
            ValueError(
                f"Judge {judge.judge_id!r} uses decision model {model!r}, which is not in "
                f"autorubric's decision-model registry ({_REGISTRY_IN_PACKAGE}, inside the "
                f"installed package); add an entry saying {asked}, or pass "
                "DecisionModelConfig(capabilities=...)"
            )
        )
    for kind in sorted(kinds, key=list(_CAPABILITY_FLAGS).index):
        flag = _CAPABILITY_FLAGS[kind]
        if capabilities.get(flag, False):
            continue
        if config.capabilities is not None:
            remedy = f"its DecisionModelConfig(capabilities=...) says {flag}: false"
        elif kind == "image" and _provider(config) == _TYPESAFE_PROVIDER:
            remedy = "use jev-1.14.0 or later"
        else:
            remedy = f"autorubric's decision-model registry does not say {flag}: true"
        raise _configuration_error(
            ValueError(
                f"Judge {judge.judge_id!r} uses {model!r}, which does not accept "
                f"{_KIND_NAMES[kind]}; {remedy}"
            )
        )
    return capabilities


_KIND_FLAGS = {"image": "images", "audio": "audio", "video": "video", "pdf": "pdf"}


def _llm_image_refusal(judge: JudgeSpec, *, declared: bool, kind: str = "image") -> ValueError:
    """The configuration error refusing LLM judge ``judge`` content holding ``kind`` of
    media (images, audio, video or PDFs).

    ``declared`` says whether its ``LLMConfig`` says it does not accept them
    (``images=False``, ``audio=False``, ...); otherwise LiteLLM's model map does not list
    its model as accepting them and nothing declares that it does. Marked by
    ``_configuration_error``, so ``fill_ground_truth`` raises it.
    """
    model = getattr(judge.llm_config, "model", None)
    names, flag = _KIND_NAMES[kind], _KIND_FLAGS[kind]
    if declared:
        message = (
            f"Judge {judge.judge_id!r} uses LLM {model!r}, which does not accept {names}; "
            f"its LLMConfig({flag}=False) says so"
        )
    else:
        message = (
            f"Judge {judge.judge_id!r} uses LLM {model!r}, which LiteLLM does not list as "
            f"accepting {names}; if it does, pass LLMConfig({flag}=True)"
        )
    return _configuration_error(ValueError(message))


def _failed_judgment_result(
    criterion: Criterion,
    judge_id: str,
    error: Exception,
    *,
    shuffle_order: list[int] | None = None,
) -> CriterionResult:
    """The result a judge gets for ``criterion`` when judging it failed with ``error``.

    The single source of failure reports for every judge kind: an LLM judge's failed call
    (once for each criterion asked about in it), a decision model's failed request (once
    for each criterion posed in it), an answer that cannot be used, and a criterion a
    decision model cannot be asked about. The failure is classified by
    ``classify_grading_error`` and logged with the judge's id. A configuration error
    (``_is_configuration_error``: LiteLLM's ``UnsupportedParamsError``, a 401, 402 (no
    credits left, ``_is_payment_required``, said so in the message), 403 (but OpenRouter's
    moderation 403) or 404 from the provider or TypeSafe, the OpenAI SDK's refusal to build
    its client) is not a failed judgment: it fails every call the judge makes, so it is
    raised, never routed (#40). Infrastructure (API/network) and parse/validation failures
    are not the submission's fault, so they abstain: ``CANNOT_ASSESS`` (binary) or ``na=True``
    (multi-choice), which the default ``CannotAssessStrategy.SKIP`` excludes from scoring,
    instead of a score-affecting worst-case verdict. Only truly unknown errors keep the
    conservative worst case. The report surfaces the failure structurally (``error``,
    prefixed with the category; see ``is_error``) and in ``reason``, and carries no usage
    or cost.

    Args:
        criterion: The criterion as evaluated (after its NA option is guaranteed).
        judge_id: The judge whose judgment failed.
        error: The exception the failure raised.
        shuffle_order: The option permutation the judge was shown for a multi-choice
            criterion, if any, recorded on the report.

    Returns:
        The failure's ``CriterionResult``.

    Raises:
        ValueError: If ``error`` is a configuration error, naming the judge, chained from
            ``error``. The grade raises it, so ``EvalRunner`` fails the item with it (and
            ``fail_fast`` stops the run on the first item).
    """
    if _is_configuration_error(error):
        cause = (
            "the provider answered 402 Payment Required (the account has no credits left, "
            "or a billing problem): "
            if _is_payment_required(error)
            else ""
        )
        raise ValueError(
            f"Judge {judge_id!r} is misconfigured ({type(error).__name__}), so every call "
            f"it makes fails: {cause}{error}"
        ) from error
    category = classify_grading_error(error)
    # The outcome fields each criterion kind's report has always been built with, so the
    # report is the same pydantic object field for field (fields set included).
    outcome: dict[str, Any]
    if criterion.options is None:
        if category == "unknown":
            verdict = _binary_worst_verdict(criterion.weight)
        else:
            verdict = CriterionVerdict.CANNOT_ASSESS
        logger.warning(
            f"Error evaluating criterion '{criterion.requirement[:50]}...' "
            f"with judge '{judge_id}' [{category}]: {error}"
        )
        outcome = {"verdict": verdict}
    else:
        logger.warning(
            f"Error evaluating multi-choice criterion '{criterion.requirement[:50]}...' "
            f"with judge '{judge_id}' [{category}]: {error}"
        )

        options = criterion.options
        if category == "unknown":
            # Conservative worst case, weight-sign-aware, among scored (non-NA)
            # options only — mirrors the binary worst case (MET if weight < 0 else
            # UNMET). Never auto-select an NA option for an unknown error; NA/skip
            # is reserved for infrastructure/parse failures. Ties resolve to the
            # first such option in declaration order (deterministic). The shared
            # helper is also used by the metrics layer's na_mode="as_unmet" remap
            # so the two layers cannot drift.
            worst_idx, worst_option = criterion.worst_scored_option()
            multi_choice_verdict = MultiChoiceVerdict(
                selected_index=worst_idx,
                selected_label=worst_option.label,
                value=worst_option.value,
                na=False,
            )
        else:
            # Infrastructure/parse: abstain (excluded under SKIP). Prefer a genuine
            # NA option — guaranteed when auto_na_option is on — so the abstain verdict
            # points at a real na=True option (resolves the contradiction for the
            # default case). With no NA option (forced-choice + no author NA) emit a
            # GENUINE abstain that selects no option (selected_index/label=None), rather
            # than forcing na=True onto a scored option (the old contradiction). It
            # stays na=True → excluded under SKIP, so infra/parse never penalizes.
            na_idx = criterion.na_option_index
            if na_idx is not None:
                na_option = options[na_idx]
                multi_choice_verdict = MultiChoiceVerdict(
                    selected_index=na_idx,
                    selected_label=na_option.label,
                    value=na_option.value,
                    na=True,
                )
            else:
                multi_choice_verdict = MultiChoiceVerdict(
                    selected_index=None,
                    selected_label=None,
                    value=0.0,
                    na=True,
                )
        outcome = {
            "verdict": None,
            "multi_choice_verdict": multi_choice_verdict,
            "shuffle_order": shuffle_order,
        }

    report = CriterionReport(
        requirement=criterion.requirement,
        **outcome,
        reason=f"Judge call failed ({category}): {str(error)}",
        error=f"{category}: {str(error)}",
        weight=criterion.weight,
        name=criterion.name,
        options=criterion.options,
        scale_type=criterion.scale_type,
        aggregation=criterion.aggregation,
    )
    return CriterionResult(report=report, usage=None, cost=None)


def _ensemble_evaluation_report(
    ensemble_reports: list[EnsembleCriterionReport],
    judge_scores: dict[str, float | None],
    score: Callable[[list[CriterionReport], bool], float | None],
    *,
    normalize: bool,
    token_usage: TokenUsage | None,
    completion_cost: float | None,
) -> EnsembleEvaluationReport:
    """An item's report, from its criteria's ensemble reports.

    ``score`` and ``raw_score`` are the weighted score over the final verdicts (normalized as
    ``normalize`` says, and raw), ``None`` when no criterion is left to score. When every
    criterion's judgment failed (its verdict stands in for failed judge calls; in a
    cascade, the escalation judges', even where the decision model judged it), the item
    has no score at all: ``score``, ``raw_score`` and ``llm_raw_score`` are ``None`` and
    ``error`` says so, as for any failed grade, whatever the ``CannotAssessStrategy``.
    ``mean_agreement`` is the criteria's mean ``agreement`` (``None`` for an empty rubric,
    never a fabricated 1.0), and ``cannot_assess_count`` counts the criteria whose final
    verdict abstains (``CANNOT_ASSESS`` or an NA option).
    Shared by ``CriterionGrader.aggregate`` and the offline cascade replay
    (``autorubric.escalation.replay_escalation``), so a replayed report is assembled
    exactly as a live one.

    Args:
        ensemble_reports: The item's criterion reports, in rubric order.
        judge_scores: Each judge's own score over the rubric (``None`` where undefined).
        score: The weighted scoring of criterion reports (``None`` when none is left to
            score), called as
            ``score(reports, normalize)`` (``score_reports`` under the grader's
            ``CannotAssessConfig``).
        normalize: Whether ``score`` is normalized to [0, 1].
        token_usage: The item's token usage, if known.
        completion_cost: The item's cost, if known.

    Returns:
        The item's ``EnsembleEvaluationReport``.
    """
    # The final verdicts as criterion reports, for scoring.
    final_reports = []
    for er in ensemble_reports:
        if er.final_multi_choice_verdict is not None:
            # Multi-choice criterion
            final_reports.append(
                CriterionReport(
                    weight=er.criterion.weight,
                    requirement=er.criterion.requirement,
                    name=er.criterion.name,
                    options=er.criterion.options,
                    scale_type=er.criterion.scale_type,
                    aggregation=er.criterion.aggregation,
                    verdict=None,  # Binary verdict is None
                    multi_choice_verdict=er.final_multi_choice_verdict,
                    reason=er.final_reason,
                )
            )
        else:
            # Binary criterion
            final_reports.append(
                CriterionReport(
                    weight=er.criterion.weight,
                    requirement=er.criterion.requirement,
                    name=er.criterion.name,
                    verdict=er.final_verdict,
                    reason=er.final_reason,
                )
            )
    error: str | None = None
    final_score: float | None = None
    raw_score: float | None = None
    if _every_judgment_failed(ensemble_reports):
        # Every criterion's judgment failed: its verdict only stands in for failed judge
        # calls, so the item has no score, and its report says why, as a failed grade's does.
        errors = list(dict.fromkeys(er.error for er in ensemble_reports if er.error is not None))
        error = f"Every criterion's judgment failed: {errors[0]}"
        if len(errors) > 1:
            others = len(errors) - 1
            error += f" (and {others} other error{'s' if others > 1 else ''})"
    else:
        final_score = score(final_reports, normalize)
        raw_score = score(final_reports, False)

    # Calculate agreement
    mean_agreement = (
        sum(er.agreement for er in ensemble_reports) / len(ensemble_reports)
        if ensemble_reports
        else None  # No criteria to agree on -> not measured (never fabricate 1.0)
    )

    # Count CANNOT_ASSESS (binary) and NA (multi-choice)
    cannot_assess_count = sum(
        1
        for er in ensemble_reports
        if (er.final_verdict == CriterionVerdict.CANNOT_ASSESS)
        or (er.final_multi_choice_verdict is not None and er.final_multi_choice_verdict.na)
    )

    return EnsembleEvaluationReport(
        score=final_score,
        raw_score=raw_score,
        llm_raw_score=raw_score,
        report=ensemble_reports,
        judge_scores=judge_scores,
        mean_agreement=mean_agreement,
        cannot_assess_count=cannot_assess_count,
        token_usage=token_usage,
        completion_cost=completion_cost,
        error=error,
    )


class CriterionGrader(Grader[EnsembleEvaluationReport]):
    """Unified criterion-based grader with compositional few-shot and ensemble support.

    This grader evaluates each criterion independently and supports:
    - Single-judge mode (via judge_model_config)
    - Ensemble mode with multiple judges (via judges)
    - Few-shot prompting (via training_data + few_shot_config)

    All combinations work: single judge, single + few-shot, ensemble, ensemble + few-shot.

    Parameters are orthogonal:
    - judge_model_config OR judges: Choose single-judge or ensemble mode
    - training_data + few_shot_config: Enable few-shot prompting (applies to every LLM judge)

    A judge is an LLM (``LLMConfig``) or a decision model (``DecisionModelConfig``), alone
    or mixed in one ensemble. An LLM judge is asked about each criterion in its own call. A
    decision-model judge is asked about the whole rubric in **one request per item**: the
    submission goes once as shared state and every criterion it can express becomes one
    question; a criterion it cannot express fails alone, and a failed request fails every
    criterion posed in it, through the same failure routing as an LLM judge's failed call.
    Its votes carry ``probabilities`` and ``confidence`` and no explanation (``reason`` is
    ``None``). In a mixed ensemble every judge votes on every criterion, and the votes
    aggregate exactly as an all-LLM ensemble's do.

    With ``llm_calls="per_item"``, each LLM judge of ``judge_model_config`` or ``judges`` is
    asked about the whole rubric in **one call per item** instead, as a decision model is:
    the submission and its context are sent once; the system prompt embeds the binary and
    multi-choice system prompts, for the kinds of criteria the rubric has, as guides to
    apply to each criterion separately and independently; every criterion is listed under
    its decision-model question id (``c0``, ``c1``, ...), posed as in a per-criterion call
    and with its options shuffled exactly as there; and the answer (``RubricJudgment``) maps
    back to one result per criterion. A missing or unusable answer fails only its criterion
    (``parse``), a failed call fails every criterion, and the call's usage and cost ride on
    the item's first result. With few-shot examples, the call shows whole training items,
    each once with its ground truth for every criterion, instead of examples drawn for each
    criterion. Votes, aggregation and scoring are the same in both modes. A cascade's
    escalation judges make that call too, but only for an item with an escalated criterion,
    and keep only the escalated criteria's results (see below).

    A confidence cascade (``escalation=EscalationConfig(...)``) puts one decision model
    first and LLM judges behind it. The decision model judges every criterion in its one
    request per item; a criterion it errored or abstained on, or answered with a
    ``confidence`` below the criterion's threshold, is escalated, and each escalation judge
    votes on the escalated criteria only. Called per criterion, an escalation judge is
    asked about each escalated criterion in a call of its own. Under
    ``llm_calls="per_item"`` it is asked about the whole rubric in one call, made only for
    an item with an escalated criterion; its judgments of the other criteria are
    discarded, a failed call fails its votes on the escalated criteria, and the call's
    usage and cost ride on the first escalated criterion's result. Either way each call is
    the one the judge would make in an otherwise identical grader without the cascade (the
    same ``seed``, ``judge_id`` and LLM settings, ``llm_calls`` included). An escalated
    criterion's report is marked ``escalated=True``, keeps the decision model's vote with
    ``superseded=True``, and takes its verdict from the escalation judges' votes alone,
    aggregated as any ensemble's; it never falls back to the decision model's vote. The
    decision model's ``judge_scores`` entry is its own score over every criterion; an
    escalation judge's is ``None`` by role, as it votes only where the decision model
    escalated, even on an item where every criterion escalated.

    Some settings exist for LLM judges only. Few-shot examples, the system prompts and
    ``shuffle_options`` apply to the LLM judges of a mixed ensemble or a cascade and never
    reach a decision model; so does ``llm_calls``. A grader whose judges are all decision
    models rejects few-shot examples and warns when a system prompt is given,
    ``shuffle_options`` is ``False`` or ``llm_calls`` is ``"per_item"``, since it has no judge
    to apply them to. A custom response format describes a generated judgment, which only an
    LLM judge produces, so it cannot be combined with any decision-model judge; it describes
    one criterion's judgment, so it cannot be combined with ``llm_calls="per_item"`` either.

    Example:
        >>> from autorubric import DecisionModelConfig, LLMConfig, FewShotConfig, RubricDataset
        >>> from autorubric.graders import CriterionGrader, JudgeSpec
        >>>
        >>> # Single LLM
        >>> grader = CriterionGrader(
        ...     judge_model_config=LLMConfig(model="gemini/gemini-3-flash-preview")
        ... )
        >>>
        >>> # Single LLM + few-shot
        >>> train, test = dataset.split_train_test(n_train=100)
        >>> grader = CriterionGrader(
        ...     judge_model_config=LLMConfig(model="gemini/gemini-3-flash-preview"),
        ...     training_data=train,
        ...     few_shot_config=FewShotConfig(n_examples=3),
        ... )
        >>>
        >>> # Ensemble
        >>> grader = CriterionGrader(
        ...     judges=[
        ...         JudgeSpec(LLMConfig(model="gemini/gemini-3-flash-preview"), "gemini"),
        ...         JudgeSpec(LLMConfig(model="anthropic/claude-sonnet-4-5-20250929"), "claude"),
        ...     ],
        ...     aggregation="majority",
        ... )
        >>>
        >>> # Ensemble + few-shot
        >>> grader = CriterionGrader(
        ...     judges=[JudgeSpec(...), JudgeSpec(...)],
        ...     aggregation="majority",
        ...     training_data=train,
        ...     few_shot_config=FewShotConfig(n_examples=3),
        ... )
        >>>
        >>> # Single LLM, one call per item for the whole rubric
        >>> grader = CriterionGrader(
        ...     judge_model_config=LLMConfig(model="gemini/gemini-3-flash-preview"),
        ...     llm_calls="per_item",
        ... )
        >>>
        >>> # Decision model: one request per item for the whole rubric
        >>> grader = CriterionGrader(judge_model_config=DecisionModelConfig(model="jev-latest"))
        >>>
        >>> # Mixed ensemble of a decision model and an LLM
        >>> grader = CriterionGrader(
        ...     judges=[
        ...         JudgeSpec(DecisionModelConfig(model="jev-latest"), "jev"),
        ...         JudgeSpec(LLMConfig(model="gemini/gemini-3-flash-preview"), "gemini"),
        ...     ],
        ... )
        >>>
        >>> # Cascade: the decision model first, an LLM for what it is unsure of
        >>> grader = CriterionGrader(
        ...     judge_model_config=DecisionModelConfig(model="jev-latest"),
        ...     escalation=EscalationConfig(
        ...         judges=LLMConfig(model="gemini/gemini-3-flash-preview"), threshold=0.72
        ...     ),
        ... )
    """

    # Class-level defaults of the cascade state and of ``llm_calls``: a grader whose
    # ``__init__`` never ran (a subclass that skips it, or one unpickled from a version
    # without them) has no cascade and calls its LLM judges per criterion, and a grader has
    # not warned about unknown ``per_criterion`` names until ``judge`` does.
    _escalation: EscalationConfig | None = None
    _escalation_names_warned: bool = False
    _llm_calls: LLMCalls = "per_criterion"
    # The question each criterion of the training rubric posed when the few-shot examples
    # were drawn (``_prepare_examples``); ``None`` for a grader whose ``__init__`` never ran,
    # which reads the training rubric as it is now (``_training_question``).
    _training_questions: tuple[tuple[object, ...], ...] | None = None
    # The (criterion index, graded question) pairs ``judge`` has warned get no few-shot
    # examples (``_warn_examples_not_shown``); none for a grader whose ``__init__`` never ran.
    _examples_not_shown_warned: frozenset[tuple[int, tuple[object, ...]]] = frozenset()
    # Each training submission holding images, loaded, while ``_prepare_examples`` draws the
    # examples (``_example_submission``); ``None`` at any other time.
    _loaded_example_submissions: dict[_Normalized, _Normalized] | None = None
    # What LiteLLM's model map said of each LLM judge's model when the grader was first to
    # send it images (``_llm_accepts_images``), by model; ``None`` until then, and for a
    # grader whose ``__init__`` never ran.
    _litellm_image_support: dict[str, bool] | None = None
    # Likewise for audio, video and PDFs (``_llm_accepts``), by model and kind.
    _litellm_media_support: dict[tuple[str, str], bool] | None = None

    def __init__(
        self,
        *,
        # Single-judge mode
        judge_model_config: LLMConfig | DecisionModelConfig | None = None,
        # Ensemble mode (mutually exclusive with judge_model_config)
        judges: list[JudgeSpec] | None = None,
        aggregation: AggregationStrategy = "majority",
        # Multi-choice aggregation strategies
        ordinal_aggregation: OrdinalAggregation = "mean",
        nominal_aggregation: NominalAggregation = "mode",
        # Few-shot mode (orthogonal - applies to every LLM judge)
        training_data: RubricDataset | None = None,
        few_shot_config: FewShotConfig | None = None,
        # Common parameters
        system_prompt: str | None = None,
        multi_choice_system_prompt: str | None = None,
        length_penalty: LengthPenalty | None = None,
        normalize: bool = True,
        cannot_assess_config: CannotAssessConfig | None = None,
        # Position bias mitigation
        shuffle_options: bool = True,
        # Multi-choice abstain channel
        auto_na_option: bool = True,
        # Reproducibility
        seed: int | None = None,
        # Structured output override for binary criteria
        binary_response_format: type[BaseModel] | None = None,
        # Structured output override for multi-choice criteria
        multi_choice_response_format: type[BaseModel] | None = None,
        # Confidence cascade: LLM judges behind a decision model
        escalation: EscalationConfig | None = None,
        # LLM calls per item: one per criterion, or one for the whole rubric
        llm_calls: LLMCalls = "per_criterion",
        # Deprecated alias of judge_model_config (every parameter is keyword-only, so
        # its position at the end changes no call)
        llm_config: LLMConfig | DecisionModelConfig | None = None,
    ):
        """Initialize the criterion grader.

        Args:
            judge_model_config: Configuration of the single judge (single-judge mode), which
                is given ``judge_id="default"``: an ``LLMConfig`` for an LLM judge or a
                ``DecisionModelConfig`` for a decision-model judge. Mutually exclusive with
                judges.
            judges: List of JudgeSpec for ensemble mode, each an LLM or a decision model,
                each with its own ``judge_id``. Mutually exclusive with judge_model_config.
            aggregation: Strategy for aggregating votes in ensemble mode (binary criteria).
            ordinal_aggregation: Strategy for aggregating ordinal multi-choice votes.
                Central tendency: "mean", "median", "weighted_mean", "mode". Conservative/
                permissive (analogs of binary unanimous/any): "min" (lowest selected
                option) / "max" (highest selected option).
            nominal_aggregation: Strategy for aggregating nominal multi-choice votes.
                Options: "mode", "weighted_mode", "unanimous". "unanimous" abstains via the
                NA option on disagreement, or falls back to mode + warns if there is no NA
                option.
            training_data: Dataset for few-shot examples. If provided, enables few-shot
                prompting for the LLM judges; examples are selected for, and sent to, LLM
                judges only, never to a decision-model judge, whose request is exactly what
                it would be without them. An example shows its item's ground truth for the
                criterion and, when ``few_shot_config.include_reason`` is True, the item's
                written reason for it (``DataItem.ground_truth_reasons``), if any. Called per
                criterion, a judge is shown examples drawn for each criterion separately.
                Under ``llm_calls="per_item"`` an example is a whole training item, shown
                once in the judge's one call per item with its ground truth (and reason) for
                every criterion it has a label for; only an item with at least one label,
                each of which resolves (a verdict for a binary criterion, an option for a
                multi-choice one), is eligible. Either way each judge draws its own
                examples, and the training data needs a global rubric, which says what each
                label means.
                Examples are drawn for that rubric's criteria and shown for the criterion at
                the same index of the rubric being graded only when the two pose the same
                question, as the judge is shown each: the same kind and requirement, for a
                binary criterion the same criterion type (a negative weight or not), for a
                multi-choice criterion the same options (labels and NA flags) in the same
                order, the NA option ``auto_na_option`` adds included. Any other graded
                criterion, or one beyond the training rubric, gets no examples (no judgment
                in a whole-rubric example); weight magnitude, name, option values,
                ``scale_type`` and ``aggregation`` do not matter. Likewise a training item
                with its own rubric (``DataItem.rubric``) lends its label for a criterion
                only when its own criterion at that index poses the training rubric's
                question (under ``llm_calls="per_item"``, its example has no judgment for
                the others). Both rubrics are read as they are when the grader is built:
                changing the training rubric afterwards changes no prompt. Grading a
                criterion shown no examples this way warns (``UserWarning``, once per grader
                per criterion index and graded question), naming the criterion and why; a
                training item's own rubric that lends no label warns nothing.
            few_shot_config: Configuration for few-shot example selection (LLM judges only).
                The grader validates and keeps its own copy, so changing the config after
                the grader is built does not affect it.
                Under ``llm_calls="per_item"``, ``n_examples`` counts the training items
                each call shows and ``balance_verdicts`` selects them by greedy label
                coverage (see ``FewShotConfig``).
            system_prompt: Custom system prompt for binary criteria. Applies to LLM judges
                only (a decision model's request has no system prompt); in a mixed ensemble
                the LLM judges use it.
            multi_choice_system_prompt: Custom system prompt for multi-choice criteria. Applies
                to LLM judges only, like ``system_prompt``. It is sent as given, whether or
                not the criteria of a call offer an NA option.
            length_penalty: Optional length penalty configuration.
            normalize: If True, normalize score to [0, 1]. If False, return raw sum.
            cannot_assess_config: Configuration for handling CANNOT_ASSESS verdicts.
            shuffle_options: If True (default), randomize the order of multi-choice options
                presented to the LLM to mitigate position bias. Each judge/call sees a
                different random order, and responses are mapped back to original indices.
                Disable for deterministic behavior in tests. Applies to LLM judges only: a
                decision model's question offers the options in the rubric's order, and in a
                mixed ensemble the LLM judges shuffle as set here.
            auto_na_option: If True (default), auto-inject a canonical NA / "cannot assess"
                option into any multi-choice criterion that lacks one, giving the judge a
                first-class abstain channel analogous to binary CANNOT_ASSESS. The injected
                option is appended at the end (highest index) so existing option indices are
                preserved. Set False for forced-choice classification (the judge must pick a
                scored option). Never strips an author-supplied NA option — author intent wins.
                The default multi-choice system prompt describes the abstain channel only
                when the criteria of the call offer an NA option, so with False a criterion
                that has none is judged under a prompt that names no abstain option.
            seed: Master seed for all non-LLM randomness (option shuffling, few-shot
                example selection). Auto-generated when None so that randomness is always
                pinned and reproducible. Any integer is accepted (numpy integers too) and
                kept as a plain ``int``; a ``bool`` or a float is refused. Inspect via the
                ``seed`` property after construction.
            binary_response_format: Pydantic model to use as the structured output schema
                for binary criterion judgments. Must be a subclass of (or compatible with)
                CriterionJudgment. If the model includes an ``affected_criteria`` field
                (list[int]), matching indices are injected as an ``[Affects: ...]`` tag
                into the reason string. Defaults to CriterionJudgment. LLM judges only: it
                describes a generated judgment, which a decision model does not produce, so
                it cannot be combined with any decision-model judge.
            multi_choice_response_format: Pydantic model to use as the structured output
                schema for multi-choice criterion judgments. Must be a subclass of (or
                compatible with) MultiChoiceJudgment. If the model includes an
                ``affected_criteria`` field (list[int]), matching indices are injected as
                an ``[Affects: ...]`` tag into the reason string (same convention as
                binary_response_format). Defaults to MultiChoiceJudgment. LLM judges only,
                like binary_response_format.
            escalation: Makes the grader a confidence cascade (see the class docstring):
                the escalation judges, all LLMs, vote only on the criteria the decision
                model errored or abstained on or answered with a confidence below the
                criterion's threshold. The grader's one judge (``judge_model_config``, or a
                single ``JudgeSpec`` in ``judges``) must then be a decision model. The
                escalation judges count as judges for the LLM-only settings: few-shot
                examples, the system prompts, ``shuffle_options`` and ``llm_calls`` apply to
                them. The grader validates and keeps its own copy of the config
                (``dataclasses.replace``), so changing the config's lists in place later
                does not affect it.
            llm_calls: How each LLM judge, a cascade's escalation judges included, is called
                for an item: ``"per_criterion"`` (the default), one call per criterion, or
                ``"per_item"``, one call for the whole rubric (see the class docstring). An
                escalation judge calls only where the decision model escalated: once per
                escalated criterion, or once, about the whole rubric, for an item with any
                escalated criterion, keeping its judgments of the escalated criteria only.
                ``"per_item"`` sends the submission once instead of once per criterion but
                generates every criterion's judgment in one reply, so ``max_tokens`` and
                ``timeout`` must allow for the whole rubric's answer: a reply cut off at
                ``max_tokens`` fails every criterion. It also shapes few-shot examples: under
                ``"per_item"`` they are whole training items, each labelled on every
                criterion (see ``training_data``). Applies to LLM judges only; a decision
                model always makes one request per item. The name counts LLM calls per item;
                it is unrelated to ``compute_metrics(per_item_metrics=...)`` and to per-item
                rubrics.
            llm_config: Deprecated alias of ``judge_model_config``; builds the same single
                judge and emits a ``DeprecationWarning``.

        Raises:
            ValueError: If neither judge_model_config nor judges is provided, if both are
                provided, or if both judge_model_config and its deprecated alias
                llm_config are provided; if escalation is given while the grader's judges
                are not exactly one decision model, with a ``judge_id`` that repeats among
                the decision model and the escalation judges, or with a config that no
                longer validates (its ``judges`` list or ``per_criterion`` dict changed in
                place since it was built, e.g. emptied); if llm_calls is not
                ``"per_criterion"`` or ``"per_item"``; if seed is neither None nor an
                integer (a ``bool`` or a float such as ``1.0`` is refused, since the seed
                keys the RNGs as text); if few_shot_config or training_data is
                given while every judge is a decision model (few-shot examples apply to LLM
                judges only), or training_data has no global rubric; if few_shot_config
                no longer validates (a field set after it was built, e.g. a negative
                ``n_examples``; see ``FewShotConfig``); if
                binary_response_format or multi_choice_response_format is given while any
                judge is a decision model, or with ``llm_calls="per_item"``;
                or if a decision-model judge has no API key, has a key the SDK would reject
                (anything but printable ASCII without whitespace), or has a resolved base
                URL (``api_base`` or the ``TYPESAFE_BASE_URL`` environment variable) that is
                not an absolute http(s) URL free of whitespace and control characters,
                query, fragment and credentials, or whose host the SDK's HTTP stack cannot
                encode (e.g. a non-ASCII name that is not a valid internationalized domain
                name). Such a judge fails here, never as an abstention or a worst case on
                every item.
            ImportError: If a judge is a decision model and the TypeSafe SDK is not
                installed (``pip install 'autorubric[typesafe]'``).

        Warns:
            UserWarning: If system_prompt or multi_choice_system_prompt is not None,
                shuffle_options is False, or llm_calls is ``"per_item"``, while every judge
                is a decision model: these settings apply to LLM judges only, so they have
                no effect. One warning per setting that differs from its default (None,
                None, True and ``"per_criterion"``); a cascade's escalation judges are LLM
                judges, so a cascade never warns.
            FutureWarning: If a ``judge_id`` repeats among ``judges``. Judges that share
                one are conflated: those of one kind (LLM or decision model) all call the
                model of the last of them, and all share one ``judge_scores`` entry, one set
                of per-judge metrics, and the same option shuffles and few-shot examples.
                Grading is otherwise unchanged; a repeat will be a ``ValueError`` in the
                next major version, as it already is in a cascade.
        """
        if llm_config is not None:
            if judge_model_config is not None:
                raise ValueError(
                    "Pass only one of judge_model_config and llm_config "
                    "(llm_config is a deprecated alias of judge_model_config)"
                )
            warnings.warn(
                "llm_config is deprecated; use judge_model_config",
                DeprecationWarning,
                stacklevel=2,
            )
            judge_model_config = llm_config

        super().__init__(length_penalty=length_penalty, normalize=normalize)

        # Validate: must have either judge_model_config or judges, not both, not neither
        if judge_model_config is None and judges is None:
            raise ValueError("Must provide either judge_model_config or judges")
        if judge_model_config is not None and judges is not None:
            raise ValueError("Cannot provide both judge_model_config and judges")

        # Normalize to ensemble representation (single judge = ensemble of 1).
        # The validation above guarantees exactly one of judge_model_config/judges is set,
        # so by this point `judges` in the else branch is a non-None list[JudgeSpec]; the
        # explicit attribute annotation lets the type checker see that without a
        # suppression comment.
        self._judges: list[JudgeSpec]
        if judge_model_config is not None:
            self._judges = [
                JudgeSpec(
                    judge_model_config=judge_model_config, judge_id=_SINGLE_JUDGE_ID, weight=1.0
                )
            ]
        else:
            assert judges is not None
            self._judges = judges

        # The grader's own copy of the cascade config, validated again: the config's list and
        # dict can have been changed in place since it was built, and can be again later.
        # Everything the cascade does reads this copy. Its escalation judges
        # (``_escalation_judges``) are kept apart from ``_judges``, which judge every
        # criterion: they judge only the criteria the decision model escalates. Every other
        # per-judge concern (clients, few-shot examples, the LLM-only settings, the
        # manifest, ``judge_ids``) covers both lists.
        self._escalation = dataclasses.replace(escalation) if escalation is not None else None
        if self._escalation is not None:
            primary = self._judges
            if len(primary) != 1 or not isinstance(primary[0].llm_config, DecisionModelConfig):
                described = [
                    f"{j.judge_id!r} (a decision model)"
                    if isinstance(j.llm_config, DecisionModelConfig)
                    else f"{j.judge_id!r} (an LLM)"
                    for j in primary
                ]
                raise ValueError(
                    "escalation needs exactly one primary judge, a decision model "
                    "(judge_model_config=DecisionModelConfig(...), or judges=[JudgeSpec("
                    "DecisionModelConfig(...), ...)]), which judges every criterion and "
                    f"escalates the ones it is unsure of; got {', '.join(described)}"
                )
            repeated = _repeated_judge_ids((*primary, *self._escalation_judges))
            if repeated:
                raise ValueError(
                    "judge_ids must be unique across the decision model and the escalation "
                    f"judges; repeated: {', '.join(repr(judge_id) for judge_id in repeated)}"
                )
        # A panel's judge_ids should be unique too, but a repeat has always been accepted,
        # so it warns until the next major version makes it the cascade's ValueError. A
        # cascade's primary is one judge, so this never warns for a cascade.
        repeated = _repeated_judge_ids(self._judges)
        if repeated:
            warnings.warn(
                f"judge_ids should be unique; repeated: {', '.join(map(repr, repeated))}. "
                "Judges that share a judge_id are conflated: those of one kind (LLM or "
                "decision model) all call the model of the last of them, and all share one "
                "judge_scores entry, one set of per-judge metrics, and the same option "
                "shuffles and few-shot examples. Give each judge its own judge_id; a "
                "repeated judge_id will be a ValueError in the next major version.",
                FutureWarning,
                stacklevel=2,
            )
        all_judges = [*self._judges, *self._escalation_judges]

        # Checked before any client is built, as the settings below are.
        _check_llm_calls(llm_calls)
        _check_multi_choice_aggregation(
            "ordinal_aggregation", ordinal_aggregation, OrdinalAggregation
        )
        _check_multi_choice_aggregation(
            "nominal_aggregation", nominal_aggregation, NominalAggregation
        )
        # The seed enters every shuffle and few-shot RNG key as text, so a bool or a float
        # would key other draws than the equal integer. Any integer is kept as a plain int
        # (as ``FewShotConfig.seed`` is), so a numpy integer keys what the int does and the
        # manifest records it.
        if seed is not None:
            checked_seed = _as_int(seed)
            if checked_seed is None:
                raise ValueError(f"seed must be None or an integer; got {seed!r}")
            seed = checked_seed

        # Settings a decision-model judge cannot use, checked before any client is built so
        # that a configuration error is reported as one.
        decision_model_ids = [
            j.judge_id for j in all_judges if isinstance(j.llm_config, DecisionModelConfig)
        ]
        every_judge_is_decision_model = 0 < len(decision_model_ids) == len(all_judges)
        if every_judge_is_decision_model and (
            few_shot_config is not None or training_data is not None
        ):
            raise ValueError(
                "few-shot examples apply to LLM judges only, and every judge of this "
                "grader is a decision model: remove few_shot_config and training_data, "
                "or add an LLM judge"
            )
        response_formats = [
            name
            for name, value in (
                ("binary_response_format", binary_response_format),
                ("multi_choice_response_format", multi_choice_response_format),
            )
            if value is not None
        ]
        if response_formats and decision_model_ids:
            raise ValueError(
                f"{' and '.join(response_formats)} cannot be combined with decision-model "
                f"judges ({', '.join(repr(judge_id) for judge_id in decision_model_ids)}): "
                "a response format describes a generated judgment, which only an LLM judge "
                "produces"
            )
        if response_formats and llm_calls == "per_item":
            raise ValueError(
                f"{' and '.join(response_formats)} cannot be combined with "
                "llm_calls='per_item': a response format describes one criterion's judgment, "
                "and a per_item call answers every criterion at once"
            )
        if every_judge_is_decision_model:
            # A setting that differs from its default asks for something no judge here
            # can do: a prompt (None is "no prompt"), shuffle_options=False (a decision
            # model never shuffles, so True, the default, is what it does anyway), or
            # llm_calls="per_item" (it changes how LLM judges are called, and there are none).
            changed = (
                ("system_prompt", system_prompt is not None),
                ("multi_choice_system_prompt", multi_choice_system_prompt is not None),
                ("shuffle_options", not shuffle_options),
                ("llm_calls", llm_calls != "per_criterion"),
            )
            for name, is_changed in changed:
                if is_changed:
                    warnings.warn(
                        f"{name} applies to LLM judges only; this grader has none (every "
                        "judge is a decision model), so it has no effect",
                        UserWarning,
                        stacklevel=2,
                    )

        self._aggregation = aggregation
        self._ordinal_aggregation = ordinal_aggregation
        self._nominal_aggregation = nominal_aggregation
        self._training_data = training_data
        self._cannot_assess_config = cannot_assess_config or CannotAssessConfig()
        self._shuffle_options = shuffle_options
        self._auto_na_option = auto_na_option
        self._llm_calls = llm_calls
        self._seed = seed if seed is not None else random.randint(0, 2**31 - 1)

        # The grader's own copy, validated again (``dataclasses.replace`` reruns
        # ``__post_init__``): a field set on the caller's config after it was built is
        # checked here, and later changes to it do not reach this grader.
        fsc = (
            dataclasses.replace(few_shot_config) if few_shot_config is not None else FewShotConfig()
        )
        # Coordinate few-shot seed with master seed when unset
        if fsc.seed is None and training_data is not None:
            # Set on the copy, not through ``dataclasses.replace``: the check in
            # ``FewShotConfig.__post_init__`` is about a seed the caller set on the config,
            # and the grader's own ``seed``, a plain int, was checked above.
            fsc.seed = self._seed
        self._few_shot_config = fsc
        self._binary_response_format = binary_response_format or CriterionJudgment
        self._multi_choice_response_format = multi_choice_response_format or MultiChoiceJudgment

        # Build system prompts (separate for binary and multi-choice)
        if system_prompt is None:
            self._system_prompt = GRADER_SYSTEM_PROMPT_DEFAULT
            if training_data is not None:
                self._system_prompt += FEW_SHOT_SYSTEM_PROMPT_ADDITION
        else:
            self._system_prompt = system_prompt

        # ``_multi_choice_system_prompt`` is the prompt of a call whose criteria all offer an
        # NA option. The default one is adapted to the criteria of each call
        # (``_multi_choice_system_prompt_for``); a custom one is sent as given.
        self._default_multi_choice_system_prompt = multi_choice_system_prompt is None
        if multi_choice_system_prompt is None:
            self._multi_choice_system_prompt = MULTI_CHOICE_SYSTEM_PROMPT
            if training_data is not None:
                self._multi_choice_system_prompt += MULTI_CHOICE_FEW_SHOT_ADDITION
        else:
            self._multi_choice_system_prompt = multi_choice_system_prompt

        # Create each judge's client: an LLMClient for an LLM judge, its API's client
        # (``decision_client``) for a decision-model judge. Building one resolves its
        # credentials, so a missing SDK or API key fails here rather than on every item.
        self._clients: dict[str, LLMClient] = {}
        self._decision_clients: dict[str, _DecisionClient] = {}
        for judge in all_judges:
            # A spec is mutable, so check the weight it has now, not only the one it was built with
            _check_judge_weight(judge.weight, judge.judge_id)
            config = judge.llm_config
            # Each judge of an ensemble or cascade caches under its own id, so judges sending
            # identical requests never read one another's answers; the lone judge keeps the
            # plain key, and with it the caches of earlier single-judge runs.
            namespace = None if judge.judge_id == _SINGLE_JUDGE_ID else judge.judge_id
            if isinstance(config, DecisionModelConfig):
                self._decision_clients[judge.judge_id] = decision_client(
                    config, cache_namespace=namespace
                )
            else:
                self._clients[judge.judge_id] = LLMClient(config, cache_namespace=namespace)

        # Pre-compute few-shot examples if training data provided
        # Note: For multi-choice, examples are stored as (submission, selected_index, reason)
        self._criterion_examples: dict[tuple[int, str], list[FewShotExample]] = {}
        self._multi_choice_examples: dict[
            tuple[int, str], list[tuple[Content, int, str | None]]
        ] = {}
        # Under llm_calls="per_item": each LLM judge's examples, whole training items in the
        # order its one call per item shows them, each as (submission, labels, reasons): a
        # label per criterion of the training rubric (_item_labels; None where the item has
        # none) and the item's reason for it, if any
        self._item_examples: dict[
            str, list[tuple[Content, list[CriterionVerdict | int | None], list[str | None]]]
        ] = {}
        if training_data is not None:
            self._prepare_examples()
            # Training images go out with every call of the judges that show them, text
            # items' calls included, so those judges are checked now, once.
            self._check_examples_reach_judges_accepting_images()

    @property
    def is_ensemble(self) -> bool:
        """Whether this grader has several judges that each judge every criterion.

        A cascade is not an ensemble: its escalation judges vote only on the criteria its
        decision model escalates.
        """
        return len(self._judges) > 1

    @property
    def _escalation_judges(self) -> list[JudgeSpec]:
        """A cascade's escalation judges (its ``EscalationConfig.judges``); none without one."""
        return self._escalation.judges if self._escalation is not None else []

    @property
    def judge_ids(self) -> list[str]:
        """The ``judge_id`` of every judge, in order: the judges that judge every criterion
        (``judges``, or the single ``"default"`` judge), then a cascade's escalation judges.
        """
        return [j.judge_id for j in (*self._judges, *self._escalation_judges)]

    @property
    def has_few_shot(self) -> bool:
        """Whether this grader uses few-shot prompting."""
        return self._training_data is not None

    @property
    def seed(self) -> int:
        """The master seed governing all non-LLM randomness in this grader."""
        return self._seed

    # =========================================================================
    # Few-Shot Example Preparation
    # =========================================================================

    def _prepare_examples(self) -> None:
        """Pre-compute the few-shot examples of each LLM judge.

        The LLM judges include a cascade's escalation judges. Decision-model judges get
        none: few-shot examples apply to LLM judges only. Each judge's selection is keyed on
        its own ``judge_id``, so leaving decision models out changes no LLM judge's
        examples, and an escalation judge gets the examples it would get in a grader without
        the cascade with the same ``judge_id``.

        Called per criterion (the default ``llm_calls``), a judge gets examples for each
        criterion, drawn for that criterion alone: ``_select_examples_for_criterion`` for a
        binary criterion, ``_select_multi_choice_examples`` for a multi-choice one. Under
        ``llm_calls="per_item"`` it gets whole training items instead, each shown once in
        its one call per item with its ground truth for every criterion
        (``_select_item_examples``), and the per-criterion examples stay empty.

        Either way an example is taken as the training item is now, its submission, labels
        and reasons: the examples are a fixed property of the judge, so changing a training
        item after the grader is built changes no prompt. So is the question each of the
        training rubric's criteria poses (``_training_questions``), which says which graded
        criterion the examples describe: changing the training rubric after the grader is
        built changes no prompt either.

        An example's submission is the training item's with its images read
        (``_example_submission``): a submission holding images is read once, here, and the
        examples hold its bytes, so grading reads no training image file.

        Raises:
            ValueError: If the training data has no global rubric, which says what each
                ground-truth label means, or a training image file is not a supported image.
            OSError: If a training image file that an example shows, or that is compared to
                pick examples, cannot be read (``FileNotFoundError`` when it is missing).
        """
        training_data = self._training_data
        if training_data is None:
            return
        # Each training submission holding images is read once while the examples are
        # drawn, however many judges and criteria show or compare it (_example_submission).
        self._loaded_example_submissions = {}
        try:
            # Raises without a global rubric, however the judges are called.
            n_criteria = training_data.num_criteria
            rubric_criteria = training_data.rubric.rubric if training_data.rubric else []
            # Taken before any example is drawn: drawing reads it (_training_label).
            self._training_questions = tuple(
                _posed_question(self._effective_criterion(criterion))
                for criterion in rubric_criteria
            )
            llm_judges = [
                j
                for j in (*self._judges, *self._escalation_judges)
                if not isinstance(j.llm_config, DecisionModelConfig)
            ]
            self._warn_unusable_binary_labels(rubric_criteria)

            if self._llm_calls == "per_item":
                for judge in llm_judges:
                    # Every selected item's labels resolve: only such an item is eligible.
                    self._item_examples[judge.judge_id] = [
                        (
                            self._example_submission(item),
                            labels,
                            [
                                None if label is None else _ground_truth_reason(item, idx)
                                for idx, label in enumerate(labels)
                            ],
                        )
                        for item in self._select_item_examples(judge.judge_id)
                        if (labels := self._item_labels(item)) is not None
                    ]
                return

            for criterion_idx in range(n_criteria):
                criterion = (
                    rubric_criteria[criterion_idx] if criterion_idx < len(rubric_criteria) else None
                )
                # Select examples per judge so that ensemble judges see decorrelated few-shot
                # subsets/orderings, mirroring per-judge option shuffling.
                for judge in llm_judges:
                    if criterion is not None and criterion.is_multi_choice:
                        examples = self._select_multi_choice_examples(criterion_idx, judge.judge_id)
                        self._multi_choice_examples[(criterion_idx, judge.judge_id)] = examples
                    else:
                        binary_examples = self._select_examples_for_criterion(
                            criterion_idx, judge.judge_id
                        )
                        self._criterion_examples[(criterion_idx, judge.judge_id)] = binary_examples
        finally:
            self._loaded_example_submissions = None

    def _example_submission(self, item: DataItem) -> Content:
        """A training item's submission as its few-shot examples show it, images read.

        Text is returned as it is (a ``str`` as the same object). A submission holding
        images is loaded (``_load_content``); while ``_prepare_examples`` draws the
        examples, the first load of each submission is kept and reused, so a submission is
        read once however many judges and criteria show it or compare it
        (``_content_identity`` reads the loaded copy's digests). A submission that is not
        content (a ``{thinking, output}`` dict) is returned unchanged, as examples showed it
        before images existed.

        Raises:
            As ``_load_content``.
        """
        if not _is_content(item.submission):
            return item.submission
        submission = _normalize_content(item.submission)
        if isinstance(submission, str):
            return submission
        loaded = self._loaded_example_submissions
        if loaded is None:
            return _load_content(submission)
        if submission not in loaded:
            loaded[submission] = _load_content(submission)
        return loaded[submission]

    def _warn_unusable_binary_labels(self, rubric_criteria: Sequence[Criterion]) -> None:
        """Warn once if a binary training label names no verdict, so an item is left out.

        A binary criterion's label is a ``CriterionVerdict`` or its value (``"MET"``,
        ``_binary_label``); any other label (``"met"``, ``"yes"``) cannot label a few-shot
        example. Called per criterion, a judge leaves the item out of that criterion's
        examples only; called per item, it leaves the whole item out, since each example
        shows an item's labels for every criterion. The warning says which, naming each
        criterion with its unusable labels and how many items have one there. Called once,
        when the grader is built, so a grader warns once however many judges draw examples.

        Args:
            rubric_criteria: The training rubric's criteria.
        """
        assert self._training_data is not None
        unusable: dict[int, tuple[set[str], list[int]]] = {}
        items_left_out = 0
        for item in self._training_data:
            item_has_unusable = False
            for criterion_idx, criterion in enumerate(rubric_criteria):
                if not criterion.is_binary:
                    continue
                label = self._training_label(item, criterion_idx)
                if label is not None and _binary_label(label) is None:
                    labels, count = unusable.setdefault(criterion_idx, (set(), [0]))
                    labels.add(repr(label))
                    count[0] += 1
                    item_has_unusable = True
            items_left_out += item_has_unusable
        if not unusable:
            return
        named = "; ".join(
            f"{_describe(rubric_criteria[idx], idx)}: {', '.join(sorted(labels))} "
            f"({_count(count[0], 'item')})"
            for idx, (labels, count) in sorted(unusable.items())
        )
        if self._llm_calls == "per_item":
            left_out = (
                f"leave out {_count(items_left_out, 'training item')} whose binary label "
                "names no verdict"
            )
        else:
            left_out = (
                "of a binary criterion leave out each training item whose label for it "
                "names no verdict"
            )
        warnings.warn(
            f"Few-shot examples {left_out} (expected MET, UNMET or CANNOT_ASSESS, as a "
            f"CriterionVerdict or its value): {named}",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )

    def _select_examples_for_criterion(
        self, criterion_idx: int, judge_id: str
    ) -> list[FewShotExample]:
        """Select stratified examples for a specific criterion and judge.

        Each example carries its item's reason for this criterion
        (``DataItem.ground_truth_reasons``), if it has one; reasons never affect the draw.
        """
        if self._training_data is None:
            return []

        config = self._few_shot_config
        seed = config.seed
        # Guaranteed non-None when training_data is present (see __init__ few-shot seed
        # coordination); _prepare_examples is the only caller and runs only in that case.
        assert seed is not None
        rng = _derive_shuffle_rng(seed, FEW_SHOT_DOMAIN, criterion_idx, judge_id)

        # Group items by verdict for this criterion. A label given as its value ("MET")
        # is its verdict; an item whose label names no verdict cannot be an example.
        verdict_groups: dict[CriterionVerdict, list[tuple[DataItem, CriterionVerdict]]] = {
            CriterionVerdict.MET: [],
            CriterionVerdict.UNMET: [],
            CriterionVerdict.CANNOT_ASSESS: [],
        }

        for item in self._training_data:
            label = self._training_label(item, criterion_idx)
            verdict = _binary_label(label) if label is not None else None
            if verdict is None:
                continue
            verdict_groups[verdict].append((item, verdict))

        available_verdicts = [v for v, items in verdict_groups.items() if items]
        if not available_verdicts:
            return []

        n_examples = config.n_examples

        if config.balance_verdicts and len(available_verdicts) > 1:
            return self._balanced_selection(verdict_groups, n_examples, criterion_idx, rng)
        else:
            all_items = [labelled for items in verdict_groups.values() for labelled in items]
            rng.shuffle(all_items)
            return [
                FewShotExample(
                    submission=self._example_submission(item),
                    verdict=verdict,
                    reason=_ground_truth_reason(item, criterion_idx),
                )
                for item, verdict in all_items[:n_examples]
            ]

    def _balanced_pick(
        self,
        groups: dict,
        n_examples: int,
        rng: random.Random,
        transform,
        identity,
    ) -> list:
        """Select items with balanced distribution across non-empty groups.

        Divides slots evenly, assigns remainder to the first groups, then
        fills any remaining slots from unused items across all groups.

        Args:
            groups: Mapping from group key to list of items.
            n_examples: Total number of items to select.
            rng: Random instance for shuffling.
            transform: Convert an item to the output type.
            identity: Extract a hashable dedup key from an item.
        """
        results = []
        available = [(k, v) for k, v in groups.items() if v]
        if not available:
            return results

        base_per_group = n_examples // len(available)
        remainder = n_examples % len(available)

        used_ids: set = set()
        for i, (_key, items) in enumerate(available):
            pool = items.copy()
            rng.shuffle(pool)
            count = min(base_per_group + (1 if i < remainder else 0), len(pool))
            for item in pool[:count]:
                results.append(transform(item))
                used_ids.add(identity(item))

        if len(results) < n_examples:
            remaining = [
                item
                for _k, items in groups.items()
                for item in items
                if identity(item) not in used_ids
            ]
            rng.shuffle(remaining)
            for item in remaining[: n_examples - len(results)]:
                results.append(transform(item))

        return results

    def _balanced_selection(
        self,
        verdict_groups: dict[CriterionVerdict, list[tuple[DataItem, CriterionVerdict]]],
        n_examples: int,
        criterion_idx: int,
        rng: random.Random,
    ) -> list[FewShotExample]:
        """Select examples with balanced verdict distribution.

        Each group holds its items paired with their verdict for the criterion.
        """
        return self._balanced_pick(
            groups=verdict_groups,
            n_examples=n_examples,
            rng=rng,
            transform=lambda labelled: FewShotExample(
                submission=self._example_submission(labelled[0]),
                verdict=labelled[1],
                reason=_ground_truth_reason(labelled[0], criterion_idx),
            ),
            identity=lambda labelled: _content_identity(self._example_submission(labelled[0])),
        )

    def _poses_training_question(self, criterion_idx: int, criterion: Criterion) -> bool:
        """Whether ``criterion`` poses the question of the training rubric's criterion there.

        Few-shot examples are drawn for the training data's rubric and shown for the
        criterion at the same index of the rubric being graded; they describe it only when
        both pose the same question (``_posed_question``), each as the judge is shown it
        (``_effective_criterion``).

        Args:
            criterion_idx: The criterion's index.
            criterion: The criterion as the judge is shown it, at that index of its rubric.

        Returns:
            ``False`` too when there is no training rubric or it has no criterion there.
        """
        training_question = self._training_question(criterion_idx)
        return training_question is not None and training_question == _posed_question(criterion)

    def _warn_examples_not_shown(self, rubric: list[Criterion]) -> None:
        """Warn about each graded criterion the few-shot examples do not describe.

        Such a criterion is shown no examples (``_poses_training_question``), whichever way
        the judges are called, so the user learns that the examples are not used for it
        and why: it poses another question than the training rubric's criterion at its
        index (another kind, requirement, criterion type or options), or the training
        rubric has no criterion there. A ``UserWarning`` attributed to the code that asked
        for grading (``_caller_stacklevel``), issued once per grader per (criterion index,
        graded question), not once per item. A pair is recorded only once the warning is
        issued, so under a warnings-as-errors filter it raises on every call. Nothing is
        checked without training data.

        Args:
            rubric: The criteria being graded, as the judges are shown them
                (``_effective_criterion``).
        """
        if self._training_data is None:
            return
        for criterion_idx, criterion in enumerate(rubric):
            question = _posed_question(criterion)
            training_question = self._training_question(criterion_idx)
            key = (criterion_idx, question)
            if question == training_question or key in self._examples_not_shown_warned:
                continue
            warnings.warn(
                f"Few-shot examples are not shown for {_describe(criterion, criterion_idx)}: "
                f"{_why_examples_do_not_apply(question, training_question)}, so the "
                "training labels do not answer it",
                UserWarning,
                stacklevel=_caller_stacklevel(),
            )
            self._examples_not_shown_warned = self._examples_not_shown_warned | {key}

    def _training_question(self, criterion_idx: int) -> tuple[object, ...] | None:
        """The question the training rubric's criterion at ``criterion_idx`` poses.

        Read from the training rubric as it was when the examples were drawn
        (``_training_questions``), so a later change to it, which changes no example, does
        not change which criteria the examples are shown for. A grader whose ``__init__``
        never ran has no such record and reads the training rubric as it is now.

        Returns:
            ``None`` when there is no training rubric or it has no criterion there.
        """
        questions = self._training_questions
        if questions is None:
            if self._training_data is None or self._training_data.rubric is None:
                return None
            criteria = self._training_data.rubric.rubric
            if criterion_idx >= len(criteria):
                return None
            return _posed_question(self._effective_criterion(criteria[criterion_idx]))
        return questions[criterion_idx] if criterion_idx < len(questions) else None

    def _training_label(self, item: DataItem, criterion_idx: int) -> CriterionVerdict | str | None:
        """A training item's ground-truth label for the training rubric's criterion, as given.

        An item's labels answer its own rubric's questions (``DataItem.rubric``, or the
        training data's rubric when it has none), so its label at ``criterion_idx`` is a
        label of the training rubric's criterion there only when the item's criterion there
        poses the same question (``_poses_training_question``).

        Returns:
            The label, or ``None`` when the item has no ground truth or no label there, or
            its own rubric poses another question there.
        """
        if item.ground_truth is None or criterion_idx >= len(item.ground_truth):
            return None
        if item.rubric is not None:
            own_criteria = item.rubric.rubric
            if criterion_idx >= len(own_criteria) or not self._poses_training_question(
                criterion_idx, self._effective_criterion(own_criteria[criterion_idx])
            ):
                return None
        return item.ground_truth[criterion_idx]

    def _label_to_option_index(self, criterion_idx: int, label: str | int) -> int | None:
        """Map a ground-truth label to a 0-based option index among the options shown.

        The options are those the judge is shown (``_effective_criterion``), as
        ``_item_labels`` resolves a whole item's labels: with ``auto_na_option`` they include
        the NA option it guarantees, so the label ``fill_ground_truth`` records when a judge
        chose that option resolves to it (index ``len(criterion.options)``); with
        ``auto_na_option=False`` no NA option is shown, so that label names none. The label
        is an option label, resolved as ``Criterion.find_option_by_label`` resolves it, or an
        option index in range (``DataItem`` takes labels only, so an index is one set on an
        item after it was built, as ``resolve_ground_truth`` also reads).

        Returns:
            The index, or ``None`` when the label names no option shown.
        """
        if self._training_data is None or self._training_data.rubric is None:
            return None
        criteria = self._training_data.rubric.rubric
        if criterion_idx >= len(criteria):
            return None
        shown = self._effective_criterion(criteria[criterion_idx])
        if isinstance(label, str):
            try:
                return shown.find_option_by_label(label)
            except ValueError:
                return None
        if isinstance(label, int) and not isinstance(label, bool):
            return label if 0 <= label < len(shown.options or []) else None
        return None

    def _select_multi_choice_examples(
        self, criterion_idx: int, judge_id: str
    ) -> list[tuple[Content, int, str | None]]:
        """Select few-shot examples for a multi-choice criterion and judge.

        Groups training items by their selected option index and balances
        across options when configured. Ground truth labels are converted
        to 0-based option indices among the options the judge is shown
        (``_label_to_option_index``), and an item whose label names none of them is left
        out of this criterion's examples. Each example carries its item's reason for
        this criterion (``DataItem.ground_truth_reasons``), if it has one;
        reasons never affect the draw.
        """
        if self._training_data is None:
            return []

        config = self._few_shot_config
        seed = config.seed
        # Guaranteed non-None when training_data is present (see __init__ few-shot seed
        # coordination); _prepare_examples is the only caller and runs only in that case.
        assert seed is not None
        rng = _derive_shuffle_rng(seed, FEW_SHOT_DOMAIN, criterion_idx, judge_id)

        # Group items by option index (converting label to index)
        option_groups: dict[int, list] = {}
        for item in self._training_data:
            label = self._training_label(item, criterion_idx)
            if label is None:
                continue
            idx = self._label_to_option_index(criterion_idx, label)
            if idx is None:
                continue
            option_groups.setdefault(idx, []).append((item, idx))

        available_options = [k for k, v in option_groups.items() if v]
        if not available_options:
            return []

        n_examples = config.n_examples

        if config.balance_verdicts and len(available_options) > 1:
            sorted_groups = {k: option_groups[k] for k in sorted(available_options)}
            return self._balanced_pick(
                groups=sorted_groups,
                n_examples=n_examples,
                rng=rng,
                transform=lambda pair: (
                    self._example_submission(pair[0]),
                    pair[1],
                    _ground_truth_reason(pair[0], criterion_idx),
                ),
                identity=lambda pair: _content_identity(self._example_submission(pair[0])),
            )
        else:
            all_pairs = [
                (item, resolved_idx)
                for pairs in option_groups.values()
                for item, resolved_idx in pairs
            ]
            rng.shuffle(all_pairs)
            return [
                (
                    self._example_submission(item),
                    resolved_idx,
                    _ground_truth_reason(item, criterion_idx),
                )
                for item, resolved_idx in all_pairs[:n_examples]
            ]

    def _select_item_examples(self, judge_id: str) -> list[DataItem]:
        """Select the whole training items a judge's one call per item shows as examples.

        Under ``llm_calls="per_item"`` an example is a training item labelled on every
        criterion of the training rubric it has a label for (``_item_labels``); only an item
        with at least one label, each of them usable, is eligible. The eligible items, in
        dataset order, are shuffled by
        ``_derive_shuffle_rng(few_shot_seed, FEW_SHOT_DOMAIN, -1, judge_id)``: ``-1`` stands
        for the whole rubric and is no criterion's index, and each judge draws its own
        examples. Then, up to ``n_examples`` items:

        - With ``balance_verdicts=False``, the first items of that seeded order.
        - With ``balance_verdicts=True``, greedy label coverage. Balancing each criterion's
          labels is impossible when an example carries every criterion's label, so each
          pick is the item showing the most (criterion index, label) pairs that no picked
          item shows yet, the earliest in the seeded order on a tie. Once no item adds a
          pair, the remaining slots are filled in the seeded order. An item whose submission
          was already picked (the same content, by ``_content_identity``) is skipped
          throughout, so no submission is shown twice.

        Reasons (``DataItem.ground_truth_reasons``) never affect the draw.

        Returns:
            The items, in the order the prompt shows them: the order they were picked in.
        """
        if self._training_data is None:
            return []

        config = self._few_shot_config
        seed = config.seed
        # Guaranteed non-None when training_data is present (see __init__ few-shot seed
        # coordination); _prepare_examples is the only caller and runs only in that case.
        assert seed is not None
        rng = _derive_shuffle_rng(seed, FEW_SHOT_DOMAIN, -1, judge_id)

        # Each eligible item with its labels, in the seeded order
        candidates = [
            (item, labels)
            for item in self._training_data
            if (labels := self._item_labels(item)) is not None
        ]
        rng.shuffle(candidates)
        n_examples = config.n_examples

        if not config.balance_verdicts:
            return [item for item, _labels in candidates[:n_examples]]

        pairs = [
            {(idx, label) for idx, label in enumerate(labels) if label is not None}
            for _item, labels in candidates
        ]
        shown: set[tuple[int, CriterionVerdict | int]] = set()
        picked: list[DataItem] = []
        identities = [
            _content_identity(self._example_submission(item)) for item, _labels in candidates
        ]
        picked_identities: set[str | tuple[str, str]] = set()
        # Picking by coverage while any item adds a pair; a picked item's submission identity
        # is among picked_identities, so an item is picked at most once.
        while len(picked) < n_examples:
            best, best_gain = None, 0
            for position, identity in enumerate(identities):
                if identity in picked_identities:
                    continue
                gain = len(pairs[position] - shown)
                if gain > best_gain:
                    best, best_gain = position, gain
            if best is None:
                break
            picked.append(candidates[best][0])
            picked_identities.add(identities[best])
            shown |= pairs[best]
        # Filling the remaining slots in the seeded order
        for (item, _labels), identity in zip(candidates, identities, strict=True):
            if len(picked) >= n_examples:
                break
            if identity not in picked_identities:
                picked.append(item)
                picked_identities.add(identity)
        return picked

    def _item_labels(self, item: DataItem) -> list[CriterionVerdict | int | None] | None:
        """A training item's ground truth as few-shot labels, one per criterion.

        One entry per criterion of the training rubric: the item's label for it
        (``_training_label``), read by the criterion's kind, or ``None`` when it has none
        there (its own rubric is shorter or poses another question there), as with the
        examples drawn per criterion. A binary criterion's label is its ``CriterionVerdict``,
        given as one or as its value (``"MET"``), as ``resolve_ground_truth`` reads it. A
        multi-choice criterion's label is the 0-based index of its option among the options
        the judge is shown (``_effective_criterion``), which with ``auto_na_option`` include
        the NA option it guarantees, so the label ``fill_ground_truth`` records when a judge
        chose that option resolves too. The index is resolved from an option label as
        ``Criterion.find_option_by_label`` resolves it, or given as an index in range: a
        ``DataItem`` takes labels only, so an index is one set on an item after it was
        built, which ``resolve_ground_truth`` reads too.

        Returns:
            The labels, in criterion order, or ``None`` when the item cannot be a
            whole-rubric example: it has no ground truth, no label for any criterion, or a
            label that is unusable (a binary criterion's names no verdict, a multi-choice
            criterion's no option).
        """
        if self._training_data is None or item.ground_truth is None:
            return None
        if self._training_data.rubric is None:
            return None
        labels: list[CriterionVerdict | int | None] = []
        for criterion_idx, criterion in enumerate(self._training_data.rubric.rubric):
            label = self._training_label(item, criterion_idx)
            if label is None:
                labels.append(None)
                continue
            if criterion.options is None:
                verdict = _binary_label(label)
                if verdict is None:
                    return None
                labels.append(verdict)
                continue
            shown = self._effective_criterion(criterion)
            option_idx: int | None = None
            if isinstance(label, str):
                try:
                    option_idx = shown.find_option_by_label(label)
                except ValueError:
                    pass
            elif isinstance(label, int) and not isinstance(label, bool):
                option_idx = label if 0 <= label < len(shown.options or []) else None
            if option_idx is None:
                return None
            labels.append(option_idx)
        if all(label is None for label in labels):
            return None
        return labels

    # =========================================================================
    # Single Criterion Evaluation
    # =========================================================================

    async def _judge_single_criterion(
        self,
        judge: JudgeSpec,
        criterion: Criterion,
        criterion_idx: int,
        to_grade: Content,
        query: Content | None = None,
        reference_submission: Content | None = None,
        *,
        guidelines: str | None = None,
        reused: bool = True,
    ) -> CriterionResult:
        """Judge a single criterion with a single judge.

        Handles both binary (MET/UNMET) and multi-choice criteria.

        ``reused`` says whether another call will read what this one shares with it, which is
        worth a cache write only if so.
        """
        client = self._clients[judge.judge_id]

        # Dispatch to appropriate handler based on criterion type
        if criterion.is_multi_choice:
            return await self._judge_multi_choice_criterion(
                client,
                judge,
                criterion,
                criterion_idx,
                to_grade,
                query,
                reference_submission,
                guidelines=guidelines,
                reused=reused,
            )
        else:
            return await self._judge_binary_criterion(
                client,
                judge,
                criterion,
                criterion_idx,
                to_grade,
                query,
                reference_submission,
                guidelines=guidelines,
                reused=reused,
            )

    async def _judge_binary_criterion(
        self,
        client: LLMClient,
        judge: JudgeSpec,
        criterion: Criterion,
        criterion_idx: int,
        to_grade: Content,
        query: Content | None = None,
        reference_submission: Content | None = None,
        *,
        guidelines: str | None = None,
        reused: bool = True,
    ) -> CriterionResult:
        """Judge a binary (MET/UNMET) criterion.

        The judge's few-shot examples for the criterion's index are shown only when the
        criterion poses the training rubric's question there (``_poses_training_question``).
        """
        examples = self._criterion_examples.get((criterion_idx, judge.judge_id), [])
        if examples and not self._poses_training_question(criterion_idx, criterion):
            examples = []

        # Build prompt (with or without few-shot examples)
        if examples:
            user_prompt = build_few_shot_user_prompt(
                criterion=criterion,
                to_grade=to_grade,
                examples=examples,
                query=query,
                include_reason=self._few_shot_config.include_reason,
                reference_submission=reference_submission,
                guidelines=guidelines,
            )
        else:
            user_prompt = build_user_prompt(
                criterion, to_grade, query, reference_submission, guidelines=guidelines
            )

        if examples:
            include_reason = self._few_shot_config.include_reason
            prefix = _few_shot_prefix(criterion, examples, include_reason, guidelines=guidelines)
            pre_1_7_prompt = _pre_1_7_few_shot_user_prompt(
                _binary_criterion_block(criterion),
                _format_few_shot_examples(examples, include_reason),
                to_grade,
                query,
                reference_submission,
                guidelines=guidelines,
            )
        else:
            shared = _shared_user_content(
                to_grade, query, reference_submission, guidelines=guidelines
            )
            prefix = shared if reused else None
            pre_1_7_prompt = _pre_1_7_user_prompt(
                user_prompt, shared, _binary_criterion_block(criterion), guidelines
            )

        try:
            result: GenerateResult = await self._generate(
                judge,
                client,
                bool(examples),
                system_prompt=self._system_prompt,
                user_prompt=user_prompt,
                response_format=self._binary_response_format,
                return_result=True,
                shared_prefix=prefix,
                pre_1_7_user_prompt=pre_1_7_prompt,
            )

            judgment = result.parsed
            # Read explanation, then criterion_status, then check for a null explanation:
            # a judgment missing a field fails on the first one read, and a null
            # explanation is a parse failure only when the verdict is readable.
            reason = _inject_affected_criteria(judgment.explanation, judgment)
            verdict = judgment.criterion_status
            reason = _require_llm_reason(reason)

            # Preserve the extended-thinking deliberation trace. getattr guards custom
            # binary_response_format models that lack the field.
            report = self._binary_report(
                criterion, verdict, reason, getattr(judgment, "reasoning", None)
            )
            return CriterionResult(report=report, usage=result.usage, cost=result.cost)

        except Exception as e:
            # Classified by classify_grading_error: infrastructure/parse abstain
            # (CANNOT_ASSESS), unknown keeps the conservative worst case; a configuration
            # error raises (_failed_judgment_result).
            return _failed_judgment_result(criterion, judge.judge_id, e)

    async def _judge_multi_choice_criterion(
        self,
        client: LLMClient,
        judge: JudgeSpec,
        criterion: Criterion,
        criterion_idx: int,
        to_grade: Content,
        query: Content | None = None,
        reference_submission: Content | None = None,
        *,
        guidelines: str | None = None,
        reused: bool = True,
    ) -> CriterionResult:
        """Judge a multi-choice criterion.

        If shuffle_options is enabled, options are presented to the LLM in a
        randomized order to mitigate position bias. The response is mapped back
        to the original option indices.

        The judge's few-shot examples for the criterion's index are shown only when the
        criterion poses the training rubric's question there (``_poses_training_question``),
        which has the same options in the same order, so each example's option index names
        the same option here.
        """
        # Shuffle options to mitigate position bias
        # shuffled_indices[shuffled_pos] = original_pos
        prompt_criterion, shuffled_indices = self._presented_criterion(
            criterion, criterion_idx, judge.judge_id, to_grade
        )

        examples = self._multi_choice_examples.get((criterion_idx, judge.judge_id), [])
        if examples and not self._poses_training_question(criterion_idx, criterion):
            examples = []

        # Build prompt (with or without few-shot examples)
        if examples:
            # Note: If shuffling is enabled and few-shot examples are used,
            # we need to transform example indices to match shuffled order.
            # Create inverse mapping: original_to_shuffled[original_pos] = shuffled_pos
            original_to_shuffled = {orig: shuf for shuf, orig in enumerate(shuffled_indices)}
            transformed_examples = [
                (submission, original_to_shuffled[orig_idx], reason)
                for submission, orig_idx, reason in examples
            ]
            include_reason = self._few_shot_config.include_reason
            user_prompt = build_multi_choice_few_shot_user_prompt(
                criterion=prompt_criterion,
                to_grade=to_grade,
                examples=transformed_examples,
                query=query,
                include_reason=include_reason,
                reference_submission=reference_submission,
                guidelines=guidelines,
            )
            prefix = _multi_choice_few_shot_prefix(
                prompt_criterion, transformed_examples, include_reason, guidelines=guidelines
            )
            pre_1_7_prompt = _pre_1_7_few_shot_user_prompt(
                _multi_choice_criterion_block(prompt_criterion),
                _format_multi_choice_examples(
                    prompt_criterion, transformed_examples, include_reason, numbered=True
                ),
                to_grade,
                query,
                reference_submission,
                guidelines=guidelines,
            )
        else:
            user_prompt = build_multi_choice_user_prompt(
                prompt_criterion, to_grade, query, reference_submission, guidelines=guidelines
            )
            shared = _shared_user_content(
                to_grade, query, reference_submission, guidelines=guidelines
            )
            prefix = shared if reused else None
            pre_1_7_prompt = _pre_1_7_user_prompt(
                user_prompt, shared, _multi_choice_criterion_block(prompt_criterion), guidelines
            )

        system_prompt = self._multi_choice_system_prompt_for([prompt_criterion])
        earlier_system_prompt = self._multi_choice_system_prompt
        try:
            result: GenerateResult = await self._generate(
                judge,
                client,
                bool(examples),
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_format=self._multi_choice_response_format,
                return_result=True,
                shared_prefix=prefix,
                pre_1_7_user_prompt=pre_1_7_prompt,
                pre_1_7_system_prompt=(
                    _pre_1_7_system_prompt(earlier_system_prompt) if examples else None
                ),
                **_earlier_system_prompt(system_prompt, earlier_system_prompt),
            )

            judgment: MultiChoiceJudgment = result.parsed
            # The judgment is the whole reply, so it also carries the extended-thinking trace.
            report = self._multi_choice_report(
                criterion, judgment.selected_option, judgment, judgment, shuffled_indices
            )
            return CriterionResult(report=report, usage=result.usage, cost=result.cost)

        except Exception as e:
            # Classified by classify_grading_error: infrastructure/parse abstain (na=True),
            # unknown keeps the conservative worst case among the scored options; a
            # configuration error raises (_failed_judgment_result).
            return _failed_judgment_result(
                criterion,
                judge.judge_id,
                e,
                shuffle_order=shuffled_indices if self._shuffle_options else None,
            )

    # =========================================================================
    # Criterion Presentation and Answer Mapping
    # =========================================================================
    # Shared by the two ways of calling an LLM judge (one call per criterion, or one per
    # item), so that a criterion is shown and its answer mapped the same way in both.

    def _presented_criterion(
        self, criterion: Criterion, criterion_idx: int, judge_id: str, to_grade: Content
    ) -> tuple[Criterion, list[int]]:
        """A multi-choice criterion as ``judge_id`` is shown it, with its option permutation.

        With ``shuffle_options`` the options are permuted by
        ``_derive_shuffle_rng(seed, item_key, criterion_idx, judge_id)``, where ``item_key``
        is the first 16 hex digits of ``_content_digest(to_grade)`` (the submission's SHA-256
        for text), so a criterion's order depends only on the item, the criterion's index
        and the judge, and is the same whether the judge is asked about it alone or with the
        whole rubric. The permutation maps each presented position to the original option
        index (``shuffled_indices[shuffled_pos] = original_pos``). Without shuffling it is the
        identity, the criterion is returned as it is, and the submission is not hashed.

        Args:
            criterion: The multi-choice criterion (from the effective rubric).
            criterion_idx: Its index in the effective rubric.
            judge_id: The judge it is shown to.
            to_grade: The submission, as the judge receives it; its digest keys the shuffle.

        Returns:
            The criterion to put in the prompt, and the permutation.

        Raises:
            ValueError: If the criterion has no options.
        """
        if criterion.options is None:
            raise ValueError("Multi-choice criterion must have options")
        shuffled_indices = list(range(len(criterion.options)))
        if not self._shuffle_options:
            return criterion, shuffled_indices
        item_key = _content_digest(to_grade)[:16]
        rng = _derive_shuffle_rng(self._seed, item_key, criterion_idx, judge_id)
        rng.shuffle(shuffled_indices)
        prompt_criterion = Criterion(
            weight=criterion.weight,
            requirement=criterion.requirement,
            name=criterion.name,
            options=[criterion.options[i] for i in shuffled_indices],
            scale_type=criterion.scale_type,
            aggregation=criterion.aggregation,
        )
        return prompt_criterion, shuffled_indices

    @staticmethod
    def _binary_report(
        criterion: Criterion,
        verdict: CriterionVerdict,
        reason: str,
        reasoning: str | None,
    ) -> CriterionReport:
        """An LLM judge's report on a binary criterion it judged.

        Args:
            criterion: The criterion (from the effective rubric).
            verdict: The judge's verdict.
            reason: The judgment's explanation, tagged (``_inject_affected_criteria``) and
                checked (``_require_llm_reason``).
            reasoning: The extended-thinking trace behind it, if any.
        """
        return CriterionReport(
            requirement=criterion.requirement,
            verdict=verdict,
            reason=reason,
            reasoning=reasoning,
            weight=criterion.weight,
            name=criterion.name,
            options=criterion.options,
            scale_type=criterion.scale_type,
            aggregation=criterion.aggregation,
        )

    def _multi_choice_report(
        self,
        criterion: Criterion,
        selected_option: int,
        judgment: Any,
        reply: Any,
        shuffled_indices: list[int],
    ) -> CriterionReport:
        """An LLM judge's report on a multi-choice criterion it judged.

        ``selected_option`` is 1-indexed in the order the judge was shown the options. It is
        checked to be in range and mapped back through the permutation to the original
        option; only then is the judgment's explanation read, and the reply's thinking trace
        last. That is the order in which a judgment has always been read, so a judgment
        with more than one fault fails on the same one.

        Args:
            criterion: The criterion (from the effective rubric).
            selected_option: The option number the judge chose.
            judgment: The judgment whose ``explanation`` (tagged by
                ``_inject_affected_criteria`` when it has ``affected_criteria``) is the
                report's reason.
            reply: The parsed reply whose ``reasoning``, if it has one, is the
                extended-thinking trace behind the judgment: the judgment itself when the
                criterion had a call of its own, the whole ``RubricJudgment`` when it was
                judged with the rubric in one call.
            shuffled_indices: The permutation the options were shown in
                (``_presented_criterion``); recorded as ``shuffle_order`` when
                ``shuffle_options`` is on.

        Raises:
            ValueError: If the criterion has no options, the option is out of range, or the
                explanation is null.
        """
        options = criterion.options
        if options is None:
            raise ValueError("Multi-choice criterion must have options")

        # Convert 1-indexed response to 0-indexed (in shuffled space)
        shuffled_idx = selected_option - 1

        # Validate index is in range
        if shuffled_idx < 0 or shuffled_idx >= len(options):
            raise ValueError(f"Selected option {selected_option} out of range [1, {len(options)}]")

        # Map back from shuffled position to original index
        original_idx = shuffled_indices[shuffled_idx]

        chosen = options[original_idx]
        multi_choice_verdict = MultiChoiceVerdict(
            selected_index=original_idx,
            selected_label=chosen.label,
            value=chosen.value,
            na=chosen.na,
        )

        reason = _require_llm_reason(_inject_affected_criteria(judgment.explanation, judgment))

        return CriterionReport(
            requirement=criterion.requirement,
            verdict=None,  # Binary verdict is None for multi-choice
            multi_choice_verdict=multi_choice_verdict,
            reason=reason,
            # Preserve the extended-thinking deliberation trace. getattr guards custom
            # multi_choice_response_format models that lack the field.
            reasoning=getattr(reply, "reasoning", None),
            weight=criterion.weight,
            name=criterion.name,
            options=criterion.options,
            scale_type=criterion.scale_type,
            aggregation=criterion.aggregation,
            shuffle_order=shuffled_indices if self._shuffle_options else None,
        )

    # =========================================================================
    # All Criteria of an Item, per Judge
    # =========================================================================

    async def _judge_all_criteria_for_judge(
        self,
        judge: JudgeSpec,
        rubric: list[Criterion],
        to_grade: Content,
        query: Content | None = None,
        reference_submission: Content | None = None,
        *,
        guidelines: str | None = None,
    ) -> JudgeCriterionResults:
        """Evaluate all criteria for a single judge, one result per criterion, in order.

        An LLM judge is asked about each criterion in its own call (``_judge_criteria``),
        each user prompt starting with the rubric's guidelines when there are any; under
        ``llm_calls="per_item"`` it is asked about the whole rubric in one call instead
        (``_judge_rubric_in_one_call``), whose user prompt starts with them. A
        decision-model judge is asked about the whole rubric in one request
        (``_judge_all_criteria_with_decision_model``), the guidelines in its state. The
        usage and cost of a judge's one call or request per item ride on its first result.
        """
        if isinstance(judge.llm_config, DecisionModelConfig):
            results = await self._judge_all_criteria_with_decision_model(
                judge, rubric, to_grade, query, reference_submission, guidelines=guidelines
            )
        elif self._llm_calls == "per_item":
            results, usage, cost = await self._judge_rubric_in_one_call(
                judge, rubric, to_grade, query, reference_submission, guidelines=guidelines
            )
            if results:
                results[0] = dataclasses.replace(results[0], usage=usage, cost=cost)
        else:
            results = await self._judge_criteria(
                judge,
                list(enumerate(rubric)),
                to_grade,
                query,
                reference_submission,
                guidelines=guidelines,
            )
        return JudgeCriterionResults(
            judge_id=judge.judge_id,
            weight=judge.weight,
            criterion_results=list(results),
        )

    async def _judge_criteria(
        self,
        judge: JudgeSpec,
        criteria: list[tuple[int, Criterion]],
        to_grade: Content,
        query: Content | None = None,
        reference_submission: Content | None = None,
        *,
        guidelines: str | None = None,
    ) -> list[CriterionResult]:
        """Ask an LLM judge about each of ``criteria`` in its own call, warming its cache first.

        Calls that start out the same can only reuse a provider's prompt cache once one of
        them has written it, so sent together they all miss. Calls with different system
        prompts share nothing (binary and multi-choice criteria, and under the default
        prompt multi-choice criteria with and without an NA option): each system prompt with
        at least two calls and a prefix worth caching (``_warms_cache``) sends its first call
        ahead of the rest. Those warming calls run together, so a mixed rubric waits about one
        call. A warming call that fails is reported as any failed call, and the rest go on.

        Args:
            judge: The LLM judge.
            criteria: ``(criterion_idx, criterion)`` pairs.
            to_grade: The submission, as ``judge`` receives it.
            query: The input that prompted the submission.
            reference_submission: An exemplar response for grading context.
            guidelines: The rubric's guidelines.

        Returns:
            One result per entry of ``criteria``, in that order.
        """

        # A criterion with examples shares a prefix with its own calls on other items
        # (``_generate``), not with this item's other criteria.
        plain = [
            (position, criterion)
            for position, (criterion_idx, criterion) in enumerate(criteria)
            if not self._shows_examples(judge, criterion_idx, criterion)
        ]

        def call(position: int) -> Awaitable[CriterionResult]:
            criterion_idx, criterion = criteria[position]
            return self._judge_single_criterion(
                judge,
                criterion,
                criterion_idx,
                to_grade,
                query,
                reference_submission,
                guidelines=guidelines,
                reused=len(by_system_prompt.get(self._criterion_system_prompt(criterion), ())) > 1,
            )

        # Calls share a prefix only under the same system prompt. Multi-choice criteria with
        # and without an NA option get different default ones.
        by_system_prompt: dict[str, list[int]] = {}
        for position, criterion in plain:
            by_system_prompt.setdefault(self._criterion_system_prompt(criterion), []).append(
                position
            )

        shared = _shared_user_content(to_grade, query, reference_submission, guidelines=guidelines)
        warming: list[int] = []
        for system_prompt, kind in by_system_prompt.items():
            if len(kind) > 1 and self._warms_cache(judge, system_prompt, shared):
                warming.append(kind[0])

        results: dict[int, CriterionResult] = {}
        results.update(
            zip(warming, await _gather_or_cancel(*map(call, warming)), strict=True),
        )
        rest = [position for position in range(len(criteria)) if position not in results]
        results.update(zip(rest, await _gather_or_cancel(*map(call, rest)), strict=True))
        return [results[position] for position in range(len(criteria))]

    def _multi_choice_system_prompt_for(self, criteria: Iterable[Criterion]) -> str:
        """The multi-choice system prompt of a call that judges ``criteria``.

        The default prompt describes the abstain channel only as far as the criteria offer
        an NA option (``multi_choice_system_prompt`` in ``prompts.py``), followed by its
        few-shot addition when there is training data. When every criterion offers one, as
        under ``auto_na_option=True``, this is ``_multi_choice_system_prompt``. A custom
        ``multi_choice_system_prompt`` is returned as given.

        Args:
            criteria: The criteria of the call, from the effective rubric
                (``_effective_criterion``). Binary criteria are ignored, and shuffling the
                options does not change the result.
        """
        if not self._default_multi_choice_system_prompt:
            return self._multi_choice_system_prompt
        prompt = multi_choice_system_prompt(criteria)
        if self._training_data is not None:
            prompt += MULTI_CHOICE_FEW_SHOT_ADDITION
        return prompt

    def _criterion_system_prompt(self, criterion: Criterion) -> str:
        """The system prompt of a per-criterion call about ``criterion``."""
        if criterion.is_multi_choice:
            return self._multi_choice_system_prompt_for([criterion])
        return self._system_prompt

    def _shows_examples(self, judge: JudgeSpec, criterion_idx: int, criterion: Criterion) -> bool:
        """Whether ``judge``'s call about this criterion shows few-shot examples."""
        examples = (
            self._multi_choice_examples if criterion.is_multi_choice else self._criterion_examples
        )
        return bool(
            examples.get((criterion_idx, judge.judge_id))
            and self._poses_training_question(criterion_idx, criterion)
        )

    async def _generate(
        self, judge: JudgeSpec, client: LLMClient, across_items: bool, **request: Any
    ) -> Any:
        """``client.generate``, the first call of a prefix shared across items going first.

        Few-shot prefixes are shared across items, which ``EvalRunner`` grades concurrently,
        so the first call with a prefix ``across_items`` writes the provider's cache and the
        calls that arrive while it runs wait for it. A prefix is warmed once per grader: a
        cache that expires between calls is written again by whichever call comes next.
        """
        prefix = request.get("shared_prefix")
        if (
            not across_items
            or prefix is None
            or not self._warms_cache(judge, request["system_prompt"], prefix)
        ):
            return await client.generate(**request)
        warmed = self.__dict__.setdefault("_warmed_prefixes", {})
        key = (judge.judge_id, request["system_prompt"], prefix)
        loop = asyncio.get_running_loop()
        warming = warmed.get(key)
        if warming is None:
            warming = warmed[key] = loop.create_future()
            try:
                return await client.generate(**request)
            except BaseException:
                # The next call warms it instead.
                del warmed[key]
                raise
            finally:
                warming.set_result(None)
        if not warming.done() and warming.get_loop() is loop:
            await asyncio.shield(warming)
        return await client.generate(**request)

    @staticmethod
    def _warms_cache(judge: JudgeSpec, system_prompt: str, shared: Content) -> bool:
        """Whether ``judge``'s model can cache a prefix of ``system_prompt`` and ``shared``."""
        config = judge.llm_config
        if not isinstance(config, LLMConfig):
            return False
        return (
            config.prompt_caching
            and _caches_prompts(config.model)
            and _prefix_reaches_cache_minimum(config.model, system_prompt, shared)
        )

    async def _judge_all_criteria_with_decision_model(
        self,
        judge: JudgeSpec,
        rubric: list[Criterion],
        to_grade: Content,
        query: Content | None = None,
        reference_submission: Content | None = None,
        *,
        guidelines: str | None = None,
    ) -> list[CriterionResult]:
        """Judge every criterion with a decision-model judge in one request.

        The state is built once from the submission (a ``<thinking>``/``<output>``
        submission is sent as its two parts) and its context, the rubric's guidelines first
        when there are any, and every criterion of the effective rubric
        that a question can express is posed under the id ``c{criterion_idx}``. Exactly one
        request is made, and none when no criterion can be expressed. Its answers map back
        to one result per criterion, in rubric order.

        Failures are scoped as tightly as they occur, and each is reported by the helper
        that reports an LLM judge's failed call (``_failed_judgment_result``, routed by
        ``classify_grading_error``):

        - A criterion that cannot be expressed is left out of the request and fails alone
          (``parse``).
        - A failed request fails every criterion posed in it, each with the request's
          error; criteria are never re-sent one at a time.
        - A missing or unusable answer fails only its criterion (``parse``).

        The request's usage and cost ride on the first result, so the judge's
        ``total_usage``/``total_cost`` are the item's totals.

        Images in the submission, query or reference submission are written into the state
        as their references (``build_state``) and sent as the request's assets, each fitted
        into the envelope the model accepts, its capabilities (``_image_capabilities``;
        ``judge`` has already refused a model that does not accept images), by
        ``DecisionModelClient.prepare_assets``, in a worker thread. Fitting happens before
        the request and outside its failure handling: an image that cannot be fitted,
        fitted images over the entry's ``max_request_bytes`` together, or an SDK too old to
        send images, raises from the grade and this judge sends nothing; it never fails the
        criteria.

        Args:
            judge: The decision-model judge.
            rubric: The effective rubric (NA options already guaranteed).
            to_grade: The submission, as ``judge`` receives it.
            query: The input that prompted the submission.
            reference_submission: An exemplar response for grading context.
            guidelines: The rubric's guidelines.

        Returns:
            One ``CriterionResult`` per criterion of ``rubric``, in order.

        Raises:
            ImportError: If the content holds an image and the installed TypeSafe SDK
                cannot send images (before 0.7.5).
            ValueError: If an image cannot be fitted for the model (it cannot be decoded, or
                is still over the size limit once fitted), or the fitted images together are
                over the model's ``max_request_bytes``.
        """
        client = self._decision_clients[judge.judge_id]
        config = client.config
        state = build_state(
            to_grade,
            query=query,
            reference_submission=reference_submission,
            guidelines=guidelines,
        )
        questions, unposed = client.pose(rubric, state)

        response = None
        request_error: Exception | None = None
        if questions:
            # Fitted before the request and outside its failure handling, so an image that
            # cannot be sent raises instead of failing the criteria.
            images = state_images(to_grade, query, reference_submission)
            assets = None
            envelope = None
            if images:
                # ``judge`` has checked the model accepts these media; this is its entry.
                envelope = _image_capabilities(judge, kinds=())
                assets = await asyncio.to_thread(client.prepare_assets, images, envelope=envelope)
                total = client.assets_size(assets)
                if total > envelope.get("max_request_bytes", math.inf):
                    raise ValueError(
                        f"Judge {judge.judge_id!r} cannot send this item's images to "
                        f"{config.model!r}: fitted, they total {total} bytes, over the "
                        f"{envelope['max_request_bytes']}-byte limit on a request's images "
                        "(max_request_bytes)"
                    )
            try:
                response = await client.ask(state, questions, assets=assets, envelope=envelope)
            except Exception as e:
                request_error = e

        # A criterion fails with its own error if it could not be posed, else with the
        # request's if the request failed, else its answer is mapped (and may fail alone).
        answers = client.answers(response) if response is not None else {}
        results: list[CriterionResult] = []
        for criterion_idx, criterion in enumerate(rubric):
            error: Exception | None = unposed.get(criterion_idx, request_error)
            if error is None:
                try:
                    report = answer_to_report(criterion, criterion_idx, answers, config)
                except Exception as e:
                    error = e
                else:
                    results.append(CriterionResult(report=report))
                    continue
            results.append(_failed_judgment_result(criterion, judge.judge_id, error))

        if response is not None and results:
            results[0] = dataclasses.replace(
                results[0],
                usage=client.token_usage(response),
                cost=client.completion_cost(response),
            )
        return results

    def _rubric_system_prompt(self, rubric: Sequence[Criterion], *, with_examples: bool) -> str:
        """The system prompt of an LLM judge's one call for ``rubric``.

        ``build_rubric_system_prompt`` embeds, as guides, the grader's system prompt of each
        kind of criterion ``rubric`` has (the default, with its few-shot addition when
        there is training data, or a custom one): ``system_prompt`` for binary criteria and
        ``multi_choice_system_prompt`` for multi-choice ones. The default multi-choice guide
        is the one for the NA options ``rubric`` offers (``_multi_choice_system_prompt_for``).

        Args:
            rubric: The criteria of the call; at least one.
            with_examples: Whether the user prompt shows few-shot examples.

        Raises:
            ValueError: If ``rubric`` is empty.
        """
        return build_rubric_system_prompt(
            self._system_prompt if any(c.is_binary for c in rubric) else None,
            (
                self._multi_choice_system_prompt_for(rubric)
                if any(c.is_multi_choice for c in rubric)
                else None
            ),
            with_examples=with_examples,
        )

    async def _judge_rubric_in_one_call(
        self,
        judge: JudgeSpec,
        rubric: list[Criterion],
        to_grade: Content,
        query: Content | None = None,
        reference_submission: Content | None = None,
        *,
        guidelines: str | None = None,
    ) -> tuple[list[CriterionResult], TokenUsage | None, float | None]:
        """Judge every criterion with an LLM judge in one call (``llm_calls="per_item"``).

        The LLM judge's counterpart of ``_judge_all_criteria_with_decision_model``. Both
        prompts are built before the call, outside its failure handling, so a configuration
        error raises instead of failing the criteria. The system prompt embeds the guide of
        each kind of criterion the rubric has (``_rubric_system_prompt``). The user prompt
        lists every criterion of the effective rubric under its id ``c{criterion_idx}``, as
        a per-criterion prompt poses it, a multi-choice criterion with its options in the
        order a per-criterion call shows them (``_presented_criterion``). Exactly one call
        is made, answered as a ``RubricJudgment``, and none for an empty rubric. Its
        judgments map back to one result per criterion, in rubric order.

        With training data, the user prompt shows the judge's few-shot examples
        (``_select_item_examples``) before the criteria, rendered with the prompts: each a
        whole training item with its judgment of each criterion under the criterion's id, a
        multi-choice criterion's option named by its label (``_rubric_examples``,
        ``_format_rubric_examples``). The system prompt's preamble then says how to read
        them. When no example has a judgment to show, the call has no examples block and the
        preamble leaves out its examples sentence; the guides keep their few-shot additions,
        which come with the training data, as a per-criterion call without examples does.

        Failures are scoped as tightly as they occur, and each is reported by
        ``_failed_judgment_result`` (routed by ``classify_grading_error``):

        - A failed call (an API error, or a reply that is not a ``RubricJudgment``, e.g.
          not JSON) fails every criterion, each with the call's error; criteria are never
          re-sent one at a time.
        - A criterion fails alone (``parse``) when the reply has no judgment with its id,
          more than one, or only an unusable one, when its judgment leaves its kind's field
          null, or when a multi-choice judgment's option is out of range. Judgments whose
          id is no criterion's are ignored, and so is the field of the other kind.

        Every criterion judged from a usable judgment carries the call's thinking trace, if
        any, as its ``reasoning``. A failed criterion's report comes from
        ``_failed_judgment_result`` and has none, as a failed per-criterion call's never
        does.

        Args:
            judge: The LLM judge.
            rubric: The effective rubric (NA options already guaranteed).
            to_grade: The submission, as ``judge`` receives it.
            query: The input that prompted the submission.
            reference_submission: An exemplar response for grading context.
            guidelines: The rubric's guidelines.

        Returns:
            One ``CriterionResult`` per criterion of ``rubric``, in order, none carrying
            usage or cost, then the call's usage and cost (``None`` when no call was made
            or it failed), for the caller to put on a result.
        """
        if not rubric:
            return [], None, None
        client = self._clients[judge.judge_id]
        presented: list[tuple[str, Criterion]] = []
        # Each multi-choice criterion's option permutation; None for a binary criterion.
        shuffles: list[list[int] | None] = []
        for criterion_idx, criterion in enumerate(rubric):
            shown: Criterion = criterion
            shuffled_indices: list[int] | None = None
            if criterion.is_multi_choice:
                shown, shuffled_indices = self._presented_criterion(
                    criterion, criterion_idx, judge.judge_id, to_grade
                )
            presented.append((question_id(criterion_idx), shown))
            shuffles.append(shuffled_indices)
        rubric_examples = self._rubric_examples(judge.judge_id, rubric, presented, shuffles)
        include_reason = self._few_shot_config.include_reason
        examples_text = _format_rubric_examples(rubric_examples, include_reason)
        system_prompt = self._rubric_system_prompt(rubric, with_examples=bool(examples_text))
        # Releases up to 1.9.2 embedded ``_multi_choice_system_prompt`` whatever NA options
        # the rubric offered.
        earlier_system_prompt = build_rubric_system_prompt(
            self._system_prompt if any(c.is_binary for c in rubric) else None,
            self._multi_choice_system_prompt if any(c.is_multi_choice for c in rubric) else None,
            with_examples=bool(examples_text),
        )
        user_prompt = build_rubric_user_prompt(
            presented,
            to_grade,
            query,
            reference_submission,
            examples_text=examples_text,
            guidelines=guidelines,
        )
        # Only a prompt with examples has a start every item's call shares.
        cache_request: dict[str, Any] = _earlier_system_prompt(system_prompt, earlier_system_prompt)
        if examples_text:
            cache_request = {
                **cache_request,
                "shared_prefix": _rubric_examples_prefix(examples_text, guidelines=guidelines),
                "pre_1_7_user_prompt": _pre_1_7_rubric_user_prompt(
                    presented,
                    _format_rubric_examples(rubric_examples, include_reason, numbered=True),
                    to_grade,
                    query,
                    reference_submission,
                    guidelines=guidelines,
                ),
                "pre_1_7_system_prompt": _pre_1_7_system_prompt(earlier_system_prompt),
            }

        try:
            # return_result=True makes generate return a GenerateResult.
            result = cast(
                GenerateResult,
                await self._generate(
                    judge,
                    client,
                    True,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_format=RubricJudgment,
                    return_result=True,
                    **cache_request,
                ),
            )
            reply: RubricJudgment = result.parsed
            # Every judgment by the id it answers, usable (an entry) or not (its error).
            answers: dict[str, list[RubricCriterionJudgment | str]] = {}
            for entry in reply.judgments:
                answers.setdefault(entry.criterion_id, []).append(entry)
            for criterion_id, error in reply._unusable:
                answers.setdefault(criterion_id, []).append(error)
        except Exception as e:
            # Classified by classify_grading_error: infrastructure/parse abstain, unknown
            # keeps the conservative worst case; the same for every criterion of the call.
            # A configuration error raises (_failed_judgment_result).
            failed = [
                _failed_judgment_result(
                    criterion,
                    judge.judge_id,
                    e,
                    shuffle_order=shuffled_indices if self._shuffle_options else None,
                )
                for criterion, shuffled_indices in zip(rubric, shuffles, strict=True)
            ]
            return failed, None, None

        results: list[CriterionResult] = []
        for criterion_idx, (criterion, shuffled_indices) in enumerate(
            zip(rubric, shuffles, strict=True)
        ):
            try:
                report = self._rubric_judgment_report(
                    criterion,
                    criterion_idx,
                    answers.get(question_id(criterion_idx), []),
                    reply,
                    shuffled_indices,
                )
            except Exception as e:
                results.append(
                    _failed_judgment_result(
                        criterion,
                        judge.judge_id,
                        e,
                        shuffle_order=shuffled_indices if self._shuffle_options else None,
                    )
                )
            else:
                results.append(CriterionResult(report=report))
        return results, result.usage, result.cost

    def _rubric_examples(
        self,
        judge_id: str,
        rubric: Sequence[Criterion],
        presented: Sequence[tuple[str, Criterion]],
        shuffles: Sequence[list[int] | None],
    ) -> list[tuple[Content, list[tuple[str, Criterion, CriterionVerdict | int, str | None]]]]:
        """The few-shot examples of a judge's one call, each with its judgments as shown.

        Each of the judge's examples (``_item_examples``, drawn by
        ``_select_item_examples``) has a judgment for each criterion of ``rubric`` that
        poses the training rubric's question at its index (``_poses_training_question``),
        as per-criterion examples are shown: its verdict, or its option renumbered to the
        option's position in the call's order, when the example has a label for it. Any
        other criterion gets no judgment, and an example with no judgment is left out.

        Args:
            judge_id: The judge whose examples to show.
            rubric: The effective rubric of the call.
            presented: Each criterion of ``rubric`` with its id, as the call shows it.
            shuffles: Each multi-choice criterion's option permutation
                (``shuffled_indices[shuffled_pos] = original_pos``); None for a binary one.

        Returns:
            Each example's submission and its judgments, ``(criterion_id, criterion as
            shown, label, reason)``, for ``_format_rubric_examples``; empty without examples.
        """
        examples = self._item_examples.get(judge_id, [])
        if self._training_data is None or not examples:
            return []
        # The criteria the examples describe; an example may have no label for some of them.
        described = [
            criterion_idx
            for criterion_idx, criterion in enumerate(rubric)
            if self._poses_training_question(criterion_idx, criterion)
        ]
        shown_examples = []
        for submission, labels, reasons in examples:
            judgments: list[tuple[str, Criterion, CriterionVerdict | int, str | None]] = []
            for criterion_idx in described:
                label = labels[criterion_idx]
                if label is None:
                    continue
                criterion_id, shown = presented[criterion_idx]
                shuffled_indices = shuffles[criterion_idx]
                if shuffled_indices is None:
                    shown_label: CriterionVerdict | int = label
                else:
                    # The same options in the same order as the training criterion's, so the
                    # label is an option index: from its original index to its position in
                    # the call's order.
                    shown_label = shuffled_indices.index(cast(int, label))
                judgments.append((criterion_id, shown, shown_label, reasons[criterion_idx]))
            if judgments:
                shown_examples.append((submission, judgments))
        return shown_examples

    def _rubric_judgment_report(
        self,
        criterion: Criterion,
        criterion_idx: int,
        answers: Sequence[RubricCriterionJudgment | str],
        reply: RubricJudgment,
        shuffled_indices: list[int] | None,
    ) -> CriterionReport:
        """A criterion's report from the judgments a one-call reply has for its id.

        Args:
            criterion: The criterion (from the effective rubric).
            criterion_idx: Its index in the effective rubric, which gives its id.
            answers: Every judgment the reply has with the criterion's id: a usable entry,
                or the validation error of an unusable one.
            reply: The whole reply, whose ``reasoning`` is the call's extended-thinking
                trace, if any.
            shuffled_indices: The option permutation a multi-choice criterion was shown
                in; None for a binary criterion.

        Raises:
            ValueError: If there is not exactly one judgment for the criterion, if it is
                unusable, if it leaves the field of the criterion's kind null, or if a
                multi-choice judgment's option is out of range.
        """
        describe = _describe(criterion, criterion_idx)
        if not answers:
            raise ValueError(
                f"no usable judgment for {describe}: the reply has no judgment with its id"
            )
        if len(answers) > 1:
            raise ValueError(
                f"no usable judgment for {describe}: the reply has {len(answers)} judgments "
                "with its id"
            )
        (answer,) = answers
        if isinstance(answer, str):
            raise ValueError(f"no usable judgment for {describe}: {answer}")
        if criterion.is_multi_choice:
            if answer.selected_option is None:
                raise ValueError(
                    f"no usable judgment for {describe}: a multi-choice criterion needs a "
                    "selected_option, got null"
                )
            # Every multi-choice criterion was presented with its option permutation.
            assert shuffled_indices is not None
            return self._multi_choice_report(
                criterion, answer.selected_option, answer, reply, shuffled_indices
            )
        if answer.criterion_status is None:
            raise ValueError(
                f"no usable judgment for {describe}: a binary criterion needs a "
                "criterion_status, got null"
            )
        reason = _require_llm_reason(_inject_affected_criteria(answer.explanation, answer))
        return self._binary_report(criterion, answer.criterion_status, reason, reply.reasoning)

    # =========================================================================
    # Judge and Aggregate (Grader Interface)
    # =========================================================================

    def _effective_criterion(self, criterion: Criterion) -> Criterion:
        """Return the criterion as actually evaluated.

        When ``auto_na_option`` is enabled, multi-choice criteria are guaranteed an
        NA/"cannot assess" option (the abstain channel) via
        :meth:`Criterion.with_guaranteed_na_option`. Binary criteria and the
        ``auto_na_option=False`` case are returned unchanged. Pure function of the
        criterion, so prompt building, verdict mapping, scoring, ensemble aggregation,
        and the metrics layer can all reconstruct the identical option set.
        """
        if self._auto_na_option and criterion.is_multi_choice:
            return criterion.with_guaranteed_na_option()
        return criterion

    async def judge(
        self,
        to_grade: Content,
        rubric: list[Criterion],
        query: Content | None = None,
        reference_submission: Content | None = None,
        *,
        guidelines: str | None = None,
    ) -> list[JudgeCriterionResults]:
        """Judge all criteria with all judges (parallel across judges).

        In a cascade the decision model judges every criterion first; then every escalation
        judge judges the escalated criteria (``_escalates``: an error, an abstention, or a
        confidence below ``EscalationConfig.threshold_for`` the criterion), all at once, and
        none when nothing is escalated: in a call per escalated criterion, or, under
        ``llm_calls="per_item"``, in one call about the whole rubric whose judgments of the
        other criteria are discarded (``_judge_escalated_criteria``).

        The submission, query and reference submission are put in canonical form and their
        image files read (``_load_content``) before any judge is called, idempotently:
        content ``Grader.grade`` has loaded reads no file again, so a grade reads each file
        once, and a direct call to ``judge`` is as safe as one through ``grade``. Every
        judge gets the same loaded content; an LLM judge receives a document's images as
        content parts in its user prompt, and a decision model as its request's assets,
        each fitted into the envelope the model accepts.

        Args:
            to_grade: The submission, as ``Grader.grade`` passes it: text, or a document
                of text and images.
            rubric: The criteria.
            query: Optional input/query that prompted the submission.
            reference_submission: Optional exemplar response for grading context.
            guidelines: Optional rubric guidelines (``Grader.grade`` passes them when the
                rubric has any; blank text means none). Every judge sees them: each LLM user
                prompt starts with ``GUIDELINES_BLOCK``, and a decision model's state holds
                them as its first field, with the framed binary questions naming them. With
                none, every prompt and request is exactly what it is without guidelines.

        Returns:
            One ``JudgeCriterionResults`` per judge, in judge order: in a cascade, the
            decision model's (``role="primary"``), then each escalation judge's
            (``role="escalation"``, ``None`` at the criteria not escalated).

        Raises:
            TypeError: If ``guidelines`` is neither a ``str`` nor ``None``, or the
                submission, query or reference submission is not ``Content``.
            OSError: If an image file cannot be read (``FileNotFoundError`` when it is
                missing); raised before any judge is called.
            ImportError: If a decision-model judge is given content holding an image and the
                installed TypeSafe SDK cannot send images (before its request).
            ValueError: If an image file is not a supported image, or the content holds an
                image and a judge that could be sent it does not accept images
                (``_check_judges_accept_images``), before any judge is called: an LLM judge
                whose ``LLMConfig(images=False)`` says so, or whose model LiteLLM's model
                map does not list as accepting images with ``images`` unset; or a
                decision-model judge whose model is neither in autorubric's decision-model
                registry nor given ``capabilities``, or does not accept images; if a
                decision-model judge is given an image it cannot fit for its model, or
                images over its model's ``max_request_bytes`` together (before its
                request); or if a judge's call or request
                fails with a configuration error, which would fail every call it makes
                (#40): LiteLLM's ``UnsupportedParamsError``, or a 401, 403 or 404 from
                the provider (``litellm.AuthenticationError``, ``PermissionDeniedError``,
                ``NotFoundError``: e.g. an invalid API key or an unknown model; a 403 also
                when LiteLLM reports it as another API error, as it does for
                OpenAI-compatible providers, Anthropic and Gemini, but not OpenRouter's,
                which flags an input by moderation) or from
                TypeSafe (``TypeSafeAuthenticationError``, ``TypeSafePermissionDeniedError``,
                ``TypeSafeNotFoundError``), or the OpenAI SDK's refusal to build its client
                before any request (e.g. no OpenAI or Azure API key), which LiteLLM wraps
                in an ``InternalServerError`` (an ``APIError`` for Azure). The message
                names the judge, and the provider's exception is its ``__cause__``. This
                holds for every judge (a single judge, a panel member, a decision model, a
                cascade's escalation judge), never as an abstention; the judge's other
                calls for the item are cancelled. Every other failure is routed as before
                (``classify_grading_error``), item-specific 400s such as
                ``ContextWindowExceededError`` and ``ContentPolicyViolationError`` included.

        Warns:
            UserWarning: Once per grader, when an ``EscalationConfig.per_criterion`` name
                matches no criterion of ``rubric`` (not while ``EvalRunner`` or
                ``fill_ground_truth`` grades a dataset, which checks the names against
                every item's rubric instead).
            UserWarning: With training data, once per grader per (criterion index, graded
                question), when a criterion of ``rubric`` is shown no few-shot examples
                because it does not pose the training rubric's question at its index
                (``_warn_examples_not_shown``).
        """
        # Checked before any judge runs; blank guidelines become None.
        guidelines = _normalize_guidelines(guidelines)
        # Every judge, a cascade's escalation judges included, gets this one loaded copy.
        # Content Grader.grade passes is loaded already, so nothing is read again here; a
        # direct call reads each image file once, here, before any judge is called.
        to_grade = await _load_content_async(to_grade)
        if query is not None:
            query = await _load_content_async(query)
        if reference_submission is not None:
            reference_submission = await _load_content_async(reference_submission)
        # Before any judge is called, so that no request at all is sent, by any judge, for
        # images one of the judges that could be sent them does not accept.
        self._check_judges_accept_images(to_grade, query, reference_submission)
        if not self._escalation_names_warned and not _ESCALATION_NAMES_CHECKED.get():
            # The flag is set only once the warning is issued, so under a
            # warnings-as-errors filter it raises on every call instead of only once.
            if self._check_escalation_names([rubric], "the rubric being graded"):
                self._escalation_names_warned = True
        # Normalize once to the effective rubric (abstain channel guaranteed for
        # multi-choice under auto_na_option). Same length/order, so criterion_idx — and
        # thus the shuffle RNG key — stays aligned; the user's rubric is never mutated.
        effective_rubric = [self._effective_criterion(c) for c in rubric]
        self._warn_examples_not_shown(effective_rubric)
        tasks = [
            self._judge_all_criteria_for_judge(
                judge,
                effective_rubric,
                to_grade,
                query,
                reference_submission,
                guidelines=guidelines,
            )
            for judge in self._judges
        ]
        results = list(await _gather_or_cancel(*tasks))
        escalation = self._escalation
        if escalation is None:
            return results

        # A cascade: ``_judges`` is its one decision model, which judged every criterion.
        (primary,) = results
        escalated = [
            criterion_idx
            for criterion_idx, (criterion, report) in enumerate(
                zip(effective_rubric, primary.reports, strict=True)
            )
            if _escalates(report, escalation.threshold_for(criterion))
        ]
        escalation_results = await _gather_or_cancel(
            *(
                self._judge_escalated_criteria(
                    judge,
                    effective_rubric,
                    escalated,
                    to_grade,
                    query,
                    reference_submission,
                    guidelines=guidelines,
                )
                for judge in self._escalation_judges
            )
        )
        return [primary, *escalation_results]

    def _check_judges_accept_images(self, *contents: Content | None) -> None:
        """Refuse content holding images for any judge that could be sent them but cannot
        take them.

        Only when one of ``contents`` (the submission, query and reference submission) holds
        an image is any judge checked, every judge that could be sent it, in order: those
        that judge every criterion (``_judges``: a single judge, each panel member, a
        cascade's decision model), then a cascade's escalation judges, which are sent the
        item whenever a criterion escalates. Text never reads a capability.

        - An LLM judge must be known to accept images (``_llm_accepts_images``: its
          ``LLMConfig.images``, else LiteLLM's model map, asked once per grader per model).
        - A decision-model judge's capabilities are looked up (``_image_capabilities``: its
          ``DecisionModelConfig.capabilities``, else autorubric's decision-model registry),
          and its client is asked whether it can send images at all
          (``check_sends_images``: for a System One client, the installed TypeSafe SDK,
          ``_sdk_image_type``), so an SDK too old to send images fails the grade before any
          judge makes a request.

        Raises:
            ValueError: Marked as a configuration error, for the first judge that does not
                accept images: an LLM judge (``_llm_image_refusal``), or a decision-model
                judge as ``_image_capabilities`` says.
            ImportError: Marked as a configuration error, if the installed TypeSafe SDK has
                no ``Image`` (before 0.7.5).
        """
        if not any(content is not None and _has_images(content) for content in contents):
            return
        kinds = _media_kinds(*contents)
        for judge in (*self._judges, *self._escalation_judges):
            if isinstance(judge.llm_config, DecisionModelConfig):
                _image_capabilities(judge, kinds)
                client = self._decision_clients[judge.judge_id]
                unsendable = sorted(set[str](kinds) - client.media_kinds)
                if unsendable:
                    names = " or ".join(_KIND_NAMES[kind] for kind in unsendable)
                    raise _configuration_error(
                        ValueError(
                            f"Judge {judge.judge_id!r} uses {judge.llm_config.model!r}, whose "
                            f"API cannot be sent {names}"
                        )
                    )
                if "image" in kinds:
                    client.check_sends_images()
            else:
                self._check_llm_accepts_images(judge, kinds, *contents)

    def _check_examples_reach_judges_accepting_images(self) -> None:
        """Refuse, when the grader is built, few-shot examples holding images for an LLM
        judge not known to accept images (``_check_llm_accepts_images``).

        A judge's examples (``_criterion_examples``, ``_multi_choice_examples``, or
        ``_item_examples`` under ``llm_calls="per_item"``) are part of every call it makes,
        so a judge shown an example holding images is checked here, once; a judge whose
        examples are all text is not, and is checked only when an item holding images is
        graded.

        Raises:
            ValueError: As ``_check_llm_accepts_images``.
        """
        shown: dict[str, list[Any]] = {}
        for (_, judge_id), examples in self._criterion_examples.items():
            shown.setdefault(judge_id, []).extend(e.submission for e in examples)
        for (_, judge_id), choices in self._multi_choice_examples.items():
            shown.setdefault(judge_id, []).extend(submission for submission, _, _ in choices)
        for judge_id, items in self._item_examples.items():
            shown.setdefault(judge_id, []).extend(submission for submission, _, _ in items)
        for judge in (*self._judges, *self._escalation_judges):
            if isinstance(judge.llm_config, DecisionModelConfig):
                continue
            with_media = [
                submission
                for submission in shown.get(judge.judge_id, ())
                if _is_content(submission) and _has_images(submission)
            ]
            if with_media:
                self._check_llm_accepts_images(judge, _media_kinds(*with_media), *with_media)

    def _check_llm_accepts_images(
        self, judge: JudgeSpec, kinds: Iterable[str] = ("image",), *contents: Content | None
    ) -> None:
        """Refuse LLM judge ``judge`` content holding a kind of media (``kinds``: images,
        audio, video, PDFs) unless it is known to accept that kind (``_llm_accepts``), and
        media of ``contents`` that cannot be written into a request to its provider.

        Raises:
            ValueError: Marked as a configuration error (``_llm_image_refusal``), naming the
                judge, its model and the kind. Unmarked, naming the media, when the judge
                accepts the kind but its provider's API cannot carry that file
                (``llm_media._unsendable``: audio that is neither wav nor mp3 for a provider
                whose chat API is OpenAI's).
        """
        # Images first and the rest by name, so that the first refusal is the same each time.
        for kind in sorted(set(kinds), key=lambda kind: (kind != "image", kind)):
            declared = getattr(judge.llm_config, _KIND_FLAGS[kind], None)
            if declared is False:
                raise _llm_image_refusal(judge, declared=True, kind=kind)
            if not self._llm_accepts(judge, kind):
                raise _llm_image_refusal(judge, declared=False, kind=kind)
        config = judge.llm_config
        provider = llm_media._provider(str(config.model), getattr(config, "api_base", None))
        for content in contents:
            for media in _images(content) if content is not None else ():
                reason = None if media.kind == "image" else llm_media._unsendable(media, provider)
                if reason is not None:
                    raise ValueError(f"Judge {judge.judge_id!r} cannot be sent it: {reason}")

    def _llm_accepts_images(self, judge: JudgeSpec) -> bool:
        """Whether LLM judge ``judge`` is known to accept images (``_llm_accepts``)."""
        return self._llm_accepts(judge, "image")

    def _llm_accepts(self, judge: JudgeSpec, kind: str) -> bool:
        """Whether LLM judge ``judge`` is known to accept ``kind`` of media.

        Its ``LLMConfig`` declaration for the kind (``images``, ``audio``, ``video``,
        ``pdf``) when that is a ``bool`` (the user's declaration, which wins); otherwise
        whether LiteLLM's model map lists its model as accepting the kind
        (``_litellm_supports_vision`` for images, ``_litellm_accepts`` for the rest, which
        read the map LiteLLM loaded at import and send no request; only an answer of
        ``True`` confirms it). The map is asked once per grader per model and kind, the
        first time the grader is to send that model the kind, and the answer kept
        (``_litellm_image_support`` for images, ``_litellm_media_support`` for the rest):
        by model, because the answer is the model's, so judges sharing one are asked about
        once and a judge whose config names another model later is asked about that one.
        """
        config = judge.llm_config
        declared = getattr(config, _KIND_FLAGS[kind], None)
        if isinstance(declared, bool):
            return declared
        model = getattr(config, "model", None)
        if not isinstance(model, str):
            return False
        if kind == "image":
            support = self._litellm_image_support
            if support is None:
                support = self._litellm_image_support = {}
            if model not in support:
                support[model] = _litellm_supports_vision(model)
            return support[model]
        others = self._litellm_media_support
        if others is None:
            others = self._litellm_media_support = {}
        if (model, kind) not in others:
            others[model, kind] = _litellm_accepts(model, kind)
        return others[model, kind]

    async def _judge_escalated_criteria(
        self,
        judge: JudgeSpec,
        rubric: list[Criterion],
        escalated: list[int],
        to_grade: Content,
        query: Content | None = None,
        reference_submission: Content | None = None,
        *,
        guidelines: str | None = None,
    ) -> JudgeCriterionResults:
        """Judge a cascade's escalated criteria with one escalation judge.

        The judge is called exactly as it would be in a grader without the cascade with the
        same ``seed``, ``judge_id`` and LLM settings, and makes no call when nothing is
        escalated:

        - Per criterion (the default ``llm_calls``), each escalated criterion goes through
          ``_judge_single_criterion``, all in parallel, under its index in the effective
          rubric, the index that keys option shuffling and few-shot selection.
        - Under ``llm_calls="per_item"``, the judge makes the one call about the whole
          effective rubric (``_judge_rubric_in_one_call``) that it makes for every item
          without the cascade: every criterion, in order, with the same option
          permutations and the same few-shot examples, which are drawn for its
          ``judge_id`` (``_select_item_examples``). Only its results for the escalated
          criteria are kept; a failed call therefore fails the escalated criteria's votes
          alone. The call's usage and cost ride on the first escalated criterion's result.

        Args:
            judge: The escalation judge (an LLM).
            rubric: The effective rubric.
            escalated: The indices of the escalated criteria, in rubric order.
            to_grade: The submission, as ``judge`` receives it.
            query: The input that prompted the submission.
            reference_submission: An exemplar response for grading context.
            guidelines: The rubric's guidelines.

        Returns:
            The judge's full-length results (``role="escalation"``): a result at each
            escalated criterion, ``None`` at the others.
        """
        criterion_results: list[CriterionResult | None] = [None] * len(rubric)
        if self._llm_calls == "per_item":
            if escalated:
                # The call a grader without the cascade makes, of which only the escalated
                # criteria's results are kept, the first of them carrying its usage and cost.
                results, usage, cost = await self._judge_rubric_in_one_call(
                    judge, rubric, to_grade, query, reference_submission, guidelines=guidelines
                )
                first = escalated[0]
                results[first] = dataclasses.replace(results[first], usage=usage, cost=cost)
                for criterion_idx in escalated:
                    criterion_results[criterion_idx] = results[criterion_idx]
        else:
            results = await self._judge_criteria(
                judge,
                [(criterion_idx, rubric[criterion_idx]) for criterion_idx in escalated],
                to_grade,
                query,
                reference_submission,
                guidelines=guidelines,
            )
            for criterion_idx, result in zip(escalated, results, strict=True):
                criterion_results[criterion_idx] = result
        return JudgeCriterionResults(
            judge_id=judge.judge_id,
            weight=judge.weight,
            criterion_results=criterion_results,
            role="escalation",
        )

    def _check_escalation_names(self, rubrics: Iterable[Iterable[Criterion]], where: str) -> bool:
        """Warn about ``EscalationConfig.per_criterion`` names that match no criterion.

        A name that no criterion of any of ``rubrics`` has sets no threshold (thresholds
        are looked up by criterion name), which is most likely a typo or a stale name. The
        warning is a ``UserWarning`` attributed to the code that asked for grading.

        Args:
            rubrics: The criteria the names are checked against, as one or more rubrics.
            where: What ``rubrics`` are, for the message (e.g. "the rubric being graded").

        Returns:
            Whether it warned. It never does for a grader without per-criterion thresholds.
        """
        per_criterion = self._escalation.per_criterion if self._escalation is not None else None
        return _warn_unknown_threshold_names(
            per_criterion, rubrics, source="EscalationConfig.per_criterion", where=where
        )

    async def aggregate(
        self, judge_results: list[JudgeCriterionResults], *, normalize: bool = True
    ) -> EnsembleEvaluationReport:
        """Aggregate results from all judges into final report.

        Handles both binary and multi-choice criteria:
        - Binary: Uses JudgeVote and _aggregate_votes()
        - Multi-choice: Uses MultiChoiceJudgeVote and _aggregate_multi_choice_votes()

        In a cascade the escalated criteria are the ones the escalation judges have results
        for (their results are ``None`` everywhere else). On those, the primary judge's vote
        is marked ``superseded=True`` and the final verdict, reason and error come from the
        votes that are not superseded, which are the escalation judges'; the report is
        marked ``escalated=True``. ``judge_scores`` holds each primary judge's score over its
        own verdicts (superseded ones included) and ``None`` for each escalation judge, by
        role: it votes only where the decision model escalated, even on an item where every
        criterion escalated.
        """
        if not judge_results:
            # Empty/failed aggregation has no score: emit None, not a fabricated 0.0
            # (which is a valid catastrophic score, indistinguishable from a real zero).
            return EnsembleEvaluationReport(
                score=None,
                raw_score=None,
                llm_raw_score=None,
                error="No judge results to aggregate",
            )

        n_criteria = len(judge_results[0].criterion_results)
        # A cascade's escalated criteria: an escalation judge has a result at each of them,
        # and only there (none at all without a cascade).
        escalated = {
            criterion_idx
            for judge_result in judge_results
            if judge_result.role == "escalation"
            for criterion_idx, cr in enumerate(judge_result.criterion_results)
            if cr is not None
        }

        # Build ensemble criterion reports
        ensemble_reports: list[EnsembleCriterionReport] = []
        for criterion_idx in range(n_criteria):
            is_escalated = criterion_idx in escalated
            # Each judge's result on this criterion, in judge order; an escalation judge
            # has one only where the criterion was escalated.
            judged: list[tuple[JudgeCriterionResults, CriterionResult]] = [
                (judge_result, cr)
                for judge_result in judge_results
                if (cr := judge_result.criterion_results[criterion_idx]) is not None
            ]
            # Get criterion from the first judge's result
            criterion_report = judged[0][1].report

            if criterion_report.is_multi_choice:
                # Multi-choice: build MultiChoiceJudgeVote list
                mc_votes: list[MultiChoiceJudgeVote] = []
                # Each MultiChoiceJudgeVote carries its own .error (parity with JudgeVote),
                # so the ensemble error is derived from the votes via _aggregate_error,
                # mirroring the binary path. Every judge call synthesizes a verdict, so the
                # `mcv is not None` guard below never drops an errored vote.
                for judge_result, cr in judged:
                    mcv = cr.report.multi_choice_verdict
                    if mcv is not None:
                        mc_votes.append(
                            MultiChoiceJudgeVote(
                                judge_id=judge_result.judge_id,
                                selected_index=mcv.selected_index,
                                selected_label=mcv.selected_label,
                                value=mcv.value,
                                reason=cr.report.reason,
                                weight=judge_result.weight,
                                na=mcv.na,
                                shuffle_order=cr.report.shuffle_order,
                                error=cr.report.error,
                                reasoning=cr.report.reasoning,
                                probabilities=cr.report.probabilities,
                                confidence=cr.report.confidence,
                                superseded=is_escalated and judge_result.role == "primary",
                            )
                        )
                aggregated_mc_votes = [v for v in mc_votes if not v.superseded]

                # Aggregate multi-choice votes
                final_mc_verdict, final_reason = self._aggregate_multi_choice_votes(
                    aggregated_mc_votes, criterion_report
                )

                ensemble_reports.append(
                    EnsembleCriterionReport(
                        criterion=Criterion(
                            weight=criterion_report.weight,
                            requirement=criterion_report.requirement,
                            name=criterion_report.name,
                            options=criterion_report.options,
                            scale_type=criterion_report.scale_type,
                            aggregation=criterion_report.aggregation,
                        ),
                        final_verdict=None,  # Binary verdict is None for multi-choice
                        final_reason=final_reason,
                        votes=[],  # Binary votes empty for multi-choice
                        final_multi_choice_verdict=final_mc_verdict,
                        multi_choice_votes=mc_votes,
                        error=_aggregate_error(aggregated_mc_votes),
                        escalated=is_escalated,
                    )
                )
            else:
                # Binary: build JudgeVote list
                votes: list[JudgeVote] = []
                for judge_result, cr in judged:
                    votes.append(
                        JudgeVote(
                            judge_id=judge_result.judge_id,
                            verdict=cr.report.verdict,
                            reason=cr.report.reason,
                            weight=judge_result.weight,
                            error=cr.report.error,
                            reasoning=cr.report.reasoning,
                            probabilities=cr.report.probabilities,
                            confidence=cr.report.confidence,
                            superseded=is_escalated and judge_result.role == "primary",
                        )
                    )
                aggregated_votes = [v for v in votes if not v.superseded]

                final_verdict, final_reason = self._aggregate_votes(
                    aggregated_votes, criterion_report.weight
                )

                ensemble_reports.append(
                    EnsembleCriterionReport(
                        criterion=Criterion(
                            weight=criterion_report.weight,
                            requirement=criterion_report.requirement,
                            name=criterion_report.name,
                        ),
                        final_verdict=final_verdict,
                        final_reason=final_reason,
                        votes=votes,
                        error=_aggregate_error(aggregated_votes),
                        escalated=is_escalated,
                    )
                )

        # Calculate per-judge scores: a primary judge's over its own verdicts on every
        # criterion; an escalation judge's is undefined, None by role on every item. A
        # judge none of whose votes on the item it judged (every call failed) has no score
        # for it either, whatever its stand-in verdicts would score.
        judge_scores: dict[str, float | None] = {}
        for judge_result in judge_results:
            judge_scores[judge_result.judge_id] = (
                self._calculate_score_from_reports(judge_result.reports, normalize)
                if judge_result.role == "primary"
                and not _every_judgment_failed(judge_result.reports)
                else None
            )

        # Aggregate token usage and cost
        total_usage = TokenUsage()
        total_cost = 0.0
        for jr in judge_results:
            if jr.total_usage:
                total_usage = total_usage + jr.total_usage
            if jr.total_cost:
                total_cost += jr.total_cost

        return _ensemble_evaluation_report(
            ensemble_reports,
            judge_scores,
            self._calculate_score_from_reports,
            normalize=normalize,
            token_usage=total_usage if total_usage.total_tokens > 0 else None,
            completion_cost=total_cost if total_cost > 0 else None,
        )

    def _aggregate_votes(
        self, votes: list[JudgeVote], weight: float
    ) -> tuple[CriterionVerdict, str | None]:
        """Aggregate votes from multiple judges into a single verdict.

        ``weight`` is the criterion weight (not a judge weight); it is used only to break
        ties in ``majority``/``weighted`` via :func:`_binary_worst_verdict` — UNMET for
        weight ≥ 0, MET for weight < 0 (consistent with ``worst_scored_option``).
        """
        if not votes:
            return CriterionVerdict.CANNOT_ASSESS, "No votes"

        # Filter out CANNOT_ASSESS for aggregation (unless all are CANNOT_ASSESS)
        assessable_votes = [v for v in votes if v.verdict != CriterionVerdict.CANNOT_ASSESS]
        if not assessable_votes:
            return CriterionVerdict.CANNOT_ASSESS, "All judges could not assess"

        met_weight = sum(v.weight for v in assessable_votes if v.verdict == CriterionVerdict.MET)
        unmet_weight = sum(
            v.weight for v in assessable_votes if v.verdict == CriterionVerdict.UNMET
        )

        if self._aggregation == "majority":
            # True head-count: count judges, ignore weights (> 50%); tie -> worst case.
            met_count = sum(1 for v in assessable_votes if v.verdict == CriterionVerdict.MET)
            unmet_count = sum(1 for v in assessable_votes if v.verdict == CriterionVerdict.UNMET)
            verdict = self._decide_binary(met_count, unmet_count, weight)
        elif self._aggregation == "weighted":
            verdict = self._decide_binary(met_weight, unmet_weight, weight)
        elif self._aggregation == "unanimous":
            verdict = CriterionVerdict.MET if unmet_weight == 0 else CriterionVerdict.UNMET
        elif self._aggregation == "any":
            verdict = CriterionVerdict.MET if met_weight > 0 else CriterionVerdict.UNMET
        else:
            verdict = self._decide_binary(met_weight, unmet_weight, weight)

        return verdict, _join_vote_reasons(votes)

    @staticmethod
    def _decide_binary(met: float, unmet: float, weight: float) -> CriterionVerdict:
        """MET if ``met`` strictly wins, UNMET if ``unmet`` strictly wins, else the
        weight-sign worst case. ``met``/``unmet`` are head-counts or summed
        weights depending on the strategy."""
        if met > unmet:
            return CriterionVerdict.MET
        if unmet > met:
            return CriterionVerdict.UNMET
        return _binary_worst_verdict(weight)

    def _aggregate_multi_choice_votes(
        self,
        votes: list[MultiChoiceJudgeVote],
        criterion: CriterionReport,
    ) -> tuple[AggregatedMultiChoiceVerdict, str | None]:
        """Aggregate multi-choice votes from multiple judges.

        Uses ordinal_aggregation for ordinal scale criteria and
        nominal_aggregation for nominal scale criteria.

        Args:
            votes: List of multi-choice votes from all judges.
            criterion: The criterion report (to access options and scale_type).

        Returns:
            Tuple of (aggregated verdict, combined reason). The reason is ``None`` when no
            vote carried one (see ``_join_vote_reasons``).
        """
        if not votes:
            # Return NA verdict if no votes
            if criterion.options:
                na_idx = criterion.na_option_index
                if na_idx is not None:
                    na_opt = criterion.options[na_idx]
                    return (
                        AggregatedMultiChoiceVerdict(
                            selected_index=na_idx,
                            selected_label=na_opt.label,
                            value=na_opt.value,
                            na=True,
                            aggregated_value=0.0,
                        ),
                        "No votes",
                    )
            # No NA option to abstain into: fall back to the weight-sign worst case
            # (consistent with worst_scored_option / the unknown-error path).
            if criterion.options:
                worst_idx, worst_opt = criterion.worst_scored_option()
                return (
                    AggregatedMultiChoiceVerdict(
                        selected_index=worst_idx,
                        selected_label=worst_opt.label,
                        value=worst_opt.value,
                        na=worst_opt.na,
                        aggregated_value=worst_opt.value,
                    ),
                    "No votes",
                )
            return (
                AggregatedMultiChoiceVerdict(
                    selected_index=0,
                    selected_label="",
                    value=0.0,
                    na=False,
                    aggregated_value=0.0,
                ),
                "No votes",
            )

        # Filter out NA votes for aggregation (unless all are NA). The extra
        # ``selected_index is not None`` is redundant at runtime (a None index always
        # carries na=True, so it is already excluded by ``not v.na``) but narrows the
        # type so the downstream index reads need no None-guards.
        assessable_votes = [v for v in votes if not v.na and v.selected_index is not None]
        if not assessable_votes:
            # All votes are NA. Prefer a vote that abstained into a GENUINE NA option
            # (selected_index is not None) so the aggregate keeps a real NA index where one
            # exists (the default auto_na_option case); fall back to a clean None-abstain
            # only when every NA vote is itself a no-NA-option error-abstain.
            na_vote = next((v for v in votes if v.selected_index is not None), votes[0])
            return (
                AggregatedMultiChoiceVerdict(
                    selected_index=na_vote.selected_index,
                    selected_label=na_vote.selected_label,
                    value=na_vote.value,
                    na=True,
                    aggregated_value=na_vote.value,
                ),
                _join_vote_reasons(votes),
            )

        # Check for per-criterion aggregation override
        agg_strategy = criterion.aggregation
        scale_type = criterion.scale_type

        # Determine which aggregation to use
        if scale_type == "ordinal":
            agg = agg_strategy or self._ordinal_aggregation
            result = self._aggregate_ordinal_votes(assessable_votes, criterion, agg)
        else:  # nominal
            agg = agg_strategy or self._nominal_aggregation
            result = self._aggregate_nominal_votes(assessable_votes, criterion, agg)

        return result, _join_vote_reasons(votes)

    def _aggregate_ordinal_votes(
        self,
        votes: list[MultiChoiceJudgeVote],
        criterion: Criterion,
        strategy: str,
    ) -> AggregatedMultiChoiceVerdict:
        """Aggregate ordinal multi-choice votes.

        Strategies:
        - mean: Average of score values, snap to nearest option
        - median: Median of score values, snap to nearest option
        - weighted_mean: Weighted average by judge weight
        - mode: Most common selection
        - min: Lowest-value option any judge selected (conservative; analog of binary
          ``unanimous``)
        - max: Highest-value option any judge selected (permissive; analog of binary ``any``)

        Tie-breaking (mode count tie, mean/median snap equidistance): the
        score-minimizing tied option by weight sign via ``criterion.worst_option_among``
        (lowest value for weight ≥ 0, highest for weight < 0; lowest index on a value
        tie). ``min``/``max`` already resolve value ties to the lowest index.

        Raises:
            ValueError: If ``strategy`` is not an ``OrdinalAggregation`` value.
        """
        _check_multi_choice_aggregation("ordinal aggregation", strategy, OrdinalAggregation)
        options = criterion.options or []
        values = [v.value for v in votes]
        weights = [v.weight for v in votes]
        # Assessable votes always carry a concrete index (None is reserved for the
        # error-abstain, filtered out before aggregation). The guard makes that contract
        # explicit and narrows the type to ``int`` for the index-based strategies.
        indices = [v.selected_index for v in votes if v.selected_index is not None]

        if strategy == "median":
            sorted_values = sorted(values)
            n = len(sorted_values)
            if n % 2 == 0:
                aggregated_value = (sorted_values[n // 2 - 1] + sorted_values[n // 2]) / 2
            else:
                aggregated_value = sorted_values[n // 2]
        elif strategy == "weighted_mean":
            total_weight = sum(weights)
            if total_weight > 0:
                aggregated_value = sum(v * w for v, w in zip(values, weights)) / total_weight
            else:
                aggregated_value = sum(values) / len(values)
        elif strategy == "mode":
            # Most common selection; count ties -> worst tied option by weight sign.
            most_common_idx = criterion.worst_option_among(_top_tied_keys(Counter(indices)))
            selected_option = options[most_common_idx]
            return AggregatedMultiChoiceVerdict(
                selected_index=most_common_idx,
                selected_label=selected_option.label,
                value=selected_option.value,
                na=selected_option.na,
                aggregated_value=selected_option.value,  # For mode, no continuous value
            )
        elif strategy in ("min", "max"):
            # Conservative / permissive analogs of binary unanimous / any: the lowest-
            # (min) or highest- (max) value option any judge selected. Value ties resolve
            # to the lowest option index (deterministic; tie rules out of scope).
            scored = [(v.value, idx) for v in votes if (idx := v.selected_index) is not None]
            if strategy == "min":
                _, chosen_idx = min(scored, key=lambda t: (t[0], t[1]))
            else:
                _, chosen_idx = max(scored, key=lambda t: (t[0], -t[1]))
            selected_option = options[chosen_idx]
            return AggregatedMultiChoiceVerdict(
                selected_index=chosen_idx,
                selected_label=selected_option.label,
                value=selected_option.value,
                na=selected_option.na,
                aggregated_value=selected_option.value,
            )
        else:  # "mean": the check above leaves no other strategy
            aggregated_value = sum(values) / len(values)

        # Snap to nearest non-NA option by value; equidistant ties -> worst tied option
        # by weight sign (deterministic, independent of option declaration order).
        distances = [
            (abs(opt.value - aggregated_value), i) for i, opt in enumerate(options) if not opt.na
        ]
        min_diff = min(d for d, _ in distances)
        tied = [i for d, i in distances if math.isclose(d, min_diff, abs_tol=1e-9)]
        closest_idx = criterion.worst_option_among(tied)

        selected_option = options[closest_idx]
        return AggregatedMultiChoiceVerdict(
            selected_index=closest_idx,
            selected_label=selected_option.label,
            value=selected_option.value,
            na=selected_option.na,
            aggregated_value=aggregated_value,  # Store continuous value before snap
        )

    def _aggregate_nominal_votes(
        self,
        votes: list[MultiChoiceJudgeVote],
        criterion: Criterion,
        strategy: str,
    ) -> AggregatedMultiChoiceVerdict:
        """Aggregate nominal multi-choice votes.

        Strategies:
        - mode: Most common selection (majority)
        - weighted_mode: Weight votes by judge weight
        - unanimous: All judges must select the same option. On disagreement, abstain
          via the criterion's NA option (verdict na=True); if there is no NA option,
          fall back to mode and warn.

        Tie-breaking (mode count tie, weighted_mode equal-weight tie): the
        score-minimizing tied option by weight sign via ``criterion.worst_option_among``
        (lowest value for weight ≥ 0, highest for weight < 0; lowest index on a value
        tie) — deterministic, independent of judge order.

        Raises:
            ValueError: If ``strategy`` is not a ``NominalAggregation`` value.
        """
        _check_multi_choice_aggregation("nominal aggregation", strategy, NominalAggregation)
        options = criterion.options or []
        # Assessable votes always carry a concrete index (None is reserved for the
        # error-abstain, filtered out before aggregation). The guard makes that contract
        # explicit and narrows the type to ``int``.
        indices = [v.selected_index for v in votes if v.selected_index is not None]

        if strategy == "mode":
            most_common_idx = criterion.worst_option_among(_top_tied_keys(Counter(indices)))
        elif strategy == "weighted_mode":
            # Accumulate weights per index; equal-weight ties -> worst tied option.
            weight_per_idx: dict[int, float] = {}
            for v in votes:
                if v.selected_index is None:
                    continue
                weight_per_idx[v.selected_index] = (
                    weight_per_idx.get(v.selected_index, 0.0) + v.weight
                )
            most_common_idx = criterion.worst_option_among(_top_tied_keys(weight_per_idx))
        else:  # "unanimous": the check above leaves no other strategy
            unique_indices = set(indices)
            if len(unique_indices) == 1:
                most_common_idx = indices[0]
            else:
                # Judges disagree -> abstain via the NA option if one exists (na=True flows
                # through the SKIP scoring path). Never set na=True against a real option.
                # With no NA option, fall back to mode and warn.
                na_idx = criterion.na_option_index
                if na_idx is not None:
                    most_common_idx = na_idx
                else:
                    logger.warning(
                        "Nominal 'unanimous' aggregation: judges disagreed (indices %s) "
                        "and the criterion has no NA option; falling back to mode.",
                        sorted(unique_indices),
                    )
                    most_common_idx = criterion.worst_option_among(_top_tied_keys(Counter(indices)))

        selected_option = options[most_common_idx]
        return AggregatedMultiChoiceVerdict(
            selected_index=most_common_idx,
            selected_label=selected_option.label,
            value=selected_option.value,
            na=selected_option.na,
            aggregated_value=selected_option.value,  # For nominal, discrete = continuous
        )

    def _calculate_score_from_reports(
        self, reports: list[CriterionReport], normalize: bool
    ) -> float | None:
        """Calculate score from criterion reports via the shared scoring core (``None``
        when no criterion is left to score)."""
        return score_reports(reports, self._cannot_assess_config, normalize)
