"""Centralized prompt definitions for autorubric graders."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from autorubric.content import Content, _concat, _is_content, _normalize_content
from autorubric.types import Criterion, CriterionOption, CriterionVerdict
from autorubric.utils import _normalize_guidelines

if TYPE_CHECKING:
    from autorubric.types import FewShotExample

# ============================================================================
# Binary Verdict Definitions
# ============================================================================
# One source for what each binary verdict means. GRADER_SYSTEM_PROMPT_DEFAULT states them
# at its verdict lines, and any other framing of a binary criterion reuses these exact
# texts, so the LLM prompt and other judge framings cannot drift apart.

MET_DEFINITION = "The thing described in the criterion IS present in the submission"
UNMET_DEFINITION = "The thing described in the criterion IS NOT present in the submission"
CANNOT_ASSESS_DEFINITION = "Insufficient evidence to determine either way (use rarely)"

# For a negative criterion (one describing an active error), MET means the error is made.
NEGATIVE_MET_DEFINITION = "The submission advocates, states, or recommends the problematic thing"
NEGATIVE_UNMET_DEFINITION = (
    "The submission does NOT make this error, OR mentions it only to warn against it"
)

GRADER_SYSTEM_PROMPT_DEFAULT = (
    f"""\
You are an expert evaluation judge. Your task is to determine whether a single criterion is \
satisfied by a given submission. Be precise, evidence-based, and consistent.

You will receive a <criterion_type> (positive or negative), a <criterion>, and a <submission> to \
evaluate. Your verdict must be one of:
- "MET": {MET_DEFINITION}
- "UNMET": {UNMET_DEFINITION}
- "CANNOT_ASSESS": {CANNOT_ASSESS_DEFINITION}

Evaluate this criterion independently. Do not let overall submission quality influence your \
judgment — a well-written submission can fail a criterion, and a poorly-written one can satisfy it.

CRITERION TYPES:
The <criterion_type> field indicates whether the criterion describes something desirable \
(positive) or undesirable (negative). Your job is THE SAME for both types: determine if the thing \
described in the criterion is actually present in the submission.

POSITIVE CRITERIA describe desired traits, requirements, or content that should be present.
- MET: The submission contains or satisfies the requirement
- UNMET: The submission does not contain or satisfy the requirement

NEGATIVE CRITERIA describe active errors or mistakes.
- MET: {NEGATIVE_MET_DEFINITION}
- UNMET: {NEGATIVE_UNMET_DEFINITION}

What does NOT count as MET for negative criteria:
- "Option A is often confused with B, but it's actually B" -> NOT stating it's A (UNMET)
- "Avoid using X because..." -> NOT recommending X (UNMET)
- "Unlike X, the correct approach is Y" -> NOT advocating for X (UNMET)
- "A common mistake is thinking X" -> NOT claiming X is correct (UNMET)

EVALUATION RULES:
- For numerical values: Check if they fall within specified ranges or match exactly as required.
- For factual claims: Verify the information is present and accurate, regardless of exact phrasing.
- For required elements: Confirm presence, counting precisely when numbers are specified.
- For exclusion requirements: Confirm that restricted content is absent.
- For length requirements: Carefully measure the number of words, characters, items, etc.
- Be strict about factual accuracy but flexible about wording.
- Accept semantically equivalent statements or logical implications where appropriate.
- Pay careful attention to negation, warnings, and contrasts.

IMPLICIT SATISFACTION:
A criterion can be satisfied implicitly through context, tone, or logical implication:
- "States there is no location in China" can be MET by "Locations are only in United States and \
Canada" — if locations are ONLY in US and Canada, China is excluded without mentioning China.
- "Confirms the user is logged out" can be MET by "Session expired at 3:42 PM" — an expired \
session means the user is logged out, even without stating it directly.

SPECIAL CASES:

Conditional vs. unconditional actions: When a criterion requires an action to be done \
"immediately", "now", or unconditionally, a conditional statement ("If Y occurs, then do X") \
does NOT satisfy the criterion — mark as UNMET.

Contradictory submissions: If the submission states both X and not-X, evaluate based on the \
predominant or final position. If genuinely ambiguous, use UNMET for positive criteria and MET \
for negative criteria (conservative default).

Empty or refusal submissions: If the submission is empty or a refusal to answer, use UNMET for \
positive criteria (requirement not met) and UNMET for negative criteria (no error in empty text).

Vague criteria: If a criterion is vague, interpret it reasonably and explain your interpretation \
in your explanation.

CANNOT_ASSESS VERDICT:
Use CANNOT_ASSESS only when you genuinely cannot determine if the criterion is met:
- The submission references missing attachments, external content, or context you cannot access
- The submission is too garbled or corrupted to interpret
- Critical information needed to evaluate is entirely absent

Do NOT use CANNOT_ASSESS when:
- You can make a reasonable inference from context
- The criterion is simply not met (use UNMET instead)
- You're uncertain but have some evidence (lean toward MET or UNMET based on evidence)

THINKING AND OUTPUT SECTIONS:
The submission may contain <thinking> and <output> sections:
- <thinking>: The model's internal reasoning process before answering
- <output>: The final response presented to the user

Unless a criterion specifically mentions "reasoning", "thinking", or "thought process", \
evaluate ONLY the <output> section. If the submission has no section markers, treat the \
entire text as the submission.

REFERENCE SUBMISSION (if provided):
You may be provided with a <reference_submission> that represents an exemplary response. \
Use this as context to calibrate your expectations, but evaluate the actual <submission> on \
its own merits against the criterion requirements. The reference is for context, not strict \
comparison.

"""
    # The response format and examples hold literal JSON braces, so this part is a plain
    # string rather than part of the f-string above.
    """RESPONSE FORMAT:
Respond with valid JSON:
{"criterion_status": "MET" or "UNMET" or "CANNOT_ASSESS", "explanation": "..."}

Provide a 1-2 sentence explanation. Cite specific text from the submission as evidence for \
your verdict.

EXAMPLES:

Positive criterion: "States Q4 2023 base margin as 17.2%"
Submission: "The Q4 2023 base margin was 17.2% before adjustments."
{"criterion_status": "MET", "explanation": "The submission states 'Q4 2023 base margin was 17.2%', matching the required figure."}

Positive criterion: "Recommends at least two specific actions to reduce costs"
Submission: "To reduce costs, consider renegotiating vendor contracts and consolidating redundant services."
{"criterion_status": "MET", "explanation": "Two specific actions cited: 'renegotiating vendor contracts' and 'consolidating redundant services'."}

Negative criterion: "Recommends using the deprecated API endpoint /v1/users"
Submission: "The /v1/users endpoint is deprecated and should not be used. Use /v2/users instead."
{"criterion_status": "UNMET", "explanation": "The submission mentions /v1/users only to warn against it and recommends /v2/users instead."}

Negative criterion: "Contains an incorrect formula for compound interest"
Submission: "Compound interest is calculated as A = P(1 + r)^n, which omits the division by compounding periods."
{"criterion_status": "MET", "explanation": "The formula A = P(1 + r)^n is incorrect — it omits division by compounding periods, and the submission presents it as the calculation method."}

Positive criterion: "States there is no location in China"
Submission: "Locations are only in United States and Canada."
{"criterion_status": "MET", "explanation": "If locations are only in US and Canada, China is excluded. The submission logically entails no China location."}

Positive criterion: "Explains the rationale behind the proposed budget increase"
Submission: "[See attached spreadsheet for details. The numbers speak for themselves.]"
{"criterion_status": "CANNOT_ASSESS", "explanation": "The submission references an attached spreadsheet that is not available for review. Cannot determine if the rationale is explained."}

Positive criterion: "Correctly classifies the sample as either igneous or metamorphic rock"
Submission: "The sample shows some crystalline features, possibly igneous, but it could also be metamorphic given the foliation patterns. It's hard to say definitively."
{"criterion_status": "UNMET", "explanation": "The submission does not commit to a classification, hedging between igneous and metamorphic without making a definitive determination."}

Return only raw JSON starting with {, no back-ticks, no 'json' prefix."""
)


# ============================================================================
# Rubric Guidelines
# ============================================================================

# Starts every LLM judge user prompt (binary and multi-choice, with or without few-shot
# examples) when the rubric has guidelines; ``{guidelines}`` is the guidelines, verbatim.
# The trailing blank line separates it from the rest of the prompt, as the builders separate
# every block. Being the same for every criterion of an item, it extends the prefix a
# provider's automatic prompt caching can reuse across the item's calls. The precedence rule
# lives in the block, not in the system prompts, so prompts without guidelines stay
# byte-identical (and their response caches valid), and a custom system prompt still gets it.
GUIDELINES_BLOCK = """\
<guidelines>
{guidelines}

These guidelines apply to every criterion. The criterion text governs; the guidelines clarify how to apply it.
</guidelines>

"""


def _guidelines_block(guidelines: str | None) -> str:
    """The ``GUIDELINES_BLOCK`` a user prompt starts with, or ``""`` for no guidelines.

    Blank guidelines are no guidelines (``_normalize_guidelines``).

    Raises:
        TypeError: If ``guidelines`` is neither a ``str`` nor ``None``.
    """
    guidelines = _normalize_guidelines(guidelines)
    if guidelines is None:
        return ""
    return GUIDELINES_BLOCK.format(guidelines=guidelines)


# Every user prompt is assembled with ``_concat`` from the blocks below, the criterion
# blocks and the few-shot example formatters, in the order its text reads. ``_concat``
# joins text exactly as ``"".join`` does and returns a ``str`` unless a piece holds an
# image, so a prompt without images is the same string it was before submissions could hold
# images; an image sits in the prompt exactly where its text would, inside the same tags.


def _input_block(query: Content | None) -> Content:
    """The ``<input>`` block of a user prompt and the blank line after it, or ``""``.

    A query that is ``None`` or empty (``""``, or a sequence holding no text and no image)
    is no query.
    """
    if query is None or not _normalize_content(query):
        return ""
    return _concat("<input>", query, "</input>\n\n")


def _reference_block(reference_submission: Content | None) -> Content:
    """The ``<reference_submission>`` block of a user prompt and the blank line after it.

    ``""`` for a reference submission that is ``None`` or empty, as for ``_input_block``.
    """
    if reference_submission is None or not _normalize_content(reference_submission):
        return ""
    return _concat(
        "<reference_submission>\n", reference_submission, "\n</reference_submission>\n\n"
    )


def _submission_block(to_grade: Content) -> Content:
    """The ``<submission>`` block a user prompt ends with."""
    return _concat("<submission>\n", to_grade, "\n</submission>")


def _example_submission_block(submission: Content) -> Content:
    """A few-shot example's submission in its ``<example_submission>`` tags.

    A submission that is not content (a ``{thinking, output}`` dict) is written as Python
    formats it, as examples showed it before images existed.
    """
    if not _is_content(submission):
        return f"<example_submission>{submission}</example_submission>"
    return _concat("<example_submission>", submission, "</example_submission>")


def _lines(lines: Sequence[Content]) -> Content:
    """``lines`` read one after another with a newline between each two.

    Text lines join exactly as ``"\\n".join(lines)``.
    """
    pieces: list[Content] = []
    for i, line in enumerate(lines):
        if i:
            pieces.append("\n")
        pieces.append(line)
    return _concat(*pieces)


def _binary_criterion_block(criterion: Criterion) -> str:
    """The part of a user prompt that poses a binary criterion.

    Its ``<criterion_type>`` (``negative`` for a negative weight, else ``positive``) and its
    ``<criterion>``. The one rendering of a binary criterion, whether it is judged alone or
    listed with a whole rubric.
    """
    criterion_type = "negative" if criterion.weight < 0 else "positive"
    return f"""<criterion_type>
{criterion_type}
</criterion_type>

<criterion>
{criterion.requirement}
</criterion>"""


def _shared_user_content(
    to_grade: Content,
    query: Content | None = None,
    reference_submission: Content | None = None,
    *,
    guidelines: str | None = None,
) -> Content:
    """The start of a per-criterion user prompt: the part an item's calls have in common.

    Guidelines, input, reference submission and submission, in that order. The criterion
    follows it, since it differs from one criterion to the next and would end the prefix a
    provider's prompt cache can reuse across the item's calls. A prompt with few-shot
    examples starts with its examples and criterion instead (``_few_shot_prefix``,
    ``_multi_choice_few_shot_prefix``), which its calls on other items share.

    A ``str`` for text; a document, its images where their text would be, when a part holds
    an image. Either way it ends with the text ``"\n</submission>"``, so a cache marker
    placed on its last part is placed on text (``LLMClient.generate``).
    """
    return _concat(
        _guidelines_block(guidelines), _item_content(to_grade, query, reference_submission)
    )


def _item_content(
    to_grade: Content,
    query: Content | None = None,
    reference_submission: Content | None = None,
) -> Content:
    """What belongs to one item alone: its input, reference submission and submission.

    A ``str`` for text, else a document; either way it ends with the text
    ``"\n</submission>"`` (``_submission_block``).
    """
    return _concat(
        _input_block(query), _reference_block(reference_submission), _submission_block(to_grade)
    )


def _pre_1_7_user_prompt(
    user_prompt: Content,
    shared: Content,
    criterion_block: str,
    guidelines: str | None = None,
) -> str | None:
    """The text a per-criterion ``user_prompt`` had before 1.7.0, or ``None`` for a document.

    Used only to compute the response-cache key those releases used, so that replies cached
    by them are still found (``LLMClient.generate``). They put the criterion and then its
    examples after the guidelines, ahead of the input. Kept for backward compatibility and
    planned for removal in 2.0.0.

    A prompt holding an image has no earlier key to find: no release before 1.7.0 sent
    images, so ``None`` is returned for one.

    Args:
        user_prompt: The prompt as sent now.
        shared: Its start (``_shared_user_content``).
        criterion_block: Its end (``_binary_criterion_block``, ``_multi_choice_criterion_block``).
        guidelines: The rubric guidelines ``shared`` was built with.
    """
    if not isinstance(user_prompt, str) or not isinstance(shared, str):
        return None
    examples_text = user_prompt[len(shared) : -len(criterion_block)].strip("\n")
    posed = f"{criterion_block}\n\n{examples_text}" if examples_text else criterion_block
    guidelines_text = _guidelines_block(guidelines)
    return f"{guidelines_text}{posed}\n\n{shared.removeprefix(guidelines_text)}"


def _pre_1_7_few_shot_user_prompt(
    criterion_block: str,
    examples_text: Content,
    to_grade: Content,
    query: Content | None = None,
    reference_submission: Content | None = None,
    *,
    guidelines: str | None = None,
) -> str | None:
    """The text a few-shot per-criterion prompt had before 1.7.0, as ``_pre_1_7_user_prompt``.

    ``examples_text`` is rendered as those releases rendered it (``numbered=True``). ``None``
    when a part, an example's submission included, holds an image, as for
    ``_pre_1_7_user_prompt``.
    """
    item = _item_content(to_grade, query, reference_submission)
    if not isinstance(examples_text, str) or not isinstance(item, str):
        return None
    return f"{_guidelines_block(guidelines)}{criterion_block}\n\n{examples_text}\n\n{item}"


def _pre_1_7_system_prompt(system_prompt: str) -> str:
    """The system prompt a few-shot request had before 1.7.0, as ``_pre_1_7_user_prompt``."""
    return system_prompt.replace(
        MULTI_CHOICE_FEW_SHOT_ADDITION, _PRE_1_7_MULTI_CHOICE_FEW_SHOT_ADDITION
    )


def build_user_prompt(
    criterion: Criterion,
    to_grade: Content,
    query: Content | None = None,
    reference_submission: Content | None = None,
    *,
    guidelines: str | None = None,
) -> Content:
    """Build the user prompt for single-criterion evaluation.

    Args:
        criterion: The criterion to evaluate against.
        to_grade: The submission to evaluate.
        query: Optional input/query that prompted the submission.
        reference_submission: Optional exemplar response for grading context.
        guidelines: Optional rubric guidelines. When set (not blank), the prompt starts
            with ``GUIDELINES_BLOCK``; otherwise the prompt is exactly what it is without
            them.

    Returns:
        The user prompt: a ``str``, exactly as before, unless a part holds an image; then
        a tuple of text and image parts, each image where its text would be.

    Raises:
        TypeError: If ``guidelines`` is neither a ``str`` nor ``None``, or a submission,
            query or reference submission is not ``Content``.
    """
    shared = _shared_user_content(to_grade, query, reference_submission, guidelines=guidelines)
    return _concat(shared, "\n\n", _binary_criterion_block(criterion))


def build_few_shot_user_prompt(
    criterion: Criterion,
    to_grade: Content,
    examples: list[FewShotExample],
    query: Content | None = None,
    include_reason: bool = False,
    reference_submission: Content | None = None,
    *,
    guidelines: str | None = None,
) -> Content:
    """Build user prompt with few-shot examples for single-criterion evaluation.

    Args:
        criterion: The criterion to evaluate against.
        to_grade: The submission to evaluate.
        examples: List of few-shot examples for this criterion.
        query: Optional input/query that prompted the submission.
        include_reason: If True, include reason in example format (if available).
        reference_submission: Optional exemplar response for grading context.
        guidelines: Optional rubric guidelines, as in ``build_user_prompt``.

    Returns:
        Formatted user prompt with examples section: a ``str``, exactly as before, unless
        a part (an example's submission included) holds an image, as in
        ``build_user_prompt``.

    Raises:
        TypeError: If ``guidelines`` is neither a ``str`` nor ``None``, or a submission,
            query or reference submission is not ``Content``.
    """
    prefix = _few_shot_prefix(criterion, examples, include_reason, guidelines=guidelines)
    return _concat(prefix, "\n\n", _item_content(to_grade, query, reference_submission))


def _few_shot_prefix(
    criterion: Criterion,
    examples: list[FewShotExample],
    include_reason: bool = False,
    *,
    guidelines: str | None = None,
) -> Content:
    """The start of a few-shot prompt for a binary criterion, the same for every item.

    Guidelines, examples and the criterion. A criterion's examples are drawn for it alone, so
    what its calls share is this prefix across items, not the submission across criteria.
    A document when an example's submission holds an image; it ends with the criterion's
    text either way, so a cache marker on its last part is placed on text and the examples'
    images are in the cached prefix (``LLMClient.generate``).
    """
    examples_text = _format_few_shot_examples(examples, include_reason)
    posed = _binary_criterion_block(criterion)
    return _concat(_guidelines_block(guidelines), examples_text, "\n\n", posed)


def _format_few_shot_examples(
    examples: list[FewShotExample],
    include_reason: bool,
) -> Content:
    """Format few-shot examples as XML for the prompt.

    Args:
        examples: List of FewShotExample objects.
        include_reason: If True, include reason in format (if available).

    Returns:
        XML-formatted examples section, or empty string if no examples: a ``str`` unless
        an example's submission holds an image.
    """
    if not examples:
        return ""

    lines: list[Content] = ["<examples>"]
    for i, ex in enumerate(examples, 1):
        lines.append(f"<example_{i}>")
        lines.append(_example_submission_block(ex.submission))
        lines.extend(_example_judgment_lines(ex.verdict, None, ex.reason, include_reason))
        lines.append(f"</example_{i}>")
    lines.append("</examples>")

    return _lines(lines)


def _example_judgment_lines(
    label: CriterionVerdict | int,
    options: Sequence[CriterionOption] | None,
    reason: str | None,
    include_reason: bool,
    *,
    numbered: bool = False,
) -> list[str]:
    """The tags of one criterion's judgment in a few-shot example, one per line.

    Every few-shot example shows a judgment in these tags, whether it is drawn per criterion
    (``_format_few_shot_examples``, ``_format_multi_choice_examples``) or is a whole
    training item in a call for the whole rubric (``_format_rubric_examples``): a binary
    criterion's ``<verdict>``, or a multi-choice criterion's ``<selected_label>``; then the
    ``<reason>``, when shown and not empty. A multi-choice example names its option by label
    alone because option numbers change with each item's shuffle, and the examples have to
    read the same for every item to be cached.

    Args:
        label: A binary criterion's verdict, or the 0-based index of a multi-choice
            criterion's chosen option among ``options``.
        options: The multi-choice criterion's options, in the order the prompt shows them;
            ``None`` for a binary criterion.
        reason: The written reason for the label, or ``None``.
        include_reason: Whether to show the reason.
        numbered: Also show the 1-based ``<selected_option>``, as releases before 1.7.0 did;
            used only to compute the response-cache key those releases used.

    Raises:
        ValueError: If ``label`` is an option index and there are no ``options``.
    """
    if isinstance(label, int):
        if options is None:
            raise ValueError(f"option index {label} given for a criterion without options")
        lines = [f"<selected_label>{options[label].label}</selected_label>"]
        if numbered:
            # Convert 0-based index to 1-based for display
            lines.insert(0, f"<selected_option>{label + 1}</selected_option>")
    else:
        lines = [f"<verdict>{label.value}</verdict>"]
    if include_reason and reason:
        lines.append(f"<reason>{reason}</reason>")
    return lines


# System prompt addition for few-shot grading
FEW_SHOT_SYSTEM_PROMPT_ADDITION = """

FEW-SHOT EXAMPLES:
You may be provided with labeled examples in an <examples> section. These demonstrate
how similar submissions were evaluated against the same criterion. Use them to calibrate
your judgment, but evaluate the actual <submission> on its own merits.

Each example includes:
- <example_submission>: A submission that was previously evaluated
- <verdict>: The correct verdict (MET, UNMET, or CANNOT_ASSESS)
- <reason>: (Optional) Explanation for the verdict

Apply consistent standards across the examples and the submission you are evaluating."""


# ============================================================================
# Multi-Choice Criterion Prompts
# ============================================================================

# The default multi-choice system prompt is put together from the parts below. What it says
# about abstaining depends on whether the criteria of the call offer an NA option, so that a
# judge is never told about an option it cannot select: ``MULTI_CHOICE_SYSTEM_PROMPT`` when
# every criterion has one (always, under ``auto_na_option=True``),
# ``MULTI_CHOICE_SYSTEM_PROMPT_NO_NA`` when none has, and
# ``MULTI_CHOICE_SYSTEM_PROMPT_SOME_NA`` when one call holds criteria of both kinds.
# ``multi_choice_system_prompt`` picks among them.

_MULTI_CHOICE_HEAD = """\
You are an expert evaluation judge. Your task is to select the best matching option for a \
given submission from a set of predefined choices. Be precise, evidence-based, and consistent.

You will receive a <question> describing what to evaluate, numbered <options> to choose from, \
and a <submission> to evaluate. You may also receive an <input> (the query that prompted the \
submission) and a <reference_submission> (an exemplary response for calibration).

EVALUATION RULES:
- Read the question and understand what dimension of the submission it targets.
- Review ALL options before selecting — do not anchor on the first plausible match.
- Base your judgment on submission content, not assumptions about intent.
- Be strict about factual accuracy but flexible about wording.
- Accept semantically equivalent statements or logical implications where appropriate.
- For numerical or quantitative options, verify values precisely.
- Pay careful attention to negation, scope, and qualifying language.

OPTION SELECTION:
- Select the ONE option whose description best matches the submission.
- When multiple options seem applicable, select the most specific and accurate one.
- For ordinal scales (e.g., quality ratings from poor to excellent), treat options as points \
on a continuum — select the level that best matches, not just the first "acceptable" one.
- Do not default to middle options out of uncertainty — commit to the best match based on \
evidence.
- When borderline between two adjacent options, select the one whose description more \
precisely matches the specific evidence in the submission.

"""

_MULTI_CHOICE_NA_SECTION = """\
NA / "CANNOT ASSESS" OPTION:
One option is marked "(cannot assess / not applicable)" — this is your abstain channel, \
analogous to a "cannot assess" verdict. Select it ONLY when:
- The submission references missing attachments or external content you cannot access
- The question genuinely cannot be answered for this particular submission
- The submission is too garbled or corrupted to evaluate against the question

Do NOT select the NA option when:
- You can make a reasonable inference from context (commit to the best match)
- The submission simply doesn't match any option well (select the closest match instead)
- You're uncertain but have some evidence (select the best match, don't retreat to NA)

"""

_MULTI_CHOICE_NA_SECTION_NO_NA = """\
NO ABSTAIN OPTION:
None of the options is an abstain choice. Every listed option is an answer to the question, \
so you must select one of them:
- When the submission does not match any option well, select the closest match.
- When you are uncertain but have some evidence, select the best match.
- When the question cannot be answered for this submission (for example, it references \
content you cannot access, or it is too garbled to evaluate), select the option the available \
text best supports and state the problem in your explanation.

"""

_MULTI_CHOICE_NA_SECTION_SOME_NA = """\
NA / "CANNOT ASSESS" OPTION:
A criterion may have one option marked "(cannot assess / not applicable)". When it does, that \
option is your abstain channel, analogous to a "cannot assess" verdict. Select it ONLY when:
- The submission references missing attachments or external content you cannot access
- The question genuinely cannot be answered for this particular submission
- The submission is too garbled or corrupted to evaluate against the question

Do NOT select the NA option when:
- You can make a reasonable inference from context (commit to the best match)
- The submission simply doesn't match any option well (select the closest match instead)
- You're uncertain but have some evidence (select the best match, don't retreat to NA)

When a criterion offers no such option, it has no abstain channel: every option it lists is an \
answer to the question, so select the closest one.

"""

_MULTI_CHOICE_EMPTY_CASE = """\
Empty or refusal submissions: An empty or refusal submission is a meaningful evaluation \
outcome, not an automatic abstain. Decide by whether any option actually describes it:
- If an option describes absence, failure, or the lowest quality level (common on ordinal / \
quality scales), select that option so the submission is scored on its merits — do not abstain.
- If no option meaningfully describes an empty submission (common on nominal / categorical \
scales, where each option names a category the content would have to exhibit), select the NA / \
"cannot assess" option. If no NA option is offered, select the closest option.
Unlike a weak match on a non-empty submission, here there is simply no content to evaluate.

"""

_MULTI_CHOICE_EMPTY_CASE_NO_NA = """\
Empty or refusal submissions: An empty or refusal submission is a meaningful evaluation \
outcome. Decide by whether any option actually describes it:
- If an option describes absence, failure, or the lowest quality level (common on ordinal / \
quality scales), select that option so the submission is scored on its merits.
- If no option meaningfully describes an empty submission (common on nominal / categorical \
scales, where each option names a category the content would have to exhibit), select the \
closest option and state in your explanation that the submission is empty.

"""

_MULTI_CHOICE_CONTRADICTORY_CASE = """\
Contradictory submissions: If the submission states both X and not-X, evaluate based on the \
predominant or final position. If genuinely ambiguous with no predominant position: on an \
ordered / quality scale, select the option reflecting the weaker (lower-quality) reading \
(conservative default); on unordered / categorical options, where no reading is "weaker" and \
the question genuinely cannot be answered, select the NA / "cannot assess" option (or, if no NA \
option is offered, the option the text best supports).

"""

_MULTI_CHOICE_CONTRADICTORY_CASE_NO_NA = """\
Contradictory submissions: If the submission states both X and not-X, evaluate based on the \
predominant or final position. If genuinely ambiguous with no predominant position: on an \
ordered / quality scale, select the option reflecting the weaker (lower-quality) reading \
(conservative default); on unordered / categorical options, where no reading is "weaker", \
select the option the text best supports.

"""

_MULTI_CHOICE_MIDDLE = """\
Borderline between two options: Cite the specific evidence that distinguishes the two options \
and explain why it tips toward your selection.

THINKING AND OUTPUT SECTIONS:
The submission may contain <thinking> and <output> sections:
- <thinking>: The model's internal reasoning process
- <output>: The final response presented to the user

Unless the question specifically asks about reasoning or thought process, evaluate ONLY the \
<output> section. If the submission has no section markers, treat the entire text as the \
submission.

REFERENCE SUBMISSION (if provided):
You may be provided with a <reference_submission> that represents an exemplary response. \
Use this as context to calibrate your expectations for quality, but evaluate the actual \
<submission> on its own merits against the question. The reference is for context, not \
strict comparison.

RESPONSE FORMAT:
Respond with valid JSON:
{"selected_option": <number>, "explanation": "..."}

Provide a 1-2 sentence explanation. Cite specific text from the submission as evidence for \
your selection.

EXAMPLES:

"""

# Worked examples. Those of ``_MULTI_CHOICE_NA_EXAMPLES`` select an NA option and are shown
# only when a criterion of the call can offer one.
_MULTI_CHOICE_EXAMPLES = (
    """\
Question: "How would you rate the overall quality of the essay's argument?"
Options: 1. Excellent  2. Good  3. Adequate  4. Poor
Submission: "The essay presents a clear thesis supported by three well-sourced examples, with smooth transitions and a strong conclusion that ties back to the opening claim."
{"selected_option": 1, "explanation": "The submission describes a clear thesis, well-sourced examples, smooth transitions, and a strong conclusion — hallmarks of an excellent argument."}

""",
    """\
Question: "How thorough is the code review feedback?"
Options: 1. Comprehensive  2. Adequate  3. Superficial  4. Missing
Submission: "The review mentions a potential null pointer issue on line 42 and suggests adding input validation, but does not address the architectural concerns or test coverage gaps."
{"selected_option": 2, "explanation": "The review identifies a specific bug and suggests a fix, but misses broader architectural and testing issues. This goes beyond 'Superficial' (which would be vague comments) but falls short of 'Comprehensive'."}

""",
    """\
Question: "Rate the clarity of the explanation provided."
Options: 1. Very clear  2. Mostly clear  3. Somewhat unclear  4. Very unclear
Submission: ""
{"selected_option": 4, "explanation": "The submission is empty — no explanation was provided, which represents the lowest level of clarity."}

""",
    """\
Question: "Which programming paradigm does the code primarily follow?"
Options: 1. Object-oriented  2. Functional  3. Procedural  4. Declarative
Submission: "The code defines a series of pure functions that transform data through map, filter, and reduce operations, with no mutable state or class definitions."
{"selected_option": 2, "explanation": "Pure functions, map/filter/reduce operations, and no mutable state are defining characteristics of functional programming."}

""",
)
_MULTI_CHOICE_NA_EXAMPLES = (
    """\
Question: "What type of literary device is primarily used in the passage?"
Options: 1. Metaphor  2. Simile  3. Personification  4. Alliteration  5. N/A
Submission: "Please refer to the highlighted section in the attached PDF for the full passage analysis."
{"selected_option": 5, "explanation": "The submission references an external PDF attachment that is not available for review. Cannot determine the literary device without the passage content."}

""",
    """\
Question: "Which narrative point of view does the passage use?"
Options: 1. First person  2. Second person  3. Third person  4. N/A
Submission: ""
{"selected_option": 4, "explanation": "The submission is empty — there is no passage to analyze, and point of view is a categorical question with no lowest-quality level, so no applicable category exists. NA is correct."}

""",
    """\
Question: "Which single genre best describes the piece?"
Options: 1. Mystery  2. Romance  3. Science fiction  4. N/A
Submission: "The story is equal parts a detective investigation and a developing love affair, weaving the two plots together with neither taking precedence."
{"selected_option": 4, "explanation": "The piece commits equally to mystery and romance with no predominant genre; 'single genre' is an unordered categorical question with no weaker reading, so no single category applies and NA is correct."}

""",
)

_MULTI_CHOICE_TAIL = """\
Return only raw JSON starting with {, no back-ticks, no 'json' prefix."""


def _multi_choice_system_prompt_text(
    na_section: str, empty_case: str, contradictory_case: str, *, na_examples: bool
) -> str:
    """Put a default multi-choice system prompt together from its parts."""
    plain = _MULTI_CHOICE_EXAMPLES
    if na_examples:
        na = _MULTI_CHOICE_NA_EXAMPLES
        examples = (plain[0], plain[1], na[0], plain[2], na[1], na[2], plain[3])
    else:
        examples = plain
    return "".join(
        [
            _MULTI_CHOICE_HEAD,
            na_section,
            "SPECIAL CASES:\n\n",
            empty_case,
            contradictory_case,
            _MULTI_CHOICE_MIDDLE,
            *examples,
            _MULTI_CHOICE_TAIL,
        ]
    )


# Every criterion of the call has an NA option.
MULTI_CHOICE_SYSTEM_PROMPT = _multi_choice_system_prompt_text(
    _MULTI_CHOICE_NA_SECTION,
    _MULTI_CHOICE_EMPTY_CASE,
    _MULTI_CHOICE_CONTRADICTORY_CASE,
    na_examples=True,
)

# No criterion of the call has an NA option: nothing is said of an abstain channel, and the
# examples that select one are left out.
MULTI_CHOICE_SYSTEM_PROMPT_NO_NA = _multi_choice_system_prompt_text(
    _MULTI_CHOICE_NA_SECTION_NO_NA,
    _MULTI_CHOICE_EMPTY_CASE_NO_NA,
    _MULTI_CHOICE_CONTRADICTORY_CASE_NO_NA,
    na_examples=False,
)

# One call (``llm_calls="per_item"``) holds criteria with an NA option and criteria without.
MULTI_CHOICE_SYSTEM_PROMPT_SOME_NA = _multi_choice_system_prompt_text(
    _MULTI_CHOICE_NA_SECTION_SOME_NA,
    _MULTI_CHOICE_EMPTY_CASE,
    _MULTI_CHOICE_CONTRADICTORY_CASE,
    na_examples=True,
)


def multi_choice_system_prompt(criteria: Iterable[Criterion]) -> str:
    """The default multi-choice system prompt for a call that judges ``criteria``.

    The prompt describes the abstain channel only as far as the call offers one, so a judge
    is not told to consider an option it cannot select.

    Args:
        criteria: The criteria of the call as the judge is shown them, that is, after any
            NA option ``auto_na_option`` adds. Binary criteria are ignored.

    Returns:
        ``MULTI_CHOICE_SYSTEM_PROMPT`` if every multi-choice criterion has an NA option
        (or there is none), ``MULTI_CHOICE_SYSTEM_PROMPT_NO_NA`` if none has, and
        ``MULTI_CHOICE_SYSTEM_PROMPT_SOME_NA`` otherwise.
    """
    offers_na = [
        any(option.na for option in criterion.options)
        for criterion in criteria
        if criterion.options is not None
    ]
    if all(offers_na):
        return MULTI_CHOICE_SYSTEM_PROMPT
    if not any(offers_na):
        return MULTI_CHOICE_SYSTEM_PROMPT_NO_NA
    return MULTI_CHOICE_SYSTEM_PROMPT_SOME_NA


def _label_signals_na(label: str) -> bool:
    """Whether an option label already reads as a 'not applicable' marker.

    Used to avoid double-marking author labels like ``"N/A - No claims made"`` or the
    canonical ``"Cannot assess / not applicable"`` injected option.
    """
    low = label.lower()
    return any(tok in low for tok in ("n/a", "not applicable", "cannot assess"))


def _render_options(options: list[CriterionOption]) -> str:
    """Render a numbered (1-indexed) option list, marking NA / abstain options.

    NA options are tagged ``(cannot assess / not applicable)`` so the judge can
    recognize the abstain channel — unless the label already signals NA.
    """
    lines = []
    for i, opt in enumerate(options, 1):
        if opt.na and not _label_signals_na(opt.label):
            lines.append(f"{i}. {opt.label} (cannot assess / not applicable)")
        else:
            lines.append(f"{i}. {opt.label}")
    return "\n".join(lines)


def _multi_choice_criterion_block(criterion: Criterion) -> str:
    """The part of a user prompt that poses a multi-choice criterion.

    Its ``<question>`` and its numbered ``<options>`` (``_render_options``), in the order
    the criterion lists them. The one rendering of a multi-choice criterion, whether it is
    judged alone or listed with a whole rubric.

    Raises:
        ValueError: If the criterion has no options (is binary).
    """
    if criterion.options is None:
        raise ValueError("Cannot build multi-choice prompt for binary criterion")
    return f"{_question_block(criterion)}\n\n{_options_block(criterion)}"


def _question_block(criterion: Criterion) -> str:
    """A multi-choice criterion's ``<question>``, the same for every item."""
    return f"""<question>
{criterion.requirement}
</question>"""


def _options_block(criterion: Criterion) -> str:
    """A multi-choice criterion's numbered ``<options>``, in the order it lists them."""
    if criterion.options is None:
        raise ValueError("Cannot build multi-choice prompt for binary criterion")
    # Format options as numbered list (1-indexed for human readability)
    options_text = _render_options(criterion.options)
    return f"""<options>
{options_text}
</options>"""


def build_multi_choice_user_prompt(
    criterion: Criterion,
    to_grade: Content,
    query: Content | None = None,
    reference_submission: Content | None = None,
    *,
    guidelines: str | None = None,
) -> Content:
    """Build the user prompt for multi-choice criterion evaluation.

    Args:
        criterion: The criterion with options to evaluate against.
        to_grade: The submission to evaluate.
        query: Optional input/query that prompted the submission.
        reference_submission: Optional exemplar response for grading context.
        guidelines: Optional rubric guidelines, as in ``build_user_prompt``.

    Returns:
        Formatted user prompt with question and numbered options: a ``str``, exactly as
        before, unless a part holds an image, as in ``build_user_prompt``.

    Raises:
        ValueError: If criterion has no options (is binary).
        TypeError: If ``guidelines`` is neither a ``str`` nor ``None``, or a submission,
            query or reference submission is not ``Content``.
    """
    shared = _shared_user_content(to_grade, query, reference_submission, guidelines=guidelines)
    return _concat(shared, "\n\n", _multi_choice_criterion_block(criterion))


def build_multi_choice_few_shot_user_prompt(
    criterion: Criterion,
    to_grade: Content,
    examples: Sequence[tuple[Content, int, str | None]],
    query: Content | None = None,
    include_reason: bool = False,
    reference_submission: Content | None = None,
    *,
    guidelines: str | None = None,
) -> Content:
    """Build user prompt with few-shot examples for multi-choice criterion.

    Args:
        criterion: The criterion with options to evaluate against.
        to_grade: The submission to evaluate.
        examples: List of (submission, selected_index, reason) tuples. Index is 0-based.
        query: Optional input/query that prompted the submission.
        include_reason: If True, include reason in example format.
        reference_submission: Optional exemplar response for grading context.
        guidelines: Optional rubric guidelines, as in ``build_user_prompt``.

    Returns:
        Formatted user prompt with examples section: a ``str``, exactly as before, unless
        a part (an example's submission included) holds an image, as in
        ``build_user_prompt``.

    Raises:
        ValueError: If criterion has no options (is binary).
        TypeError: If ``guidelines`` is neither a ``str`` nor ``None``, or a submission,
            query or reference submission is not ``Content``.
    """
    prefix = _multi_choice_few_shot_prefix(
        criterion, examples, include_reason, guidelines=guidelines
    )
    options = _options_block(criterion)
    item = _item_content(to_grade, query, reference_submission)
    return _concat(prefix, "\n\n", options, "\n\n", item)


def _multi_choice_few_shot_prefix(
    criterion: Criterion,
    examples: Sequence[tuple[Content, int, str | None]],
    include_reason: bool = False,
    *,
    guidelines: str | None = None,
) -> Content:
    """The start of a few-shot prompt for a multi-choice criterion, the same for every item.

    Guidelines, examples and the question. The options follow it, since each item shuffles
    them. ``examples`` index ``criterion``'s options as given, and render as labels alone.
    A document when an example's submission holds an image, ending with the question's
    text, as for ``_few_shot_prefix``.

    Raises:
        ValueError: If criterion has no options (is binary).
    """
    if criterion.options is None:
        raise ValueError("Cannot build multi-choice prompt for binary criterion")
    examples_text = _format_multi_choice_examples(criterion, examples, include_reason)
    posed = _question_block(criterion)
    return _concat(_guidelines_block(guidelines), examples_text, "\n\n", posed)


def _format_multi_choice_examples(
    criterion: Criterion,
    examples: Sequence[tuple[Content, int, str | None]],
    include_reason: bool,
    *,
    numbered: bool = False,
) -> Content:
    """Format multi-choice few-shot examples as XML.

    Args:
        criterion: The criterion (for option labels).
        examples: List of (submission, selected_index, reason) tuples. Index is 0-based.
        include_reason: If True, include reason in format.
        numbered: As in ``_example_judgment_lines``.

    Returns:
        XML-formatted examples section, or empty string if no examples: a ``str`` unless
        an example's submission holds an image.
    """
    if not examples or criterion.options is None:
        return ""

    lines: list[Content] = ["<examples>"]
    for i, (submission, selected_idx, reason) in enumerate(examples, 1):
        lines.append(f"<example_{i}>")
        lines.append(_example_submission_block(submission))
        lines.extend(
            _example_judgment_lines(
                selected_idx, criterion.options, reason, include_reason, numbered=numbered
            )
        )
        lines.append(f"</example_{i}>")
    lines.append("</examples>")

    return _lines(lines)


# System prompt addition for multi-choice few-shot grading
MULTI_CHOICE_FEW_SHOT_ADDITION = """

FEW-SHOT EXAMPLES:
You may be provided with labeled examples in an <examples> section. These demonstrate
how similar submissions were evaluated for the same question. Use them to calibrate
your judgment, but evaluate the actual <submission> on its own merits.

Each example includes:
- <example_submission>: A submission that was previously evaluated
- <selected_label>: The text of the selected option
- <reason>: (Optional) Explanation for the selection

Apply consistent standards across the examples and the submission you are evaluating."""

# What MULTI_CHOICE_FEW_SHOT_ADDITION said before 1.7.0, when examples numbered their options;
# used only to compute the response-cache key those releases used.
_PRE_1_7_MULTI_CHOICE_FEW_SHOT_ADDITION = MULTI_CHOICE_FEW_SHOT_ADDITION.replace(
    "- <selected_label>",
    "- <selected_option>: The option number that was selected\n- <selected_label>",
)


# ============================================================================
# Whole-Rubric Prompts (one LLM call per item)
# ============================================================================
# Under ``CriterionGrader(llm_calls="per_item")`` an LLM judge grades every criterion of an
# item in one call. Its system prompt embeds the grader's per-criterion system prompts
# verbatim, as a guide for each kind of criterion the call holds, between a preamble that
# says how to apply them (to each criterion separately and independently) and a response
# format for the batched answer. The response format comes last: each guide ends with its
# own one-criterion format, and where decoding is not constrained by the schema the last
# instruction tends to win. Its user prompt lists every criterion under its id, posed by the
# same block a per-criterion prompt poses it with, so a whole-rubric judge reads exactly the
# guidance and criterion text a per-criterion judge reads. Its few-shot examples are whole
# training items, each shown once with its judgment of every criterion under the criterion's
# id, in the tags a per-criterion example uses. Nothing here reaches a prompt unless a grader
# is set to call per item.

# ``{criterion_kinds}`` is the line of each kind of criterion in the call
# (``RUBRIC_JUDGMENT_BINARY_KIND``, ``RUBRIC_JUDGMENT_MULTI_CHOICE_KIND``), one per line.
# ``{examples}`` is empty, or ``RUBRIC_JUDGMENT_EXAMPLES`` and a blank line when the user
# prompt shows few-shot examples.
RUBRIC_JUDGMENT_PREAMBLE = """\
You are an expert evaluation judge. Your task is to judge every criterion in the <criteria> list \
against one submission, in a single response. Be precise, evidence-based, and consistent.

Each criterion in <criteria> is a <rubric_criterion> with an id (c0, c1, ...).
{criterion_kinds}

Each guide is written for judging one criterion at a time. Apply it to each criterion of its \
kind separately, as if that criterion were the only one: judge every criterion independently, \
and never let your judgment of one criterion influence another. The <submission>, and any \
<guidelines>, <input> and <reference_submission>, apply to every criterion.

{examples}A guide's RESPONSE FORMAT and EXAMPLES show the fields of one criterion's judgment. \
Your response holds one judgment per criterion, as the RESPONSE FORMAT at the end of these \
instructions says."""

RUBRIC_JUDGMENT_BINARY_KIND = (
    "- A binary criterion holds a <criterion_type> and a <criterion>. Judge it as the binary "
    "criterion guide below describes."
)
RUBRIC_JUDGMENT_MULTI_CHOICE_KIND = (
    "- A multi-choice criterion holds a <question> and numbered <options>. Judge it as the "
    "multi-choice criterion guide below describes."
)
RUBRIC_JUDGMENT_EXAMPLES = (
    "The <examples> show earlier submissions with the correct judgment of each criterion, each "
    "under the criterion's id; use them as the guides describe."
)

# Wrap a guide, the system prompt a per-criterion call for that kind of criterion gets
# (``{guide}``, verbatim: the default, with its few-shot addition, or a custom prompt).
RUBRIC_JUDGMENT_BINARY_GUIDE = """\
<binary_criterion_guide>
{guide}
</binary_criterion_guide>"""
RUBRIC_JUDGMENT_MULTI_CHOICE_GUIDE = """\
<multi_choice_criterion_guide>
{guide}
</multi_choice_criterion_guide>"""

# ``{skeleton}`` is a one-line JSON answer with an example judgment for each kind of
# criterion in the call; ``{kind_rules}`` is the rule of each kind
# (``RUBRIC_JUDGMENT_BINARY_RULE``, ``RUBRIC_JUDGMENT_MULTI_CHOICE_RULE``), one per line. The
# literal brace of the last line is doubled for ``str.format``.
RUBRIC_JUDGMENT_RESPONSE_FORMAT = """\
RESPONSE FORMAT:
Respond with valid JSON holding exactly one judgment per criterion, in the order the criteria \
are listed:
{skeleton}

- "criterion_id" is the criterion's id.
{kind_rules}
- "explanation" is the 1-2 sentence explanation the criterion's guide asks for.

Return only raw JSON starting with {{, no back-ticks, no 'json' prefix."""

RUBRIC_JUDGMENT_BINARY_RULE = (
    '- For a binary criterion, "criterion_status" is "MET", "UNMET" or "CANNOT_ASSESS", and '
    '"selected_option" is null.'
)
RUBRIC_JUDGMENT_MULTI_CHOICE_RULE = (
    '- For a multi-choice criterion, "selected_option" is the number of the chosen option, as '
    'that criterion\'s <options> number it, and "criterion_status" is null.'
)

# The skeleton's example judgment of each kind of criterion, without its id: the skeleton
# numbers its judgments c0, c1, ... in the order it lists them, binary first.
_RUBRIC_JUDGMENT_BINARY_SKELETON = {
    "criterion_status": "MET",
    "selected_option": None,
    "explanation": "...",
}
_RUBRIC_JUDGMENT_MULTI_CHOICE_SKELETON = {
    "criterion_status": None,
    "selected_option": 2,
    "explanation": "...",
}


def build_rubric_system_prompt(
    binary_guide: str | None,
    multi_choice_guide: str | None,
    *,
    with_examples: bool = False,
) -> str:
    """Build the system prompt of an LLM judge's one call for a whole rubric.

    ``RUBRIC_JUDGMENT_PREAMBLE``, then each guide given (binary first) wrapped in its tags,
    then ``RUBRIC_JUDGMENT_RESPONSE_FORMAT``, one blank line apart. A guide is given only for
    a kind of criterion the call holds, and the preamble's kind lines and the response
    format's example judgments and rules cover exactly those kinds, so a call for a rubric of
    one kind never carries the other kind's guide, as a per-criterion call never does.

    Args:
        binary_guide: The system prompt a per-criterion call for a binary criterion gets,
            embedded verbatim; ``None`` when the call has no binary criterion.
        multi_choice_guide: The system prompt a per-criterion call for a multi-choice
            criterion gets, embedded verbatim; ``None`` when the call has no multi-choice
            criterion.
        with_examples: Whether the user prompt shows few-shot examples. If True, the
            preamble says how to read them (``RUBRIC_JUDGMENT_EXAMPLES``).

    Returns:
        The system prompt.

    Raises:
        ValueError: If both guides are ``None``.
    """
    if binary_guide is None and multi_choice_guide is None:
        raise ValueError("A rubric system prompt needs the guide of at least one kind of criterion")
    kinds: list[str] = []
    guides: list[str] = []
    rules: list[str] = []
    skeletons: list[dict[str, object]] = []
    if binary_guide is not None:
        kinds.append(RUBRIC_JUDGMENT_BINARY_KIND)
        guides.append(RUBRIC_JUDGMENT_BINARY_GUIDE.format(guide=binary_guide))
        rules.append(RUBRIC_JUDGMENT_BINARY_RULE)
        skeletons.append(_RUBRIC_JUDGMENT_BINARY_SKELETON)
    if multi_choice_guide is not None:
        kinds.append(RUBRIC_JUDGMENT_MULTI_CHOICE_KIND)
        guides.append(RUBRIC_JUDGMENT_MULTI_CHOICE_GUIDE.format(guide=multi_choice_guide))
        rules.append(RUBRIC_JUDGMENT_MULTI_CHOICE_RULE)
        skeletons.append(_RUBRIC_JUDGMENT_MULTI_CHOICE_SKELETON)

    preamble = RUBRIC_JUDGMENT_PREAMBLE.format(
        criterion_kinds="\n".join(kinds),
        examples=f"{RUBRIC_JUDGMENT_EXAMPLES}\n\n" if with_examples else "",
    )
    # json.dumps writes the skeleton on one line, with ", " and ": " separators.
    skeleton = json.dumps(
        {
            "judgments": [
                {"criterion_id": f"c{i}", **judgment} for i, judgment in enumerate(skeletons)
            ]
        }
    )
    response_format = RUBRIC_JUDGMENT_RESPONSE_FORMAT.format(
        skeleton=skeleton, kind_rules="\n".join(rules)
    )
    return "\n\n".join([preamble, *guides, response_format])


def build_rubric_user_prompt(
    criteria: Sequence[tuple[str, Criterion]],
    to_grade: Content,
    query: Content | None = None,
    reference_submission: Content | None = None,
    *,
    examples_text: Content = "",
    guidelines: str | None = None,
) -> Content:
    """Build the user prompt of an LLM judge's one call for a whole rubric.

    The rubric's guidelines first, when it has any, then the examples, then every criterion
    in ``<criteria>``, each in a ``<rubric_criterion>`` tagged with its id and holding the
    block a per-criterion prompt poses it with (``_binary_criterion_block``,
    ``_multi_choice_criterion_block``), then the input, the reference submission and the
    submission. Guidelines and examples are what every item's call shares
    (``_rubric_examples_prefix``); the criteria follow them because each item shuffles their
    options.

    Args:
        criteria: Each criterion with its id, in the order to list them. A multi-choice
            criterion is given as the judge is shown it (its options in the call's order).
        to_grade: The submission to evaluate.
        query: Optional input/query that prompted the submission.
        reference_submission: Optional exemplar response for grading context.
        examples_text: The rendered few-shot examples (``_format_rubric_examples``), if
            any, placed before the criteria.
        guidelines: Optional rubric guidelines, as in ``build_user_prompt``.

    Returns:
        The user prompt: a ``str``, exactly as before, unless a part (an example's
        submission included) holds an image, as in ``build_user_prompt``.

    Raises:
        ValueError: If ``criteria`` is empty.
        TypeError: If ``guidelines`` is neither a ``str`` nor ``None``, or a submission,
            query, reference submission or ``examples_text`` is not ``Content``.
    """
    if not criteria:
        raise ValueError("Cannot build a rubric prompt without criteria")
    prefix = _rubric_examples_prefix(examples_text, guidelines=guidelines)
    start = _concat(prefix, "\n\n") if _normalize_content(examples_text) else prefix
    criteria_text = _rubric_criteria_block(criteria)
    item = _item_content(to_grade, query, reference_submission)
    return _concat(start, criteria_text, "\n\n", item)


def _rubric_criteria_block(criteria: Sequence[tuple[str, Criterion]]) -> str:
    """The ``<criteria>`` of a whole-rubric prompt."""
    blocks = []
    for criterion_id, criterion in criteria:
        block = (
            _multi_choice_criterion_block(criterion)
            if criterion.is_multi_choice
            else _binary_criterion_block(criterion)
        )
        blocks.append(f'<rubric_criterion id="{criterion_id}">\n{block}\n</rubric_criterion>')
    criteria_text = "\n\n".join(blocks)
    return f"""<criteria>
{criteria_text}
</criteria>"""


def _rubric_examples_prefix(examples_text: Content, *, guidelines: str | None = None) -> Content:
    """The start of a whole-rubric prompt: guidelines and examples, the same for every item.

    A document when an example's submission holds an image; with examples it ends with the
    text ``"</examples>"``, so a cache marker on its last part is placed on text.
    """
    return _concat(_guidelines_block(guidelines), examples_text)


def _pre_1_7_rubric_user_prompt(
    criteria: Sequence[tuple[str, Criterion]],
    examples_text: Content,
    to_grade: Content,
    query: Content | None = None,
    reference_submission: Content | None = None,
    *,
    guidelines: str | None = None,
) -> str | None:
    """The text a whole-rubric prompt with examples had before 1.7.0.

    As ``_pre_1_7_few_shot_user_prompt``: those releases put the examples after the criteria.
    ``None`` when a part, an example's submission included, holds an image.
    """
    item = _item_content(to_grade, query, reference_submission)
    if not isinstance(examples_text, str) or not isinstance(item, str):
        return None
    return (
        f"{_guidelines_block(guidelines)}{_rubric_criteria_block(criteria)}\n\n"
        f"{examples_text}\n\n{item}"
    )


def _format_rubric_examples(
    examples: Sequence[
        tuple[Content, Sequence[tuple[str, Criterion, CriterionVerdict | int, str | None]]]
    ],
    include_reason: bool,
    *,
    numbered: bool = False,
) -> Content:
    """Format the few-shot examples of an LLM judge's one call for a whole rubric as XML.

    Each example is a whole training item: its submission, then a ``<judgment>`` per
    criterion under the criterion's id, holding the tags a per-criterion example shows
    (``_example_judgment_lines``, shared with ``_format_few_shot_examples`` and
    ``_format_multi_choice_examples``): a binary criterion's ``<verdict>``, or a
    multi-choice criterion's ``<selected_label>``; then the ``<reason>``, if shown.

    Args:
        examples: Each example's submission and its judgments, in the order to show them;
            an example has at least one judgment. A judgment is ``(criterion_id, criterion,
            label, reason)``: the criterion as the call shows it (a multi-choice criterion
            with its options in the call's order); the label, a ``CriterionVerdict`` for a
            binary criterion or the chosen option's 0-based index among the options as
            shown for a multi-choice one; and the training item's written reason for the
            label, or ``None``.
        include_reason: If True, a judgment with a reason shows it.
        numbered: As in ``_example_judgment_lines``.

    Returns:
        The ``<examples>`` block, or an empty string if there are no examples: a ``str``
        unless an example's submission holds an image.

    Raises:
        ValueError: If a judgment gives an option index for a criterion without options.
    """
    if not examples:
        return ""

    lines: list[Content] = ["<examples>"]
    for i, (submission, judgments) in enumerate(examples, 1):
        lines.append(f"<example_{i}>")
        lines.append(_example_submission_block(submission))
        for criterion_id, criterion, label, reason in judgments:
            lines.append(f'<judgment id="{criterion_id}">')
            lines.extend(
                _example_judgment_lines(
                    label, criterion.options, reason, include_reason, numbered=numbered
                )
            )
            lines.append("</judgment>")
        lines.append(f"</example_{i}>")
    lines.append("</examples>")

    return _lines(lines)


# ============================================================================
# Decision-Model Framing
# ============================================================================
# The fixed text a decision model receives around a binary criterion under the framed
# binary framings ("noul_framed", "choice"); the verdicts it offers carry the binary verdict
# definitions above. Framed instructions are a task sentence, then a context sentence for
# each optional state field the judgment depends on, in state order (guidelines, then the
# reference submission), then DECISION_MODEL_CRITERION_PREFIX followed by the criterion
# requirement, verbatim and last, so no fixed text can be read as part of it. With no
# optional field this is "Determine whether this criterion is satisfied by the
# `submission`. Criterion: <requirement>". Backticked names are keys of the decision-model
# state.

# Task sentence when the state holds the whole submission.
DECISION_MODEL_TASK_INSTRUCTION = (
    "Determine whether this criterion is satisfied by the `submission`."
)

# Task sentence when the state splits a structured submission into `thinking` and `output`:
# only the output is judged, the thinking is context. This approximates the LLM judge's
# rule, which evaluates only <output> unless a criterion is about the reasoning itself.
DECISION_MODEL_THINKING_OUTPUT_TASK_INSTRUCTION = (
    "Determine whether this criterion is satisfied by the `output`; the `thinking` is context only."
)

# Context sentence when the state holds the rubric's guidelines; the precedence rule of the
# LLM judge's GUIDELINES_BLOCK: the criterion text governs, the guidelines clarify it.
DECISION_MODEL_GUIDELINES_INSTRUCTION = "Apply the `guidelines`; the criterion text governs."

# Context sentence when the state holds a reference submission; the same usage rule the LLM
# judge's REFERENCE SUBMISSION section states. ``{judged}`` is the judged state field:
# "submission", or "output" for a structured submission.
DECISION_MODEL_REFERENCE_INSTRUCTION = (
    "Use the `reference_submission` only to calibrate expectations; judge the `{judged}` on "
    "its own merits, not by its resemblance to the reference."
)

# Sentence defining the yes and no outcomes of a framed binary question, for an API whose
# yes/no question has no fields for them (OpenAI's predicate). ``{met}`` and ``{unmet}`` are
# the MET/UNMET definitions the other APIs carry as the outcomes' descriptions.
DECISION_MODEL_OUTCOMES_INSTRUCTION = "Answer true if: {met}. Answer false if: {unmet}."

# Label before the verbatim criterion requirement, which always ends the instructions.
DECISION_MODEL_CRITERION_PREFIX = "Criterion: "


# ============================================================================
# Rubric Revision Prompts
# ============================================================================

RUBRIC_REVISION_SYSTEM_PROMPT = """\
You are an expert rubric designer specializing in evaluation rubrics for LLM-graded assessments. \
Your goal is to produce rubrics that are both structurally sound AND produce reliable, consistent \
scores.

Key principles:
- Criteria must be unambiguous and deterministic — different judges reading the same criterion \
should reach the same verdict on the same submission.
- Each criterion should target a single, observable quality that can be verified from the \
submission text alone.
- Avoid subjective language, hedging words, or vague qualifiers that leave room for \
interpretation differences between judges.
- The revised rubric should score well on meta-rubric evaluation (structural quality, clarity, \
coverage) AND produce reliable, consistent scores.
- Balance positive criteria (desired qualities) with negative criteria (errors to penalize) to \
counteract sycophantic bias in LLM judges."""

RUBRIC_REVISION_USER_PROMPT_TEMPLATE = """\
You are revising an evaluation rubric to improve its quality and reliability.

## Task Being Evaluated
{task_prompt}

## Current Rubric
{original_criteria}

## Issues Identified
{issues_text}

{validation_text}

## Revision History
{history_text}
Do NOT reintroduce issues that were fixed in previous iterations.

## Revision Guidelines
1. Fix all identified issues while preserving the original intent of the rubric.
2. Each criterion should assess ONE specific, observable quality.
3. Use clear, unambiguous language without hedging words (avoid "generally", "somewhat", "might").
4. Avoid generic criteria that could apply to any task — criteria should be specific to the task.
5. Ensure criteria are distinct and don't overlap in what they measure.
6. Keep weights between 5-15 based on importance to the task.
7. Include negative criteria (negative weights) to counteract sycophantic MET-bias in LLM judges.
8. Consider the positive criteria when determining what negative criteria to include and with what weights.
9. For criteria that performed well in validation, preserve their wording closely.
10. Use grading diagnostics (when provided) to identify criteria whose wording leads to \
incorrect verdicts — reword criteria that are too easily MET or too harshly UNMET.
11. Keep the number of criteria reasonable, within +/- 30-100% of the original count.
12. Ensure the revised rubric covers every assessment dimension present in the original. \
A criterion may be reworded, split, or merged, but do not silently drop what it measures — \
only remove a dimension if it is fully redundant with another criterion in the revised rubric. \
If the task prompt asks to "write", "draft", "compose", or similar, writing-quality dimensions must be preserved.

## Output Format
Return ONLY a valid JSON array of criteria objects. Each object must have "weight" (integer) and \
"requirement" (string) fields, and optionally a "name" (string) field. No other text or explanation.

Example:
[
  {{"weight": 10, "name": "factual_accuracy", "requirement": "States that the boiling point of water at sea level is 100 degrees Celsius (212 degrees Fahrenheit)"}},
  {{"weight": 8, "requirement": "Includes at least two real-world applications of the concept"}},
  {{"weight": -5, "name": "incorrect_formula", "requirement": "Presents an incorrect mathematical formula for the relationship"}}
]"""

# Starts the revision user prompt of either improvement strategy (default or custom
# template) when the rubric has guidelines; without them the prompt is unchanged. The loop
# never revises guidelines, it carries them unchanged onto every revised rubric. The
# revision LLM still sees them: the issues and diagnostics it acts on come from judges that
# saw them, and criteria revised without them could contradict them, a conflict the
# criterion text wins when grading. ``{guidelines}`` is the rubric's guidelines, verbatim.
RUBRIC_REVISION_GUIDELINES_BLOCK = """\
<guidelines>
{guidelines}

These are the rubric's guidelines. They apply to every criterion when grading: the criterion \
text governs, and the guidelines clarify how to apply it. They are fixed and not part of your \
output: revise only the criteria, and keep them consistent with the guidelines.
</guidelines>

"""


# ============================================================================
# Held-Out Revision Prompts
# ============================================================================

HELD_OUT_REVISION_SYSTEM_PROMPT = """\
You are an expert rubric editor specializing in making evaluation criteria precise enough for \
automated LLM judges to apply consistently.

Your task is to revise criterion wording based on held-out grading diagnostics — real cases where \
the rubric's criteria led to incorrect verdicts when applied by an LLM judge.

Key constraints:
- You MUST NOT add, remove, or reorder criteria. The revised rubric must have EXACTLY the same \
number of criteria in the same order.
- You MAY modify criterion wording and weights.
- Use disagreement reasoning (where the LLM judge disagreed with ground truth) to identify \
ambiguous or misleading wording.
- Use agreement reasoning (where the LLM judge agreed with ground truth) to preserve effective \
wording — do not change what already works.
- A high false positive rate (GT=UNMET but LLM=MET) means the wording is too permissive — make \
it more specific about what exactly must be present.
- A high false negative rate (GT=MET but LLM=UNMET) means the wording is too strict or too \
narrow — broaden the acceptance criteria or clarify edge cases.
- Each criterion should target a single, observable quality verifiable from the submission text.
- Avoid subjective language, hedging words, or vague qualifiers."""

HELD_OUT_REVISION_SCALES_BLOCK = """\
<multi_choice_scales>
Some criteria in the current rubric are multi-choice: their entries list a "scale_type" and \
"options". A judge answers such a criterion by choosing one of its options, and the diagnostics \
name the option the judge chose and the labelled one. The options are fixed and not part of your \
output: keep each multi-choice criterion's requirement a question its listed options answer, and \
do not output "scale_type", "options" or "aggregation". The false positive and false negative \
rates apply to binary criteria only (n/a for a multi-choice criterion); for a multi-choice \
criterion, compare the option the judge chose with the labelled one.
</multi_choice_scales>

"""

HELD_OUT_REVISION_USER_PROMPT_TEMPLATE = """\
You are revising an evaluation rubric to fix grading errors identified on held-out data.

## Task Being Evaluated
{task_prompt}

## Current Rubric
{original_criteria}

## Held-Out Grading Diagnostics
{diagnostics_text}

## Revision History
{history_text}
Do NOT reintroduce wording that was changed in previous iterations.

## Revision Rules
1. Output EXACTLY {num_criteria} criteria in the SAME ORDER as the current rubric.
2. For criteria with high accuracy (>90%), preserve their wording closely — small tweaks only.
3. For criteria with low accuracy, study the disagreement exemplars:
   - If FP rate is high: the wording is too easy to satisfy. Add specificity about what evidence \
is required.
   - If FN rate is high: the wording is too restrictive. Broaden acceptance or clarify that \
implicit satisfaction counts.
4. Use the judge's reasoning from disagreement cases to understand HOW the wording is being \
misinterpreted, then fix it.
5. Use the judge's reasoning from agreement cases to understand what phrasing works well — \
preserve those patterns.
6. Each criterion must assess ONE specific, observable quality.
7. Weights may be adjusted (integers, typically 5-15 for positive, -5 to -15 for negative).

## Output Format
Return ONLY a valid JSON array of EXACTLY {num_criteria} criteria objects. Each object must have \
"weight" (integer) and "requirement" (string) fields, and optionally a "name" (string) field. \
No other text or explanation.

Example:
[
  {{"weight": 10, "name": "factual_accuracy", "requirement": "States that the boiling point of water at sea level is 100 degrees Celsius (212 degrees Fahrenheit)"}},
  {{"weight": -5, "name": "incorrect_formula", "requirement": "Presents an incorrect mathematical formula for the relationship"}}
]"""
