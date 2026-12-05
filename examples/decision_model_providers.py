#!/usr/bin/env python3
"""Grade one essay with a decision model from each hosted provider.

A decision model grades a whole rubric in one request and returns a probability for every
verdict. The provider is chosen by the prefix of the model's name, and the rest of the
configuration is the same for all of them:

    openai/gpt-6-luna                             needs OPENAI_API_KEY
    gemini/gemini-decision-1                      needs GEMINI_API_KEY (or GOOGLE_API_KEY)
    openrouter/microsoft/microsoft-decision-1.1   needs OPENROUTER_API_KEY
    jev-latest                                    needs TYPESAFE_API_KEY and
                                                  pip install 'autorubric[typesafe]'

The script grades the same essay against the same rubric with every provider whose key is
set (in the environment or in a ``.env`` file in the working directory) and prints, per
provider, each criterion's verdict with its probability, the request's token usage and its
cost. It sends one request per provider, which costs a fraction of a US cent in all.

    python examples/decision_model_providers.py

To run an open model instead, in this process or behind an HTTP server, see
``examples/system_one_server.py``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os

from autorubric import DecisionModelConfig, Rubric
from autorubric.graders import CriterionGrader

PROVIDERS = [
    ("openai/gpt-6-luna", ("OPENAI_API_KEY",)),
    ("gemini/gemini-decision-1", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    ("openrouter/microsoft/microsoft-decision-1.1", ("OPENROUTER_API_KEY",)),
    ("jev-latest", ("TYPESAFE_API_KEY",)),
]

RUBRIC = Rubric.from_dict(
    [
        {"name": "evidence", "weight": 2.0, "requirement": "The essay cites a study."},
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
            "options": [
                {"label": "work", "value": 1.0},
                {"label": "sports", "value": 0.0},
            ],
        },
    ]
)

ESSAY = (
    "Remote work raises productivity. A 2023 Stanford study of 1,600 employees found "
    "that hybrid schedules cut attrition by a third without lowering output."
)


def why_skipped(model: str, keys: tuple[str, ...]) -> str | None:
    """Why ``model`` cannot be asked here, or ``None`` when it can."""
    if not any(os.environ.get(key) for key in keys):
        return f"{' or '.join(keys)} is not set"
    if model == "jev-latest" and importlib.util.find_spec("typesafe_sdk") is None:
        return "the TypeSafe SDK is not installed (pip install 'autorubric[typesafe]')"
    return None


async def main() -> None:
    for model, keys in PROVIDERS:
        print(f"\n{model}")
        reason = why_skipped(model, keys)
        if reason is not None:
            print(f"  skipped: {reason}")
            continue
        grader = CriterionGrader(judge_model_config=DecisionModelConfig(model=model))
        report = await RUBRIC.grade(to_grade=ESSAY, grader=grader)
        if report.error is not None:
            print(f"  failed: {report.error}")
            continue
        for criterion in report.report:
            if criterion.final_verdict is not None:
                verdict = criterion.final_verdict.value
                names = dict(criterion.votes[0].probabilities)
            else:
                # A multi-choice vote's probabilities are keyed by option index; the index
                # after the rubric's last option is the "not applicable" option AutoRubric adds.
                verdict = criterion.final_multi_choice_verdict.selected_label
                options = criterion.criterion.options
                names = {
                    options[int(i)].label if int(i) < len(options) else "NA": p
                    for i, p in criterion.multi_choice_votes[0].probabilities.items()
                }
            probabilities = ", ".join(f"{outcome}={p:.2f}" for outcome, p in names.items())
            print(f"  {criterion.criterion.name:<9} {verdict:<13} {probabilities}")
        usage = report.token_usage
        cost = "unknown" if report.completion_cost is None else f"${report.completion_cost:.6f}"
        print(f"  score {report.score:.2f}; {usage.prompt_tokens} input tokens; cost {cost}")
        if usage.input_tokens_by_modality:
            print(f"  input tokens by modality: {usage.input_tokens_by_modality}")


if __name__ == "__main__":
    asyncio.run(main())
