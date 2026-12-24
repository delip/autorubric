# Multi-Choice

Ordinal and nominal scales beyond binary MET/UNMET verdicts.

## Overview

Multi-choice criteria support evaluation beyond binary verdicts:

- **Ordinal scales**: Satisfaction ratings, quality levels with ordered values
- **Nominal scales**: Categorical judgments where options may share values
- **NA options**: Options excluded from scoring

!!! tip "Research Background"

    Multiple sources recommend low-precision ordinal scales (0-3 or 1-5) rather than high-precision numeric scales (1-10). Broad scales invite central-tendency and anchoring problems. Multi-choice criteria with explicit option values provide clear behavioral anchors (Kim et al., 2024; Zheng et al., 2023).

## Ordinal Scale Example

```yaml
# rubric.yaml
- name: satisfaction
  requirement: "How satisfied would you be with this response?"
  weight: 10.0
  scale_type: ordinal
  options:
    - label: "1"
      value: 0.0
    - label: "2"
      value: 0.33
    - label: "3"
      value: 0.67
    - label: "4"
      value: 1.0
```

## Nominal Scale Example

```yaml
- name: efficiency
  requirement: "Is the number of exchange turns appropriate?"
  weight: 5.0
  scale_type: nominal
  options:
    - label: "Too few interactions"
      value: 0.0
    - label: "Too many interactions"
      value: 0.0
    - label: "Just right"
      value: 1.0
```

## NA Options

Exclude options from scoring (like CANNOT_ASSESS for binary):

```yaml
options:
  - label: "None"
    value: 0.0
  - label: "All claims"
    value: 1.0
  - label: "NA - No references provided"
    na: true
```

An NA option needs no `value`, since it is left out of scoring. Every other option must have one.

## Option Labels

Each option needs its own label. Labels are compared ignoring case and surrounding
whitespace, as ground-truth labels are matched to options, so `"Good"` and `" good "` count as
the same label, and a criterion with both raises `ValueError`. Otherwise a label meant for the
second option would be read as the first.

A criterion without an NA option of its own is shown to the judge with an NA option added
(`"Cannot assess / not applicable"`, under the default `auto_na_option=True`), and ground-truth
labels are read against the options with that one added. So in such a criterion no scored
option may have that label, and a criterion that gives one the label raises `ValueError` when it
is built (including from a rubric file), whatever `auto_na_option` is. Otherwise a judge's choice
of the added option would be read back as your scored option. Rename the option, or mark it
`na: true` if it is meant as the criterion's abstain option. A criterion with its own NA option
gets none added, so there a scored option may use the label.

## Judge instructions and the NA option

The default system prompt of an LLM judge describes an abstain option only when the judge can
select one. Which text is sent depends on the NA options of the criteria in the call.

| Criteria in the call | What the judge is told |
|---|---|
| Every criterion has an NA option. This is always so under the default `auto_na_option=True`. | One option is the abstain channel, with rules for when to select it. |
| No criterion has an NA option (`auto_na_option=False` and none written into the rubric). | No option is an abstain choice. Every listed option is an answer, and the closest one is selected. For an empty submission that no option describes, the judge selects the closest option and says so in its explanation. |
| Some criteria have one and some do not (one call for the whole rubric, `llm_calls="per_item"`, under `auto_na_option=False`). | A criterion may have an abstain option. One without it has no abstain channel. |

An option is an NA option when it has `na: true`. Its label does not decide this, so a scored
option labelled "Not applicable" in a criterion with no NA option is presented as an answer like
the others. A custom `multi_choice_system_prompt` is sent as given in every case.

Graders with the default `auto_na_option=True` send the prompt they sent in earlier releases.
With `auto_na_option=False`, releases up to 1.9.2 sent the first text to every judge, which told
a judge of an option it was not offered. Replies cached by those releases are still read from
the response cache. To have such criteria judged again under the new text, clear the cache or
set a new `cache_dir`.

The three texts are `MULTI_CHOICE_SYSTEM_PROMPT`, `MULTI_CHOICE_SYSTEM_PROMPT_NO_NA` and
`MULTI_CHOICE_SYSTEM_PROMPT_SOME_NA` in `autorubric.prompts`, and
`multi_choice_system_prompt(criteria)` returns the one for a list of criteria.

## Ensemble Aggregation

```python
from autorubric.graders import CriterionGrader

grader = CriterionGrader(
    judges=[...],
    aggregation="majority",           # For binary criteria
    ordinal_aggregation="mean",       # "mean", "median", "weighted_mean", "mode", "min", "max"
    nominal_aggregation="mode",       # "mode", "weighted_mode", "unanimous"
)
```

The three knobs are independent. For ordinal criteria, `min`/`max` are the conservative/
permissive analogs of binary `unanimous`/`any` (lowest/highest option any judge selected).
For nominal criteria, `unanimous` abstains via the NA option on disagreement (falling back
to `mode` and warning if there is no NA option).

A multi-choice criterion can set its own strategy with `aggregation`, which replaces the
grader's `ordinal_aggregation` or `nominal_aggregation` for that criterion. The value must be
a strategy of the criterion's `scale_type`. Any other value raises `ValueError` when the
rubric is loaded, for example `"median"` on a nominal criterion.

```yaml
- name: tone
  requirement: "Which tone does the reply take?"
  scale_type: nominal
  aggregation: unanimous
  options: [...]
```

## Position Bias Mitigation

LLM judges exhibit position bias in multi-choice settings. AutoRubric shuffles options by default:

```python
# Default: shuffling enabled, seed auto-generated
grader = CriterionGrader(judge_model_config=config)

# Pin the seed for reproducible shuffles
grader = CriterionGrader(judge_model_config=config, seed=42)

# Disable shuffling entirely
grader = CriterionGrader(judge_model_config=config, shuffle_options=False)
```

The shuffle order each judge saw is recorded on its vote, `MultiChoiceJudgeVote.shuffle_order` (in the criterion's `multi_choice_votes`), and persisted in experiment checkpoints.

## Ground Truth Format

```python
dataset.add_item(
    submission="Response text...",
    description="Good response",
    ground_truth=[
        CriterionVerdict.MET,  # Binary criterion
        "4",                    # Multi-choice ordinal
        "Just right",           # Multi-choice nominal
    ]
)
```

---

## CriterionOption

Single option for multi-choice criteria.

::: autorubric.CriterionOption
    options:
      show_source: true
      members_order: source

---

## MultiChoiceVerdict

Verdict for a multi-choice criterion.

::: autorubric.MultiChoiceVerdict
    options:
      show_source: true
      members_order: source

---

## AggregatedMultiChoiceVerdict

Aggregated verdict from ensemble for multi-choice criteria.

::: autorubric.AggregatedMultiChoiceVerdict
    options:
      show_source: true
      members_order: source

---

## MultiChoiceJudgment

LLM judgment for a multi-choice criterion.

::: autorubric.MultiChoiceJudgment
    options:
      show_source: true
      members_order: source

---

## MultiChoiceJudgeVote

Individual judge vote for multi-choice criteria in ensemble.

::: autorubric.MultiChoiceJudgeVote
    options:
      show_source: true
      members_order: source

---

## OrdinalAggregation

Aggregation strategy for ordinal multi-choice criteria in ensemble.

::: autorubric.OrdinalAggregation
    options:
      show_source: true

---

## NominalAggregation

Aggregation strategy for nominal multi-choice criteria in ensemble.

::: autorubric.NominalAggregation
    options:
      show_source: true

---

## References

Kim, S., Suk, J., Longpre, S., Lin, B. Y., Shin, J., Welleck, S., Neubig, G., Lee, M., Lee, K., and Seo, M. (2024). Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 4334–4353.

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., and Stoica, I. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. arXiv:2306.05685.
