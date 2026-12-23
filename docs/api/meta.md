# Meta-Rubric Evaluation

Utilities for assessing the quality of grading rubrics using meta-rubrics (rubrics for evaluating rubrics).

## Overview

The `autorubric.meta` module provides tools to evaluate rubric quality before using them for actual grading. This helps identify issues like vague criteria, anti-patterns, or misalignment with the task being evaluated.

Two evaluation modes are supported:

| Mode | Function | Use Case |
|------|----------|----------|
| **Standalone** | `evaluate_rubric_standalone()` | Evaluate rubric quality in isolation (clarity, structure, LLM-friendliness) |
| **In-Context** | `evaluate_rubric_in_context()` | Evaluate rubric quality relative to a specific task prompt |

## Quick Example

```python
from autorubric import LLMConfig, Rubric
from autorubric.meta import evaluate_rubric_standalone, evaluate_rubric_in_context

llm_config = LLMConfig(model="openai/gpt-5.6-luna")
rubric = Rubric.from_file("my_rubric.json")

# Standalone evaluation with terminal output. result.score is `float | None` (None if the
# meta-rubric grade failed or no criterion was left to score); guard before formatting.
result = await evaluate_rubric_standalone(rubric, llm_config, display="stdout")
print(
    f"Rubric quality score: {result.score:.2f}"
    if result.score is not None
    else "Rubric quality score: n/a"
)

# In-context evaluation with HTML report
result = await evaluate_rubric_in_context(
    rubric,
    task_prompt="Write a comprehensive summary of the research paper.",
    llm_config=llm_config,
    display="html",
    output_html_path="rubric_evaluation.html",
)
```

## Display Modes

Both evaluation functions accept a `display` parameter:

| Value | Behavior |
|-------|----------|
| `None` | No display output (default) |
| `"stdout"` | Rich terminal output with colored tables |
| `"html"` | Generates styled HTML report (requires `output_html_path`) |

### Terminal Output

```python
result = await evaluate_rubric_standalone(rubric, llm_config, display="stdout")
```

Produces formatted output with:

- Score summary panel
- Per-section criterion tables with color-coded statuses
- Issues found section with full feedback

### HTML Output

```python
result = await evaluate_rubric_in_context(
    rubric, task_prompt, llm_config,
    display="html",
    output_html_path="report.html"
)
```

Generates a self-contained HTML file with:

- Dark theme styling
- Visual grouping by rubric sections
- Color-coded status badges (green for MET/CLEAR, red for UNMET/DETECTED)
- Full issue descriptions

## Meta-Rubric Criteria

### Standalone Meta-Rubric

Evaluates intrinsic rubric quality across these sections:

| Section | Focus |
|---------|-------|
| **Clarity & Precision** | Clear requirements, specific language, unidimensional criteria, behavioral language |
| **Structure & Design** | Appropriate count, balanced weights, orthogonal criteria |
| **LLM-Friendliness** | Independent verification, objective assessment, well-defined options |
| **Reliability Predictors** | Clear decision boundaries, deterministic assessability, consistent granularity |
| **Anti-Patterns** | Double-barreled criteria, vague wording, circular definitions, excessive overlap, verbosity, hedging language, generic boilerplate |
| **LLM-Judge Anti-Patterns** | Missing negative criteria, unfalsifiable criteria, ambiguous boundaries, verbosity-rewarding wording, poorly-anchored ordinals, counting dependence |

### In-Context Meta-Rubric

Includes all standalone criteria plus:

| Section | Focus |
|---------|-------|
| **Construct Alignment** | Task alignment, coverage of key aspects, appropriate emphasis |
| **Discriminative Power** | Distinguishes quality levels, avoids trivial criteria |
| **Anti-Patterns (In-Context)** | Irrelevant criteria, missing critical aspects |

## Accessing Meta-Rubrics Directly

You can load the meta-rubrics as `Rubric` objects for inspection or custom use:

```python
from autorubric.meta import get_standalone_meta_rubric, get_in_context_meta_rubric

standalone = get_standalone_meta_rubric()
print(f"Standalone meta-rubric: {len(standalone.rubric)} criteria")

in_context = get_in_context_meta_rubric()
print(f"In-context meta-rubric: {len(in_context.rubric)} criteria")
```

## Using a Custom Meta-Rubric

Both evaluation functions take `meta_rubric=`, which replaces the packaged meta-rubric with your own. Pass a `Rubric`, or the path of a rubric file (`.json`, `.yaml` or `.yml`, in any format `Rubric.from_file` reads). The rubric under review is the submission, and each criterion of your meta-rubric is a statement about it.

```python
from autorubric import Criterion, Rubric
from autorubric.meta import evaluate_rubric_standalone

meta_rubric = Rubric(
    [
        Criterion(
            name="states_boundary",
            weight=10.0,
            requirement="Every criterion states where a passing response ends and a failing one begins.",
        ),
        Criterion(
            name="quotes_examples",
            weight=-5.0,
            requirement="A criterion quotes a worked example in place of stating a rule.",
        ),
    ],
    guidelines="Judge each criterion of the rubric separately before answering.",
)

result = await evaluate_rubric_standalone(rubric, llm_config, meta_rubric=meta_rubric)
```

A few things follow from the meta-rubric being an ordinary rubric.

- A criterion with a positive weight describes a quality the rubric should have. A criterion with a negative weight describes an anti-pattern, and counts against the rubric when it is `MET`.
- The meta-rubric's `guidelines`, when it has them, reach the meta-judge with every criterion.
- With `evaluate_rubric_in_context`, the meta-judge also sees the task prompt, so the criteria can refer to the task.
- A meta-rubric file with `sections` has its criteria grouped by section in the terminal and HTML display. A `Rubric` object carries no sections, so its criteria are shown as one group.

To start from the packaged criteria, load them with `get_standalone_meta_rubric()` or `get_in_context_meta_rubric()` and build a new `Rubric` from the criteria you want to keep plus your own.

`improve_rubric` and `ImprovementConfig` accept the same argument; see [Rubric Improvement](meta-improvement.md#custom-meta-rubric).

---

## evaluate_rubric_standalone

Evaluate a rubric's quality in isolation.

::: autorubric.meta.evaluate_rubric_standalone
    options:
      show_source: false
      members_order: source

---

## evaluate_rubric_in_context

Evaluate a rubric's quality relative to a task prompt.

::: autorubric.meta.evaluate_rubric_in_context
    options:
      show_source: false
      members_order: source

---

## get_standalone_meta_rubric

Load the standalone meta-rubric.

::: autorubric.meta.get_standalone_meta_rubric
    options:
      show_source: false

---

## get_in_context_meta_rubric

Load the in-context meta-rubric.

::: autorubric.meta.get_in_context_meta_rubric
    options:
      show_source: false

---

## Rubric Improvement

For the iterative rubric improvement API (`improve_rubric`, `ImprovementRunner`, building blocks, etc.), see the dedicated **[Rubric Improvement](meta-improvement.md)** page.
