
<p align="center">
  <a href="https://badge.fury.io/py/autorubric">
    <img src="https://badge.fury.io/py/autorubric.svg" alt="PyPI version" />
  </a>
  <a href="https://pypi.python.org/pypi/autorubric">
    <img src="https://img.shields.io/pypi/pyversions/autorubric.svg" alt="Python versions" />
  </a>
  <a href="https://autorubric.org">
    <img src="https://img.shields.io/badge/site-autorubric.org-blue.svg" alt="Website" />
  </a>
  <a href="https://arxiv.org/abs/2603.00077">
    <img src="https://img.shields.io/badge/arXiv-2603.00077-<COLOR>.svg" alt="arXiv" />
  </a>
  <a href="https://github.com/delip/autorubric/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MITNC--1.0-red.svg" alt="License: MITNC-1.0" />
  </a>
  <a href="https://autorubric.org/blog/autorubric-1-9-0-mitnc-license/#the-declauded-badge">
    <img src="https://autorubric.org/assets/declauded.svg" alt="declauded" />
  </a>
</p>

# AutoRubric

A Python library for evaluating text outputs against weighted criteria using AI judges such as LLMs and decision models.

```bibtex
  @inproceedings{rao2026autorubric,
        title={Autorubric: A Unifying Framework for Rubric-Based LLM Evaluation on Non-Verifiable Tasks},
        author={Delip Rao and Chris Callison-Burch},
        booktitle={Conference on Language Modeling (COLM)},
        year={2026},
        eprint={2603.00077},
        archivePrefix={arXiv},
        url={https://arxiv.org/abs/2603.00077},
  }
```

---


## Installation

```bash
pip install autorubric
```

[Decision-model judges](https://autorubric.org/docs/cookbook/decision-models/) from OpenAI, Gemini and OpenRouter need no extra, only the provider's key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`). For TypeSafe's Jev, install the TypeSafe extra and set its key:

```bash
pip install 'autorubric[typesafe]'
export TYPESAFE_API_KEY=your_key_here
```

To install every optional extra at once:

```bash
pip install 'autorubric[all]'
```

## Quick Example

```python
import asyncio
from autorubric import Rubric, LLMConfig, DecisionModelConfig
from autorubric.graders import CriterionGrader

async def main():
    grader = CriterionGrader(judge_model_config=LLMConfig(model="openai/gpt-5.6-luna"))
    # Or let a decision model grade the whole rubric in one request:
    # grader = CriterionGrader(judge_model_config=DecisionModelConfig(model="openai/gpt-6-luna"))
    # grader = CriterionGrader(judge_model_config=DecisionModelConfig(model="jev-latest"))  # pip install 'autorubric[typesafe]'

    rubric = Rubric.from_dict([
        {"weight": 10.0, "requirement": "States NMC cell-level energy density in the 250-300 Wh/kg range"},
        {"weight": 8.0, "requirement": "Identifies LFP thermal runaway threshold (~270°C) as higher than NMC (~210°C)"},
        {"weight": 6.0, "requirement": "States LFP cycle life advantage (2000-5000 cycles vs 1000-2000 for NMC)"},
        {"weight": -15.0, "requirement": "Incorrectly claims LFP has higher gravimetric energy density than NMC"}
    ])

    result = await rubric.grade(
        to_grade="""NMC cathodes (LiNixMnyCozO2) achieve 250-280 Wh/kg at the cell level,
        while LFP (LiFePO4) typically reaches 150-205 Wh/kg. However, LFP offers superior
        thermal stability with decomposition onset at ~270°C compared to ~210°C for NMC,
        and delivers 2000-5000 charge cycles versus 1000-2000 for NMC.""",
        grader=grader,
        query="Compare NMC and LFP cathode materials for EV battery applications.",
    )

    # result.score is `float | None` (None if the grade failed or no criterion was left
    # to score); guard before formatting.
    print(f"Score: {result.score:.2f}" if result.score is not None else "Score: n/a")
    for criterion in result.report:
        print(f"  [{criterion.final_verdict}] {criterion.criterion.requirement}")

asyncio.run(main())
```

## Documentation

Full documentation, API reference, and a cookbook with several dozen recipes are available at **[autorubric.org](https://autorubric.org/)**.

| Resource      | Link                                                                  |
| ------------- | --------------------------------------------------------------------- |
| Project site  | [autorubric.org](https://autorubric.org)                              |
| API reference | [autorubric.org/docs/api](https://autorubric.org/docs/api/)           |
| Cookbook      | [autorubric.org/docs/cookbook](https://autorubric.org/docs/cookbook/) |
| Upgrade notes | [upgrade-notes/](https://github.com/delip/autorubric/tree/main/upgrade-notes), one file per release |

## Using AutoRubric in Claude Code, Codex, Gemini CLI, and other coding agents

AutoRubric's documentation is indexed by [Context7](https://context7.com/websites/autorubric), so you can give your coding agent live access to the current API reference and cookbook. With it connected, the agent writes correct, idiomatic AutoRubric code — right imports, the async grading API, weighted criteria, ensemble and multi-choice config — instead of guessing from stale memory.

### 1. Connect the Context7 MCP server

Get a free API key at [context7.com/dashboard](https://context7.com/dashboard), then add the server to your agent (swap in your key):

**Claude Code**

```bash
claude mcp add --scope user --header "CONTEXT7_API_KEY: YOUR_API_KEY" \
  --transport http context7 https://mcp.context7.com/mcp
```

**Codex CLI**

```bash
codex mcp add context7 -- npx -y @upstash/context7-mcp --api-key YOUR_API_KEY
```

**Gemini CLI** — add to `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "context7": {
      "httpUrl": "https://mcp.context7.com/mcp",
      "headers": { "CONTEXT7_API_KEY": "YOUR_API_KEY" }
    }
  }
}
```

**Other clients** (Cursor, VS Code, Windsurf, Zed, …): run `npx ctx7 setup`, or see the [full client list](https://context7.com/docs/resources/all-clients). The underlying package is `@upstash/context7-mcp`.

### 2. Point the agent at AutoRubric

Reference the library in your prompt so Context7 loads the right docs — AutoRubric's library ID is `/websites/autorubric`:

> Write an AutoRubric grader that scores answers against weighted criteria with an ensemble of two judges. use context7, library /websites/autorubric

Context7 exposes a `resolve-library-id` tool (to find the library) and a docs-query tool (to fetch version-specific docs and examples); your agent invokes these automatically.

### Make it the default — drop this into your `CLAUDE.md` / `AGENTS.md`

To get high-quality AutoRubric code on every task (not just when you remember to ask), add a block like this to your agent's instruction file — `CLAUDE.md` for Claude Code, `AGENTS.md` for Codex, Gemini CLI, and most other agents:

```markdown
## Writing AutoRubric code

When writing or editing code that uses AutoRubric:

- Load the current docs via Context7 (library `/websites/autorubric`) first — rely on
  the real API, not prior memory or guesswork.
- The grading APIs are async: `await` `Rubric.grade`, `Grader.grade`, and `EvalRunner`,
  and treat `result.score` as `float | None` (guard before formatting).
- Use the feature that fits the task: weighted (±) criteria, `CriterionGrader` with LLM
  judges (`LLMConfig`) or decision-model judges (`DecisionModelConfig`), ensemble judging
  with aggregation strategies, confidence cascades (`EscalationConfig`), multi-choice
  (ordinal/nominal) criteria, batch `EvalRunner` with checkpointing, agreement metrics and
  bootstrap CIs, YAML configs, or meta-rubric improvement.
- Verify exact signatures and types against the API reference
  (https://autorubric.org/docs/api/) and reuse patterns from the cookbook
  (https://autorubric.org/docs/cookbook/).
- Ensure provider keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, …) are set in the
  environment or present in the project's `.env`; AutoRubric reaches 100+ providers via
  LiteLLM.
- If `TYPESAFE_API_KEY` is set in the environment or present in the project's `.env`
  (check without printing its value), ask the user which judges to use before writing
  the grader (TypeSafe decision models need `pip install 'autorubric[typesafe]'`; `openai/`,
  `gemini/` and `openrouter/` decision models need no extra):
  - a cheaper decision model (`DecisionModelConfig`, one request per item);
  - an LLM judge, or a panel of LLM judges (`judges=[JudgeSpec(...), ...]`);
  - a mixed panel, in which a decision model votes alongside LLM judges;
  - a cascade (`EscalationConfig`), in which the decision model grades first and
    escalates uncertain criteria to LLM judges.
```

## Features

| Feature                    | Description                                                              |
| -------------------------- | ------------------------------------------------------------------------ |
| Weighted criteria          | Positive and negative weights with explicit requirements                 |
| Per-criterion explanations | Every LLM verdict includes the judge's reasoning                         |
| 100+ LLM providers         | OpenAI, Anthropic, Google, Azure, Groq, Ollama, and more via LiteLLM     |
| Ensemble judging           | Combine multiple judges, LLMs and decision models alike, with configurable aggregation strategies |
| Decision-model judges      | One request per item with TypeSafe's Jev, the OpenAI Decisions API (backed by GPT-6-Luna), Gemini's `gemini-decision-1` and `gemini-decision-2`, Microsoft Decision 1.1 through OpenRouter, or an open System One model run locally or served over HTTP, alone or as a cheap first pass with an LLM fallback |
| Holistic rubric grading    | Grade an item's whole rubric in one LLM call instead of one per criterion (`llm_calls="per_item"`); offered for completeness, per-criterion grading is recommended |
| Few-shot calibration       | Provide labeled examples to LLM judges to improve grading consistency    |
| Multi-choice criteria      | Ordinal and nominal scales beyond binary met/unmet verdicts              |
| Image inputs               | Submissions, prompts and references that hold images (`Image`), graded by vision LLMs and decision models |
| Audio, video and PDFs      | The same content can hold recordings, videos and PDFs (`Media`), graded by LLMs and decision models whose model accepts the kind; large files are uploaded to the provider |
| Batch evaluation           | High-throughput `EvalRunner` with checkpointing and resumption           |
| Metrics & validation       | Agreement metrics, bootstrap confidence intervals, distribution analysis |
| Length penalty             | Configurable penalty for overly long responses                           |
| Thinking/reasoning support | Budget-controlled extended thinking for supported models                 |
| Response caching           | Disk-based caching to avoid redundant LLM and decision-model calls       |
| Dataset support            | Structured datasets with per-item rubrics, prompts, and ground truth     |
| YAML configuration         | Define rubrics, LLM configs, and datasets in YAML                        |
| Meta-rubric evaluation     | Evaluate and automatically improve rubric quality                        |

## License

AutoRubric is released under the MIT + NO CLAUDE License (`MITNC-1.0`), a source-available license with MIT-style terms for everyone except Anthropic, PBC. The portions that come from `rubric` v1.2.8 remain under the MIT License. See the [LICENSE](LICENSE) file for details.

## Acknowledgments

This research was developed with funding from the Defense Advanced Research Projects Agency’s (DARPA) SciFy program (Agreement No. HR00112520300). The views expressed
are those of the author and do not reflect the official policy or position of the Department of Defense or the U.S. Government.

This material is also based upon work supported by the U.S. National Science Foundation under Cooperative Agreement No. 2433450 (NSF AI Institute for Human-AI Cooperation; NSF HAIC). Any opinions, findings and conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the U.S. National Science Foundation.
