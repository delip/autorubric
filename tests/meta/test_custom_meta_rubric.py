"""A custom meta-rubric in meta-rubric evaluation and the improvement loop.

- ``meta_rubric=`` takes a ``Rubric`` or the path of a rubric file and replaces the packaged
  meta-rubric; the rubric under review is graded against its criteria.
- The display groups the criteria by the sections of a meta-rubric file, and shows one
  group for a meta-rubric without sections.
- ``ImprovementConfig.meta_rubric`` reaches every quality evaluation of the loop and is
  recorded in ``summary.json``.

Without ``meta_rubric`` nothing changes (``test_meta_prompt_goldens.py`` pins the prompts).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

import autorubric.meta._evaluate as evaluate_module
from autorubric import Criterion, CriterionVerdict, LLMConfig, Rubric
from autorubric.llm import GenerateResult
from autorubric.meta import (
    ImprovementConfig,
    ImprovementRunner,
    evaluate_rubric_in_context,
    evaluate_rubric_standalone,
    improve_rubric,
)
from autorubric.meta._display import _load_section_mapping, render_to_html
from autorubric.types import (
    EnsembleCriterionReport,
    EnsembleEvaluationReport,
    JudgeVote,
    TokenUsage,
)

TASK = "Decide whether a slot filler is supported by the cited document."
META_GUIDELINES = "A rule counts as covered only if a criterion states it in full."

SECTIONED = {
    "rubric": {
        "guidelines": META_GUIDELINES,
        "sections": [
            {
                "name": "Fidelity",
                "criteria": [
                    {"name": "states_boundary", "weight": 10, "requirement": "States the boundary"}
                ],
            },
            {
                "name": "Anti-Patterns",
                "criteria": [
                    {"name": "worked_examples", "weight": -5, "requirement": "Quotes examples"}
                ],
            },
        ],
    }
}


def _reviewed_rubric() -> Rubric:
    return Rubric(
        [
            Criterion(name="supported", weight=1.0, requirement="The document supports it"),
            Criterion(name="exact", weight=1.0, requirement="The filler string is exact"),
        ]
    )


def _custom_meta_rubric() -> Rubric:
    return Rubric(
        [
            Criterion(name="states_boundary", weight=10.0, requirement="States the boundary"),
            Criterion(name="worked_examples", weight=-5.0, requirement="Quotes examples"),
        ],
        guidelines=META_GUIDELINES,
    )


def _report(score: float = 1.0) -> EnsembleEvaluationReport:
    def entry(name: str, weight: float, verdict: CriterionVerdict) -> EnsembleCriterionReport:
        return EnsembleCriterionReport(
            criterion=Criterion(name=name, weight=weight, requirement=name),
            final_verdict=verdict,
            final_reason=f"reason for {name}",
            votes=[JudgeVote(judge_id="j", verdict=verdict, reason=f"reason for {name}")],
            agreement=1.0,
        )

    return EnsembleEvaluationReport(
        score=score,
        raw_score=score,
        report=[
            entry("states_boundary", 10.0, CriterionVerdict.UNMET),
            entry("worked_examples", -5.0, CriterionVerdict.UNMET),
        ],
        mean_agreement=1.0,
        token_usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        completion_cost=0.001,
    )


def _write(path: Path, data: Any) -> Path:
    if path.suffix == ".json":
        path.write_text(json.dumps(data), encoding="utf-8")
    else:
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


async def _evaluate(run: str, **kwargs: Any) -> Any:
    if run == "standalone":
        return await evaluate_rubric_standalone(
            _reviewed_rubric(), LLMConfig(model="meta"), **kwargs
        )
    return await evaluate_rubric_in_context(
        _reviewed_rubric(), TASK, LLMConfig(model="meta"), **kwargs
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run", ["standalone", "in_context"])
class TestEvaluateWithCustomMetaRubric:
    @pytest.mark.asyncio
    async def test_rubric_object_is_graded_with_and_the_packaged_one_is_not_loaded(
        self, run: str
    ) -> None:
        grade = AsyncMock(return_value=_report())
        packaged = MagicMock(side_effect=AssertionError("packaged meta-rubric was loaded"))
        meta_rubric = _custom_meta_rubric()
        with (
            patch.object(Rubric, "grade", grade),
            patch.object(evaluate_module, "get_standalone_meta_rubric", packaged),
            patch.object(evaluate_module, "get_in_context_meta_rubric", packaged),
            patch.object(Rubric, "from_file", packaged),
        ):
            result = await _evaluate(run, meta_rubric=meta_rubric)
        assert result.score == 1.0
        # The submission is the rubric under review, exactly as with the packaged meta-rubric.
        submission = grade.await_args.kwargs["to_grade"]
        payload = json.loads(submission[submission.index("{") :])
        reviewed = payload["rubric"] if run == "in_context" else payload
        assert [c["name"] for c in reviewed["criteria"]] == ["supported", "exact"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml"])
    @pytest.mark.parametrize("as_path", [True, False])
    async def test_file_is_loaded_and_graded_with(
        self, run: str, suffix: str, as_path: bool, tmp_path: Path
    ) -> None:
        path = _write(tmp_path / f"meta{suffix}", SECTIONED)
        graded_with: list[Rubric] = []

        async def grade(self: Rubric, **kwargs: Any) -> EnsembleEvaluationReport:
            graded_with.append(self)
            return _report()

        with patch.object(Rubric, "grade", grade):
            await _evaluate(run, meta_rubric=path if as_path else str(path))
        (meta_rubric,) = graded_with
        assert [c.name for c in meta_rubric.rubric] == ["states_boundary", "worked_examples"]
        assert meta_rubric.guidelines == META_GUIDELINES

    @pytest.mark.asyncio
    async def test_display_gets_the_file_path_or_none(self, run: str, tmp_path: Path) -> None:
        path = _write(tmp_path / "meta.yaml", SECTIONED)
        display = MagicMock()
        with (
            patch.object(Rubric, "grade", AsyncMock(return_value=_report())),
            patch.object(evaluate_module, "display_meta_rubric_result", display),
        ):
            await _evaluate(run, meta_rubric=path, display="stdout")
            await _evaluate(run, meta_rubric=_custom_meta_rubric(), display="stdout")
        assert [c.args[1] for c in display.call_args_list] == [path, None]

    @pytest.mark.asyncio
    async def test_html_display_groups_by_the_files_sections(
        self, run: str, tmp_path: Path
    ) -> None:
        path = _write(tmp_path / "meta.yaml", SECTIONED)
        out = tmp_path / "report.html"
        with patch.object(Rubric, "grade", AsyncMock(return_value=_report())):
            await _evaluate(run, meta_rubric=path, display="html", output_html_path=out)
        html = out.read_text(encoding="utf-8")
        assert "Fidelity" in html and "Anti-Patterns" in html

    @pytest.mark.asyncio
    async def test_empty_meta_rubric_is_rejected(self, run: str) -> None:
        with pytest.raises(ValueError, match="meta_rubric has no criteria"):
            await _evaluate(run, meta_rubric=Rubric([]))

    @pytest.mark.asyncio
    async def test_wrong_type_is_rejected(self, run: str) -> None:
        with pytest.raises(TypeError, match="meta_rubric must be a Rubric"):
            await _evaluate(run, meta_rubric={"criteria": []})

    @pytest.mark.asyncio
    async def test_missing_file_is_reported(self, run: str, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            await _evaluate(run, meta_rubric=tmp_path / "absent.yaml")


@pytest.mark.asyncio
async def test_custom_meta_rubric_is_graded_end_to_end() -> None:
    """No mock of ``Rubric.grade``: the judge is asked each custom criterion."""
    asked: list[str] = []

    async def generate(self: Any, system_prompt: str, user_prompt: str, **kwargs: Any) -> Any:
        asked.append(user_prompt)
        response_format = kwargs["response_format"]
        parsed = response_format(
            criterion_status="MET", explanation="ok", reasoning="ok", affected_criteria=[1]
        )
        return GenerateResult(content="", parsed=parsed, cost=0.0)

    with patch("autorubric.llm.LLMClient.generate", generate):
        result = await evaluate_rubric_standalone(
            _reviewed_rubric(), LLMConfig(model="meta"), meta_rubric=_custom_meta_rubric()
        )
    assert [cr.criterion.name for cr in result.report or []] == [
        "states_boundary",
        "worked_examples",
    ]
    assert len(asked) == 2
    assert all(META_GUIDELINES in prompt for prompt in asked)
    assert all('"name": "supported"' in prompt for prompt in asked)


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------


class TestSectionMapping:
    @pytest.mark.parametrize("suffix", [".json", ".yaml"])
    def test_sections_under_rubric_or_at_top_level(self, suffix: str, tmp_path: Path) -> None:
        expected = {"states_boundary": "Fidelity", "worked_examples": "Anti-Patterns"}
        nested = _write(tmp_path / f"nested{suffix}", SECTIONED)
        top = _write(tmp_path / f"top{suffix}", SECTIONED["rubric"])
        assert _load_section_mapping(nested) == expected
        assert _load_section_mapping(top) == expected

    def test_no_sections_gives_an_empty_mapping(self, tmp_path: Path) -> None:
        criteria = [{"name": "a", "weight": 1, "requirement": "A"}]
        assert _load_section_mapping(_write(tmp_path / "list.json", criteria)) == {}
        assert _load_section_mapping(_write(tmp_path / "flat.yaml", {"criteria": criteria})) == {}
        assert _load_section_mapping(None) == {}

    def test_criteria_without_sections_are_shown_as_one_group(self) -> None:
        html = render_to_html(_report(), None, "Custom")
        assert "Criteria" in html
        assert "Other" not in html

    def test_unmapped_criteria_of_a_sectioned_file_go_under_other(self, tmp_path: Path) -> None:
        only_first = {"sections": [SECTIONED["rubric"]["sections"][0]]}
        html = render_to_html(_report(), _write(tmp_path / "meta.json", only_first), "Custom")
        assert "Fidelity" in html and "Other" in html


# ---------------------------------------------------------------------------
# Improvement loop
# ---------------------------------------------------------------------------


def _config(**kwargs: Any) -> ImprovementConfig:
    defaults: dict[str, Any] = {
        "eval_llm": LLMConfig(model="test-eval"),
        "revision_llm": LLMConfig(model="test-revision"),
        "show_progress": False,
        "max_iterations": 1,
    }
    defaults.update(kwargs)
    return ImprovementConfig(**defaults)


def _summary_config(artifacts_dir: Path) -> dict[str, Any]:
    (summary,) = artifacts_dir.rglob("summary.json")
    return json.loads(summary.read_text(encoding="utf-8"))["config"]


class TestImprovementLoopUsesCustomMetaRubric:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mode", "target"),
        [
            ("in_context", "evaluate_rubric_in_context"),
            ("standalone", "evaluate_rubric_standalone"),
        ],
    )
    async def test_quality_evaluation_receives_it(
        self, mode: str, target: str, tmp_path: Path
    ) -> None:
        meta_rubric = _custom_meta_rubric()
        evaluate = AsyncMock(return_value=_report())
        config = _config(mode=mode, meta_rubric=meta_rubric, artifacts_dir=str(tmp_path))
        with patch(f"autorubric.meta._improve.{target}", evaluate):
            await ImprovementRunner(_reviewed_rubric(), TASK, config=config).run()
        assert evaluate.await_args.kwargs["meta_rubric"] is meta_rubric
        assert _summary_config(tmp_path)["meta_rubric"] == {
            "guidelines": META_GUIDELINES,
            "criteria": [
                {"name": "states_boundary", "weight": 10.0, "requirement": "States the boundary"},
                {"name": "worked_examples", "weight": -5.0, "requirement": "Quotes examples"},
            ],
        }

    @pytest.mark.asyncio
    async def test_keyword_shortcut_and_path_in_summary(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "meta.yaml", SECTIONED)
        artifacts = tmp_path / "artifacts"
        evaluate = AsyncMock(return_value=_report())
        with patch("autorubric.meta._improve.evaluate_rubric_in_context", evaluate):
            await improve_rubric(
                _reviewed_rubric(),
                TASK,
                config=_config(artifacts_dir=str(artifacts)),
                meta_rubric=path,
            )
        assert evaluate.await_args.kwargs["meta_rubric"] == path
        assert _summary_config(artifacts)["meta_rubric"] == str(path)

    @pytest.mark.asyncio
    async def test_default_passes_none_and_leaves_the_summary_unchanged(
        self, tmp_path: Path
    ) -> None:
        evaluate = AsyncMock(return_value=_report())
        with patch("autorubric.meta._improve.evaluate_rubric_in_context", evaluate):
            await ImprovementRunner(
                _reviewed_rubric(), TASK, config=_config(artifacts_dir=str(tmp_path))
            ).run()
        assert evaluate.await_args.kwargs["meta_rubric"] is None
        assert "meta_rubric" not in _summary_config(tmp_path)
