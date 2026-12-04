"""Dataset classes for rubric-based evaluation.

This module provides data structures for organizing evaluation datasets with
ground truth labels, supporting both training and evaluation workflows.
"""

from __future__ import annotations

import inspect
import json
import mimetypes
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from autorubric.content import (
    _MEDIA_TYPES_BY_EXTENSION,
    Content,
    Image,
    _has_images,
    _is_content,
)
from autorubric.rubric import Rubric
from autorubric.types import CriterionVerdict

if TYPE_CHECKING:
    from autorubric.types import Criterion

# The file extension ``to_file`` gives an image it saves, by the image's media type.
_IMAGE_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
}


def _media_extension(media_type: str) -> str:
    """The file extension ``to_file`` gives media it saves: an image's from
    ``_IMAGE_EXTENSIONS``, other media's the first extension content recognises for the
    type (``_MEDIA_TYPES_BY_EXTENSION``), else the standard ``mimetypes`` table's (``bin``
    for a type neither lists)."""
    extension = _IMAGE_EXTENSIONS.get(media_type)
    if extension is not None:
        return extension
    for listed, listed_type in _MEDIA_TYPES_BY_EXTENSION.items():
        if listed_type == media_type:
            return listed.removeprefix(".")
    guessed = mimetypes.guess_extension(media_type, strict=False)
    return guessed.removeprefix(".") if guessed else "bin"


def _criterion_scale_data(criterion: Criterion) -> dict[str, Any]:
    """A multi-choice criterion's scale as rubric files record it, for ``Rubric.from_dict``.

    ``scale_type``, ``options`` (each option's ``label``, ``value`` and ``na``) and, when set,
    ``aggregation``. Empty for a binary criterion, whose entry has none of these keys.
    """
    if criterion.options is None:
        return {}
    data: dict[str, Any] = {
        "scale_type": criterion.scale_type,
        "options": [
            {"label": opt.label, "value": opt.value, "na": opt.na} for opt in criterion.options
        ],
    }
    if criterion.aggregation is not None:
        data["aggregation"] = criterion.aggregation
    return data


def _image_reference(value: Any) -> str | None:
    """The path of a dataset file's media object, else ``None``.

    A media object is a JSON object that is either ``{"image": "<path>"}``, an image, with
    ``"image"`` its only key and a string value; or ``{"media": "<path>"}``, audio, video or
    a PDF, optionally with ``"media_type": "<type>"``, both strings and no other key.
    """
    if isinstance(value, dict):
        if len(value) == 1 and isinstance(value.get("image"), str):
            return value["image"]
        if (
            isinstance(value.get("media"), str)
            and set(value) <= {"media", "media_type"}
            and isinstance(value.get("media_type", ""), str)
        ):
            return value["media"]
    return None


def _image_from_reference(
    reference: str, base_dir: str | Path | None, where: str, media_type: str | None = None
) -> Image:
    """The media a dataset file's ``{"image": reference}`` or ``{"media": reference}`` names
    (the latter with its ``media_type``, when the file gives one), reading no file.

    A relative path (written with ``/``) is resolved against ``base_dir``, or the current
    working directory when it is None (``Image`` makes the path absolute); an absolute one
    is kept. Only a relative path consults the working directory, and only here, so a
    dataset without one never does.

    Raises:
        ValueError: If ``reference`` is empty.
    """
    if not reference:
        raise ValueError(f"{where}: an image object's path must not be empty")
    path = Path(reference)
    if path.is_absolute() or base_dir is None:
        return Image(path, media_type)
    return Image(Path(base_dir) / path, media_type)


def _content_from_json(value: Any, base_dir: str | Path | None, where: str) -> Any:
    """A dataset file's value for a submission, prompt or reference submission, as content.

    A string is text, returned as it is. An image object (``{"image": "<path>"}``, the only
    key) is an ``Image`` of that path (``_image_from_reference``). An array whose every
    element is a string or an image object is a document, returned as a list of its parts
    in order. Any other value is returned unchanged, so a file that loaded before images
    existed still loads, and is graded as it was then (see ``RubricDataset.from_json``).
    """
    reference = _image_reference(value)
    if reference is not None:
        return _image_from_reference(reference, base_dir, where, value.get("media_type"))
    if isinstance(value, list) and all(
        isinstance(part, str) or _image_reference(part) is not None for part in value
    ):
        return [_content_from_json(part, base_dir, where) for part in value]
    return value


def _content_to_json(value: Any, write_image: Callable[[Image, str], str], where: str) -> Any:
    """``value`` in the form a dataset file holds it: each ``Image`` as ``{"image": path}``.

    ``write_image(image, where)`` gives the path an image is written as. A sequence (other
    than text or bytes) becomes a list of its converted parts; any other value is returned
    unchanged, so text is written exactly as before images existed.
    """
    if isinstance(value, Image):
        if value._kind_hint == "image":
            return {"image": write_image(value, where)}
        # Audio, video or a PDF: its media type is written when it was given, since the
        # path's extension may not say it.
        media: dict[str, str] = {"media": write_image(value, where)}
        if value._declared is not None:
            media["media_type"] = value._declared
        return media
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_content_to_json(part, write_image, where) for part in value]
    return value


def _image_path_writer(base_dir: str | Path | None) -> Callable[[Image, str], str]:
    """How ``RubricDataset.to_json`` writes an image: the POSIX path of its file.

    The path is relative to ``base_dir`` when the file is inside it (compared as written,
    without resolving symlinks or ``..``), else absolute; with no ``base_dir`` it is always
    absolute. An image held as bytes has no path to write and raises ``ValueError``.
    """
    base = None if base_dir is None else Path(base_dir).absolute()

    def write(image: Image, where: str) -> str:
        path = image.path
        if path is None:
            raise ValueError(
                f"{where} holds an image given as bytes ({image!r}), which to_json cannot "
                "write: a dataset file refers to images by path. Save the dataset with "
                "to_file(path), which writes such images beside the file, or build the "
                "Image from a file path."
            )
        if base is not None and path.is_relative_to(base):
            return path.relative_to(base).as_posix()
        return path.as_posix()

    return write


def _dataset_has_images(dataset: RubricDataset) -> bool:
    """Whether any submission, prompt or reference submission in ``dataset`` holds an image.

    The dataset's own prompt and reference submission count, as do every item's. Nothing is
    read: an ``Image`` is recognized by its type alone. A value that is not content (a
    ``{thinking, output}`` dict submission, or a JSON value a dataset file kept as it was)
    holds no image, so it never counts and never stops an ``EvalRunner`` run: such an
    item fails alone, when it is graded.
    """
    contents = [dataset.prompt, dataset.reference_submission]
    for item in dataset.items:
        contents.extend((item.submission, item.prompt, item.reference_submission))
    return any(
        content is not None and _is_content(content) and _has_images(content)
        for content in contents
    )


def _takes_base_dir(from_json: Callable[..., Any]) -> bool:
    """Whether ``from_json`` (a ``RubricDataset`` class's, bound) can be passed
    ``base_dir=``: it has a ``base_dir`` parameter that can be passed by keyword, or takes
    ``**kwargs``. A signature that cannot be read is taken to accept it, as ours does."""
    try:
        parameters = inspect.signature(from_json).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        or (
            parameter.name == "base_dir"
            and parameter.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        for parameter in parameters
    )


@dataclass
class DataItem:
    """A single item to be graded, optionally with ground truth verdicts.

    Attributes:
        submission: The content to be evaluated (``Content``): plain text (or a
            JSON-serialized string for structured data, e.g. dialogues), an ``Image``, or a
            document, a list of text and images read in order.
        description: A brief description of this item (e.g., "High quality response").
        ground_truth: Optional list of ground truth values, one per criterion.
            - For binary criteria: CriterionVerdict (MET, UNMET, CANNOT_ASSESS)
            - For multi-choice criteria: str (option label)
            Used for computing evaluation metrics against LLM predictions.
        rubric: Optional per-item rubric. If provided, this rubric is used for grading
            instead of the dataset-level rubric. Useful for datasets where each item
            has unique evaluation criteria (e.g., ResearcherBench). It replaces the
            dataset-level rubric entirely, guidelines included: this rubric carries its
            own ``guidelines`` (possibly none) and never inherits the dataset-level ones.
        reference_submission: Optional exemplar response for grading context
            (``Content``, as ``submission``). When present, helps calibrate the grader's
            expectations. Item-level takes precedence over dataset-level reference.
        prompt: Optional per-item prompt (``Content``, as ``submission``). If provided,
            overrides the dataset-level prompt for this item.
        ground_truth_reasons: Optional written reasons for the ground truth, one per
            criterion and aligned index-for-index with ``ground_truth``, which must then be
            set. A ``None`` entry means that criterion's ground truth has no written reason.
            A few-shot example drawn from this item shows its reason for the criterion when
            ``FewShotConfig.include_reason`` is True.

    Example:
        >>> # Binary criteria only
        >>> item = DataItem(
        ...     submission="The Industrial Revolution began in Britain around 1760...",
        ...     description="Excellent essay covering all criteria",
        ...     ground_truth=[CriterionVerdict.MET, CriterionVerdict.MET, CriterionVerdict.UNMET]
        ... )
        >>> # Mixed binary and multi-choice
        >>> item = DataItem(
        ...     submission="The assistant responded helpfully...",
        ...     description="Good dialogue",
        ...     ground_truth=[CriterionVerdict.MET, "Very satisfied", "Yes - reasonable"]
        ... )
        >>> # With written reasons for the ground truth (None where there is none)
        >>> item = DataItem(
        ...     submission="The Industrial Revolution began in Britain around 1760...",
        ...     description="Excellent essay",
        ...     ground_truth=[CriterionVerdict.MET, CriterionVerdict.UNMET],
        ...     ground_truth_reasons=["Dates the start and names Britain.", None],
        ... )
        >>> # With per-item rubric
        >>> from autorubric import Rubric, Criterion
        >>> item = DataItem(
        ...     submission="Response to a specific question...",
        ...     description="Question-specific grading",
        ...     rubric=Rubric([Criterion(name="Relevance", weight=1.0, requirement="...")])
        ... )
    """

    submission: Content
    description: str
    ground_truth: list[CriterionVerdict | str] | None = None
    rubric: Rubric | None = None
    reference_submission: Content | None = None
    prompt: Content | None = None
    ground_truth_reasons: list[str | None] | None = None

    def __post_init__(self) -> None:
        """Validate ground truth values, their reasons, and rubric consistency."""
        if self.ground_truth is not None:
            for v in self.ground_truth:
                if not isinstance(v, (CriterionVerdict, str)):
                    raise ValueError(
                        f"Ground truth values must be CriterionVerdict or str, "
                        f"got {type(v).__name__}"
                    )
            # Validate ground_truth length against per-item rubric if present
            if self.rubric is not None and len(self.ground_truth) != len(self.rubric.rubric):
                raise ValueError(
                    f"Ground truth has {len(self.ground_truth)} values, "
                    f"but item rubric has {len(self.rubric.rubric)} criteria"
                )
        if self.ground_truth_reasons is not None:
            # Reasons align index-for-index with ground_truth, so they are checked against it
            # (and, through it, against the rubric)
            if not isinstance(self.ground_truth_reasons, list):
                raise ValueError(
                    f"Ground truth reasons must be a list, "
                    f"got {type(self.ground_truth_reasons).__name__}"
                )
            if self.ground_truth is None:
                raise ValueError(
                    "Ground truth reasons require ground truth, but ground_truth is None"
                )
            if len(self.ground_truth_reasons) != len(self.ground_truth):
                raise ValueError(
                    f"Ground truth reasons have {len(self.ground_truth_reasons)} values, "
                    f"but ground truth has {len(self.ground_truth)} values"
                )
            for r in self.ground_truth_reasons:
                if r is not None and not isinstance(r, str):
                    raise ValueError(
                        f"Ground truth reasons must be str or None, got {type(r).__name__}"
                    )


@dataclass
class RubricDataset:
    """A collection of DataItems tied to a specific prompt and rubric.

    The RubricDataset encapsulates:
    - The prompt that generated the responses
    - The rubric used for evaluation (global or per-item)
    - A collection of DataItems with optional ground truth labels

    This is useful for:
    - Evaluating LLM grader accuracy against human judgments
    - Training reward models with labeled data
    - Benchmarking different grading strategies

    Attributes:
        prompt: Optional global prompt/question that items are responses to
            (``Content``: text, an ``Image``, or a document). Can be None if all items have
            their own prompts.
        rubric: Optional global Rubric used to evaluate items. Can be None if all
            items have their own rubrics.
        items: List of DataItem instances to evaluate.
        name: Optional name for the dataset (e.g., "essay-grading-v1").
        reference_submission: Optional global exemplar response for grading context
            (``Content``). When present, provides calibration for the grader. Item-level reference
            takes precedence over this dataset-level reference.

    Example:
        >>> from autorubric import Rubric, Criterion, CriterionVerdict
        >>> rubric = Rubric([
        ...     Criterion(name="Accuracy", weight=10.0, requirement="Factually correct"),
        ...     Criterion(name="Clarity", weight=5.0, requirement="Clear and concise"),
        ... ])
        >>> dataset = RubricDataset(
        ...     prompt="Explain photosynthesis",
        ...     rubric=rubric,
        ... )
        >>> dataset.add_item(
        ...     submission="Photosynthesis is the process...",
        ...     description="Good response",
        ...     ground_truth=[CriterionVerdict.MET, CriterionVerdict.MET]
        ... )
    """

    prompt: Content | None = None
    rubric: Rubric | None = None
    items: list[DataItem] = field(default_factory=list)
    name: str | None = None
    reference_submission: Content | None = None

    def __post_init__(self) -> None:
        """Validate dataset consistency."""
        for i, item in enumerate(self.items):
            # Validate prompt availability
            if item.prompt is None and self.prompt is None:
                raise ValueError(f"Item {i} has no prompt and dataset has no global prompt")
            effective_rubric = self.get_item_rubric(i)
            if item.ground_truth is not None and len(item.ground_truth) != len(
                effective_rubric.rubric
            ):
                raise ValueError(
                    f"Item {i} has {len(item.ground_truth)} ground truth values, "
                    f"but rubric has {len(effective_rubric.rubric)} criteria"
                )

    def get_item_rubric(self, idx: int) -> Rubric:
        """Get the effective rubric for an item (per-item or global fallback).

        Args:
            idx: Index of the item.

        Returns:
            The item's rubric if set, otherwise the dataset's global rubric.

        Raises:
            ValueError: If neither item nor dataset has a rubric.
        """
        item = self.items[idx]
        if item.rubric is not None:
            return item.rubric
        if self.rubric is not None:
            return self.rubric
        raise ValueError(f"Item {idx} has no rubric and dataset has no global rubric")

    def get_item_reference_submission(self, idx: int) -> Content | None:
        """Get the effective reference submission for an item.

        Item-level reference takes precedence over dataset-level reference.

        Args:
            idx: Index of the item.

        Returns:
            The item's reference_submission if set, otherwise the dataset's
            global reference_submission. May be None if neither is set.
        """
        item = self.items[idx]
        if item.reference_submission is not None:
            return item.reference_submission
        return self.reference_submission

    def get_item_prompt(self, idx: int) -> Content:
        """Get the effective prompt for an item (per-item or global fallback).

        Args:
            idx: Index of the item.

        Returns:
            The item's prompt if set, otherwise the dataset's global prompt.

        Raises:
            ValueError: If neither item nor dataset has a prompt.
        """
        item = self.items[idx]
        if item.prompt is not None:
            return item.prompt
        if self.prompt is not None:
            return self.prompt
        raise ValueError(f"Item {idx} has no prompt and dataset has no global prompt")

    @property
    def criterion_names(self) -> list[str]:
        """Get criterion names from global rubric.

        Raises:
            ValueError: If no global rubric is set.
        """
        if self.rubric is None:
            raise ValueError(
                "Cannot access criterion_names: no global rubric set. "
                "Use get_item_rubric(idx) for per-item rubrics."
            )
        return [c.name or f"C{i + 1}" for i, c in enumerate(self.rubric.rubric)]

    @property
    def num_criteria(self) -> int:
        """Number of criteria in the global rubric.

        Raises:
            ValueError: If no global rubric is set.
        """
        if self.rubric is None:
            raise ValueError(
                "Cannot access num_criteria: no global rubric set. "
                "Use get_item_rubric(idx) for per-item rubrics."
            )
        return len(self.rubric.rubric)

    @property
    def total_positive_weight(self) -> float:
        """Sum of all positive criterion weights in global rubric.

        Raises:
            ValueError: If no global rubric is set.
        """
        if self.rubric is None:
            raise ValueError(
                "Cannot access total_positive_weight: no global rubric set. "
                "Use get_item_rubric(idx) for per-item rubrics."
            )
        return sum(c.weight for c in self.rubric.rubric if c.weight > 0)

    def compute_weighted_score(
        self,
        verdicts: list[CriterionVerdict | str],
        normalize: bool = True,
        rubric: Rubric | None = None,
    ) -> float | None:
        """Compute weighted score from verdicts (binary or multi-choice).

        Args:
            verdicts: List of verdict values, one per criterion.
                - For binary criteria: CriterionVerdict (MET=1.0, UNMET=0.0)
                - For multi-choice criteria: str (option label, resolved to value)
            normalize: If True, normalize score to [0, 1]. If False, return raw sum.
            rubric: Optional rubric to use for scoring. If None, uses global rubric.

        Returns:
            Weighted score based on criterion weights and verdicts, or ``None`` when
            every verdict abstains (CANNOT_ASSESS or an NA option), leaving nothing to
            score.

        Raises:
            ValueError: If a multi-choice label doesn't match any option, or if
                rubric is None and no global rubric is set.
        """
        effective_rubric = rubric if rubric is not None else self.rubric
        if effective_rubric is None:
            raise ValueError("Cannot compute score: no rubric provided and no global rubric set")
        # Delegate to the rubric's unified scorer. The default
        # cannot_assess_strategy=SKIP matches this method's historical behavior
        # (CANNOT_ASSESS / NA excluded from numerator and denominator), and routes
        # through the shared score_reports core so all scoring paths agree.
        return effective_rubric.compute_score(verdicts, normalize=normalize)

    def add_item(
        self,
        submission: Content,
        description: str,
        ground_truth: list[CriterionVerdict | str] | None = None,
        rubric: Rubric | None = None,
        reference_submission: Content | None = None,
        prompt: Content | None = None,
        *,
        ground_truth_reasons: list[str | None] | None = None,
    ) -> None:
        """Add a new item to the dataset.

        Args:
            submission: The content to be evaluated.
            description: A brief description of this item.
            ground_truth: Optional list of ground truth values.
                - For binary criteria: CriterionVerdict (MET, UNMET, CANNOT_ASSESS)
                - For multi-choice criteria: str (option label)
            rubric: Optional per-item rubric. If None, uses global rubric.
            reference_submission: Optional exemplar response for grading context.
            prompt: Optional per-item prompt. If None, uses global prompt.
            ground_truth_reasons: Optional written reasons for the ground truth, one per
                criterion and aligned with ``ground_truth`` (which must then be given); a
                ``None`` entry means that criterion has no written reason. Few-shot
                examples show them when ``FewShotConfig.include_reason`` is True.

        Raises:
            ValueError: If ground_truth length doesn't match effective rubric criteria count,
                or if neither per-item nor global rubric is available, or if neither
                per-item nor global prompt is available, or if ground_truth_reasons is
                not a list of ``str`` or ``None`` entries aligned with ground_truth.
        """
        if prompt is None and self.prompt is None:
            raise ValueError(
                "Cannot add item: no per-item prompt provided and no global prompt set"
            )
        item = DataItem(
            submission=submission,
            description=description,
            ground_truth=ground_truth,
            rubric=rubric,
            reference_submission=reference_submission,
            prompt=prompt,
            ground_truth_reasons=ground_truth_reasons,
        )
        effective_rubric = item.rubric if item.rubric is not None else self.rubric
        if effective_rubric is None:
            raise ValueError(
                "Cannot add item: no per-item rubric provided and no global rubric set"
            )
        if item.ground_truth is not None and len(item.ground_truth) != len(effective_rubric.rubric):
            raise ValueError(
                f"Ground truth has {len(item.ground_truth)} values, "
                f"but rubric has {len(effective_rubric.rubric)} criteria"
            )
        self.items.append(item)

    def __len__(self) -> int:
        """Return number of items in the dataset."""
        return len(self.items)

    def __iter__(self) -> Iterator[DataItem]:
        """Iterate over items in the dataset."""
        return iter(self.items)

    def __getitem__(self, idx: int) -> DataItem:
        """Get item by index."""
        return self.items[idx]

    # =========================================================================
    # Serialization
    # =========================================================================

    def _serialize_rubric(self, rubric: Rubric) -> list[dict[str, Any]] | dict[str, Any]:
        """Serialize a Rubric to the form ``Rubric.from_dict`` reads back.

        A rubric without guidelines is written as a list of criterion dicts, exactly as
        before guidelines existed, so such files round-trip byte-identically. A rubric with
        guidelines is written as ``{"guidelines": ..., "criteria": [...]}``.
        """
        rubric_data = []
        for c in rubric.rubric:
            criterion_data: dict[str, Any] = {
                "name": c.name,
                "weight": c.weight,
                "requirement": c.requirement,
                **_criterion_scale_data(c),
            }
            rubric_data.append(criterion_data)
        if rubric.guidelines is None:
            return rubric_data
        return {"guidelines": rubric.guidelines, "criteria": rubric_data}

    def to_json(self, indent: int | None = 2, *, base_dir: str | Path | None = None) -> str:
        """Serialize the dataset to a JSON string.

        A submission, prompt or reference submission is written as ``from_json`` reads it:
        text as a string, an ``Image`` as ``{"image": "<path>"}`` and a document as an
        array of both. An image's path is written with ``/``, relative to ``base_dir`` when
        its file is inside that directory (compared as written: symlinks and ``..`` are not
        resolved), else absolute; with no ``base_dir`` it is always absolute. No image file
        is read. A dataset without images is written exactly as before images existed.

        Args:
            indent: Number of spaces for indentation. None for compact output.
            base_dir: The directory image paths are written relative to, normally that of
                the file the JSON is saved in (``to_file`` passes it).

        Returns:
            JSON string representation of the dataset.

        Raises:
            ValueError: If an image is held as bytes, which has no path to write; the
                message names the item and field. ``to_file`` saves such images.
        """
        return self._to_json(indent, _image_path_writer(base_dir))

    def _to_json(self, indent: int | None, write_image: Callable[[Image, str], str]) -> str:
        """``to_json``, writing each image as the path ``write_image(image, where)`` gives
        (``where`` names the item and field, for messages)."""
        data: dict[str, Any] = {}
        if self.name is not None:
            data["name"] = self.name
        if self.prompt is not None:
            data["prompt"] = _content_to_json(self.prompt, write_image, "The dataset prompt")

        # Serialize global rubric (can be None)
        if self.rubric is not None:
            data["rubric"] = self._serialize_rubric(self.rubric)
        else:
            data["rubric"] = None

        # Serialize global reference_submission if present
        if self.reference_submission is not None:
            data["reference_submission"] = _content_to_json(
                self.reference_submission, write_image, "The dataset reference_submission"
            )

        # Serialize items with ground truth and per-item rubrics
        items_data = []
        for i, item in enumerate(self.items):
            item_data: dict[str, Any] = {
                "submission": _content_to_json(
                    item.submission, write_image, f"Item {i} submission"
                ),
                "description": item.description,
            }
            if item.ground_truth is not None:
                # Serialize ground truth: CriterionVerdict -> str, str stays str
                gt_values = []
                for v in item.ground_truth:
                    if isinstance(v, CriterionVerdict):
                        gt_values.append(v.value)
                    else:
                        gt_values.append(v)  # Already a string (option label)
                item_data["ground_truth"] = gt_values
            else:
                item_data["ground_truth"] = None
            # Serialize ground truth reasons if present (an item without them is written
            # exactly as before they existed)
            if item.ground_truth_reasons is not None:
                item_data["ground_truth_reasons"] = item.ground_truth_reasons
            # Serialize per-item rubric if present
            if item.rubric is not None:
                item_data["rubric"] = self._serialize_rubric(item.rubric)
            # Serialize per-item reference_submission if present
            if item.reference_submission is not None:
                item_data["reference_submission"] = _content_to_json(
                    item.reference_submission, write_image, f"Item {i} reference_submission"
                )
            # Serialize per-item prompt if present
            if item.prompt is not None:
                item_data["prompt"] = _content_to_json(item.prompt, write_image, f"Item {i} prompt")
            items_data.append(item_data)
        data["items"] = items_data

        return json.dumps(data, indent=indent)

    def to_file(self, path: str | Path) -> None:
        """Save dataset to a JSON file.

        Image paths are written relative to the file's directory when inside it, else
        absolute (``to_json`` with ``base_dir`` set to that directory), so ``from_file``
        still finds the images inside the directory after the directory is moved. An
        image held as bytes is saved beside the file as ``<stem>_images/<digest>.<ext>``
        (``<stem>`` the file name without its suffix, ``<digest>`` the image's SHA-256,
        ``<ext>`` one of ``png``, ``jpg``, ``gif`` and ``webp``), written only when no such
        file exists yet, and referred to by that relative path. The JSON file is written
        last. A dataset without images is written by ``self.to_json()``, as before images
        existed, so a subclass's ``to_json`` still writes it.

        Args:
            path: Path to write the JSON file.
        """
        path = Path(path)
        if not _dataset_has_images(self):
            path.write_text(self.to_json(), encoding="utf-8")
            return
        base_dir = path.parent
        write_path = _image_path_writer(base_dir)
        images_dir = f"{path.stem}_images"
        pending: dict[Path, bytes] = {}

        def write_image(image: Image, where: str) -> str:
            if image.path is not None:
                return write_path(image, where)
            name = f"{images_dir}/{image.digest}.{_media_extension(image.media_type)}"
            pending[base_dir / name] = image.read_bytes()
            return name

        text = self._to_json(2, write_image)
        for image_path, data in pending.items():
            if not image_path.exists():
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(data)
        path.write_text(text, encoding="utf-8")

    @classmethod
    def from_json(cls, json_string: str, *, base_dir: str | Path | None = None) -> RubricDataset:
        """Deserialize a dataset from a JSON string.

        A submission, prompt or reference submission (of an item or of the dataset) is read
        as content: a string is text; an image object, ``{"image": "<path>"}`` with
        ``"image"`` its only key and a string value, is an ``Image``; an array whose every
        element is a string or an image object is a document, read as a list of its parts.
        Any other value is kept as it is, so every file that loaded before images existed
        still loads, and is graded as it was then (``Grader.grade``): an object is read as
        the ``{thinking, output}`` form, so one with neither key grades as an empty
        submission, while a number, or an array holding a part that is not content, raises
        when its item is graded. An image path is written with ``/``; a relative one is
        resolved against ``base_dir``, or the current working directory at the time of the
        call when ``base_dir`` is None, and an absolute one is kept; the working directory is
        consulted only for such a relative path (a relative ``base_dir`` included). No
        image file is opened: a missing file fails when its item is graded.

        Args:
            json_string: JSON string representation of the dataset.
            base_dir: The directory relative image paths are resolved against, normally
                that of the file the JSON was read from (``from_file`` passes it).

        Returns:
            RubricDataset instance.

        Raises:
            ValueError: If the JSON is invalid, missing required fields, or if
                an item has no rubric when no global rubric is set, or if an item's
                ``ground_truth_reasons`` do not align with its ``ground_truth``, or if an
                image object's path is empty.
        """
        try:
            data = json.loads(json_string)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON: {e}") from e

        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object, got {type(data).__name__}")

        # Validate required fields
        if "rubric" not in data:
            raise ValueError("Missing required field: 'rubric'")

        # Parse global rubric (can be None/null)
        rubric_data = data["rubric"]
        rubric: Rubric | None = None
        if rubric_data is not None:
            rubric = Rubric.from_dict(rubric_data)

        # Parse items
        items: list[DataItem] = []
        for i, item_data in enumerate(data.get("items", [])):
            if not isinstance(item_data, dict):
                raise ValueError(f"Item {i} must be a dict, got {type(item_data).__name__}")

            submission = _content_from_json(
                item_data.get("submission"), base_dir, f"Item {i} submission"
            )
            description = item_data.get("description")

            if submission is None:
                raise ValueError(f"Item {i} missing required field: 'submission'")
            if description is None:
                raise ValueError(f"Item {i} missing required field: 'description'")

            # Parse per-item rubric if present
            item_rubric_data = item_data.get("rubric")
            item_rubric: Rubric | None = None
            if item_rubric_data is not None:
                item_rubric = Rubric.from_dict(item_rubric_data)

            # Validate that item has access to a rubric
            effective_rubric = item_rubric if item_rubric is not None else rubric
            if effective_rubric is None:
                raise ValueError(f"Item {i} has no rubric and dataset has no global rubric")

            # Parse ground truth against the effective rubric
            ground_truth_raw = item_data.get("ground_truth")
            ground_truth: list[CriterionVerdict | str] | None = None
            if ground_truth_raw is not None:
                ground_truth = []
                for j, v in enumerate(ground_truth_raw):
                    criterion = (
                        effective_rubric.rubric[j] if j < len(effective_rubric.rubric) else None
                    )

                    if criterion is not None and criterion.is_multi_choice:
                        # Multi-choice: keep as string (option label)
                        if not isinstance(v, str):
                            raise ValueError(
                                f"Item {i}, ground_truth[{j}]: multi-choice criterion "
                                f"expects option label string, got {type(v).__name__}"
                            )
                        # Validate that the label names an option, among the options a
                        # judge is shown: the label of the NA option the grader adds to a
                        # criterion without one (CANONICAL_NA_OPTION, which
                        # fill_ground_truth records when a judge chose it) is one too
                        try:
                            criterion.with_guaranteed_na_option().find_option_by_label(v)
                        except ValueError as e:
                            raise ValueError(f"Item {i}, ground_truth[{j}]: {e}") from None
                        ground_truth.append(v)
                    else:
                        # Binary: parse as CriterionVerdict
                        try:
                            ground_truth.append(CriterionVerdict(v))
                        except ValueError:
                            raise ValueError(
                                f"Item {i}, ground_truth[{j}]: invalid verdict '{v}'. "
                                f"Must be 'MET', 'UNMET', or 'CANNOT_ASSESS'."
                            ) from None

            # Parse ground truth reasons if present (DataItem checks them against the
            # ground truth)
            ground_truth_reasons = item_data.get("ground_truth_reasons")
            # Parse per-item reference_submission if present
            item_reference = _content_from_json(
                item_data.get("reference_submission"), base_dir, f"Item {i} reference_submission"
            )
            # Parse per-item prompt if present
            item_prompt = _content_from_json(item_data.get("prompt"), base_dir, f"Item {i} prompt")

            items.append(
                DataItem(
                    submission=submission,
                    description=description,
                    ground_truth=ground_truth,
                    rubric=item_rubric,
                    reference_submission=item_reference,
                    prompt=item_prompt,
                    ground_truth_reasons=ground_truth_reasons,
                )
            )

        return cls(
            prompt=_content_from_json(data.get("prompt"), base_dir, "The dataset prompt"),
            rubric=rubric,
            items=items,
            name=data.get("name"),
            reference_submission=_content_from_json(
                data.get("reference_submission"), base_dir, "The dataset reference_submission"
            ),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> RubricDataset:
        """Load dataset from a JSON file.

        Relative image paths are resolved against the file's directory, not the current
        working directory (``from_json`` with ``base_dir`` set to it). A subclass whose
        ``from_json`` takes no ``base_dir`` (one written before images existed) is called
        as before, ``from_json(text)``, so its relative image paths resolve against the
        working directory.

        Args:
            path: Path to the JSON file.

        Returns:
            RubricDataset instance.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the JSON is invalid.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        text = path.read_text(encoding="utf-8")
        if not _takes_base_dir(cls.from_json):
            return cls.from_json(text)
        return cls.from_json(text, base_dir=path.parent)

    # =========================================================================
    # Dataset Splitting
    # =========================================================================

    def split_train_test(
        self,
        n_train: int,
        *,
        stratify: bool = True,
        seed: int | None = None,
    ) -> tuple[RubricDataset, RubricDataset]:
        """Split dataset into training and test sets.

        The training set can be used to provide few-shot examples for grading,
        while the test set is used for evaluation.

        Args:
            n_train: Exact number of items for training set.
            stratify: If True, stratify by per-criterion verdict distribution.
                This ensures each split has similar proportion of MET/UNMET/CANNOT_ASSESS
                for each criterion position. Requires all items to have ground_truth.
            seed: Random seed for reproducible splits.

        Returns:
            Tuple of (train_dataset, test_dataset).

        Raises:
            ValueError: If n_train is invalid or stratify=True but items lack ground_truth.

        Example:
            >>> dataset = RubricDataset.from_file("data.json")
            >>> train, test = dataset.split_train_test(n_train=100, stratify=True, seed=42)
            >>> print(f"Train: {len(train)}, Test: {len(test)}")
        """
        if n_train < 0:
            raise ValueError(f"n_train must be non-negative, got {n_train}")
        if n_train > len(self.items):
            raise ValueError(f"n_train ({n_train}) exceeds dataset size ({len(self.items)})")

        rng = random.Random(seed)

        if stratify:
            train_items, test_items = self._stratified_split(n_train, rng)
        else:
            indices = list(range(len(self.items)))
            rng.shuffle(indices)
            train_items = [self.items[i] for i in indices[:n_train]]
            test_items = [self.items[i] for i in indices[n_train:]]

        train_dataset = RubricDataset(
            prompt=self.prompt,
            rubric=self.rubric,
            items=train_items,
            name=self.name,
            reference_submission=self.reference_submission,
        )
        test_dataset = RubricDataset(
            prompt=self.prompt,
            rubric=self.rubric,
            items=test_items,
            reference_submission=self.reference_submission,
            name=self.name,
        )

        return train_dataset, test_dataset

    def _stratified_split(
        self,
        n_train: int,
        rng: random.Random,
    ) -> tuple[list[DataItem], list[DataItem]]:
        """Perform stratified split based on verdict signature patterns.

        Groups items by their full verdict signature (e.g., "MET-UNMET-MET" for
        binary criteria, or "MET-Satisfied-Just right" for mixed criteria).

        Args:
            n_train: Number of items for training set.
            rng: Random number generator for reproducibility.

        Returns:
            Tuple of (train_items, test_items).
        """
        from collections import defaultdict

        # Group by verdict signature
        groups: dict[str, list[DataItem]] = defaultdict(list)
        for item in self.items:
            if item.ground_truth is None:
                raise ValueError(
                    "Stratified split requires ground_truth on all items. "
                    "Use stratify=False for items without ground truth."
                )
            # Build signature: CriterionVerdict.value for binary, str for multi-choice
            sig_parts = []
            for v in item.ground_truth:
                if isinstance(v, CriterionVerdict):
                    sig_parts.append(v.value)
                else:
                    sig_parts.append(v)  # Already a string (option label)
            signature = "-".join(sig_parts)
            groups[signature].append(item)

        train_items: list[DataItem] = []
        test_items: list[DataItem] = []
        total_items = len(self.items)

        # Shuffle each group
        for items in groups.values():
            rng.shuffle(items)

        # Allocate proportionally from each group
        remaining_train = n_train
        remaining_total = total_items

        for signature, group_items in groups.items():
            group_size = len(group_items)

            # Calculate how many to take from this group
            # Use proportional allocation with rounding
            if remaining_total > 0:
                n_from_group = round(group_size * remaining_train / remaining_total)
                n_from_group = max(0, min(n_from_group, group_size, remaining_train))
            else:
                n_from_group = 0

            train_items.extend(group_items[:n_from_group])
            test_items.extend(group_items[n_from_group:])

            remaining_train -= n_from_group
            remaining_total -= group_size

        # Final shuffle to mix up the signatures
        rng.shuffle(train_items)
        rng.shuffle(test_items)

        return train_items, test_items
