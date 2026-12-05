"""Decision-model judges: configuration, client, framing and answer mapping.

A *decision model* is a judge that does not generate text. It receives a ``state`` (the
material to judge) and a set of typed questions, and returns, for each question, a
probability distribution over that question's answer space. TypeSafe's Jev is the reference
model; any served endpoint that speaks the same System One protocol
(``POST {api_base}/v1/systemone``) works, for example a self-hosted model.

The transport is the official TypeSafe SDK (``typesafe-sdk``), an optional dependency
installed with ``pip install 'autorubric[typesafe]'``. It is imported only when a client is
built or a question object is created, so ``import autorubric`` and ``DecisionModelConfig``
never need it.

A decision model grades an item with one request for the whole rubric. The helpers below
are pure and synchronous: ``build_state`` builds the shared state (the rubric's guidelines
included), ``build_questions`` poses each criterion of the effective rubric as one question
(id ``question_id(criterion_idx)``), and ``answer_to_report`` turns each answer into a
``CriterionReport`` carrying the answer's ``probabilities`` and the ``selection_confidence``
of the selected outcome.

A submission, query or reference submission may hold images. The state then carries a
deterministic reference to each image, ``<image:{sha256}>`` (``_state_text``), and the
request sends the images as System One assets under those references: ``state_images``
collects them, and ``DecisionModelClient.prepare_assets`` fits each into the envelope the
model accepts (``_fit_for_system_one``), since System One never resizes an image itself.
Which models accept images, and that envelope, come from autorubric's decision-model
registry, ``data/decision_models.json`` (``decision_model_capabilities``), or from the
judge's own ``DecisionModelConfig.capabilities``, which replaces the registry entry
(``_judge_capabilities``); either is read only for a request that would carry images.
"""

from __future__ import annotations

import abc
import asyncio
import contextlib
import functools
import hashlib
import importlib.resources
import io
import json
import logging
import math
import os
import weakref
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, TypeVar, cast, get_args
from urllib.parse import urlsplit

import diskcache
import PIL.Image as pil_image
from PIL import ExifTags, ImageOps
from pydantic import BaseModel

from autorubric.content import Content, Image, _images, _normalize_content
from autorubric.llm import _open_response_cache
from autorubric.prompts import (
    CANNOT_ASSESS_DEFINITION,
    DECISION_MODEL_CRITERION_PREFIX,
    DECISION_MODEL_GUIDELINES_INSTRUCTION,
    DECISION_MODEL_OUTCOMES_INSTRUCTION,
    DECISION_MODEL_REFERENCE_INSTRUCTION,
    DECISION_MODEL_TASK_INSTRUCTION,
    DECISION_MODEL_THINKING_OUTPUT_TASK_INSTRUCTION,
    MET_DEFINITION,
    NEGATIVE_MET_DEFINITION,
    NEGATIVE_UNMET_DEFINITION,
    UNMET_DEFINITION,
)
from autorubric.rate_limit import RateLimitPool
from autorubric.types import (
    Criterion,
    CriterionReport,
    CriterionVerdict,
    MultiChoiceVerdict,
    TokenUsage,
    _as_int,
    _binary_worst_verdict,
)
from autorubric.utils import (
    _has_thinking_output_sections,
    _normalize_guidelines,
    parse_thinking_output,
)

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

    import httpx2
    from typesafe_sdk import (
        Answer,
        AsyncTypeSafeClient,
        Choice,
        JSONContent,
        Noul,
        Question,
        Score,
        SystemOneResponse,
    )
    from typesafe_sdk import Image as AssetImage

logger = logging.getLogger(__name__)

BinaryFraming = Literal["noul", "noul_framed", "choice"]
"""How a binary criterion is posed to a decision model (see ``DecisionModelConfig``)."""

OrdinalFraming = Literal["choice", "score"]
"""How an ordinal multi-choice criterion is posed to a decision model."""

_DEFAULT_PORTS = {"http": 80, "https": 443}


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_SYSTEM_ONE_PATH = "/v1/systemone"
"""The System One endpoint's path, which the SDK appends to the base URL string."""

_DEFAULT_CONNECTIONS = 100
"""Requests a client keeps in flight per event loop when ``max_parallel_requests`` is
``None``: the connections of httpx's default pool, the one the SDK's own HTTP client has."""


def _shown_url(url: str) -> str:
    """``url`` as an error message may show it: never a URL that may hold credentials."""
    if "@" in url:
        return "a URL not repeated here, because it has an '@' and so may hold credentials"
    return repr(url)


def _check_base_url(
    url: str,
    source: str,
    *,
    path: str = _SYSTEM_ONE_PATH,
    http: ModuleType | None = None,
    example: str = "https://api.typesafe.ai",
    key_hint: str = "DecisionModelConfig.api_key or the TYPESAFE_API_KEY environment variable",
) -> None:
    """Raise ``ValueError`` unless every request can use ``url`` as its base URL.

    The defaults are those of a TypeSafe System One client, described below. A client of
    another API passes its endpoint ``path``, the HTTP library that sends its requests
    (``http``: ``httpx``, which has the same ``URL`` and ``InvalidURL``), an ``example`` URL
    and where its API key is set (``key_hint``).

    The SDK appends the endpoint path to the URL string, and its HTTP stack, ``httpx2``,
    parses the result on every request. Parsing it here once, with ``httpx2``, turns what
    that parse refuses (control characters, a host that is not a valid internationalized
    domain name or IPv4 address, a malformed port) into a construction error. The rest are
    URLs ``httpx2`` parses but no request could use:

    - Whitespace, such as a trailing newline or space, which ``httpx2`` refuses (line breaks,
      tabs) or percent-encodes, even in the host (spaces).
    - A URL that is not absolute http(s), which ``httpx2`` refuses only when it sends.
    - Credentials (``user:password@``), which the HTTP layer sends as Basic authentication
      in place of the bearer API key.
    - A query or fragment, even an empty one: the appended path would land in the query, or
      be dropped with the fragment.

    A URL with an ``@`` may hold credentials, so no message repeats it; ``httpx2``'s own
    messages never show credentials.
    """
    if http is None:
        import httpx2 as http

    shown = _shown_url(url)
    if any(char.isspace() for char in url):
        raise ValueError(f"{source} cannot contain whitespace; got {shown}")
    try:
        request_url = http.URL(url + path)
    except http.InvalidURL as exc:
        raise ValueError(f"{source} is not a URL HTTP requests can use: {exc}") from exc
    if request_url.scheme not in _DEFAULT_PORTS or not request_url.host:
        raise ValueError(
            f"{source} must be an absolute http(s) URL such as {example!r}; got {shown}"
        )
    if request_url.userinfo:
        raise ValueError(
            f"{source} cannot contain credentials (user:password@host): the HTTP layer would "
            "send them as Basic authentication in place of the API key. Authenticate with "
            f"api_key instead ({key_hint})."
        )
    if "?" in url or "#" in url:
        raise ValueError(
            f"{source} cannot have a query or fragment ('?' or '#'): requests go to "
            f"{{base URL}}{path}, and a path appended after a query or fragment "
            f"never reaches the endpoint; got {shown}"
        )


_SDK_OWNED_HEADERS = frozenset(
    {
        "accept",
        "authorization",
        "content-encoding",  # on a body the SDK compresses
        "content-type",
        "user-agent",
        "x-typesafe-retry-count",
        "x-typesafe-runtime",
        "x-typesafe-sdk",
    }
)
"""The headers (lowercased) the TypeSafe SDK sets itself on System One requests, replacing
any value given for them: ``Authorization`` carries the bearer API key, and
``X-TypeSafe-Retry-Count`` is set on retries only. ``Content-Encoding`` is set only on a
body the SDK compresses (one of at least 1024 bytes, when zstd is available: Python 3.14 or
``backports.zstd``); a value given for it would be sent on every other body, which is not
encoded. Header names are case-insensitive."""

_IMAGES_HEADER = "TypeSafe-Danger-Zone-Images"
"""The header, sent with the value ``"true"``, that System One requires on every request
carrying an image. The SDK defines no constant for it. autorubric sets it on a request that
carries images, and only on such a request, so a text-only request is exactly what it is
without image support."""


def _check_extra_headers(headers: Mapping[str, str], source: str) -> None:
    """Raise ``ValueError`` for a header no request can carry as given.

    The SDK's HTTP stack checks a header only when it sends it: ``h11``, which writes each
    HTTP/1.1 request, refuses a name that is not a token and a value that is not an ASCII
    string or has a line break or surrounding whitespace (typically a secret read from a
    file with its trailing newline). Refused on every request, after every retry, the error
    would repeat the value into every failed report. So each header is checked here, once,
    with ``h11``. A header the SDK sets itself (``_SDK_OWNED_HEADERS``) is refused too: the
    SDK replaces the value given, so it would never be sent. Header values may be secrets,
    so messages name the header, never its value.
    """
    import h11

    for name, value in headers.items():
        try:
            h11.Request(
                method="POST", target=_SYSTEM_ONE_PATH, headers=[("Host", "h"), (name, value)]
            )
        except (h11.LocalProtocolError, TypeError, UnicodeError):
            raise ValueError(
                f"{source}[{name!r}] is not a header HTTP can send: its name must be a token "
                "(letters, digits or !#$%&'*+-.^_`|~) and its value an ASCII string with no "
                "line breaks or leading or trailing whitespace. The value is not shown."
            ) from None
        lowered = name.lower()
        if lowered == _IMAGES_HEADER.lower():
            raise ValueError(
                f"{source} cannot set {name!r}: autorubric sets that header itself on each "
                "request that carries images, and only on those."
            )
        if lowered == "content-encoding":
            raise ValueError(
                f"{source} cannot set {name!r}: the TypeSafe SDK sets that header on each "
                "request body it compresses, and a value given would be sent on bodies it "
                "does not compress, which are not encoded."
            )
        if lowered in _SDK_OWNED_HEADERS:
            hint = (
                " The API key is sent as the bearer token of the Authorization header: set "
                "it with api_key or the TYPESAFE_API_KEY environment variable."
                if lowered == "authorization"
                else ""
            )
            raise ValueError(
                f"{source} cannot set {name!r}: the TypeSafe SDK sets that header on every "
                f"request, replacing any value given.{hint}"
            )


def _url_host(url: str) -> str:
    """The host of ``url`` as a URL writes it: lowercased, with any non-default port.

    Credentials in the URL are never part of it.
    """
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:  # an IPv6 literal keeps its brackets
        host = f"[{host}]"
    port = parts.port
    if port is not None and port != _DEFAULT_PORTS.get(parts.scheme):
        host = f"{host}:{port}"
    return host


@dataclass
class DecisionModelConfig:
    """Configuration of a decision-model judge.

    A decision model grades an item with **one request for the whole rubric**: the
    submission (with the prompt, a reference submission and rubric guidelines when present)
    is sent once as shared ``state``, and each criterion becomes one typed question. It
    returns probabilities, not text, so its votes carry ``probabilities`` and ``confidence``
    and have no explanation (``reason`` is ``None``).

    Use it wherever a judge config is accepted, e.g.
    ``CriterionGrader(judge_model_config=DecisionModelConfig(model="jev-latest"))`` or
    ``JudgeSpec(DecisionModelConfig(...), "jev")`` in an ensemble.

    The model's name says which API is asked, as a LiteLLM model name does for an LLM:

    - no prefix, or ``typesafe/``: TypeSafe's System One API through the TypeSafe SDK
      (``pip install 'autorubric[typesafe]'``), or an endpoint serving the same API at
      ``api_base``. Key: ``TYPESAFE_API_KEY``.
    - ``openai/``: the OpenAI Decisions API (backed by GPT-6-Luna), named
      ``"openai/gpt-6-luna"``. Key: ``OPENAI_API_KEY``; ``OPENAI_BASE_URL`` replaces the
      default base URL.
    - ``gemini/``: Gemini's Decisions API, e.g. ``"gemini/gemini-decision-1"``. Key:
      ``GEMINI_API_KEY``, then ``GOOGLE_API_KEY``.
    - ``openrouter/``: OpenRouter's Decisions API, e.g.
      ``"openrouter/microsoft/microsoft-decision-1.1"``. Key: ``OPENROUTER_API_KEY``.
    - ``systemone/``: a server that answers plain-JSON System One requests at
      ``{api_base}/v1/systemone``, such as an open model served locally or remotely
      (``examples/system_one_server.py``). ``api_base`` is required; a key is optional.
    - any name with ``backend=``: a model run in this process.

    The four prefixed APIs and ``backend`` need no extra: autorubric sends their requests
    itself. Every field below applies to every provider unless it says otherwise, and
    where a field's description names TypeSafe's SDK, the other clients follow the same
    rule with their own HTTP client. The rubric is posed the same way to each; only the
    wire format differs. Votes, confidence, cascades, mixed panels, the response cache,
    usage and cost work alike.

    Building the grader builds the client (for a TypeSafe model that needs the SDK);
    constructing this config does not. The client's HTTP
    requests honour the environment's TLS and proxy settings (``SSL_CERT_FILE``,
    ``HTTPS_PROXY`` and the like), and settings no HTTP client can be built with (e.g. a CA
    file that does not exist) fail the grader's construction with ``ValueError``. Field names match
    ``LLMConfig`` wherever the concept is the same. Every field after ``model`` is
    keyword-only.

    Few-shot examples (``FewShotConfig``, ``training_data``) apply to LLM judges only and
    are never sent to a decision model; a grader whose only judges are decision models
    rejects them. A decision model's calibration channels are rubric guidelines and, in a
    cascade, the escalation threshold.

    Decision-model answers are not bit-deterministic: repeating an identical request can
    return slightly different probabilities, so a verdict whose probability lies near
    ``decision_threshold`` can change between runs. Enable ``cache_enabled`` to make
    re-runs reproducible: a cached request returns the stored answers, usage included.

    Attributes:
        model: Model name or alias sent with each request, e.g. ``"jev-latest"`` or the
            model id a self-hosted endpoint serves. Required. A TypeSafe model may also be
            named as LiteLLM names an LLM, with its provider first: ``"typesafe/jev-1.14.0"``
            sends ``"jev-1.14.0"``. The prefix is removed before the id is sent, so both
            forms make the same request (and share response-cache entries), and an
            experiment's manifest records the string as given. Any model works for text.
            Sending images needs a model that autorubric's decision-model registry
            (``decision_model_capabilities``) lists as accepting them, such as
            ``"jev-1.14.0"``, or ``capabilities`` saying it does; either is consulted only
            for a request with images. A name starting ``openai/``, ``gemini/``,
            ``openrouter/`` or ``systemone/`` selects that API (see above) and sends what
            follows the prefix; ``"typesafe/openai/x"`` sends ``"openai/x"`` to TypeSafe.
        api_key: API key, sent as a bearer token (Gemini: as ``x-goog-api-key``). ``None``
            (default) reads the provider's environment variable (``TYPESAFE_API_KEY``,
            ``OPENAI_API_KEY``, ``GEMINI_API_KEY`` then ``GOOGLE_API_KEY``,
            ``OPENROUTER_API_KEY``), which a ``.env`` file may set, as for LLM provider
            keys. A ``systemone/`` server needs none, and sends one only when given.
            Surrounding whitespace is stripped, as the SDK strips it, so
            a key read with its trailing newline works. Building a client without either,
            or with a key the SDK rejects (anything but printable ASCII without
            whitespace), raises ``ValueError``, so a grader fails at construction rather
            than abstaining on every item. No message repeats the key, and it is never
            recorded.
        api_base: Base URL of the endpoint. For TypeSafe and ``systemone/`` models requests
            go to ``{api_base}/v1/systemone``; for the other APIs to ``{api_base}/decisions``
            (defaults ``https://api.openai.com/v1``,
            ``https://generativelanguage.googleapis.com/v1beta`` and
            ``https://openrouter.ai/api/alpha``). ``None`` (default) reads
            ``TYPESAFE_BASE_URL`` for a TypeSafe model (surrounding whitespace stripped),
            then falls back to TypeSafe's API, ``https://api.typesafe.ai``; ``openai/``
            reads ``OPENAI_BASE_URL``; ``systemone/`` has no default and requires it.
            The URL is resolved and checked once, when a client
            (and so the grader) is built: the request URL is parsed with the SDK's HTTP
            stack, which refuses, e.g., a host that is not a valid internationalized domain
            name, and the URL must be absolute http(s), with no whitespace (a trailing
            newline included), query or fragment (the path is appended to the URL) and no
            credentials (they would replace the bearer ``api_key``). Anything else raises
            ``ValueError``, never repeating a URL that holds an ``@``, so a base URL no
            request could use fails when the grader is built. The resolved URL is part of
            the response cache key, and its host (with any non-default port) names the
            rate-limit bucket. The URL is not a secret: a failed
            request's error, recorded in the reports it fails, shows it with its path, as
            the SDK's logs do. Only its host goes into an experiment's manifest.
        timeout: Per-request timeout in seconds, applied to each HTTP operation, as in
            ``LLMConfig``. It also sets the retry budget (see ``max_retries``). A request's
            wait for its turn (see ``max_parallel_requests``) is not timed.
        max_retries: Total attempts per request, including the first, as in ``LLMConfig``
            (which stops after that many attempts). Rate limits (429), request timeouts
            (408), server errors (5xx), connection failures and timeouts are retried with
            exponential backoff, honouring the endpoint's ``Retry-After``. Retries stay
            within a budget, counted from the first attempt, of ``max_retries * (timeout +
            b)`` seconds, where ``b`` is the SDK's longest backoff wait (5 s): room for
            every attempt's full timeout and a backoff wait before each, so backoff
            retries are never cut short. A retry whose wait would end past the budget is
            not made, and the request fails with its last error (its criteria abstain), so
            a ``Retry-After`` beyond the budget fails the request at once instead of
            stalling the run, much as ``LLMConfig`` caps each wait at ``retry_max_wait``.
            An integer >= 1; numpy integers are accepted and kept as a plain ``int``, a
            ``bool`` or a float is refused.
        max_parallel_requests: Maximum concurrent requests to the endpoint, as in
            ``LLMConfig``. The limit is shared by every decision-model config whose resolved
            base URL has the same host, whatever its model name; the strictest limit wins.
            The limit applies within one event loop; each ``asyncio.run`` call has its own.
            ``None`` (default) sets no shared limit: the judge then keeps at most 100
            requests in flight per event loop, one per connection of its HTTP client (the
            size of the SDK's default pool). A limit sizes the pool instead, so one above
            100 is honoured. A request waits for its turn before it is sent, so the wait,
            however long, counts against neither ``timeout`` nor the retry budget: those
            measure the endpoint. ``None`` or an integer >= 1; numpy integers are accepted
            and kept as a plain ``int``, a ``bool`` or a float is refused.
        cache_enabled: Cache responses on disk, as in ``LLMConfig``. There is one entry per
            request, keyed by the model, the resolved base URL, the state and the questions,
            plus, for a request carrying images, their asset references (each image's
            SHA-256, as given, not as fitted), and the ``judge_id`` of any judge other than
            a lone ``judge_model_config`` judge, so that judges of one decision model keep
            their own answers. A hit returns the stored response, usage included, without a
            request. Failed requests are never cached.
        cache_dir: Directory of the response cache. It is the same store that LLM judges
            use when their ``cache_dir`` matches.
        cache_ttl: Lifetime of a cache entry in seconds; ``None`` (default) never expires.
        extra_headers: Additional HTTP headers sent with every request, header names to
            values, both strings. Building a client checks each header with the HTTP/1.1
            layer's own rule (``h11``): a name that is not a token (letters, digits and
            ``!#$%&'*+-.^_`|~``), or a value that is not an ASCII string or has a line
            break or surrounding whitespace, such as a secret read from a file with its
            trailing newline, raises ``ValueError`` naming the header but never its value:
            the HTTP layer would refuse it on every request. Unlike ``LLMConfig``, a few
            headers cannot be set: the TypeSafe SDK sets ``Authorization`` (the bearer
            ``api_key``), ``Accept``, ``Content-Type``, ``User-Agent``, ``X-TypeSafe-SDK``,
            ``X-TypeSafe-Runtime`` and ``X-TypeSafe-Retry-Count`` itself on every request,
            replacing any value given, so naming one of them, in any letter case, raises
            ``ValueError`` too. So does ``TypeSafe-Danger-Zone-Images``, which autorubric
            sets itself on each request that carries images, and only on those. The other
            clients refuse the headers they set themselves: ``Content-Type`` and the one
            carrying the key (``Authorization``, or ``x-goog-api-key`` for Gemini).
        binary_framing: How a binary criterion is posed. The criterion's ``requirement`` is
            always sent verbatim; only the structure around it differs.

            - ``"noul_framed"`` (default): a yes/no question. The requirement is wrapped in
              a fixed sentence asking whether the submission satisfies it, and the yes and
              no outcomes carry the same MET/UNMET definitions as the LLM judge's system
              prompt (the negative-criterion definitions for negative weights). P(MET) is
              compared with ``decision_threshold``. The fixed text adapts to the state: a
              structured submission is judged by its output, with the thinking as context
              only, and a reference submission comes with the LLM judge's rule for using
              it (calibrate expectations, judge the submission on its own merits).
            - ``"noul"``: a yes/no question whose instructions are the bare requirement,
              with no wrapper and no definitions. Thresholded like ``"noul_framed"``. It
              sees the input, reference and thinking only through the state.
            - ``"choice"``: a choice among ``MET``, ``UNMET`` and ``CANNOT_ASSESS`` with the
              same definitions and fixed text as ``"noul_framed"``; the selected option is
              the verdict. This is the only binary framing that can abstain.
        ordinal_framing: How an ordinal multi-choice criterion is posed. The requirement is
            the bare instructions and option labels are always sent verbatim, in the
            rubric's order. Nominal criteria are always posed as ``"choice"``. Option
            shuffling (``CriterionGrader(shuffle_options=...)``) does not apply to decision
            models.

            - ``"choice"`` (default): a choice over the option labels, the NA option
              included; the selected option is the verdict. It needs unique labels (they
              are the choice keys) and at most 255 options.
            - ``"score"``: an ordered scale over the non-NA options, which needs 2 to 10 of
              them (2 to 255 for a ``gemini/`` model).
              The expected level ``s`` is snapped to level ``round(s)``, clamped to
              the scale; ``round`` is Python's, half to even, so a level exactly halfway
              between two snaps to the even one (0.5 to 0, 1.5 to 2), whatever the
              criterion's weight sign. The NA option is not among the levels offered, so a
              Score-framed criterion cannot abstain.

            A criterion its framing cannot express is left out of the item's request and
            fails alone, as a ``parse`` error; the other criteria are still asked. So does
            a choice with an option label over 128 characters for a ``gemini/`` model. A
            rubric with more criteria than the API takes in one request (400 for OpenAI,
            1000 for Gemini) sends nothing, and the item fails.
        decision_threshold: Cut on P(MET) for the Noul framings, in [0, 1]. Above it the
            verdict is MET, below it UNMET; at exactly the threshold the verdict is the
            worst case for the criterion's weight sign, the same tie rule as ensemble
            aggregation. Choice and Score answers ignore it. It is not part of the cache
            key: changing it re-reads cached answers instead of asking again.
        input_cost_per_token: Price in USD per input token, e.g. ``0.042e-6``. When set, a
            request's cost is its input tokens times this price, for every provider.
            ``None`` (default) leaves the cost to the provider's own source: OpenRouter
            reports each request's cost, and OpenAI and Gemini requests are priced from
            LiteLLM's price map (the model's Decisions prices, cached tokens at their own
            rates). A TypeSafe, ``systemone/`` or ``backend`` model has no such source, so
            its cost is then unknown and it contributes nothing to a report's
            ``completion_cost``: set the price whenever cost matters.
        capabilities: What the model accepts, declared on the config: an entry of the same
            shape as one in autorubric's decision-model registry
            (``decision_model_capabilities``), e.g. ``{"provider": "acme", "images": True,
            "image_formats": ["png", "jpeg"], "min_side_px": 280, "max_side_px": 1568,
            "max_image_bytes": 16777216, "max_request_bytes": 33554432}``, or
            ``{"provider": "acme", "images": False}``. When set it replaces the registry
            entry for this judge entirely, for a model the registry lists and one it does
            not, so a model the installed package does not list can be sent images without
            editing the package. ``None`` (default) uses the registry. Checked here by the
            rules a registry entry follows (``_checked_capabilities``), so a malformed entry
            raises ``ValueError`` naming this field; stored as a plain ``dict`` copy
            (``image_formats`` as a list), so the config still pickles and compares. Like
            the registry, it is read only for a request that would carry images: images
            are fitted into its limits, and those limits are part of such a request's cache
            key. An experiment's manifest records it when set. The image limits are
            optional (one left out is not enforced), and the flags ``"audio"``, ``"video"``
            and ``"pdf"`` say which other media the model takes (default ``False``).
        backend: A model run in this process, as a callable
            ``backend(state, questions, *, assets=None)`` returning (or, as a coroutine
            function, resolving to) ``{"answers": {...}, "usage": {"input_tokens": ...,
            "output_tokens": ...}}`` in the System One schema. ``questions`` maps each
            question id to ``{"type": "noul" | "choice" | "score", "instructions": ...,
            "criteria": ...}``; ``assets`` is passed only for a submission holding media,
            mapping each reference in the state (``<image:{sha256}>``) to ``{"type",
            "format", "data_base64"}``. ``model`` is then a label: it names the judge in
            the manifest and the cache key, so with ``cache_enabled``
            two different backends need different ``model`` names. One call runs at a time unless
            ``max_parallel_requests`` says otherwise. It cannot be combined with
            ``api_base``, ``api_key``, ``extra_headers`` or a provider prefix, and it is
            not part of the config's equality or its manifest entry.

    Examples:
        >>> jev = DecisionModelConfig(model="jev-latest", cache_enabled=True)
        >>> self_hosted = DecisionModelConfig(
        ...     model="my-org/rubric-dm-7b",
        ...     api_base="https://xyz.endpoints.huggingface.cloud",
        ...     api_key="hf_...",
        ... )
        >>> luna = DecisionModelConfig(model="openai/gpt-6-luna")
        >>> gemini = DecisionModelConfig(model="gemini/gemini-decision-1")
        >>> microsoft = DecisionModelConfig(model="openrouter/microsoft/microsoft-decision-1.1")
        >>> served = DecisionModelConfig(
        ...     model="systemone/LiquidAI/d1-omni-600M", api_base="http://localhost:8000"
        ... )
        >>> with_images = DecisionModelConfig(
        ...     model="my-org/rubric-dm-7b",
        ...     capabilities={
        ...         "provider": "my-org",
        ...         "images": True,
        ...         "image_formats": ["png", "jpeg"],
        ...         "min_side_px": 64,
        ...         "max_side_px": 1024,
        ...         "max_image_bytes": 4_000_000,
        ...         "max_request_bytes": 8_000_000,
        ...     },
        ... )
    """

    model: str
    _: KW_ONLY
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = None
    timeout: float = 60.0
    max_retries: int = 3
    max_parallel_requests: int | None = None
    cache_enabled: bool = False
    cache_dir: str | Path = ".autorubric_cache"
    cache_ttl: int | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    binary_framing: BinaryFraming = "noul_framed"
    ordinal_framing: OrdinalFraming = "choice"
    decision_threshold: float = 0.5
    input_cost_per_token: float | None = None
    capabilities: Mapping[str, Any] | None = None
    backend: Callable[..., Any] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        """Validate the configuration.

        ``api_base`` and ``extra_headers`` are checked when a client is built, with the SDK's
        HTTP stack, which this config does not need. ``capabilities`` is checked here and
        replaced by a plain ``dict`` copy (``_checked_capabilities``).

        Raises:
            ValueError: If a field is out of range or not one of its allowed values.
        """
        name = type(self).__name__
        if not isinstance(self.model, str) or not self.model:
            raise ValueError(f"{name}.model is required and cannot be empty")
        provider, api_id = _split_model(self.model)
        if not api_id:
            raise ValueError(
                f"{name}.model {self.model!r} names no model after its provider prefix, "
                'e.g. "typesafe/jev-1.14.0"'
            )
        if self.backend is not None:
            if not callable(self.backend):
                raise ValueError(
                    f"{name}.backend must be a callable taking (state, questions) and "
                    f"returning the System One answers; got {self.backend!r}"
                )
            given = [
                setting
                for setting, value in (
                    ("api_base", self.api_base),
                    ("api_key", self.api_key),
                    ("extra_headers", self.extra_headers or None),
                )
                if value is not None
            ]
            if api_id != self.model:
                given.append(f'a "{provider}/" provider prefix on model')
            if given:
                raise ValueError(
                    f"{name}.backend runs the model in this process, so it cannot be combined "
                    f"with {', '.join(given)}: those configure an HTTP endpoint"
                )
        elif provider == _SYSTEM_ONE_SERVER and self.api_base is None:
            raise ValueError(
                f'{name}.model {self.model!r} names a System One server ("{provider}/"), so '
                f"{name}.api_base must give its base URL, e.g. 'http://localhost:8000'"
            )
        if self.binary_framing not in get_args(BinaryFraming):
            raise ValueError(
                f"{name}.binary_framing must be one of {get_args(BinaryFraming)}; "
                f"got {self.binary_framing!r}"
            )
        if self.ordinal_framing not in get_args(OrdinalFraming):
            raise ValueError(
                f"{name}.ordinal_framing must be one of {get_args(OrdinalFraming)}; "
                f"got {self.ordinal_framing!r}"
            )
        if not (_is_real_number(self.decision_threshold) and 0 <= self.decision_threshold <= 1):
            raise ValueError(
                f"{name}.decision_threshold must be a number in [0, 1]; "
                f"got {self.decision_threshold!r}"
            )
        if not (_is_real_number(self.timeout) and math.isfinite(self.timeout) and self.timeout > 0):
            raise ValueError(
                f"{name}.timeout must be a positive, finite number of seconds; got {self.timeout!r}"
            )
        # Integer counts take any integer but a bool (numpy integers too) and are kept as a
        # plain int, as ``FewShotConfig``'s are.
        max_retries = _as_int(self.max_retries)
        if max_retries is None or max_retries < 1:
            raise ValueError(
                f"{name}.max_retries is the total number of attempts and must be an "
                f"integer >= 1; got {self.max_retries!r}"
            )
        self.max_retries = max_retries
        if self.max_parallel_requests is not None:
            max_parallel_requests = _as_int(self.max_parallel_requests)
            if max_parallel_requests is None or max_parallel_requests < 1:
                raise ValueError(
                    f"{name}.max_parallel_requests must be None or an integer >= 1; "
                    f"got {self.max_parallel_requests!r}"
                )
            self.max_parallel_requests = max_parallel_requests
        if self.cache_ttl is not None and not (
            _is_real_number(self.cache_ttl) and self.cache_ttl > 0
        ):
            raise ValueError(
                f"{name}.cache_ttl must be None or a positive number of seconds; "
                f"got {self.cache_ttl!r}"
            )
        price = self.input_cost_per_token
        if price is not None and not (
            _is_real_number(price) and math.isfinite(price) and price >= 0
        ):
            raise ValueError(
                f"{name}.input_cost_per_token must be None or a finite number >= 0; got {price!r}"
            )
        if self.capabilities is not None:

            def malformed(problem: str) -> ValueError:
                return ValueError(f"{name}.capabilities is malformed: {problem}")

            self.capabilities = _checked_capabilities(self.capabilities, malformed)


# =============================================================================
# The decision-model registry: which models accept images, and the images they accept
# =============================================================================

_TYPESAFE_PROVIDER = "typesafe"
"""The provider of TypeSafe's models; ``"typesafe/"`` may prefix their ids (``_api_model_id``)."""

_SYSTEM_ONE_SERVER = "systemone"
"""The provider of a System One model served over plain JSON, at ``api_base``."""

_LOCAL_PROVIDER = "local"
"""The provider a judge whose ``DecisionModelConfig.backend`` runs the model in this process
is recorded under. It is not a model prefix."""

_PROVIDER_PREFIXES = (_TYPESAFE_PROVIDER, "openai", "gemini", "openrouter", _SYSTEM_ONE_SERVER)
"""The providers ``DecisionModelConfig.model`` may name before a ``/``, as LiteLLM names an
LLM's: whose API the judge calls. A model without one of them is TypeSafe's."""

_MEDIA_FLAGS = ("audio", "video", "pdf")
"""The optional capability flags, one per kind of media other than images, each ``true`` for
a model that accepts that kind. Absent means ``false``."""

_REGISTRY_RESOURCE: Traversable = (
    importlib.resources.files("autorubric") / "data" / "decision_models.json"
)
"""autorubric's decision-model registry, shipped with the package; read on first use
(``_decision_model_registry``)."""

_REGISTRY_IN_PACKAGE = "autorubric/data/decision_models.json"
"""Where the registry lives inside the installed ``autorubric`` package, as error messages
name it: the file to add a model to."""

_IMAGE_LIMIT_KEYS = (
    "image_formats",
    "min_side_px",
    "max_side_px",
    "max_image_bytes",
    "max_request_bytes",
)
"""The keys only an entry whose model accepts images may have: the images it accepts. Each is
optional; a limit an entry does not give is not enforced (``image_formats`` then is PNG and
JPEG, the formats an image can be sent in)."""


def _split_model(model: str) -> tuple[str, str]:
    """``model`` as ``(provider, id sent to the API)``.

    ``DecisionModelConfig.model`` may name its provider first, as LiteLLM names an LLM's:
    ``"openai/gpt-6-luna"`` is OpenAI's ``"gpt-6-luna"``. Only one leading prefix, and only
    one of ``_PROVIDER_PREFIXES``, is read as a provider; a model without one is TypeSafe's
    and is sent as it is, so ``"my-org/rubric-dm-7b"`` on a self-hosted System One endpoint
    keeps its whole id. A TypeSafe-served model whose own id starts with another provider's
    name is written with the TypeSafe prefix (``"typesafe/openai/x"`` sends ``"openai/x"``).
    """
    prefix, slash, rest = model.partition("/")
    if slash and prefix in _PROVIDER_PREFIXES:
        return prefix, rest
    return _TYPESAFE_PROVIDER, model


def _api_model_id(model: str) -> str:
    """``model`` as sent to the API: without its optional provider prefix (``_split_model``).

    ``"typesafe/jev-1.14.0"`` and ``"jev-1.14.0"`` both send ``"jev-1.14.0"``; a string
    without a known provider prefix is returned as it is.
    """
    return _split_model(model)[1]


def _provider(config: DecisionModelConfig) -> str:
    """Whose API a judge configured by ``config`` calls: ``"local"`` for one whose
    ``backend`` runs the model in this process, else its model's provider (``_split_model``)."""
    return _LOCAL_PROVIDER if config.backend is not None else _split_model(config.model)[0]


def _object_without_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object's pairs as a dict; ``ValueError`` for a key given twice.

    ``json`` keeps the last of repeated keys, which in a hand-edited file would silently
    drop an entry or a limit.
    """
    counts = Counter(key for key, _ in pairs)
    repeated = sorted(key for key, count in counts.items() if count > 1)
    if repeated:
        raise ValueError(f"repeated keys {repeated!r}")
    return dict(pairs)


def _checked_capabilities(entry: object, malformed: Callable[[str], ValueError]) -> dict[str, Any]:
    """One decision model's capabilities ``entry``, checked, as a plain dict copy.

    The rules a packaged registry entry and ``DecisionModelConfig.capabilities`` share: a
    mapping with a non-empty ``provider`` string, a ``bool`` ``images`` and optionally a
    ``notes`` string and the ``bool`` flags ``audio``, ``video`` and ``pdf`` (``_MEDIA_FLAGS``;
    absent means the model does not take that kind). An entry with ``images: true`` may
    also give any of ``_IMAGE_LIMIT_KEYS``, and only such an entry may: ``image_formats``,
    a list of ``"png"`` and ``"jpeg"`` (System One's names, the formats an image can be
    sent in), each at most once; and the integers >= 1 ``min_side_px`` <= ``max_side_px``
    and ``max_image_bytes`` <= ``max_request_bytes``. A limit left out is not enforced: an
    API that documents no pixel or byte limit has none to state. Any other key is refused,
    so a misspelled limit cannot go unread. ``image_formats`` may also be a tuple, as in an
    entry ``decision_model_capabilities`` hands out (JSON never gives one); the copy holds
    it as a list, so the copy is JSON's shape (``_read_only_capabilities`` hands it out).

    Args:
        entry: The entry to check.
        malformed: Builds the error for a problem, naming where the entry comes from.

    Raises:
        ValueError: ``malformed(problem)``, for the first rule ``entry`` breaks.
    """
    if not isinstance(entry, Mapping):
        raise malformed(f"it must be a JSON object; it is a {type(entry).__name__}")
    entry = cast(Mapping[str, Any], entry)
    provider = entry.get("provider")
    if not isinstance(provider, str) or not provider:
        raise malformed(f'"provider" must be a non-empty string; got {provider!r}')
    images = entry.get("images")
    if not isinstance(images, bool):
        raise malformed(f'"images" must be true or false; got {images!r}')
    allowed = {
        "provider",
        "images",
        "notes",
        *_MEDIA_FLAGS,
        *(_IMAGE_LIMIT_KEYS if images else ()),
    }
    unknown = sorted(set(entry) - allowed, key=str)
    if unknown:
        raise malformed(f"unknown keys {unknown!r} (an entry can have {sorted(allowed)!r})")
    if not isinstance(entry.get("notes", ""), str):
        raise malformed(f'"notes" must be a string; got {entry["notes"]!r}')
    for flag in _MEDIA_FLAGS:
        if not isinstance(entry.get(flag, False), bool):
            raise malformed(f'"{flag}" must be true or false; got {entry[flag]!r}')
    checked = dict(entry)
    if "image_formats" in entry:
        formats = entry["image_formats"]
        if not (
            isinstance(formats, (list, tuple))
            and formats
            and all(f in _SYSTEM_ONE_FORMATS.values() for f in formats)
            and len(set(formats)) == len(formats)
        ):
            raise malformed(
                '"image_formats" must be a non-empty list of "png" and "jpeg", each at '
                f"most once; got {formats!r}"
            )
        checked["image_formats"] = list(formats)
    for key in _IMAGE_LIMIT_KEYS[1:]:
        value = entry.get(key, 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise malformed(f'"{key}" must be an integer >= 1; got {value!r}')
    if entry.get("min_side_px", 1) > entry.get("max_side_px", math.inf):
        raise malformed('"min_side_px" is over "max_side_px"')
    if entry.get("max_image_bytes", 1) > entry.get("max_request_bytes", math.inf):
        raise malformed('"max_image_bytes" is over "max_request_bytes"')
    return checked


def _read_only_capabilities(checked: Mapping[str, Any]) -> Mapping[str, Any]:
    """A checked entry (``_checked_capabilities``) as handed out: a read-only view whose
    ``image_formats``, when present, is a tuple."""
    view = dict(checked)
    if "image_formats" in view:
        view["image_formats"] = tuple(view["image_formats"])
    return MappingProxyType(view)


def _checked_registry(data: object, source: str) -> Mapping[str, Mapping[str, Any]]:
    """The registry ``data`` read from ``source``, checked entry by entry, as read-only views.

    Each entry is keyed by a model id as sent to the API (no provider prefix) and follows
    the rules of ``_checked_capabilities``; each is handed out by
    ``_read_only_capabilities`` (``image_formats`` a tuple).

    Raises:
        ValueError: Naming ``source`` and the entry, for the first entry that breaks a rule.
    """
    if not isinstance(data, dict):
        raise ValueError(
            f"The decision-model registry {source} must be a JSON object of entries keyed "
            f"by model id; it is a {type(data).__name__}"
        )

    entries: dict[str, Mapping[str, Any]] = {}
    # JSON object keys are strings; the values are checked here.
    for model, entry in cast(dict[str, Any], data).items():

        def malformed(problem: str, model: str = model) -> ValueError:
            return ValueError(
                f"The decision-model registry {source} has a malformed entry {model!r}: {problem}"
            )

        provider, api_id = _split_model(model)
        if not api_id or model.startswith(f"{_TYPESAFE_PROVIDER}/"):
            raise malformed(
                f"a TypeSafe model's entry is keyed by the model id as sent to the API, "
                f'without a "{_TYPESAFE_PROVIDER}/" prefix'
            )
        checked = _checked_capabilities(entry, malformed)
        if api_id != model and checked["provider"] != provider:
            raise malformed(
                f'its key names the provider "{provider}", so its "provider" must be '
                f'"{provider}"; got {checked["provider"]!r}'
            )
        entries[model] = _read_only_capabilities(checked)
    return MappingProxyType(entries)


@functools.cache
def _decision_model_registry() -> Mapping[str, Mapping[str, Any]]:
    """autorubric's decision-model registry (``_REGISTRY_RESOURCE``), read and checked once.

    Raises:
        ValueError: If the file is not JSON, repeats a key or has a malformed entry
            (``_checked_registry``), naming the file. A failed read is not cached. The
            error is marked as a configuration error (``_configuration_error``): a
            malformed registry fails every item with images alike, so ``fill_ground_truth``
            raises it instead of leaving each such item out.
    """
    source = str(_REGISTRY_RESOURCE)
    try:
        data = json.loads(
            _REGISTRY_RESOURCE.read_text(encoding="utf-8"),
            object_pairs_hook=_object_without_repeated_keys,
        )
    except ValueError as error:
        raise _configuration_error(
            ValueError(f"The decision-model registry {source} cannot be read: {error}")
        ) from error
    try:
        return _checked_registry(data, source)
    except ValueError as error:
        raise _configuration_error(error)


def decision_model_capabilities(model: str) -> Mapping[str, Any] | None:
    """What autorubric's decision-model registry says ``model`` accepts.

    The registry, ``data/decision_models.json`` in the package, lists decision models by
    the id sent to the API, each with its ``provider``, whether it accepts images
    (``images``), an optional ``notes`` string and, for a model that accepts images, the
    images it accepts: ``image_formats`` (System One's names, ``"png"`` and ``"jpeg"``),
    ``min_side_px`` and ``max_side_px`` (inclusive bounds on each side),
    ``max_image_bytes`` (per image) and ``max_request_bytes`` (all of a request's images
    together). ``CriterionGrader`` reads it only for a request that would carry images,
    and fits each image into the model's entry; text never needs an entry.

    Args:
        model: The model as ``DecisionModelConfig.model`` names it: its id, or its id with a
            ``typesafe/`` prefix, which is removed for the lookup (``_api_model_id``) and
            then matches only an entry whose ``provider`` is ``"typesafe"``.

    Returns:
        The model's entry as a read-only mapping (``image_formats`` a tuple), or ``None``
        when the registry does not list it.

    Raises:
        ValueError: If the registry file is malformed, naming the file and the entry. It is
            read and checked on the first call.
    """
    provider, api_id = _split_model(model)
    if provider != _TYPESAFE_PROVIDER:
        return _decision_model_registry().get(model)
    entry = _decision_model_registry().get(api_id)
    if entry is None or (api_id != model and entry["provider"] != _TYPESAFE_PROVIDER):
        return None
    return entry


def _judge_capabilities(config: DecisionModelConfig) -> Mapping[str, Any] | None:
    """What a decision-model judge configured by ``config`` accepts: the one lookup.

    ``config.capabilities`` when set, which replaces the registry entry entirely, else the
    registry's entry for ``config.model`` (``decision_model_capabilities``). Either is handed
    out read-only (``_read_only_capabilities``, ``image_formats`` a tuple). A declared entry
    is checked again here, so a dict changed after the config was built cannot bypass the
    rules.

    Returns:
        The entry, or ``None`` when ``capabilities`` is unset and the registry does not list
        the model.

    Raises:
        ValueError: If the registry file is malformed, or ``config.capabilities`` has been
            changed into a malformed entry since the config was built; marked as a
            configuration error (``_configuration_error``).
    """
    if config.capabilities is None:
        return decision_model_capabilities(config.model)
    name = type(config).__name__

    def malformed(problem: str) -> ValueError:
        return _configuration_error(ValueError(f"{name}.capabilities is malformed: {problem}"))

    return _read_only_capabilities(_checked_capabilities(config.capabilities, malformed))


_CONFIGURATION_ERROR_NOTE = "autorubric: judge configuration error (fails every item alike)"
"""The note (PEP 678) that marks an error raised from a grade as a judge configuration
error, one that says nothing about the item (``_configuration_error``)."""

_E = TypeVar("_E", bound=BaseException)


def _configuration_error(error: _E) -> _E:
    """``error``, marked as a judge configuration error by ``_CONFIGURATION_ERROR_NOTE``.

    Such an error is raised from the grade before any request, e.g. a decision model that
    does not accept images, or an SDK too old to send them; it would fail every item with
    images alike. The note, shown under the error's traceback, is what
    ``_is_judge_configuration_error`` recognizes, so ``fill_ground_truth`` raises the error
    instead of leaving the item out, as it does for a judge's #40 configuration errors. It
    leaves the error's type and message unchanged.
    """
    error.add_note(_CONFIGURATION_ERROR_NOTE)
    return error


def _is_valid_api_key(key: str) -> bool:
    """Whether a stripped API key is one the SDK accepts: printable ASCII, no whitespace.

    This is the SDK's own rule, which it applies only when it builds a client, that is on
    a request. Applying it when the grader is built makes an unusable key fail there
    instead of abstaining on every item, and keeps a key with a line break or other
    control character from ever reaching the HTTP layer, whose error would repeat it
    (into every failed report's ``error``) under an SDK that does not redact it.
    """
    return key.isascii() and key.isprintable() and " " not in key


def _import_typesafe_sdk() -> ModuleType:
    """Import the optional TypeSafe SDK, or explain how to install it."""
    try:
        import typesafe_sdk
    except ImportError as exc:
        raise ImportError(
            "Decision-model judges need the TypeSafe SDK (typesafe-sdk), which is not "
            "installed. Install it with: pip install 'autorubric[typesafe]'",
            name="typesafe_sdk",
        ) from exc
    return typesafe_sdk


def _json_fallback(value: object) -> object:
    """Encode the non-JSON types a request may hold: question objects and abstract containers."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return list(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _canonical_json(value: object) -> str:
    """One deterministic JSON text for a request component.

    Question objects are written in their wire form and any mapping or sequence type as a
    JSON object or array, so equivalent representations of one request encode alike. Key
    order is kept, not sorted: the endpoint receives it, and a Choice question's option
    order is part of what the model sees.
    """
    return json.dumps(value, separators=(",", ":"), default=_json_fallback)


# =============================================================================
# Images: fitting each image into the envelope System One accepts
# =============================================================================

_DEFAULT_IMAGE_FORMATS = ("png", "jpeg")
"""The formats a model accepts when its capabilities give no ``image_formats``."""

_SYSTEM_ONE_FORMATS = {"PNG": "png", "JPEG": "jpeg"}
"""System One's names for the image formats it reads, by Pillow's format names. A JPEG
holding several pictures (Pillow's ``"MPO"``) is not among them: it is re-encoded as its
first picture."""


def _sdk_image_type(typesafe: ModuleType) -> type[AssetImage]:
    """The SDK's ``Image`` asset type, or an ``ImportError`` saying which SDK provides it."""
    asset_type = getattr(typesafe, "Image", None)
    if asset_type is None:
        # Marked as a configuration error: it fails every item with images alike.
        raise _configuration_error(
            ImportError(
                "Sending images to a decision model needs typesafe-sdk 0.7.5 or later, whose "
                "typesafe_sdk.Image carries them, and the installed typesafe-sdk has no "
                "Image. Upgrade it with: pip install -U 'autorubric[typesafe]' (which "
                "requires typesafe-sdk>=0.7.5)",
                name="typesafe_sdk",
            )
        )
    return asset_type


def _system_one_size(
    width: int, height: int, *, min_side: int, max_side: float
) -> tuple[int, int, int, int]:
    """The size an image of ``width`` x ``height`` pixels is sent at.

    An image whose sides are all in ``[min_side, max_side]`` keeps its size. Otherwise it is
    scaled, keeping its aspect ratio: down so that its longest side is ``max_side`` when that
    side is longer; else up so that its shortest side is ``min_side``, as far as its longest
    side stays at most ``max_side``. A side still shorter than ``min_side`` (an image too
    elongated to fit by scaling, e.g. 953 x 89, scaled to 1568 x 146) is then padded to
    ``min_side`` on a canvas the image is centered on (1568 x 280). Sides are rounded to the
    nearest pixel (Python's ``round``), never below 1, and a side that rounding alone leaves
    short of ``min_side`` (scaled to more than ``min_side - 1``, e.g. 1600 x 285 to
    1568 x 279.3) is set to ``min_side`` (1568 x 280) instead of padded by a pixel. An image
    that scaling up would change by at most one pixel per side (e.g. 1567 x 279, up by a
    factor of 1.0006) keeps its size and is only padded (1567 x 280): resampling it would
    blur it for no gain.

    Returns:
        ``(new_width, new_height, canvas_width, canvas_height)``: the scaled size, and the
        size of the canvas it is centered on, equal to the scaled size when nothing is
        padded.
    """
    longest, shortest = max(width, height), min(width, height)
    if longest > max_side:
        scale = max_side / longest
    elif shortest < min_side:
        scale = min(min_side / shortest, max_side / longest)
        if abs(round(width * scale) - width) <= 1 and abs(round(height * scale) - height) <= 1:
            scale = 1.0  # a change of a pixel at most: pad only
    else:
        return width, height, width, height

    def scaled(side: int) -> int:
        exact = side * scale
        rounded = max(round(exact), 1)
        if rounded < min_side < exact + 1 and scale != 1.0:
            rounded = min_side  # short of the minimum by rounding alone
        return int(min(rounded, max_side))

    new_width, new_height = scaled(width), scaled(height)
    return new_width, new_height, max(new_width, min_side), max(new_height, min_side)


def _passes_through(
    opened: pil_image.Image, system_one_format: str | None, size: int, envelope: Mapping[str, Any]
) -> bool:
    """Whether System One takes the decoded image ``opened``, of ``size`` bytes, as it is.

    It does when the image is a PNG or plain JPEG in ``envelope["image_formats"]``, still
    (one frame), not rotated by its EXIF orientation (System One ignores the tag), a JPEG
    baseline (not progressive) in mode L or RGB, with every side within the envelope's
    bounds, and at most ``envelope["max_image_bytes"]`` bytes.
    """
    min_side, max_side = envelope.get("min_side_px", 1), envelope.get("max_side_px", math.inf)
    return (
        system_one_format is not None
        and system_one_format in envelope.get("image_formats", _DEFAULT_IMAGE_FORMATS)
        and not getattr(opened, "is_animated", False)
        and opened.getexif().get(ExifTags.Base.Orientation, 1) == 1
        and (
            system_one_format != "jpeg"
            or (not opened.info.get("progressive") and opened.mode in ("L", "RGB"))
        )
        and all(min_side <= side <= max_side for side in opened.size)
        and size <= envelope.get("max_image_bytes", math.inf)
    )


def _encode_image(frame: pil_image.Image, target: str) -> bytes:
    """``frame`` encoded as ``target`` (``"png"`` or ``"jpeg"``) with Pillow's default encoder
    settings and JPEG quality 95: what ``typesafe_sdk.Image.from_pil`` does, without the SDK."""
    buffer = io.BytesIO()
    frame.save(buffer, format=target, quality=95)
    return buffer.getvalue()


def _fit_for_system_one(
    image: Image,
    *,
    envelope: Mapping[str, Any],
    encode: Callable[[pil_image.Image, str], bytes] | None = None,
) -> tuple[bytes, str]:
    """``image`` as it is sent to System One: its bytes and format (``"png"`` or ``"jpeg"``).

    An image System One takes as it is (``_passes_through``) is sent as its original bytes,
    unchanged. Any other is re-encoded from its first frame (an animated PNG, GIF or WebP,
    or a JPEG holding several pictures, sends its first), turned upright by its EXIF
    orientation (``ImageOps.exif_transpose``), and resized with Lanczos resampling to the
    size ``_system_one_size`` gives, centered on a canvas padded with white (transparent
    white for an image with transparency) when a side is padded. Samples deeper than 8 bits
    are reduced to 8-bit grayscale first: integer modes (``I``, ``I;16`` and its byte orders)
    as 16-bit values scaled by 1/256, floating point (``F``) clamped to [0, 255]. It is
    encoded as a PNG when it came from a PNG, GIF or WebP, was a palette, 1-bit or alpha
    image, or has transparency (as RGBA), else as a baseline JPEG in mode L or RGB (a CMYK
    JPEG, for one, becomes RGB), by
    ``typesafe_sdk.Image.from_pil``, with the SDK's encoder settings (JPEG quality 95); when
    the envelope lists only one of the two formats, that one is used, an image with
    transparency then flattened onto white for a JPEG. An ICC colour profile is not carried
    into a re-encoded JPEG or a padded image, and colours are not converted to sRGB (no
    ``ImageCms``), so an image in another colour space (Display P3, say) that is re-encoded
    is judged with shifted colours. Fitting reads no file but the image's own and is
    deterministic for a given Pillow version.

    Args:
        image: The image.
        envelope: The images the model accepts: the judge's capabilities
            (``_judge_capabilities``), of which ``image_formats``,
            ``min_side_px``, ``max_side_px`` and ``max_image_bytes`` are read. A limit it
            does not give is not enforced: any side length, any size, PNG and JPEG.
        encode: Encodes a fitted Pillow image as ``"png"`` or ``"jpeg"``. ``None``
            (default) uses the TypeSafe SDK's ``Image.from_pil``; a client of another API
            passes ``_encode_image``, which encodes alike without the SDK.

    Raises:
        ImportError: If an image needs re-encoding and the installed TypeSafe SDK has no
            ``Image`` (before 0.7.5).
        OSError: If a file-backed image that does not hold its bytes cannot be read.
        ValueError: If the image cannot be decoded, if the envelope lists neither PNG nor
            JPEG, or if the fitted image is still over ``envelope["max_image_bytes"]``. The
            message names the image.
    """
    data = image.read_bytes()
    try:
        opened = pil_image.open(io.BytesIO(data))
        opened.load()
    except (OSError, SyntaxError, ValueError, EOFError, pil_image.DecompressionBombError) as error:
        raise ValueError(
            f"{image!r} cannot be sent to a decision model: Pillow cannot decode it ({error})"
        ) from error
    with opened:
        system_one_format = _SYSTEM_ONE_FORMATS.get(opened.format or "")
        if _passes_through(opened, system_one_format, len(data), envelope):
            assert system_one_format is not None  # checked by _passes_through
            return data, system_one_format
        source_format = opened.format
        frame = ImageOps.exif_transpose(opened)  # a copy of the first frame, upright

    # A palette, 1-bit or alpha image is encoded as a PNG, whatever its source format.
    lossless = frame.mode in ("P", "PA", "1", "LA", "La", "RGBA", "RGBa")
    if frame.mode.startswith("I"):  # I, I;16, I;16B, I;16L, I;16N: 16-bit samples
        frame = frame.convert("I").point(lambda value: value * (1 / 256)).convert("L")
    elif frame.mode == "F":  # floating point: clamped to [0, 255] and rounded
        frame = frame.convert("L")
    if frame.has_transparency_data:
        frame = frame.convert("RGBA")
    elif frame.mode not in ("L", "RGB"):
        frame = frame.convert("L" if frame.mode == "1" else "RGB")
    formats = envelope.get("image_formats", _DEFAULT_IMAGE_FORMATS)
    wanted = (
        "png"
        if source_format in ("PNG", "GIF", "WEBP") or lossless or frame.mode == "RGBA"
        else "jpeg"
    )
    target = wanted if wanted in formats else ("jpeg" if wanted == "png" else "png")
    if target not in formats:
        raise ValueError(
            f"{image!r} cannot be sent to a decision model: it accepts {list(formats)!r}, "
            "and an image can be encoded only as PNG or JPEG"
        )
    if target == "jpeg" and frame.mode == "RGBA":
        flattened = pil_image.new("RGB", frame.size, (255, 255, 255))
        flattened.paste(frame, mask=frame.getchannel("A"))
        frame = flattened

    new_width, new_height, canvas_width, canvas_height = _system_one_size(
        *frame.size,
        min_side=envelope.get("min_side_px", 1),
        max_side=envelope.get("max_side_px", math.inf),
    )
    if (new_width, new_height) != frame.size:
        frame = frame.resize((new_width, new_height), pil_image.Resampling.LANCZOS)
    if (canvas_width, canvas_height) != frame.size:
        white = {"RGBA": (255, 255, 255, 0), "RGB": (255, 255, 255), "L": 255}[frame.mode]
        canvas = pil_image.new(frame.mode, (canvas_width, canvas_height), white)
        canvas.paste(frame, ((canvas_width - new_width) // 2, (canvas_height - new_height) // 2))
        frame = canvas

    if encode is None:
        encoded = cast(bytes, _sdk_image_type(_import_typesafe_sdk()).from_pil(frame, target).data)
    else:
        encoded = encode(frame, target)
    if len(encoded) > envelope.get("max_image_bytes", math.inf):
        raise ValueError(
            f"{image!r} cannot be sent to a decision model: fitted to "
            f"{canvas_width} x {canvas_height} pixels it is still {len(encoded)} bytes, over "
            f"the {envelope['max_image_bytes']}-byte limit"
        )
    return encoded, target


def _envelope_key(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The part of ``envelope`` a cache key names: the image limits it gives
    (``_IMAGE_LIMIT_KEYS``, in that order), which decide how each image is fitted."""
    return {key: envelope[key] for key in _IMAGE_LIMIT_KEYS if key in envelope}


class _DecisionClient(abc.ABC):
    """What ``CriterionGrader`` needs of a decision-model judge's client, whichever API
    serves the model.

    A decision-model judge grades an item in five steps, each a method here, so the grader
    never depends on one API's request or response types:

    1. ``pose`` turns the effective rubric into the API's questions, one per criterion.
    2. ``prepare_assets`` turns the item's images into what the API is sent
       (``check_sends_images`` says beforehand whether it can be sent any; ``assets_size``
       measures them for the model's limit on a request).
    3. ``ask`` sends the one request and returns the API's response.
    4. ``answers`` reads the response's answers, each in the form ``answer_to_report``
       reads, keyed by question id.
    5. ``token_usage`` and ``completion_cost`` read what the request used and cost.

    A subclass is the client of one API. It resolves and checks its credentials when it is
    built, so a misconfigured judge fails the grader's construction, never every item.
    This class holds what no API changes: the configuration, the ``cache_namespace`` and the
    on-disk response cache.
    """

    media_kinds: ClassVar[frozenset[str]] = frozenset({"image"})
    """The kinds of media (``Media.kind``) this client's API can be sent. To be sent a kind,
    a model must also accept it (its capabilities)."""

    def __init__(self, config: DecisionModelConfig, *, cache_namespace: str | None = None) -> None:
        """Keep ``config`` and ``cache_namespace``; the cache is opened on first use, or by
        a subclass once its own construction has succeeded (``_ensure_cache``)."""
        self.config = config
        self._cache_namespace = cache_namespace
        self._cache: diskcache.Cache | None = None

    @property
    @abc.abstractmethod
    def host(self) -> str | None:
        """Host of the endpoint the client sends to (with any non-default port), recorded in
        an experiment's manifest; never credentials."""

    @abc.abstractmethod
    def pose(
        self, rubric: Sequence[Criterion], state: Mapping[str, object]
    ) -> tuple[dict[str, Any], dict[int, ValueError]]:
        """Pose every criterion of the effective rubric, for one request.

        Returns:
            ``(questions, errors)``: the API's questions keyed by
            ``question_id(criterion_idx)`` in rubric order, and a ``ValueError`` per
            criterion index that could not be posed, which fails alone (``parse``). When
            ``questions`` is empty there is nothing to send.
        """

    @abc.abstractmethod
    def check_sends_images(self) -> None:
        """Raise, marked as a configuration error (``_configuration_error``), if this client
        cannot send images at all, whatever the model accepts."""

    @abc.abstractmethod
    def prepare_assets(
        self, images: Mapping[str, Image], *, envelope: Mapping[str, Any]
    ) -> dict[str, Any]:
        """What the API is sent for ``images``, under the same keys, each fitted into
        ``envelope`` (the judge's capabilities). CPU work: call it off the event loop."""

    @abc.abstractmethod
    def assets_size(self, assets: Mapping[str, Any]) -> int:
        """The bytes ``assets`` (from ``prepare_assets``) hold together, as they are sent."""

    @abc.abstractmethod
    async def ask(
        self,
        state: Any,
        questions: Mapping[str, Any],
        *,
        assets: Mapping[str, Any] | None = None,
        envelope: Mapping[str, Any] | None = None,
    ) -> Any:
        """Send one request, ``questions`` (from ``pose``) about ``state``, with ``assets``
        (from ``prepare_assets``, fitted into ``envelope``) when the state refers to any,
        and return the API's response. A failed request raises; ``classify_grading_error``
        routes the exception."""

    @abc.abstractmethod
    def answers(self, response: Any) -> Mapping[str, Any]:
        """The answers of a response from ``ask``, keyed by question id, each in the form
        ``answer_to_report`` reads: its ``type`` (``"noul"``, ``"choice"`` or ``"score"``)
        and that type's fields."""

    @staticmethod
    @abc.abstractmethod
    def token_usage(response: Any) -> TokenUsage:
        """Token usage of a response from ``ask``."""

    @abc.abstractmethod
    def completion_cost(self, response: Any) -> float | None:
        """Cost in USD of a response from ``ask``, or ``None`` when it is unknown."""

    def _ensure_cache(self) -> diskcache.Cache:
        """The response cache, opened on first use."""
        if self._cache is None:
            self._cache = _open_response_cache(self.config.cache_dir)
        return self._cache

    def close(self) -> None:
        """Close the on-disk cache, releasing its file handles.

        Mirrors ``LLMClient.close``: call it when done so the cache directory can be
        removed (Windows refuses to delete open files). Safe without a cache.
        """
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class DecisionModelClient(_DecisionClient):
    """Client for a System One-compatible decision model; the counterpart of ``LLMClient``.

    Wraps the SDK's ``AsyncTypeSafeClient`` and adds what AutoRubric gives every judge: a
    response cache in the shared on-disk store, rate limiting through ``RateLimitPool``,
    and usage and cost accounting. Retries and timeouts are delegated to the SDK.

    Resolution happens once, at construction: the SDK is imported, and the API key and base
    URL are resolved the way the SDK resolves them (explicit value, then ``TYPESAFE_API_KEY``
    / ``TYPESAFE_BASE_URL``, then, for the URL, the SDK's default) and checked, the key by
    the SDK's own rule, the request URL by the SDK's HTTP stack (``_check_base_url``) and
    each extra header by the HTTP/1.1 layer's rule (``_check_extra_headers``), so that a
    misconfiguration fails when the grader is built, never on every item.

    Each SDK client gets a new HTTP client, and ``httpx2`` reads the environment's TLS and
    proxy settings whenever it builds one, outside the SDK's error handling. So one is also
    built at construction, and an environment in which none can be built fails there. If the
    environment changes later so that one cannot be built, the request is not sent and
    raises ``TypeSafeAPIConnectionError``, which ``classify_grading_error`` routes as
    ``infrastructure`` (an abstention), as it does an endpoint that cannot be reached.

    SDK clients hold connections bound to the event loop that opened them. One SDK client is
    therefore shared by all requests in flight together on a loop, and it is closed, on
    that loop, when the last of them finishes. A later request, or a request on another
    loop (e.g. successive ``asyncio.run`` calls), gets a new one. No connection outlives
    its loop.

    A request is handed to the SDK only when its SDK client has a free connection: the
    client's HTTP client holds one connection per request it may have in flight
    (``max_parallel_requests``, else 100), and the request first waits for one of that many
    slots. Waiting inside the SDK instead would count against the request's timeout and its
    retry budget, both counted from the first attempt, although the endpoint is not
    involved; a long queue would then fail requests the endpoint never saw.
    """

    def __init__(self, config: DecisionModelConfig, *, cache_namespace: str | None = None) -> None:
        """Build a client for ``config``.

        Args:
            config: The decision-model configuration.
            cache_namespace: Keeps this client's response-cache entries apart from those of
                other clients that send identical requests, such as several judges of one
                decision model, each of which gets its own answer. It becomes part of the
                cache key; ``None`` (the default) leaves the key exactly as without it.

        Raises:
            ImportError: If the TypeSafe SDK is not installed.
            ValueError: If no API key is given or set in ``TYPESAFE_API_KEY``, or the key is
                not printable ASCII without whitespace (the SDK's rule); if the resolved
                base URL (``api_base`` or ``TYPESAFE_BASE_URL``) is one no request could use
                (``_check_base_url``); if an extra header is one no request could carry
                (``_check_extra_headers``); or if ``httpx2`` cannot build an HTTP client in
                this environment (e.g. an ``SSL_CERT_FILE`` that names a missing file, or a
                SOCKS proxy without the ``socksio`` package), chained to the error it raised.
        """
        super().__init__(config, cache_namespace=cache_namespace)
        self._typesafe = _import_typesafe_sdk()
        constants = self._typesafe.constants

        if config.api_key is not None:
            api_key, key_source = config.api_key, "DecisionModelConfig.api_key"
        else:
            api_key = os.environ.get(constants.API_KEY_ENV, "")
            key_source = f"the {constants.API_KEY_ENV} environment variable"
        self._api_key = api_key.strip()
        if not self._api_key:
            raise ValueError(
                f"No API key for decision model {config.model!r}: pass "
                f"DecisionModelConfig(api_key=...) or set the {constants.API_KEY_ENV} "
                "environment variable."
            )
        if not _is_valid_api_key(self._api_key):
            # The message never repeats the key.
            raise ValueError(
                f"The API key for decision model {config.model!r} ({key_source}) must "
                "contain only printable ASCII characters without whitespace."
            )

        if config.api_base is not None:
            base_url, source = config.api_base, "DecisionModelConfig.api_base"
        else:
            base_url = os.environ.get(constants.BASE_URL_ENV, "").strip()
            base_url, source = base_url or constants.DEFAULT_BASE_URL, constants.BASE_URL_ENV
        self._base_url: str = base_url.rstrip("/")
        _check_base_url(self._base_url, source)
        self._host = _url_host(self._base_url)
        _check_extra_headers(config.extra_headers, "DecisionModelConfig.extra_headers")

        limit = config.max_parallel_requests
        self._connections = _DEFAULT_CONNECTIONS if limit is None else limit
        # httpx2 reads TLS and proxy settings from the environment whenever it builds an HTTP
        # client, and each loop's SDK client gets a new one. Building one here makes an
        # environment in which none can be built fail construction, like a missing key,
        # instead of every request. It opens no connection, so it is simply dropped.
        try:
            self._new_http_client()
        except Exception as exc:
            raise ValueError(
                f"Decision model {config.model!r} cannot build an HTTP client "
                f"({type(exc).__name__}: {exc}): check the TLS and proxy settings httpx2 "
                "reads from the environment (SSL_CERT_FILE, SSL_CERT_DIR, HTTP_PROXY, "
                "HTTPS_PROXY, ALL_PROXY and NO_PROXY, in either letter case) and the "
                "system's proxy settings."
            ) from exc

        # max_retries counts attempts; the SDK counts retries after the first. The SDK honours
        # the endpoint's Retry-After with no cap of its own; the only bound on its waits is
        # the policy's total budget, counted from the first attempt. The budget leaves room
        # for every attempt's full timeout plus the longest backoff wait before each, so it
        # never cuts backoff retries short, while a Retry-After that would end past it fails
        # the request at once instead of stalling the run.
        longest_backoff = self._typesafe.RetryPolicy().backoff_max
        self._retry_policy = self._typesafe.RetryPolicy(
            max_retries=config.max_retries - 1,
            timeout=config.max_retries * (config.timeout + longest_backoff),
        )
        # Per loop: the SDK client, its connection slots, and the requests leasing them.
        self._sdk_clients: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, tuple[AsyncTypeSafeClient, asyncio.Semaphore, int]
        ] = weakref.WeakKeyDictionary()

        if config.cache_enabled:
            self._ensure_cache()

    @property
    def base_url(self) -> str:
        """The resolved base URL, without a trailing slash."""
        return self._base_url

    @property
    def host(self) -> str:
        """Host of the resolved base URL, with any non-default port; never credentials."""
        return self._host

    @property
    def rate_limit_key(self) -> str:
        """The ``RateLimitPool`` bucket: ``decision-model@<host>``, shared by the host's models."""
        return f"decision-model@{self._host}"

    def pose(
        self, rubric: Sequence[Criterion], state: Mapping[str, object]
    ) -> tuple[dict[str, Question], dict[int, ValueError]]:
        """The rubric's System One questions (``build_questions`` under this config)."""
        return build_questions(rubric, self.config, state)

    def check_sends_images(self) -> None:
        """Raise if the installed TypeSafe SDK cannot send images (``_sdk_image_type``).

        Raises:
            ImportError: Marked as a configuration error, if the SDK has no ``Image``
                (before 0.7.5).
        """
        _sdk_image_type(self._typesafe)

    def assets_size(self, assets: Mapping[str, AssetImage]) -> int:
        """The fitted bytes ``assets`` hold together (each holds its own, ``prepare_assets``)."""
        return sum(len(cast(bytes, asset.data)) for asset in assets.values())

    async def ask(
        self,
        state: JSONContent,
        questions: Mapping[str, Question],
        *,
        assets: Mapping[str, AssetImage] | None = None,
        envelope: Mapping[str, Any] | None = None,
    ) -> SystemOneResponse:
        """One System One request (``system_one``), cached as ``config.cache_enabled`` says."""
        return await self.system_one(state, questions, assets=assets, envelope=envelope)

    def answers(self, response: SystemOneResponse) -> Mapping[str, Answer]:
        """The response's answers, the SDK's own ``Answer`` objects."""
        return response.answers

    async def system_one(
        self,
        state: JSONContent,
        questions: Mapping[str, Question],
        *,
        assets: Mapping[str, AssetImage] | None = None,
        envelope: Mapping[str, Any] | None = None,
        use_cache: bool | None = None,
    ) -> SystemOneResponse:
        """Send one System One request: ``questions`` about ``state``.

        Without ``assets`` the request is exactly what it was before image support: the SDK
        is given the state and the questions and nothing else. With ``assets``, the SDK is
        also given them, keyed by the references ``state`` holds, and the request carries
        the ``TypeSafe-Danger-Zone-Images: true`` header (``_IMAGES_HEADER``) that System
        One requires on a request with images, alongside ``config.extra_headers``.

        Args:
            state: The material every question sees: text, a JSON object or an array.
            questions: Question objects (``Noul``, ``Choice``, ``Score``) or their dict
                forms, keyed by the ids the answers come back under.
            assets: The SDK images the state refers to, keyed by their references
                (``prepare_assets``). ``None`` or empty (default): a request without images.
            envelope: The envelope ``prepare_assets`` fitted ``assets`` into (the judge's
                capabilities, ``_judge_capabilities``); required with ``assets``, whose
                cache key names its image limits (``_cache_key``). Ignored without assets.
            use_cache: Whether to use the response cache for this request. ``None``
                (default) follows ``config.cache_enabled``.

        Returns:
            The SDK's ``SystemOneResponse``: answers keyed by question id, the model that
            answered, and token usage. A cache hit returns the stored response; transport
            metadata (the raw HTTP response and request id) is not stored, because it
            carries the request's headers.

        Raises:
            ValueError: If ``assets`` is not empty and ``envelope`` is ``None``; nothing is
                sent.
            typesafe_sdk.TypeSafeError: The request failed after the configured attempts,
                or the endpoint's answer did not validate. ``classify_grading_error`` routes
                every SDK exception.
        """
        if assets and envelope is None:
            raise ValueError(
                "A request carrying images needs the envelope they were fitted into "
                "(envelope=), which is part of its cache key"
            )
        should_cache = self.config.cache_enabled if use_cache is None else use_cache
        cache_key: str | None = None
        if should_cache:
            cache_key = self._cache_key(state, questions, assets, envelope)
            cached = self._cached_response(cache_key)
            if cached is not None:
                return cached

        async with self._lease_sdk_client() as (sdk_client, connection_slots):
            semaphore = await RateLimitPool.get_instance().get_semaphore(
                self.rate_limit_key, self.config.max_parallel_requests
            )
            shared_limit = semaphore if semaphore is not None else contextlib.nullcontext()
            async with shared_limit, connection_slots:
                if assets:
                    response = await sdk_client.system_one(
                        state=state,
                        questions=questions,
                        assets=assets,
                        extra_headers={_IMAGES_HEADER: "true"},
                    )
                else:
                    response = await sdk_client.system_one(state=state, questions=questions)

        if cache_key is not None:
            self._ensure_cache().set(
                cache_key, response.model_dump_json(), expire=self.config.cache_ttl
            )
            logger.debug("Cached decision-model response for %s...", cache_key[:8])
        return response

    @staticmethod
    def token_usage(response: SystemOneResponse) -> TokenUsage:
        """Token usage of a response: input tokens are prompt tokens, output are completion.

        A count the endpoint does not report counts as 0, as for LLM responses.
        """
        prompt = response.usage.input_tokens or 0
        completion = response.usage.output_tokens or 0
        return TokenUsage(
            prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
        )

    def completion_cost(self, response: SystemOneResponse) -> float | None:
        """Cost in USD: input tokens times ``config.input_cost_per_token``.

        A cached response carries its original usage, so a re-run served from the cache
        reports the same cost as the run that made the request, at the configured price.

        Returns:
            The cost, or ``None`` when it is unknown: no price is configured, or the
            endpoint did not report input tokens.
        """
        price = self.config.input_cost_per_token
        input_tokens = response.usage.input_tokens
        if price is None or input_tokens is None:
            return None
        return input_tokens * price

    def _cache_key(
        self,
        state: JSONContent,
        questions: Mapping[str, Question],
        assets: Mapping[str, object] | None = None,
        envelope: Mapping[str, Any] | None = None,
    ) -> str:
        """SHA-256 over the model, the resolved base URL, the state and the questions.

        The model is its id as sent (``_api_model_id``), so ``"typesafe/jev-1.14.0"`` and
        ``"jev-1.14.0"``, which make the same request, share cache entries.

        Everything that shapes the request is in the key, and so is the client's
        ``cache_namespace`` when it has one; nothing else is. Framing is already expressed in
        the questions, and ``decision_threshold`` only post-processes answers, so changing it
        re-reads cached answers instead of asking again. A request carrying images adds
        ``{"assets": [...], "envelope": {...}}`` after the questions: its asset references
        sorted, each the SHA-256 of an image as given, and the image limits of the envelope
        the images were fitted into (``_IMAGE_LIMIT_KEYS``, in that order; not
        ``provider`` or ``notes``, which shape nothing). Fitting is deterministic given the
        image and those limits, so changing a model's limits, in the registry or in
        ``DecisionModelConfig.capabilities``, never reuses answers about differently fitted
        images. A request without images has the key it had before image support;
        ``envelope`` is then ignored.

        Raises:
            ValueError: If ``assets`` is not empty and ``envelope`` is ``None``.
        """
        parts: list[object] = [_api_model_id(self.config.model), self._base_url, state, questions]
        if assets:
            if envelope is None:
                raise ValueError(
                    "A request carrying images needs the envelope they were fitted into "
                    "(envelope=), which is part of its cache key"
                )
            parts.append(
                {
                    "assets": sorted(assets),
                    "envelope": _envelope_key(envelope),
                }
            )
        if self._cache_namespace is not None:
            parts.append({"namespace": self._cache_namespace})
        content = _canonical_json(parts)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def prepare_assets(
        self, images: Mapping[str, Image], *, envelope: Mapping[str, Any]
    ) -> dict[str, AssetImage]:
        """The SDK assets of a request carrying ``images``, each fitted for System One.

        Each image is fitted into the envelope the model accepts (``_fit_for_system_one``):
        passed through unchanged when System One takes it as it is, else re-encoded, and
        resized or padded when its size is outside the envelope. The decision model judges
        the fitted image. Decoding and encoding are CPU work, so call this off the event
        loop (``asyncio.to_thread``). The request's limit on all its images together
        (``max_request_bytes``) is the caller's to check, on the assets returned.

        Args:
            images: The images a state refers to, keyed by their references
                (``state_images``).
            envelope: The images the model accepts: the judge's capabilities
                (``_judge_capabilities``: ``DecisionModelConfig.capabilities``, else its
                registry entry). Pass the same envelope to ``system_one``.

        Returns:
            ``typesafe_sdk.Image`` assets under the same keys, in the same order.

        Raises:
            ImportError: If the installed TypeSafe SDK has no ``Image`` (before 0.7.5); only
                when ``images`` is not empty.
            OSError: If a file-backed image that does not hold its bytes cannot be read.
            ValueError: If an image cannot be decoded, or is over the envelope's size limit
                even once fitted. The message names the image.
        """
        if not images:
            return {}
        for image in images.values():
            if image.kind != "image":
                raise _configuration_error(
                    ValueError(
                        f"{image!r} cannot be sent to {self.config.model!r}: the TypeSafe "
                        "client sends images only"
                    )
                )
        asset_type = _sdk_image_type(self._typesafe)
        return {
            reference: asset_type(_fit_for_system_one(image, envelope=envelope)[0])
            for reference, image in images.items()
        }

    def _cached_response(self, cache_key: str) -> SystemOneResponse | None:
        """The cached response for ``cache_key``; an unreadable entry counts as a miss."""
        cached = self._ensure_cache().get(cache_key)
        if cached is None:
            return None
        try:
            response = self._typesafe.SystemOneResponse.model_validate_json(cached)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Ignoring an unreadable decision-model cache entry %s... (asking the endpoint "
                "again and replacing it): %s",
                cache_key[:8],
                exc,
            )
            return None
        logger.debug("Cache hit for %s...", cache_key[:8])
        return response

    def _new_http_client(self) -> httpx2.AsyncClient:
        """A new HTTP client for an SDK client, holding ``self._connections`` connections.

        Its timeout times each HTTP operation but not a wait for a connection
        (``pool=None``), which is local, not the endpoint's. Building it reads the
        environment's TLS and proxy settings, as building any ``httpx2`` client does.
        """
        import httpx2

        return httpx2.AsyncClient(
            limits=httpx2.Limits(max_connections=self._connections),
            timeout=httpx2.Timeout(self.config.timeout, pool=None),
        )

    @contextlib.asynccontextmanager
    async def _lease_sdk_client(
        self,
    ) -> AsyncIterator[tuple[AsyncTypeSafeClient, asyncio.Semaphore]]:
        """Lease the running loop's SDK client and its connection slots.

        The first request in flight on a loop creates them: an SDK client whose HTTP client
        (``_new_http_client``) holds ``max_parallel_requests`` connections
        (``_DEFAULT_CONNECTIONS`` without a limit), and a semaphore with one slot per
        connection. A request holding a slot thus always finds a free connection. If the
        environment no longer lets an HTTP client be built, the request is not sent and
        raises ``TypeSafeAPIConnectionError`` (``infrastructure``).

        The last request to finish on a loop closes that loop's client there, the only place
        its connections can be closed; the SDK client closes the HTTP client it was given. A
        failure to close is logged, not raised: the request itself has already succeeded or
        failed on its own terms.
        """
        loop = asyncio.get_running_loop()
        lease = self._sdk_clients.get(loop)
        if lease is None:
            try:
                http_client = self._new_http_client()
            except Exception as exc:
                # One was built at construction, so the environment has changed since.
                raise self._typesafe.TypeSafeAPIConnectionError(
                    "Request not sent: no HTTP client can be built with the environment's TLS "
                    f"and proxy settings ({type(exc).__name__}: {exc})"
                ) from exc
            sdk_client = self._typesafe.AsyncTypeSafeClient(
                api_key=self._api_key,
                base_url=self._base_url,
                model=_api_model_id(self.config.model),
                headers=self.config.extra_headers,
                retry=self._retry_policy,
                http_client=http_client,  # the SDK takes its timeout from it
            )
            lease = (sdk_client, asyncio.Semaphore(self._connections), 0)
        sdk_client, connection_slots, in_flight = lease
        self._sdk_clients[loop] = (sdk_client, connection_slots, in_flight + 1)
        try:
            yield sdk_client, connection_slots
        finally:
            sdk_client, connection_slots, in_flight = self._sdk_clients[loop]
            if in_flight > 1:
                self._sdk_clients[loop] = (sdk_client, connection_slots, in_flight - 1)
            else:
                del self._sdk_clients[loop]
                try:
                    await sdk_client.aclose()
                except Exception:
                    logger.warning("Closing a decision-model SDK client failed", exc_info=True)


# =============================================================================
# Framing: the shared state and one question per criterion
# =============================================================================

_MAX_CHOICE_OPTIONS = 255
"""Most options one Choice question may offer (a System One API limit)."""

_MIN_SCORE_LEVELS, _MAX_SCORE_LEVELS = 2, 10
"""Fewest and most levels one Score question may offer (a System One API limit)."""

_GEMINI_MAX_SCORE_LEVELS = 255
"""Most levels one Score question may offer under Gemini's Decisions API."""

_BINARY_VERDICTS = (CriterionVerdict.MET, CriterionVerdict.UNMET, CriterionVerdict.CANNOT_ASSESS)
"""The verdicts a binary Choice question offers, in the order it offers them."""

_QuestionKind = Literal["noul", "choice", "score"]


def question_id(criterion_idx: int) -> str:
    """Id of the question posing criterion ``criterion_idx``: ``"c{criterion_idx}"``.

    ``criterion_idx`` is the criterion's index in the effective rubric (the rubric after NA
    options are guaranteed), the same index that keys option shuffling and, when an LLM
    judge is called per criterion, few-shot selection, so ids are unique and stable even for
    unnamed or duplicate-named criteria.
    """
    return f"c{criterion_idx}"


def _asset_reference(image: Image) -> str:
    """The text standing for ``image`` in a decision model's state: ``<image:{sha256}>``.

    The reference is the full SHA-256 of the image's bytes (``Image.digest``), so it is the
    same on every run, and the same for an image that occurs twice. The request sends the
    image as the asset of that name (``state_images``); System One finds the reference
    anywhere inside a string of the state. Other media are named by their kind
    (``Media.kind``): ``<audio:{sha256}>``, ``<video:{sha256}>``, ``<pdf:{sha256}>``.

    Raises:
        OSError: If a file-backed image that does not hold its bytes cannot be read.
        ValueError: If that file is not a supported image.
    """
    return f"<{image.kind}:{image.digest}>"


def _state_text(content: Content) -> str:
    """``content`` as a string of the state: its text, each image's reference in its place.

    Text is returned as it is (a ``str`` as the same object), so a text-only state is the
    state built before images existed.

    Raises:
        As ``_asset_reference``.
    """
    normalized = _normalize_content(content)
    if isinstance(normalized, str):
        return normalized
    return "".join(
        _asset_reference(part) if isinstance(part, Image) else part for part in normalized
    )


def state_images(*contents: Content | None) -> dict[str, Image]:
    """The images a state built from ``contents`` refers to, keyed by their references.

    Images are taken in order, ``contents`` one after another (pass the submission, the
    query and the reference submission, as ``build_state`` lays them out; ``None`` is
    skipped); an image that occurs again, in any of them, is kept once, where it first
    occurs. Text-only contents give ``{}``.

    Raises:
        As ``_asset_reference``.
    """
    images: dict[str, Image] = {}
    for content in contents:
        if content is not None:
            for image in _images(content):
                images.setdefault(_asset_reference(image), image)
    return images


def build_state(
    to_grade: Content,
    *,
    query: Content | None = None,
    reference_submission: Content | None = None,
    guidelines: str | None = None,
) -> dict[str, str]:
    """The state a decision model judges: every question of the item's request sees it.

    Field names mirror the XML tags of the LLM judge's user prompt. Optional fields appear
    only when present (non-empty, the rule the LLM user prompt applies; for guidelines, not
    blank, the rule of ``Rubric.guidelines``), in this order:

    - ``"guidelines"``: the rubric's guidelines, verbatim. Sent once per request whatever
      the number of criteria, and, being part of the state, part of the response cache key.
    - ``"input"``: the query that prompted the submission.
    - ``"reference_submission"``: an exemplar response, for calibration.
    - ``"submission"``: the text to grade, sent unchanged. When ``to_grade`` is text
      holding a ``<thinking>`` or ``<output>`` section (``Grader.grade`` flattens a
      ``{"thinking", "output"}`` submission into such sections), the parts recovered by
      ``parse_thinking_output`` are sent as ``"thinking"`` and ``"output"`` instead, both
      always, ``"thinking"`` possibly empty. Only an opening marker followed by its
      closing marker is a section; other text, stray markers included, is a plain
      submission, and so is a document (content holding images), whatever its text.

    Content holding images is written as its text with each image's reference,
    ``<image:{sha256}>``, where the image is (``_state_text``); the request sends the
    images as the assets ``state_images`` collects under those references. Text is sent
    exactly as before images existed.

    Args:
        to_grade: The submission, as ``CriterionGrader.judge`` receives it.
        query: The input that prompted the submission.
        reference_submission: An exemplar response for grading context.
        guidelines: The rubric's guidelines.

    Returns:
        The state, a JSON object of strings.

    Raises:
        TypeError: If ``guidelines`` is neither a ``str`` nor ``None``, or a content
            argument is not ``Content``.
        OSError: If a file-backed image that does not hold its bytes cannot be read.
        ValueError: If that file is not a supported image.
    """
    state: dict[str, str] = {}
    guidelines = _normalize_guidelines(guidelines)
    if guidelines is not None:
        state["guidelines"] = guidelines
    query_text = None if query is None else _state_text(query)
    if query_text:
        state["input"] = query_text
    reference_text = None if reference_submission is None else _state_text(reference_submission)
    if reference_text:
        state["reference_submission"] = reference_text
    submission = _normalize_content(to_grade)
    if isinstance(submission, str) and _has_thinking_output_sections(submission):
        sections = parse_thinking_output(submission)
        state["thinking"] = sections.get("thinking", "")
        state["output"] = sections.get("output", "")
    else:
        state["submission"] = _state_text(submission)
    return state


def _question_kind(criterion: Criterion, config: DecisionModelConfig) -> _QuestionKind:
    """The question type posing ``criterion`` under ``config``'s framings."""
    if criterion.options is None:
        return "choice" if config.binary_framing == "choice" else "noul"
    if criterion.scale_type == "ordinal" and config.ordinal_framing == "score":
        return "score"
    return "choice"


def _framed_instructions(
    requirement: str, state: Mapping[str, object], outcomes: tuple[str, str] | None = None
) -> str:
    """Framed instructions for a binary criterion: task, context sentences, criterion.

    The task sentence names the judged state field (``submission``, or ``output`` when the
    state splits a structured submission); each optional state field the judgment depends
    on adds its usage sentence, in state order (``guidelines``, then
    ``reference_submission``); the requirement comes last, verbatim, after the
    ``"Criterion: "`` label. Every sentence is a ``prompts.py`` constant. ``outcomes``, the
    definitions of the yes and no outcomes, adds a sentence stating them before the
    criterion, for an API whose yes/no question has no fields for them.
    """
    structured = "output" in state
    sentences = [
        DECISION_MODEL_THINKING_OUTPUT_TASK_INSTRUCTION
        if structured
        else DECISION_MODEL_TASK_INSTRUCTION
    ]
    if "guidelines" in state:
        sentences.append(DECISION_MODEL_GUIDELINES_INSTRUCTION)
    if "reference_submission" in state:
        judged = "output" if structured else "submission"
        sentences.append(DECISION_MODEL_REFERENCE_INSTRUCTION.format(judged=judged))
    if outcomes is not None:
        met, unmet = outcomes
        sentences.append(DECISION_MODEL_OUTCOMES_INSTRUCTION.format(met=met, unmet=unmet))
    sentences.append(DECISION_MODEL_CRITERION_PREFIX + requirement)
    return " ".join(sentences)


def _choice_labels(criterion: Criterion) -> list[str]:
    """A multi-choice criterion's option labels, as the keys of its Choice question.

    Raises:
        ValueError: If a Choice question cannot express the options: a label repeats
            (Choice options are keyed by label) or there are more options than one Choice
            question may offer. ``Criterion`` refuses repeated labels and a scored
            option labelled as the NA option ``Criterion.with_guaranteed_na_option`` adds to
            a criterion without one, so a label repeats here only in a criterion built
            without validation (``model_copy``, ``model_construct``).
    """
    labels = [option.label for option in criterion.options or []]
    repeated = [label for label, count in Counter(labels).items() if count > 1]
    if repeated:
        raise ValueError(
            "a Choice question is keyed by option label, and these option labels are not "
            f"unique: {repeated!r}"
        )
    if len(labels) > _MAX_CHOICE_OPTIONS:
        raise ValueError(
            f"the criterion has {len(labels)} options, and a Choice question offers at most "
            f"{_MAX_CHOICE_OPTIONS}"
        )
    return labels


def _max_score_levels(config: DecisionModelConfig) -> int:
    """Most levels one Score question may offer the model ``config`` names: 255 for Gemini's
    Decisions API, else 10 (System One, and the OpenAI Decisions API)."""
    return _GEMINI_MAX_SCORE_LEVELS if _provider(config) == "gemini" else _MAX_SCORE_LEVELS


def _score_levels(criterion: Criterion, max_levels: int = _MAX_SCORE_LEVELS) -> list[int]:
    """Original option indices of a criterion's Score levels: its non-NA options, in order.

    Raises:
        ValueError: If the number of non-NA options is outside what one Score question may
            offer (``_MIN_SCORE_LEVELS`` to ``max_levels``).
    """
    levels = [i for i, option in enumerate(criterion.options or []) if not option.na]
    if not _MIN_SCORE_LEVELS <= len(levels) <= max_levels:
        raise ValueError(
            f"the criterion has {len(levels)} non-NA levels, and a Score question takes "
            f"{_MIN_SCORE_LEVELS} to {max_levels}"
        )
    return levels


def _question_spec(
    criterion: Criterion,
    config: DecisionModelConfig,
    state: Mapping[str, object],
) -> dict[str, Any]:
    """One criterion of the effective rubric as a question, in no API's own types.

    The spec is a plain dict in the System One question schema, which every decision-model
    API's questions can be written from: ``"type"`` (``"noul"``, ``"choice"`` or
    ``"score"``, as ``_question_kind`` says), ``"instructions"``, and ``"criteria"``:

    - ``"noul"``: ``None`` for the bare framing, else ``{"true": ..., "false": ...}``, the
      definitions of the yes and no outcomes.
    - ``"choice"``: the option keys mapped to their descriptions (``None`` for an option
      with none), in the order offered.
    - ``"score"``: the level labels, lowest first.

    ``build_question`` documents what each framing puts in them.

    Raises:
        ValueError: If the question cannot express the criterion (``_choice_labels``,
            ``_score_levels``).
    """
    kind = _question_kind(criterion, config)
    requirement = criterion.requirement
    if criterion.options is not None:
        if kind == "score":
            levels = _score_levels(criterion, _max_score_levels(config))
            labels = [criterion.options[i].label for i in levels]
            return {"type": kind, "instructions": requirement, "criteria": labels}
        return {
            "type": kind,
            "instructions": requirement,
            "criteria": dict.fromkeys(_choice_labels(criterion)),
        }
    if config.binary_framing == "noul":
        return {"type": kind, "instructions": requirement, "criteria": None}
    negative = criterion.weight < 0
    met = NEGATIVE_MET_DEFINITION if negative else MET_DEFINITION
    unmet = NEGATIVE_UNMET_DEFINITION if negative else UNMET_DEFINITION
    if kind == "noul":
        # OpenAI's predicate has no fields for the outcomes' definitions: its instructions
        # state them.
        in_instructions = (met, unmet) if _provider(config) == "openai" else None
        instructions = _framed_instructions(requirement, state, in_instructions)
        return {
            "type": kind,
            "instructions": instructions,
            "criteria": {"true": met, "false": unmet},
        }
    definitions = (met, unmet, CANNOT_ASSESS_DEFINITION)
    return {
        "type": kind,
        "instructions": _framed_instructions(requirement, state),
        "criteria": {
            verdict.value: definition
            for verdict, definition in zip(_BINARY_VERDICTS, definitions, strict=True)
        },
    }


def build_question(
    criterion: Criterion,
    config: DecisionModelConfig,
    state: Mapping[str, object],
) -> Noul | Choice | Score:
    """Pose one criterion of the effective rubric as a decision-model question.

    The requirement and every option label are sent verbatim; only the structure around
    them depends on the framing:

    - Binary, ``binary_framing="noul"``: ``Noul(instructions=requirement)``.
    - Binary, ``"noul_framed"``: ``Noul`` whose instructions are the framed instructions
      and whose yes/no outcomes carry the MET/UNMET definitions of the LLM judge's system
      prompt (its negative-criterion definitions for a negative weight).
    - Binary, ``"choice"``: ``Choice`` over ``MET``, ``UNMET`` and ``CANNOT_ASSESS`` with the
      same definitions and the framed instructions.
    - Multi-choice, nominal, or ordinal with ``ordinal_framing="choice"``: ``Choice`` whose
      keys are the option labels, NA option included, with no descriptions.
    - Multi-choice, ordinal with ``ordinal_framing="score"``: ``Score`` whose levels are the
      labels of the non-NA options, in order.

    Framed instructions (``prompts.py`` constants) ask whether the criterion is satisfied
    by the ``submission``, or by the ``output`` with the ``thinking`` as context only when
    ``state`` splits a structured submission; ``guidelines`` in ``state`` add their
    precedence rule ("Apply the `guidelines`; the criterion text governs."), then a
    ``reference_submission`` its usage rule. The requirement ends them, after
    ``"Criterion: "``. Bare Noul and multi-choice questions get no such text: they see
    those fields only through the state.

    Args:
        criterion: The criterion, as evaluated (after its NA option is guaranteed).
        config: The decision model's configuration, which selects the framings.
        state: The item's state, from ``build_state``. Only which fields it holds matters.

    Returns:
        The SDK question object, built from the criterion's ``_question_spec``.

    Raises:
        ValueError: If the question cannot express the criterion: repeated option labels
            or more than 255 options for a Choice, or fewer than 2 or more than 10 non-NA
            options for a Score. ``classify_grading_error`` routes it as ``parse``.
        ImportError: If the TypeSafe SDK is not installed.
    """
    sdk = _import_typesafe_sdk()
    spec = _question_spec(criterion, config, state)
    instructions, criteria = spec["instructions"], spec["criteria"]
    if spec["type"] == "score":
        return sdk.Score(instructions=instructions, criteria=criteria)
    if spec["type"] == "choice":
        return sdk.Choice(instructions=instructions, criteria=criteria)
    if criteria is None:  # the bare framing: no criteria is sent, not an empty one
        return sdk.Noul(instructions=instructions)
    return sdk.Noul(instructions=instructions, criteria=criteria)


def _describe(criterion: Criterion, criterion_idx: int) -> str:
    """How messages name a criterion: its question id, and its name when it has one."""
    qid = question_id(criterion_idx)
    return f"criterion {qid} ({criterion.name!r})" if criterion.name else f"criterion {qid}"


def build_questions(
    rubric: Sequence[Criterion],
    config: DecisionModelConfig,
    state: Mapping[str, object],
) -> tuple[dict[str, Question], dict[int, ValueError]]:
    """Pose every criterion of the effective rubric, for one request.

    Questions are built before anything is sent. A criterion whose question cannot be built
    is left out of the request, not failed with it: it gets its own error, and every other
    criterion still goes into the single request under its original id.

    Args:
        rubric: The effective rubric (NA options already guaranteed), in order.
        config: The decision model's configuration.
        state: The item's state, from ``build_state``.

    Returns:
        ``(questions, errors)``: the questions keyed by ``question_id(criterion_idx)`` in
        rubric order, and a ``ValueError`` per criterion index that could not be posed
        (``classify_grading_error`` routes it as ``parse``). When ``questions`` is empty
        there is nothing to send.
    """
    questions: dict[str, Question] = {}
    errors: dict[int, ValueError] = {}
    for criterion_idx, criterion in enumerate(rubric):
        try:
            questions[question_id(criterion_idx)] = build_question(criterion, config, state)
        except ValueError as exc:
            error = ValueError(
                f"Cannot pose {_describe(criterion, criterion_idx)} to the decision model: {exc}"
            )
            error.__cause__ = exc
            errors[criterion_idx] = error
    return questions, errors


# =============================================================================
# Answers: one report per criterion, and the confidence of what was selected
# =============================================================================


def selection_confidence(p_selected: float, n_outcomes: int) -> float:
    """A judge's support for the outcome it selected, in [0, 1].

    ``clamp((K * p - 1) / (K - 1), 0, 1)`` for ``K = n_outcomes`` offered and the selected
    outcome's probability ``p``: ``1.0`` when ``p`` is 1, ``0.0`` at chance (``p = 1/K``)
    or below. For the most probable of a Choice's options this is TypeSafe's reported
    confidence; for a Noul verdict at ``decision_threshold=0.5`` it is ``2 * |p - 0.5|``.
    An outcome can be selected without being the most probable (a Score level snapped
    from the expected score, a Noul verdict under a threshold other than 0.5); when its
    probability is at or below chance, the confidence is ``0.0``: no support for the
    outcome issued.

    Args:
        p_selected: Probability of the selected outcome, in [0, 1].
        n_outcomes: Number of outcomes offered, at least 2.

    Returns:
        The confidence.

    Raises:
        ValueError: If ``n_outcomes`` is not an integer >= 2 or ``p_selected`` is not a
            number in [0, 1].
    """
    n = _as_int(n_outcomes)
    if n is None or n < 2:
        raise ValueError(f"n_outcomes must be an integer >= 2; got {n_outcomes!r}")
    if not (_is_real_number(p_selected) and 0 <= p_selected <= 1):
        raise ValueError(f"p_selected must be a number in [0, 1]; got {p_selected!r}")
    return min(1.0, max(0.0, (n * p_selected - 1) / (n - 1)))


def _checked_probability(value: object, what: str) -> float:
    """``value`` as a probability, or ``ValueError`` naming ``what`` it was meant to be."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1:
        return float(value)  # NaN fails both comparisons and is rejected
    raise ValueError(f"{what}, {value!r}, is not a number in [0, 1]")


_Outcome = TypeVar("_Outcome", str, int)


def _checked_probabilities(
    probabilities: object, offered: Sequence[_Outcome]
) -> dict[_Outcome, float]:
    """An answer's probabilities, checked to cover exactly the ``offered`` outcomes.

    The values are the endpoint's own, unrenormalized: they sum to 1 only approximately
    when the endpoint rounds them.

    Raises:
        ValueError: If an offered outcome has no probability, a probability is for an
            outcome not offered, or a probability is not a number in [0, 1].
    """
    if not isinstance(probabilities, Mapping) or set(probabilities) != set(offered):
        given = list(probabilities) if isinstance(probabilities, Mapping) else probabilities
        raise ValueError(
            f"its probabilities must cover exactly the outcomes offered, {list(offered)!r}; "
            f"got {given!r}"
        )
    by_outcome = cast(Mapping[_Outcome, object], probabilities)
    return {
        outcome: _checked_probability(by_outcome[outcome], f"the probability of {outcome!r}")
        for outcome in offered
    }


def _snapped_level(expected: float, n_levels: int) -> int:
    """The level an expected Score snaps to: ``round(expected)`` clamped to the scale.

    ``round`` is Python's, half to even (0.5 snaps to 0, 1.5 to 2), with no tolerance band.
    Halves go down as often as up, so snapping adds no systematic bias toward either end
    of the scale, and the snap does not depend on the criterion's weight sign.
    """
    return min(max(round(expected), 0), n_levels - 1)


def _report(
    criterion: Criterion,
    *,
    probabilities: dict[str, float],
    confidence: float,
    verdict: CriterionVerdict | None = None,
    multi_choice_verdict: MultiChoiceVerdict | None = None,
) -> CriterionReport:
    """The criterion's report: its own fields, the outcome, and no explanation."""
    return CriterionReport(
        **{name: getattr(criterion, name) for name in Criterion.model_fields},
        verdict=verdict,
        multi_choice_verdict=multi_choice_verdict,
        reason=None,
        reasoning=None,
        probabilities=probabilities,
        confidence=confidence,
    )


def _binary_report(
    criterion: Criterion, answer: Any, config: DecisionModelConfig
) -> CriterionReport:
    """Report for a binary criterion's Noul or Choice answer."""
    if answer.type == "noul":
        p = _checked_probability(answer.noul, "its probability of yes")
        threshold = config.decision_threshold
        if p > threshold:
            verdict = CriterionVerdict.MET
        elif p < threshold:
            verdict = CriterionVerdict.UNMET
        else:  # exactly at the threshold: the ensemble tie rule
            verdict = _binary_worst_verdict(criterion.weight)
        probabilities = {CriterionVerdict.MET.value: p, CriterionVerdict.UNMET.value: 1.0 - p}
    else:
        offered = [verdict.value for verdict in _BINARY_VERDICTS]
        probabilities = _checked_probabilities(answer.probabilities, offered)
        if answer.choice not in offered:
            raise ValueError(
                f"its choice {answer.choice!r} is not one of the verdicts offered, {offered!r}"
            )
        verdict = CriterionVerdict(answer.choice)
    return _report(
        criterion,
        verdict=verdict,
        probabilities=probabilities,
        confidence=selection_confidence(probabilities[verdict.value], len(probabilities)),
    )


def _multi_choice_report(
    criterion: Criterion, answer: Any, config: DecisionModelConfig
) -> CriterionReport:
    """Report for a multi-choice criterion's Choice or Score answer."""
    options = criterion.options or []
    if answer.type == "score":
        levels = _score_levels(criterion, _max_score_levels(config))
        by_level = _checked_probabilities(answer.probabilities, list(range(len(levels))))
        expected = answer.score
        if not (_is_real_number(expected) and math.isfinite(expected)):
            raise ValueError(f"its expected score, {expected!r}, is not a finite number")
        # NA is not a level, so a Score answer never abstains.
        selected = levels[_snapped_level(expected, len(levels))]
        probabilities = {str(levels[level]): p for level, p in by_level.items()}
    else:
        labels = _choice_labels(criterion)
        by_label = _checked_probabilities(answer.probabilities, labels)
        if answer.choice not in labels:
            raise ValueError(f"its choice {answer.choice!r} is not one of the option labels")
        selected = labels.index(answer.choice)
        probabilities = {str(index): by_label[label] for index, label in enumerate(labels)}
    option = options[selected]
    return _report(
        criterion,
        multi_choice_verdict=MultiChoiceVerdict(
            selected_index=selected,
            selected_label=option.label,
            value=option.value,
            na=option.na,
        ),
        probabilities=probabilities,
        confidence=selection_confidence(probabilities[str(selected)], len(probabilities)),
    )


def answer_to_report(
    criterion: Criterion,
    criterion_idx: int,
    answers: Mapping[str, Answer],
    config: DecisionModelConfig,
) -> CriterionReport:
    """Map the decision model's answer for one criterion to its ``CriterionReport``.

    The answer is the one under ``question_id(criterion_idx)``; it must be of the type the
    criterion was posed as (``build_question``).

    - Noul: P(yes) is P(MET). Above ``decision_threshold`` the verdict is MET, below it
      UNMET; exactly at it, the worst case for the weight sign (``_binary_worst_verdict``,
      the ensemble tie rule). ``probabilities`` is ``{"MET": p, "UNMET": 1 - p}``.
    - Binary Choice: the selected option is the verdict; ``CANNOT_ASSESS`` is an
      abstention. ``probabilities`` has the three verdict values as keys.
    - Multi-choice Choice: the option whose label equals the choice; the NA option sets
      ``na=True``. ``probabilities`` has ``str(i)`` for every option ``i``, NA included.
    - Score: level ``round(score)`` (Python's half-to-even ``round``) clamped to the scale,
      mapped to its original option index. ``probabilities`` has ``str(i)`` for the non-NA
      options only: NA was not offered, so it is absent, not ``0.0``. A Score-framed
      criterion cannot abstain.

    Probability keys follow the rubric's original option order. A multi-choice report's
    ``value`` is the selected option's ``value``, never a fractional expected score.
    ``confidence`` is ``selection_confidence`` of the selected outcome, over the outcomes
    offered. A decision model gives no explanation: ``reason`` and ``reasoning`` are
    ``None``.

    Args:
        criterion: The criterion, as evaluated (after its NA option is guaranteed).
        criterion_idx: Its index in the effective rubric.
        answers: The response's answers, keyed by question id.
        config: The decision model's configuration (framings and ``decision_threshold``).

    Returns:
        The criterion's report.

    Raises:
        ValueError: If there is no answer for the criterion, the answer has the wrong type,
            selects an outcome that was not offered, or has malformed probabilities, or if
            the criterion cannot be posed at all. ``classify_grading_error`` routes it as
            ``parse``.
    """
    describe = _describe(criterion, criterion_idx)
    answer = answers.get(question_id(criterion_idx))
    if answer is None:
        raise ValueError(f"The decision model returned no answer for {describe}")
    try:
        expected_type = _question_kind(criterion, config)
        answer_type = getattr(answer, "type", None)
        if answer_type != expected_type:
            raise ValueError(f"expected a {expected_type} answer, got {answer_type!r}")
        if criterion.options is None:
            return _binary_report(criterion, answer, config)
        return _multi_choice_report(criterion, answer, config)
    except ValueError as exc:
        raise ValueError(f"Unusable decision-model answer for {describe}: {exc}") from exc


__all__ = ["BinaryFraming", "DecisionModelConfig", "OrdinalFraming"]
