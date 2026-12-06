"""Decision-model clients for APIs other than TypeSafe's SDK.

``autorubric.decision`` defines the judge-facing parts every decision model shares: the
configuration (``DecisionModelConfig``), the state and the questions a rubric becomes, and
the mapping from answers to reports. It also holds the TypeSafe client
(``DecisionModelClient``), which talks to a System One endpoint through the TypeSafe SDK.

This module holds the other clients, all subclasses of ``_DecisionClient``:

- ``_OpenAIClient``: the OpenAI Decisions API (backed by GPT-6-Luna): ``openai/`` models,
  e.g. ``openai/gpt-6-luna``.
- ``_GeminiClient``: Gemini's Decisions API (``gemini/`` models, e.g.
  ``gemini/gemini-decision-1``).
- ``_OpenRouterClient``: OpenRouter's Decisions API (``openrouter/`` models, e.g.
  ``openrouter/microsoft/microsoft-decision-1.1``).
- ``_SystemOneServerClient``: a System One model served over plain JSON at ``api_base``
  (``systemone/`` models), such as an open model behind a local or remote HTTP server.
- ``_LocalDecisionClient``: a System One model run in this process by
  ``DecisionModelConfig.backend``.

The HTTP clients send their requests with ``httpx``, not with a vendor SDK, so one
implementation gives every provider the same retries, timeouts, rate limiting, response
cache and error routing, and none needs an optional dependency. ``decision_client`` builds
the client a config names.
"""

from __future__ import annotations

import abc
import asyncio
import base64
import contextlib
import email.utils
import hashlib
import inspect
import json
import logging
import math
import os
import time
import weakref
from collections.abc import AsyncIterator, Mapping, Sequence
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import httpx
import litellm

from autorubric.content import Image, _kind_of
from autorubric.decision import (
    _DEFAULT_CONNECTIONS,
    _LOCAL_PROVIDER,
    _SYSTEM_ONE_PATH,
    _SYSTEM_ONE_SERVER,
    _TYPESAFE_PROVIDER,
    DecisionModelClient,
    DecisionModelConfig,
    _api_model_id,
    _canonical_json,
    _check_base_url,
    _DecisionClient,
    _describe,
    _encode_image,
    _envelope_key,
    _fit_for_system_one,
    _is_valid_api_key,
    _provider,
    _question_spec,
    _url_host,
    question_id,
)
from autorubric.llm import DecisionModelRequestError, ErrorCategory
from autorubric.rate_limit import RateLimitPool
from autorubric.types import Criterion, TokenUsage

logger = logging.getLogger(__name__)

_RETRIED_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
"""The HTTP statuses a request is tried again after: a request timeout, a rate limit and
server errors, as the TypeSafe SDK retries them."""

_CONFIGURATION_STATUSES = frozenset({401, 402, 403, 404})
"""The HTTP statuses that say the judge is misconfigured: an invalid key, no credits, no
access, and an unknown model or endpoint."""

_REQUEST_STATUSES = frozenset({400, 413, 422})
"""The HTTP statuses that refuse this request, not the judge: it is malformed, too large or
unprocessable. They fail the item's criteria as ``parse`` errors (abstentions)."""

_LONGEST_BACKOFF = 5.0
"""The longest wait before a retry, in seconds, unless the endpoint's ``Retry-After`` says
otherwise: the TypeSafe SDK's ``RetryPolicy().backoff_max``."""

_MAX_ERROR_TEXT = 500
"""Most characters of a provider's error message an exception repeats."""

_ALL_MEDIA_KINDS = frozenset({"image", "audio", "video", "pdf"})

_sleep = asyncio.sleep
"""How a retry waits; replaced in tests."""


def _media_type(image_format: str) -> str:
    """The MIME type of a fitted image's format (``"png"`` or ``"jpeg"``)."""
    return f"image/{image_format}"


def _data_base64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds the endpoint asks to wait before a retry (``Retry-After``), if it says."""
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        pass
    else:
        return max(seconds, 0.0) if not math.isnan(seconds) else None
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(when.timestamp() - time.time(), 0.0)


def _object(value: object) -> Mapping[str, Any] | None:
    """``value`` when it is a JSON object, else ``None``."""
    return cast(Mapping[str, Any], value) if isinstance(value, Mapping) else None


def _error_message(body: object) -> str:
    """The message of a provider's error answer ``body``, as far as it has one."""
    message: object = body
    answer = _object(body)
    if answer is not None:
        message = answer.get("error", answer)
        error = _object(message)
        if error is not None:
            message = error.get("message") or error.get("detail") or error
    text = message if isinstance(message, str) else json.dumps(message, default=str)
    return text[:_MAX_ERROR_TEXT]


def _probabilities(given: object, *, keys_are_levels: bool = False) -> object:
    """An answer's probabilities as ``answer_to_report`` reads them.

    A Score answer's levels are integers, which JSON writes as strings (``"0"``, ``"1"``).
    Anything that is not a mapping, or a level that is not an integer, is returned as it
    is, for ``answer_to_report`` to refuse.
    """
    by_level = _object(given)
    if not keys_are_levels or by_level is None:
        return given
    try:
        return {int(level): p for level, p in by_level.items()}
    except (TypeError, ValueError):
        return given


def _system_one_answer(answer: object) -> SimpleNamespace:
    """A System One answer (a JSON object) as the object ``answer_to_report`` reads.

    An answer of another shape, a refusal included, keeps its ``type`` (or has none), which
    ``answer_to_report`` refuses as not the type the criterion was posed as.
    """
    answer = _object(answer)
    if answer is None:
        return SimpleNamespace(type=None)
    kind = answer.get("type")
    return SimpleNamespace(
        type=kind,
        noul=answer.get("noul"),
        choice=answer.get("choice"),
        score=answer.get("score"),
        probabilities=_probabilities(answer.get("probabilities"), keys_are_levels=kind == "score"),
    )


def _system_one_answers(response: Mapping[str, Any]) -> dict[str, SimpleNamespace]:
    """The answers of a System One response, keyed by question id.

    Raises:
        ValueError: If the response has no ``answers`` object.
    """
    answers = response.get("answers")
    if not isinstance(answers, Mapping):
        raise ValueError(
            f"The decision model's response has no answers object: {str(response)[:200]}"
        )
    return {str(qid): _system_one_answer(answer) for qid, answer in answers.items()}


def _system_one_questions(specs: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Question specs (``_question_spec``) as a System One request's questions.

    A spec is already in the System One question schema; a bare yes/no question sends no
    ``criteria``, not an empty one.
    """
    return {
        qid: {
            key: value for key, value in spec.items() if not (key == "criteria" and value is None)
        }
        for qid, spec in specs.items()
    }


def _system_one_assets(assets: Mapping[str, tuple[bytes, str]]) -> dict[str, dict[str, str]]:
    """Prepared assets as a System One JSON request's ``assets``: each keyed by the reference
    the state holds for it, with its ``type`` (``"image"``, ``"audio"``, ``"video"`` or
    ``"pdf"``), its ``format`` (the subtype of its media type: ``"png"`` or ``"jpeg"`` for
    an image, ``"wav"``, ``"mp4"``, ``"pdf"``, ...) and its base64 data."""
    return {
        reference: {
            "type": _kind_of(media_type) or "image",
            "format": media_type.partition("/")[2],
            "data_base64": _data_base64(data),
        }
        for reference, (data, media_type) in assets.items()
    }


def _count(value: object) -> int:
    """A token count as an ``int``; a count the endpoint does not report counts as 0."""
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


class _PlainDecisionClient(_DecisionClient):
    """A decision-model client that builds its requests and reads its answers as plain JSON.

    Shared by every client of this module. Questions are the rubric's question specs
    (``_question_spec``), keyed by question id; a subclass writes them, the state and the
    assets as its API's request (``_request``), sends it (``_send``) and reads the response,
    a JSON object, back (``answers``, ``token_usage``, ``completion_cost``). Assets are the
    fitted bytes of each image with its MIME type, keyed by the reference the state holds.

    The response cache stores a response as its JSON text, usage included, under a key over
    the provider, the model, the endpoint and the request as sent.
    """

    provider: ClassVar[str]
    """The provider this client calls, as a manifest records it."""

    max_questions: ClassVar[int | None] = None
    """Most questions one request may hold, when the API sets a limit."""

    def __init__(self, config: DecisionModelConfig, *, cache_namespace: str | None = None) -> None:
        super().__init__(config, cache_namespace=cache_namespace)
        self._model = _api_model_id(config.model)

    @property
    def _endpoint(self) -> str | None:
        """What a cache key names as where requests go; ``None`` for a model in this process."""
        return None

    def _check_question(self, spec: Mapping[str, Any]) -> None:
        """Raise ``ValueError`` for a question spec this client's API cannot take."""

    def pose(
        self, rubric: Sequence[Criterion], state: Mapping[str, object]
    ) -> tuple[dict[str, Any], dict[int, ValueError]]:
        """The rubric's question specs, keyed by question id, and the criteria left out.

        A criterion whose question cannot be built (``_question_spec``), or that this API
        cannot take (``_check_question``), is left out and fails alone. A rubric with more
        criteria than one request may hold questions (``max_questions``) fails every one of
        them: nothing is sent.
        """
        questions: dict[str, Any] = {}
        errors: dict[int, ValueError] = {}
        for criterion_idx, criterion in enumerate(rubric):
            try:
                spec = _question_spec(criterion, self.config, state)
                self._check_question(spec)
            except ValueError as exc:
                error = ValueError(
                    f"Cannot pose {_describe(criterion, criterion_idx)} to the decision model: "
                    f"{exc}"
                )
                error.__cause__ = exc
                errors[criterion_idx] = error
            else:
                questions[question_id(criterion_idx)] = spec
        if self.max_questions is not None and len(questions) > self.max_questions:
            for criterion_idx, criterion in enumerate(rubric):
                errors.setdefault(
                    criterion_idx,
                    ValueError(
                        f"Cannot pose {_describe(criterion, criterion_idx)} to the decision "
                        f"model: the rubric has {len(questions)} questions, and one request "
                        f"to {self.config.model!r} holds at most {self.max_questions}"
                    ),
                )
            return {}, errors
        return questions, errors

    def check_sends_images(self) -> None:
        """Nothing to check: images are fitted and encoded with Pillow, a core dependency."""

    def prepare_assets(
        self, images: Mapping[str, Image], *, envelope: Mapping[str, Any]
    ) -> dict[str, tuple[bytes, str]]:
        """Each image fitted into ``envelope`` (``_fit_for_system_one``), as ``(bytes, MIME
        type)`` under its reference. Audio, video and PDFs are sent as their own bytes,
        unchanged, with their media type.

        Raises:
            OSError: If a file-backed image that does not hold its bytes cannot be read.
            ValueError: If an image cannot be decoded, or is over the envelope's size limit
                even once fitted.
        """
        assets: dict[str, tuple[bytes, str]] = {}
        for reference, image in images.items():
            if image.kind != "image":  # audio, video or a PDF is sent as it is
                assets[reference] = (image.read_bytes(), image.media_type)
                continue
            data, image_format = _fit_for_system_one(image, envelope=envelope, encode=_encode_image)
            assets[reference] = (data, _media_type(image_format))
        return assets

    def assets_size(self, assets: Mapping[str, tuple[bytes, str]]) -> int:
        """The fitted bytes ``assets`` hold together."""
        return sum(len(data) for data, _ in assets.values())

    @abc.abstractmethod
    def _request(
        self,
        state: Mapping[str, object],
        questions: Mapping[str, Mapping[str, Any]],
        assets: Mapping[str, tuple[bytes, str]] | None,
    ) -> Any:
        """The request for ``questions`` about ``state``, as this client sends it."""

    @abc.abstractmethod
    async def _send(self, request: Any) -> dict[str, Any]:
        """Send ``request``; the response as a JSON object."""

    def _cache_key(
        self,
        state: Mapping[str, object],
        questions: Mapping[str, Mapping[str, Any]],
        assets: Mapping[str, tuple[bytes, str]] | None,
        envelope: Mapping[str, Any] | None,
    ) -> str:
        """SHA-256 over the provider, the model, the endpoint and the request as sent.

        The request is named without its assets' bytes: a request carrying images adds
        their references, sorted (each the SHA-256 of an image as given), and the image
        limits of the envelope they were fitted into, as the TypeSafe client's key does.
        The client's ``cache_namespace`` is added when it has one.
        """
        parts: list[object] = [
            {"provider": self.provider, "model": self._model, "endpoint": self._endpoint},
            self._request(state, questions, None),
        ]
        if assets:
            parts.append({"assets": sorted(assets), "envelope": _envelope_key(envelope or {})})
        if self._cache_namespace is not None:
            parts.append({"namespace": self._cache_namespace})
        return hashlib.sha256(_canonical_json(parts).encode("utf-8")).hexdigest()

    def _cached_response(self, cache_key: str) -> dict[str, Any] | None:
        """The cached response for ``cache_key``; an unreadable entry counts as a miss."""
        cached = self._ensure_cache().get(cache_key)
        if cached is None:
            return None
        try:
            response = json.loads(cached)
            self.answers(response)
        except (TypeError, ValueError, AttributeError) as exc:
            logger.warning(
                "Ignoring an unreadable decision-model cache entry %s... (asking the model "
                "again and replacing it): %s",
                cache_key[:8],
                exc,
            )
            return None
        return response

    async def ask(
        self,
        state: Mapping[str, object],
        questions: Mapping[str, Mapping[str, Any]],
        *,
        assets: Mapping[str, tuple[bytes, str]] | None = None,
        envelope: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """One request: ``questions`` about ``state``, cached as ``config.cache_enabled`` says.

        Returns:
            The response, a JSON object. A cache hit returns the stored response, usage
            included.

        Raises:
            DecisionModelRequestError: The request failed after the configured attempts.
            ValueError: The response has no usable answers.
        """
        cache_key: str | None = None
        if self.config.cache_enabled:
            cache_key = self._cache_key(state, questions, assets, envelope)
            cached = self._cached_response(cache_key)
            if cached is not None:
                return cached
        response = await self._send(self._request(state, questions, assets or None))
        self.answers(response)  # a malformed response fails here, and is never cached
        if cache_key is not None:
            self._ensure_cache().set(cache_key, json.dumps(response), expire=self.config.cache_ttl)
        return response

    def answers(self, response: Mapping[str, Any]) -> Mapping[str, Any]:
        """The response's answers, keyed by question id (a System One response's)."""
        return _system_one_answers(response)

    @staticmethod
    def token_usage(response: Mapping[str, Any]) -> TokenUsage:
        """Token usage of a System One response: ``usage.input_tokens`` and
        ``usage.output_tokens``; a count it does not report counts as 0."""
        usage = response.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        prompt, completion = _count(usage.get("input_tokens")), _count(usage.get("output_tokens"))
        return TokenUsage(
            prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
        )

    def _priced_input(self, response: Mapping[str, Any]) -> float | None:
        """Cost at ``config.input_cost_per_token``: every input token at that price. ``None``
        when no price is configured."""
        price = self.config.input_cost_per_token
        if price is None:
            return None
        return self.token_usage(response).prompt_tokens * price

    def completion_cost(self, response: Mapping[str, Any]) -> float | None:
        """Cost in USD: input tokens times ``config.input_cost_per_token``, or ``None`` when
        no price is configured (the cost of a self-served model is not known)."""
        return self._priced_input(response)


class _HttpDecisionClient(_PlainDecisionClient):
    """A decision-model client that posts JSON to an HTTP endpoint with ``httpx``.

    Construction resolves and checks, once, what every request needs, so a misconfigured
    judge fails when the grader is built: the API key (``config.api_key``, else the
    provider's environment variables), the base URL (``config.api_base``, else the
    provider's default) and the extra headers.

    A request is retried, with exponential backoff and honouring ``Retry-After``, after a
    rate limit (429), a request timeout (408), a server error (5xx), a connection failure or
    a timeout, up to ``config.max_retries`` attempts and within a budget of ``max_retries *
    (timeout + 5)`` seconds counted from the first attempt, as the TypeSafe client's are. It
    waits its turn for ``config.max_parallel_requests`` (shared per host through
    ``RateLimitPool``) and for a connection before it is sent, so waiting counts against
    neither the timeout nor the budget.

    One ``httpx`` client is shared by the requests in flight together on an event loop and
    closed there when the last of them finishes, so no connection outlives its loop.
    """

    label: ClassVar[str]
    """The API's name in messages."""

    default_base_url: ClassVar[str | None] = None
    base_url_env: ClassVar[str | None] = None
    path: ClassVar[str]
    key_envs: ClassVar[tuple[str, ...]] = ()
    key_required: ClassVar[bool] = True

    owned_headers: ClassVar[frozenset[str]] = frozenset({"authorization", "content-type"})
    """The headers (lowercased) the client sets itself, which ``extra_headers`` cannot."""

    _transport: ClassVar[httpx.AsyncBaseTransport | None] = None
    """The transport of each HTTP client; ``None`` is ``httpx``'s own. Replaced in tests."""

    def __init__(self, config: DecisionModelConfig, *, cache_namespace: str | None = None) -> None:
        """Build a client for ``config``.

        Raises:
            ValueError: If the provider needs an API key and none is given or set in its
                environment variables, or the key is not printable ASCII without whitespace;
                if no base URL is given for a provider without a default, or the URL is one
                no request could use (``_check_base_url``); if an extra header is one no
                request could carry or one the client sets itself; or if ``httpx`` cannot
                build an HTTP client in this environment.
        """
        super().__init__(config, cache_namespace=cache_namespace)
        self._api_key = self._resolved_key()
        if config.api_base is not None:
            base_url, source = config.api_base, "DecisionModelConfig.api_base"
        else:
            from_env = os.environ.get(self.base_url_env, "").strip() if self.base_url_env else ""
            base_url = from_env or self.default_base_url or ""
            source = self.base_url_env or "DecisionModelConfig.api_base"
        if not base_url:
            raise ValueError(
                f"Decision model {config.model!r} needs DecisionModelConfig.api_base: the "
                "base URL of the server that serves it"
            )
        self._base_url = base_url.rstrip("/")
        key_hint = "DecisionModelConfig.api_key" + "".join(
            f" or the {env} environment variable" for env in self.key_envs[:1]
        )
        _check_base_url(
            self._base_url,
            source,
            path=self.path,
            http=httpx,
            example=self.default_base_url or "http://localhost:8000",
            key_hint=key_hint,
        )
        self._host = _url_host(self._base_url)
        self._check_headers(config.extra_headers)
        limit = config.max_parallel_requests
        self._connections = _DEFAULT_CONNECTIONS if limit is None else limit
        try:
            self._new_http_client()
        except Exception as exc:
            raise ValueError(
                f"Decision model {config.model!r} cannot build an HTTP client "
                f"({type(exc).__name__}: {exc}): check the TLS and proxy settings httpx reads "
                "from the environment (SSL_CERT_FILE, SSL_CERT_DIR, HTTP_PROXY, HTTPS_PROXY, "
                "ALL_PROXY and NO_PROXY, in either letter case)."
            ) from exc
        self._budget = config.max_retries * (config.timeout + _LONGEST_BACKOFF)
        # Per loop: the HTTP client, its connection slots, and the requests leasing them.
        self._http_clients: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, tuple[httpx.AsyncClient, asyncio.Semaphore, int]
        ] = weakref.WeakKeyDictionary()
        if config.cache_enabled:
            self._ensure_cache()

    def _resolved_key(self) -> str | None:
        """The API key, stripped: ``config.api_key``, else the first of ``key_envs`` set.

        Raises:
            ValueError: If the provider needs a key and there is none, or the key is not
                printable ASCII without whitespace. The message never repeats the key.
        """
        config = self.config
        envs = " or ".join(self.key_envs)
        if config.api_key is not None:
            api_key, source = config.api_key, "DecisionModelConfig.api_key"
        else:
            api_key, source = "", f"the {envs} environment variable"
            for env in self.key_envs:
                api_key = os.environ.get(env, "")
                if api_key.strip():
                    source = f"the {env} environment variable"
                    break
        api_key = api_key.strip()
        if not api_key:
            if not self.key_required:
                return None
            raise ValueError(
                f"No API key for decision model {config.model!r}: pass "
                f"DecisionModelConfig(api_key=...) or set the {envs} environment variable."
            )
        if not _is_valid_api_key(api_key):
            raise ValueError(
                f"The API key for decision model {config.model!r} ({source}) must contain "
                "only printable ASCII characters without whitespace."
            )
        return api_key

    def _check_headers(self, headers: Mapping[str, str]) -> None:
        """Raise ``ValueError`` for an extra header no request can carry, or one the client
        sets itself. Header values may be secrets, so messages never show them."""
        import h11  # the HTTP/1.1 layer httpx sends with

        source = "DecisionModelConfig.extra_headers"
        for name, value in headers.items():
            try:
                h11.Request(method="POST", target=self.path, headers=[("Host", "h"), (name, value)])
            except (h11.LocalProtocolError, TypeError, UnicodeError):
                raise ValueError(
                    f"{source}[{name!r}] is not a header HTTP can send: its name must be a "
                    "token (letters, digits or !#$%&'*+-.^_`|~) and its value an ASCII string "
                    "with no line breaks or leading or trailing whitespace. The value is not "
                    "shown."
                ) from None
            if name.lower() in self.owned_headers:
                raise ValueError(
                    f"{source} cannot set {name!r}: the decision-model client sets that header "
                    "itself on every request. Set the API key with api_key."
                )

    @property
    def base_url(self) -> str:
        """The resolved base URL, without a trailing slash."""
        return self._base_url

    @property
    def host(self) -> str:
        """Host of the resolved base URL, with any non-default port; never credentials."""
        return self._host

    @property
    def _endpoint(self) -> str:
        return self._base_url

    @property
    def rate_limit_key(self) -> str:
        """The ``RateLimitPool`` bucket: ``decision-model@<host>``, shared by the host's models."""
        return f"decision-model@{self._host}"

    def _auth_headers(self) -> dict[str, str]:
        """The headers that authenticate a request: the bearer API key, when there is one."""
        return {} if self._api_key is None else {"Authorization": f"Bearer {self._api_key}"}

    def _new_http_client(self) -> httpx.AsyncClient:
        """A new HTTP client holding ``self._connections`` connections. Its timeout times
        each HTTP operation but not a wait for a connection (``pool=None``)."""
        return httpx.AsyncClient(
            limits=httpx.Limits(max_connections=self._connections),
            timeout=httpx.Timeout(self.config.timeout, pool=None),
            transport=self._transport,
        )

    @contextlib.asynccontextmanager
    async def _lease_http_client(
        self,
    ) -> AsyncIterator[tuple[httpx.AsyncClient, asyncio.Semaphore]]:
        """Lease the running loop's HTTP client and its connection slots.

        The first request in flight on a loop creates them; the last to finish closes the
        client there. A failure to close is logged, not raised.
        """
        loop = asyncio.get_running_loop()
        lease = self._http_clients.get(loop)
        if lease is None:
            try:
                http_client = self._new_http_client()
            except Exception as exc:
                raise DecisionModelRequestError(
                    "Request not sent: no HTTP client can be built with the environment's TLS "
                    f"and proxy settings ({type(exc).__name__}: {exc})"
                ) from exc
            lease = (http_client, asyncio.Semaphore(self._connections), 0)
        http_client, slots, in_flight = lease
        self._http_clients[loop] = (http_client, slots, in_flight + 1)
        try:
            yield http_client, slots
        finally:
            http_client, slots, in_flight = self._http_clients[loop]
            if in_flight > 1:
                self._http_clients[loop] = (http_client, slots, in_flight - 1)
            else:
                del self._http_clients[loop]
                try:
                    await http_client.aclose()
                except Exception:
                    logger.warning("Closing a decision-model HTTP client failed", exc_info=True)

    def _routing(self, status: int, body: object) -> tuple[ErrorCategory, bool]:
        """How a failed answer is routed: its category, and whether it says the judge is
        misconfigured. A provider whose answers differ overrides this."""
        configuration = status in _CONFIGURATION_STATUSES
        category: ErrorCategory = "parse" if status in _REQUEST_STATUSES else "infrastructure"
        return category, configuration

    def _status_error(self, response: httpx.Response) -> DecisionModelRequestError:
        """The error for an answer that is not a success."""
        try:
            body: object = response.json()
        except ValueError:
            body = response.text
        category, configuration = self._routing(response.status_code, body)
        return DecisionModelRequestError(
            f"{self.label} answered HTTP {response.status_code} for {self.config.model!r}: "
            f"{_error_message(body)}",
            status=response.status_code,
            category=category,
            configuration=configuration,
        )

    async def _send(self, request: Any) -> dict[str, Any]:
        """Post ``request`` as JSON, within the retry policy; the response's JSON object.

        Raises:
            DecisionModelRequestError: The request failed after the configured attempts, or
                the answer was not a JSON object.
        """
        headers = {**self.config.extra_headers, **self._auth_headers()}
        url = self._base_url + self.path
        async with self._lease_http_client() as (http_client, slots):
            semaphore = await RateLimitPool.get_instance().get_semaphore(
                self.rate_limit_key, self.config.max_parallel_requests
            )
            shared_limit = semaphore if semaphore is not None else contextlib.nullcontext()
            async with shared_limit, slots:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + self._budget
                for attempt in range(self.config.max_retries):
                    wait: float | None = None
                    try:
                        response = await http_client.post(url, json=request, headers=headers)
                    except httpx.TransportError as exc:  # connection failures and timeouts
                        error = DecisionModelRequestError(
                            f"{self.label} request for {self.config.model!r} failed: "
                            f"{type(exc).__name__}: {exc}"
                        )
                        error.__cause__ = exc
                    except httpx.HTTPError as exc:
                        raise DecisionModelRequestError(
                            f"{self.label} request for {self.config.model!r} failed: "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                    else:
                        if response.is_success:
                            return self._json_object(response)
                        error = self._status_error(response)
                        if response.status_code not in _RETRIED_STATUSES or error.configuration:
                            raise error
                        wait = _retry_after(response)
                    if wait is None:
                        wait = min(0.5 * 2**attempt, _LONGEST_BACKOFF)
                    last = attempt == self.config.max_retries - 1
                    if last or loop.time() + wait > deadline:
                        raise error
                    await _sleep(wait)
        raise AssertionError("unreachable: max_retries is at least 1")  # pragma: no cover

    def _json_object(self, response: httpx.Response) -> dict[str, Any]:
        """The JSON object of a successful answer.

        Raises:
            DecisionModelRequestError: Routed as ``parse``, if the answer is not one.
        """
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise DecisionModelRequestError(
                f"{self.label} answered {self.config.model!r} with something other than a "
                f"JSON object: {response.text[:200]!r}",
                status=response.status_code,
                category="parse",
            )
        return body


class _SystemOneServerClient(_HttpDecisionClient):
    """Client of a System One model served over plain JSON: ``systemone/`` models.

    A request is ``POST {api_base}/v1/systemone`` with the JSON body ``{"model", "state",
    "questions"}`` in the System One schema, plus ``"assets"`` for a request carrying
    media: each one keyed by the reference the state holds for it, as ``{"type": "image" |
    "audio" | "video" | "pdf", "format": "png" | "jpeg" | "wav" | ..., "data_base64": ...}``
    (OpenRouter's asset format, with the other kinds written the same way).
    The answer is ``{"answers": {...}, "usage": {"input_tokens", "output_tokens"}}``. An API
    key is optional: when ``config.api_key`` is set it is sent as a bearer token.
    """

    provider = _SYSTEM_ONE_SERVER
    label = "The System One server"
    path = _SYSTEM_ONE_PATH
    key_required = False
    media_kinds = _ALL_MEDIA_KINDS

    def _request(
        self,
        state: Mapping[str, object],
        questions: Mapping[str, Mapping[str, Any]],
        assets: Mapping[str, tuple[bytes, str]] | None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self._model,
            "state": state,
            "questions": _system_one_questions(questions),
        }
        if assets:
            request["assets"] = _system_one_assets(assets)
        return request


class _OpenRouterClient(_SystemOneServerClient):
    """Client of OpenRouter's Decisions API: ``openrouter/`` models.

    ``POST https://openrouter.ai/api/alpha/decisions`` with a System One-shaped body and the
    bearer ``OPENROUTER_API_KEY``. The response reports the request's cost in USD
    (``usage.cost``), which is the cost recorded unless ``input_cost_per_token`` is set.
    """

    provider = "openrouter"
    label = "OpenRouter's Decisions API"
    default_base_url = "https://openrouter.ai/api/alpha"
    path = "/decisions"
    key_envs = ("OPENROUTER_API_KEY",)
    key_required = True
    media_kinds = frozenset({"image"})

    def _routing(self, status: int, body: object) -> tuple[ErrorCategory, bool]:
        """OpenRouter answers 400 for a model it does not know, a configuration error, and
        403 when moderation flags the input, which is specific to the item."""
        category, configuration = super()._routing(status, body)
        if status == 403:
            return "infrastructure", False
        if status == 400 and "does not exist" in _error_message(body):
            return "infrastructure", True
        return category, configuration

    def completion_cost(self, response: Mapping[str, Any]) -> float | None:
        """Cost in USD: the cost OpenRouter reports (``usage.cost``), or input tokens times
        ``config.input_cost_per_token`` when that is set. ``None`` when neither is known."""
        priced = self._priced_input(response)
        if priced is not None:
            return priced
        usage = response.get("usage")
        cost = usage.get("cost") if isinstance(usage, Mapping) else None
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            return float(cost)
        return None


def _model_prices(key: str) -> Mapping[str, Any]:
    """LiteLLM's price entry for ``key``, or an empty mapping when it lists none."""
    entry = litellm.model_cost.get(key)
    return entry if isinstance(entry, Mapping) else {}


def _price(prices: Mapping[str, Any], name: str, *, large: bool) -> float | None:
    """The per-token price ``name`` for a Decisions request, from a LiteLLM price entry.

    The entry's price for the Decisions API (``<name>_decisions``) is read before its
    general one, and for a request of more than 272,000 input tokens (``large``) the tier
    above that size, when the entry has one.
    """
    tiers = (f"{name}_above_272k_tokens", name) if large else (name,)
    for tier in tiers:
        for key in (f"{tier}_decisions", tier):
            value = prices.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
    return None


_LARGE_REQUEST_TOKENS = 272_000
"""Input tokens above which LiteLLM's price map lists a higher price tier."""


class _OpenAIClient(_HttpDecisionClient):
    """Client of the OpenAI Decisions API (backed by GPT-6-Luna): ``openai/`` models.

    ``POST https://api.openai.com/v1/decisions`` with the bearer ``OPENAI_API_KEY``. The
    state is sent as one user message holding it as structured JSON (an ``input_json``
    part); each image follows as an ``input_text`` part giving its reference and an
    ``input_image`` part giving the image. Questions are sent as a list, each with its id as
    ``name``:

    - A yes/no question is a ``predicate``, which has no fields describing its outcomes; a
      framed one states the MET/UNMET definitions in its instructions (``_question_spec``).
    - A choice sends ``choices``, each a ``value`` with its ``description`` when it has one.
    - A score sends ``levels``, each a ``label``.

    Usage reports cached input tokens, which OpenAI bills at a lower price, and the cost is
    computed from LiteLLM's price map (``completion_cost``).
    """

    provider = "openai"
    label = "The OpenAI Decisions API"
    default_base_url = "https://api.openai.com/v1"
    base_url_env = "OPENAI_BASE_URL"
    path = "/decisions"
    key_envs = ("OPENAI_API_KEY",)
    max_questions = 400

    def _request(
        self,
        state: Mapping[str, object],
        questions: Mapping[str, Mapping[str, Any]],
        assets: Mapping[str, tuple[bytes, str]] | None,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "input_json", "data": state}]
        for reference, (data, media_type) in (assets or {}).items():
            content.append({"type": "input_text", "text": reference})
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{media_type};base64,{_data_base64(data)}",
                }
            )
        return {
            "model": self._model,
            "input": [{"role": "user", "content": content}],
            "questions": [self._question(qid, spec) for qid, spec in questions.items()],
        }

    @staticmethod
    def _question(qid: str, spec: Mapping[str, Any]) -> dict[str, Any]:
        """A question spec as one of OpenAI's questions."""
        question: dict[str, Any] = {"name": qid, "instructions": spec["instructions"]}
        if spec["type"] == "noul":
            return {"type": "predicate", **question}
        if spec["type"] == "choice":
            choices = [
                {"value": value}
                if description is None
                else {"value": value, "description": description}
                for value, description in spec["criteria"].items()
            ]
            return {"type": "choice", **question, "choices": choices}
        return {
            "type": "score",
            **question,
            "levels": [{"label": label} for label in spec["criteria"]],
        }

    def _routing(self, status: int, body: object) -> tuple[ErrorCategory, bool]:
        """OpenAI answers 429 with the code ``insufficient_quota`` for an account with no
        credits left, a configuration error no retry cures."""
        category, configuration = super()._routing(status, body)
        error = _object((_object(body) or {}).get("error"))
        if error is not None and error.get("code") == "insufficient_quota":
            return "infrastructure", True
        return category, configuration

    def answers(self, response: Mapping[str, Any]) -> Mapping[str, Any]:
        """The response's answers, a list, keyed by each answer's ``name``.

        A predicate's ``probability`` is the probability of yes; a choice's and a score's
        probabilities are lists, read here as mappings by value (a score's values are its
        0-based levels). A refusal keeps its type, which ``answer_to_report`` refuses.

        Raises:
            ValueError: If the response has no ``answers`` list.
        """
        answers = response.get("answers")
        if not isinstance(answers, list):
            raise ValueError(
                f"The decision model's response has no answers list: {str(response)[:200]}"
            )
        by_name: dict[str, SimpleNamespace] = {}
        for answer in answers:
            if not isinstance(answer, Mapping) or not isinstance(answer.get("name"), str):
                continue
            kind = answer.get("type")
            listed = answer.get("probabilities")
            probabilities: object = listed
            if isinstance(listed, list) and all(isinstance(p, Mapping) for p in listed):
                probabilities = {p.get("value"): p.get("probability") for p in listed}
            by_name[answer["name"]] = SimpleNamespace(
                type="noul" if kind == "predicate" else kind,
                noul=answer.get("probability"),
                choice=answer.get("choice"),
                score=answer.get("score"),
                probabilities=probabilities,
            )
        return by_name

    @staticmethod
    def token_usage(response: Mapping[str, Any]) -> TokenUsage:
        """Token usage: ``usage.input_tokens`` (cached tokens included) and
        ``usage.output_tokens``, with the input tokens read from OpenAI's prompt cache
        (``cached_tokens``) and written to it (``cache_write_tokens``)."""
        usage = response.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        details = usage.get("input_tokens_details")
        details = details if isinstance(details, Mapping) else {}
        prompt, completion = _count(usage.get("input_tokens")), _count(usage.get("output_tokens"))
        return TokenUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            cache_creation_input_tokens=_count(details.get("cache_write_tokens")),
            cache_read_input_tokens=_count(details.get("cached_tokens")),
        )

    def completion_cost(self, response: Mapping[str, Any]) -> float | None:
        """Cost in USD, from LiteLLM's price map: input tokens at the model's Decisions
        price, those read from the prompt cache and those written to it at their own prices
        when the map lists them, and output tokens at theirs.

        ``config.input_cost_per_token``, when set, prices every input token instead.

        Returns:
            The cost, or ``None`` when no price is configured and LiteLLM's map does not
            list the model's input price.
        """
        priced = self._priced_input(response)
        if priced is not None:
            return priced
        usage = self.token_usage(response)
        prices = _model_prices(self._model)
        large = usage.prompt_tokens > _LARGE_REQUEST_TOKENS
        input_price = _price(prices, "input_cost_per_token", large=large)
        if input_price is None:
            return None
        read_price = _price(prices, "cache_read_input_token_cost", large=large)
        write_price = _price(prices, "cache_creation_input_token_cost", large=large)
        output_price = _price(prices, "output_cost_per_token", large=large) or 0.0
        read, written = usage.cache_read_input_tokens, usage.cache_creation_input_tokens
        fresh = max(usage.prompt_tokens - read - written, 0)
        return (
            fresh * input_price
            + read * (input_price if read_price is None else read_price)
            + written * (input_price if write_price is None else write_price)
            + usage.completion_tokens * output_price
        )


_GEMINI_MAX_KEY_CHARS = 128
"""Most characters one option of a Gemini choice question may have: it is a key."""

_GEMINI_KEY_ERRORS = frozenset({"API_KEY_INVALID", "API_KEY_SERVICE_BLOCKED"})
"""The ``reason`` of the error details with which Gemini answers 400 for an unusable key."""


class _GeminiClient(_HttpDecisionClient):
    """Client of Gemini's Decisions API: ``gemini/`` models, e.g. ``gemini/gemini-decision-1``.

    ``POST https://generativelanguage.googleapis.com/v1beta/decisions`` with the key in the
    ``x-goog-api-key`` header (``GEMINI_API_KEY``, else ``GOOGLE_API_KEY``). The input is
    the state as JSON text; a request carrying images sends it as a text block followed, for
    each image, by a text block giving its reference and a block giving the image. Questions
    are a map by id, in the System One schema but for their ``criteria``:

    - A yes/no question's outcome definitions are ``true_description`` and
      ``false_description``.
    - A choice's options map to their descriptions, ``""`` for one without.
    - A score's levels are a list of labels, 2 to 255 of them.

    The cost is computed from LiteLLM's price map (``completion_cost``).
    """

    provider = "gemini"
    label = "Gemini's Decisions API"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta"
    path = "/decisions"
    key_envs = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    max_questions = 1000
    owned_headers = frozenset({"x-goog-api-key", "content-type"})
    media_kinds = _ALL_MEDIA_KINDS

    def _auth_headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self._api_key or ""}

    def _check_question(self, spec: Mapping[str, Any]) -> None:
        if spec["type"] == "choice":
            long = [key for key in spec["criteria"] if len(key) > _GEMINI_MAX_KEY_CHARS]
            if long:
                raise ValueError(
                    "a Gemini choice question's options are keys of at most "
                    f"{_GEMINI_MAX_KEY_CHARS} characters, and these option labels are longer: "
                    f"{[key[:40] + '...' for key in long]!r}"
                )

    def _request(
        self,
        state: Mapping[str, object],
        questions: Mapping[str, Mapping[str, Any]],
        assets: Mapping[str, tuple[bytes, str]] | None,
    ) -> dict[str, Any]:
        text = json.dumps(state, ensure_ascii=False)
        request_input: str | list[dict[str, str]] = text
        if assets:
            request_input = [{"type": "text", "text": text}]
            for reference, (data, media_type) in assets.items():
                request_input.append({"type": "text", "text": reference})
                request_input.append(
                    {
                        "type": _GEMINI_BLOCK_TYPES.get(media_type.partition("/")[0], "document"),
                        "data": _data_base64(data),
                        "mime_type": media_type,
                    }
                )
        return {
            "model": self._model,
            "input": request_input,
            "questions": {qid: self._question(spec) for qid, spec in questions.items()},
        }

    @staticmethod
    def _question(spec: Mapping[str, Any]) -> dict[str, Any]:
        """A question spec as one of Gemini's questions."""
        question: dict[str, Any] = {"type": spec["type"], "instructions": spec["instructions"]}
        criteria = spec["criteria"]
        if spec["type"] == "noul":
            if criteria is not None:
                question["criteria"] = {
                    "true_description": criteria["true"],
                    "false_description": criteria["false"],
                }
        elif spec["type"] == "choice":
            question["criteria"] = {key: description or "" for key, description in criteria.items()}
        else:
            question["criteria"] = list(criteria)
        return question

    def _routing(self, status: int, body: object) -> tuple[ErrorCategory, bool]:
        """Gemini answers 400, not 401, for an invalid API key: a configuration error."""
        category, configuration = super()._routing(status, body)
        error = _object((_object(body) or {}).get("error"))
        details = None if error is None else error.get("details")
        if status == 400 and isinstance(details, list):
            reasons = {d.get("reason") for d in details if isinstance(d, Mapping)}
            if reasons & _GEMINI_KEY_ERRORS:
                return "infrastructure", True
        return category, configuration

    @staticmethod
    def token_usage(response: Mapping[str, Any]) -> TokenUsage:
        """Token usage: ``usage.total_input_tokens`` and ``usage.total_output_tokens``, with
        the input tokens of each modality (``usage.input_tokens_by_modality``: text, image,
        audio, video; a PDF's pages count as images)."""
        usage = response.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        prompt = _count(usage.get("total_input_tokens"))
        completion = _count(usage.get("total_output_tokens"))
        listed = usage.get("input_tokens_by_modality")
        by_modality: dict[str, int] | None = None
        if isinstance(listed, list):
            by_modality = {}
            for entry in listed:
                if isinstance(entry, Mapping) and isinstance(entry.get("modality"), str):
                    name = entry["modality"].lower()
                    by_modality[name] = by_modality.get(name, 0) + _count(entry.get("tokens"))
        return TokenUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            input_tokens_by_modality=by_modality,
        )

    def completion_cost(self, response: Mapping[str, Any]) -> float | None:
        """Cost in USD, from LiteLLM's price map: input tokens at the model's input price,
        output tokens at its output price. ``config.input_cost_per_token``, when set, prices
        the input tokens instead.

        Returns:
            The cost, or ``None`` when no price is configured and LiteLLM's map does not
            list the model's input price.
        """
        priced = self._priced_input(response)
        if priced is not None:
            return priced
        usage = self.token_usage(response)
        prices = _model_prices(f"gemini/{self._model}")
        input_price = _price(prices, "input_cost_per_token", large=False)
        if input_price is None:
            return None
        output_price = _price(prices, "output_cost_per_token", large=False) or 0.0
        return usage.prompt_tokens * input_price + usage.completion_tokens * output_price


_GEMINI_BLOCK_TYPES = {"image": "image", "audio": "audio", "video": "video"}
"""Gemini's input block type for a MIME type's main type; anything else is a ``document``."""


class _LocalDecisionClient(_PlainDecisionClient):
    """Client of a System One model run in this process by ``DecisionModelConfig.backend``.

    The backend is called as ``backend(state, questions)`` with the state and the questions
    in the System One schema (``_system_one_questions``), and, only for a request carrying
    images, ``assets=``: each image keyed by its reference in the state, in the System One
    server's asset format (``_system_one_assets``). It returns ``{"answers": {...}}`` in the
    System One schema, optionally with ``"usage": {"input_tokens", "output_tokens"}``. The
    result must be JSON-serializable, as it is what the response cache stores.

    A backend that is a plain function runs in a worker thread, so the event loop is not
    blocked; a coroutine function is awaited. One call runs at a time per event loop unless
    ``config.max_parallel_requests`` allows more: a model on one device gains nothing from
    concurrent calls. ``timeout`` and ``max_retries`` do not apply: a failure of the backend
    fails the item's criteria with the exception it raised.
    """

    provider = _LOCAL_PROVIDER
    media_kinds = _ALL_MEDIA_KINDS

    def __init__(self, config: DecisionModelConfig, *, cache_namespace: str | None = None) -> None:
        super().__init__(config, cache_namespace=cache_namespace)
        self._slots: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
            weakref.WeakKeyDictionary()
        )
        if config.cache_enabled:
            self._ensure_cache()

    @property
    def host(self) -> None:
        """A model in this process has no host."""
        return None

    def _request(
        self,
        state: Mapping[str, object],
        questions: Mapping[str, Mapping[str, Any]],
        assets: Mapping[str, tuple[bytes, str]] | None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {"state": state, "questions": _system_one_questions(questions)}
        if assets:
            request["assets"] = _system_one_assets(assets)
        return request

    async def _send(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Call the backend with ``request``; its result as a JSON object.

        Raises:
            ValueError: If the backend's result is not a JSON-serializable mapping.
        """
        backend = self.config.backend
        assert backend is not None  # decision_client builds this client only for a backend
        loop = asyncio.get_running_loop()
        slots = self._slots.get(loop)
        if slots is None:
            slots = asyncio.Semaphore(self.config.max_parallel_requests or 1)
            self._slots[loop] = slots
        extra = {"assets": request["assets"]} if "assets" in request else {}
        async with slots:
            if inspect.iscoroutinefunction(backend):
                result = await backend(request["state"], request["questions"], **extra)
            else:
                result = await asyncio.to_thread(
                    backend, request["state"], request["questions"], **extra
                )
        if not isinstance(result, Mapping):
            raise ValueError(
                "DecisionModelConfig.backend must return a mapping with the model's "
                f'"answers"; it returned a {type(result).__name__}'
            )
        try:
            return json.loads(_canonical_json(result))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"DecisionModelConfig.backend returned a result that is not JSON: {exc}"
            ) from exc


_CLIENT_TYPES: dict[str, type[_DecisionClient]] = {
    _TYPESAFE_PROVIDER: DecisionModelClient,
    _OpenAIClient.provider: _OpenAIClient,
    _GeminiClient.provider: _GeminiClient,
    _OpenRouterClient.provider: _OpenRouterClient,
    _SystemOneServerClient.provider: _SystemOneServerClient,
    _LocalDecisionClient.provider: _LocalDecisionClient,
}
"""The client type of each provider (``_provider``)."""


def decision_client(
    config: DecisionModelConfig, *, cache_namespace: str | None = None
) -> _DecisionClient:
    """Build the client of the API ``config`` names.

    ``config.backend`` selects the in-process client; otherwise the provider prefix of
    ``config.model`` selects it (``openai/``, ``gemini/``, ``openrouter/``, ``systemone/``),
    and a model without one, or with ``typesafe/``, gets the TypeSafe client, as before
    other providers existed.

    Raises:
        ImportError: If the TypeSafe SDK is needed and not installed.
        ValueError: If the client cannot be built from ``config`` (a missing API key, an
            unusable base URL or header).
    """
    return _CLIENT_TYPES[_provider(config)](config, cache_namespace=cache_namespace)
