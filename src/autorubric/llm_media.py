"""How audio clips, videos and PDFs reach an LLM judge.

An image is sent to an LLM inside the request, as it always was (``autorubric.llm``). The
other kinds of media (``Media.kind`` ``"audio"``, ``"video"``, ``"pdf"``) are handled here:

- ``_media_part`` writes one as the content part its provider reads. The shape depends on
  the provider, and a part of the wrong shape can vanish without an error (LiteLLM drops an
  ``input_audio`` part sent to Claude, and a ``video_url`` part sent to Gemini), so every
  shape written here is one the provider either reads or refuses with an error.
- ``_plan_uploads`` says which media of one request are too large to send inside it.
- ``_upload`` uploads one to the provider's files API and remembers its file id, so one
  file is uploaded once per process for a given provider and key.

Nothing here imports from the rest of ``autorubric`` except the content model.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from typing import Any

import httpx
import litellm

from autorubric.content import Media

logger = logging.getLogger(__name__)

_MEGABYTE = 1024 * 1024

# Providers whose chat API is OpenAI's: audio goes as an ``input_audio`` part there, which
# carries wav and mp3 only. Every other provider gets a ``file`` part for every kind.
_OPENAI_STYLE = frozenset(
    {"openai", "azure", "openrouter", "hosted_vllm", "lm_studio", "custom_openai", "openai_like"}
)
_INPUT_AUDIO_FORMATS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
}

# The kinds each provider's files API can hold and its chat API can then refer to by id.
# A provider not listed has no upload path here: everything is sent inside the request.
_UPLOADABLE: dict[str, frozenset[str]] = {
    "openai": frozenset({"pdf"}),
    "anthropic": frozenset({"pdf"}),
    "gemini": frozenset({"pdf", "audio", "video"}),
}

# Uploaded files are not deleted. OpenAI and Anthropic are asked to expire them after a
# day; Gemini removes its own after two. An upload is made again when it has less than
# ``_EXPIRY_MARGIN`` left, so that a file never expires under a request that refers to it.
_EXPIRY_SECONDS = 24 * 60 * 60
_GEMINI_EXPIRY_SECONDS = 48 * 60 * 60
_EXPIRY_MARGIN = 60 * 60

_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
_ANTHROPIC_VERSION = "2023-06-01"
# How long an upload may take, whatever the judge's request timeout: a large file takes
# longer to send than a prompt takes to answer.
_UPLOAD_TIMEOUT = 600.0
# How long Gemini is given to process an uploaded file before it can be referred to.
_GEMINI_PROCESSING_TIMEOUT = 300.0
_GEMINI_POLL_SECONDS = 2.0

# Tests replace this with a transport that answers Anthropic's upload in memory.
_anthropic_transport: httpx.AsyncBaseTransport | None = None


def _provider(model: str, api_base: str | None = None) -> str | None:
    """The provider LiteLLM sends ``model`` to (``"openai"``, ``"anthropic"``, ``"gemini"``,
    ...), or ``None`` when it cannot tell. Reads names only: no request is sent."""
    try:
        return litellm.get_llm_provider(model=model, api_base=api_base)[1]
    except Exception:  # an unknown model name is not an error here
        head, sep, _ = model.partition("/")
        return head if sep else None


def _is_gemini(provider: str | None) -> bool:
    return provider is not None and (provider == "gemini" or provider.startswith("vertex_ai"))


def _unsendable(media: Media, provider: str | None) -> str | None:
    """Why ``media`` cannot be written into a request to ``provider``, or ``None`` when it
    can. Today that is one case: an audio clip that is neither wav nor mp3 for a provider
    whose chat API is OpenAI's, which carries no other audio type."""
    if media.kind == "audio" and provider in _OPENAI_STYLE:
        if media.media_type not in _INPUT_AUDIO_FORMATS:
            return (
                f"{media!r} is {media.media_type}, and {provider}'s chat API carries audio "
                "as wav or mp3 only; convert the clip to one of them"
            )
    return None


def _file_name(media: Media) -> str:
    if media.path is not None:
        return media.path.name
    return {"pdf": "document.pdf", "audio": "audio", "video": "video"}.get(media.kind, "file")


def _media_part(media: Media, provider: str | None, file_id: str | None = None) -> dict[str, Any]:
    """``media`` (audio, video or a PDF) as the content part ``provider`` reads.

    - With ``file_id`` (the media was uploaded): a ``file`` part naming the id and the
      media type.
    - Audio for a provider whose chat API is OpenAI's: an ``input_audio`` part holding the
      base64 bytes and ``"wav"`` or ``"mp3"``.
    - Everything else: a ``file`` part holding the media as a ``data:`` URL, with the media
      type as ``format`` and, for OpenAI-style providers, a ``filename``.

    Raises:
        ValueError: If the media cannot be written for the provider (``_unsendable``).
    """
    if file_id is not None:
        return {"type": "file", "file": {"file_id": file_id, "format": media.media_type}}
    reason = _unsendable(media, provider)
    if reason is not None:
        raise ValueError(reason)
    data_url = media._data_url
    if media.kind == "audio" and provider in _OPENAI_STYLE:
        return {
            "type": "input_audio",
            "input_audio": {
                "data": data_url.partition(",")[2],
                "format": _INPUT_AUDIO_FORMATS[media.media_type],
            },
        }
    file: dict[str, Any] = {"file_data": data_url}
    if provider in _OPENAI_STYLE:
        file["filename"] = _file_name(media)
    else:
        file["format"] = media.media_type
    return {"type": "file", "file": file}


# Environment variables that point a provider's client at a server other than the
# provider's own (a gateway, a proxy, a local server), where no files API is assumed.
_BASE_URL_VARIABLES = {
    "openai": ("OPENAI_BASE_URL", "OPENAI_API_BASE"),
    "anthropic": ("ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"),
    "gemini": ("GEMINI_API_BASE",),
}


_OWN_HOSTS = {
    "openai": "api.openai.com",
    "anthropic": "api.anthropic.com",
    "gemini": "generativelanguage.googleapis.com",
}


def _has_upload_path(provider: str | None, api_key: str | None, api_base: str | None) -> bool:
    """Whether files can be uploaded for a judge of ``provider``: only to the provider's
    own API. A server of the caller's own, named by ``api_base`` or by the provider's
    base-URL environment variable (``_BASE_URL_VARIABLES``), is sent everything inside the
    request, since nothing says it has a files API (``openai/<model>`` with ``api_base``
    is how a vLLM or LM Studio server is reached); a base URL on the provider's own host
    (``_OWN_HOSTS``) is the provider's API. Anthropic's upload also needs an API key, the
    one credential its files API is sent here; without one (a bearer token alone) nothing
    is uploaded."""
    if provider not in _UPLOADABLE:
        return False
    bases = [api_base, *(os.environ.get(name) for name in _BASE_URL_VARIABLES.get(provider, ()))]
    for base in bases:
        if base and httpx.URL(base).host != _OWN_HOSTS[provider]:
            return False
    if provider == "anthropic" and not (api_key or os.environ.get("ANTHROPIC_API_KEY")):
        return False
    return True


def _plan_uploads(
    media: list[Media], provider: str | None, over_mb: float | None, *, has_upload_path: bool
) -> list[Media]:
    """The media of one request to upload instead of sending inside it, each once.

    ``media`` is everything the request holds, images included. With ``over_mb`` ``None``,
    or a provider with no upload path, nothing is uploaded. Otherwise a file the provider
    can refer to by id (``_UPLOADABLE``) is uploaded when it is larger than ``over_mb``
    megabytes, and then, while the media still sent inside the request exceed ``over_mb``
    together, the largest remaining such file is. Images are never uploaded, but they
    count towards what the request holds.
    """
    kinds = _UPLOADABLE.get(provider or "", frozenset())
    if over_mb is None or not has_upload_path or not kinds:
        return []
    limit = over_mb * _MEGABYTE
    unique = list({item.digest: item for item in media}.values())
    sizes = {item.digest: len(item.read_bytes()) for item in unique}
    candidates = sorted(
        (item for item in unique if item.kind in kinds),
        key=lambda item: sizes[item.digest],
        reverse=True,
    )
    chosen = [item for item in candidates if sizes[item.digest] > limit]
    inline = sum(sizes.values()) - sum(sizes[item.digest] for item in chosen)
    for item in candidates:
        if inline <= limit:
            break
        if item not in chosen:
            chosen.append(item)
            inline -= sizes[item.digest]
    return chosen


def _credentials_key(provider: str, api_key: str | None) -> str:
    """A fingerprint of the account an upload goes to, for the registry key. The key itself
    is never stored: a file uploaded with one key is not offered to a request made with
    another, which may belong to another project."""
    secret = api_key or ""
    if not secret:
        names = {
            "openai": ("OPENAI_API_KEY",),
            "anthropic": ("ANTHROPIC_API_KEY",),
            "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        }.get(provider, ())
        secret = next((os.environ[name] for name in names if os.environ.get(name)), "")
    return hashlib.sha256(secret.encode()).hexdigest()


# (provider, credentials fingerprint, media digest) -> (file id, time it stops being used)
_uploaded: dict[tuple[str, str, str], tuple[str, float]] = {}
# Uploads in flight, per event loop: calls that need the same file wait on one upload.
_uploading: dict[tuple[int, tuple[str, str, str]], asyncio.Task[str]] = {}


def _forget(file_ids: set[str]) -> None:
    """Drop the registry's entries for ``file_ids`` (files the provider no longer has)."""
    for key in [key for key, (file_id, _) in _uploaded.items() if file_id in file_ids]:
        del _uploaded[key]


async def _upload(
    media: Media,
    provider: str,
    *,
    model: str,
    api_key: str | None = None,
) -> str:
    """Upload ``media`` to ``provider``'s own files API and return its file id.

    The id is remembered per process by provider, account and the media's SHA-256 digest
    until an hour before the file expires, so a file is uploaded once however many requests
    hold it; calls that arrive while it is being uploaded wait for that upload.

    Raises:
        litellm exceptions: As a completion would (``AuthenticationError`` for a bad key,
            ``APIConnectionError`` when the provider cannot be reached, ...), so that a
            failed upload is classified like a failed request.
    """
    key = (provider, _credentials_key(provider, api_key), media.digest)
    known = _uploaded.get(key)
    if known is not None and time.time() < known[1]:
        return known[0]
    slot = (id(asyncio.get_running_loop()), key)
    task = _uploading.get(slot)
    if task is None:

        async def run() -> str:
            lifetime = _GEMINI_EXPIRY_SECONDS if provider == "gemini" else _EXPIRY_SECONDS
            started = time.time()
            if provider == "anthropic":
                file_id = await _upload_to_anthropic(media, model, api_key)
            else:
                file_id = await _upload_through_litellm(media, provider, api_key)
            _uploaded[key] = (file_id, started + lifetime - _EXPIRY_MARGIN)
            return file_id

        task = asyncio.ensure_future(run())
        _uploading[slot] = task
        task.add_done_callback(lambda _: _uploading.pop(slot, None))
    # Shielded: a caller that is cancelled does not cancel the upload others wait on.
    return await asyncio.shield(task)


async def _upload_through_litellm(media: Media, provider: str, api_key: str | None) -> str:
    """Upload to OpenAI (with a 24-hour expiry) or Gemini through LiteLLM's files API."""
    extra: dict[str, Any] = {}
    if api_key:
        extra["api_key"] = api_key
    if provider == "openai":
        extra["expires_after"] = {"anchor": "created_at", "seconds": _EXPIRY_SECONDS}
    created = await litellm.acreate_file(
        file=(_file_name(media), media.read_bytes(), media.media_type),
        purpose="user_data",  # type: ignore[arg-type]  # OpenAI's purpose for model inputs
        custom_llm_provider=provider,  # type: ignore[arg-type]
        **extra,
    )
    file_id = created.id
    if provider == "gemini":
        await _wait_until_gemini_has_processed(file_id, getattr(created, "status", None), extra)
    return file_id


async def _wait_until_gemini_has_processed(
    file_id: str, status: str | None, extra: dict[str, Any]
) -> None:
    """Wait until Gemini can be sent the file: it processes a video after the upload, and
    refuses a request that refers to one still being processed."""
    deadline = time.time() + _GEMINI_PROCESSING_TIMEOUT
    while status != "processed":
        if status == "error":
            raise litellm.BadRequestError(
                message=f"Gemini could not process the uploaded file {file_id}",
                model="",
                llm_provider="gemini",
            )
        if time.time() > deadline:
            raise litellm.Timeout(
                message=f"Gemini was still processing the uploaded file {file_id} after "
                f"{_GEMINI_PROCESSING_TIMEOUT:.0f} seconds",
                model="",
                llm_provider="gemini",
            )
        await asyncio.sleep(_GEMINI_POLL_SECONDS)
        retrieved = await litellm.afile_retrieve(
            file_id=file_id, custom_llm_provider="gemini", **extra
        )
        status = getattr(retrieved, "status", None)


async def _upload_to_anthropic(media: Media, model: str, api_key: str | None) -> str:
    """Upload to Anthropic's files API with a 24-hour expiry.

    LiteLLM's Anthropic upload sends a fixed set of form fields and cannot carry the
    expiry, so this one request is made with ``httpx``. Its failures are raised as the
    LiteLLM exceptions a completion raises for the same answer.
    """
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise litellm.AuthenticationError(
            message="ANTHROPIC_API_KEY is not set, so the file cannot be uploaded",
            llm_provider="anthropic",
            model=model,
        )
    url = f"{_ANTHROPIC_BASE_URL}/v1/files"
    try:
        async with httpx.AsyncClient(
            timeout=_UPLOAD_TIMEOUT, transport=_anthropic_transport
        ) as client:
            response = await client.post(
                url,
                headers={"x-api-key": key, "anthropic-version": _ANTHROPIC_VERSION},
                files={"file": (_file_name(media), media.read_bytes(), media.media_type)},
                data={"expires_in_seconds": str(_EXPIRY_SECONDS)},
            )
    except httpx.HTTPError as error:
        raise litellm.APIConnectionError(
            message=f"Anthropic's files API could not be reached: {error}",
            llm_provider="anthropic",
            model=model,
        ) from error
    if response.status_code == 200:
        return response.json()["id"]
    message = f"Anthropic's files API answered HTTP {response.status_code}: {response.text[:300]}"
    raised = {
        400: litellm.BadRequestError,
        401: litellm.AuthenticationError,
        403: litellm.PermissionDeniedError,
        404: litellm.NotFoundError,
        413: litellm.BadRequestError,
        429: litellm.RateLimitError,
    }.get(response.status_code, litellm.InternalServerError)
    raise raised(message=message, llm_provider="anthropic", model=model, response=response)
