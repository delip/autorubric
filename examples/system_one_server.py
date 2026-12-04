"""Serve an open System One decision model over HTTP, or run it in-process.

AutoRubric grades with any decision model that answers System One requests: a state plus
named ``noul`` / ``choice`` / ``score`` questions, answered with probabilities. An open model
that can do so, such as LiquidAI's ``d1-omni-600M``, can judge in two ways.

**In this process.** Give the model as a ``backend``: a callable taking the state and the
questions and returning the answers.

    from autorubric import DecisionModelConfig
    from autorubric.graders import CriterionGrader
    from examples.system_one_server import d1_backend

    judge = DecisionModelConfig(
        model="LiquidAI/d1-omni-600M",
        backend=d1_backend("LiquidAI/d1-omni-600M"),
    )
    grader = CriterionGrader(judge_model_config=judge)

**Behind an HTTP server, local or remote.** Run this file, then name the model with the
``systemone/`` prefix and the server's base URL:

    python examples/system_one_server.py --model LiquidAI/d1-omni-600M --port 8000

    judge = DecisionModelConfig(
        model="systemone/LiquidAI/d1-omni-600M",
        api_base="http://localhost:8000",
        api_key="...",  # only if the server was started with --api-key
    )

The server speaks the plain-JSON System One protocol AutoRubric's ``systemone/`` client
sends: ``POST /v1/systemone`` with ``{"model", "state", "questions", "assets"?}``, answered
with ``{"answers": {...}, "usage": {"input_tokens", "output_tokens"}}``. ``assets`` holds
each image or audio clip the state refers to, keyed by its reference in the state
(``<image:{sha256}>``), as ``{"type", "format", "data_base64"}``. Any server that speaks
this protocol works; this one is a reference implementation on the standard library.

Requirements for ``d1-omni-600M``: ``pip install "transformers>=5.15" torch torchvision
pillow soundfile``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Backend = Callable[..., Mapping[str, Any]]
"""``backend(state, questions, *, assets=None) -> {"answers": {...}, "usage": {...}}``."""


def d1_backend(model_id: str = "LiquidAI/d1-omni-600M", device: str | None = None) -> Backend:
    """A backend running a LiquidAI d1 model with ``transformers``.

    The model is loaded once, here. Each call answers one request with the model's own
    ``system_one``. Images are decoded with Pillow and passed in the order the request
    lists them; one audio clip is decoded with ``soundfile``. The model takes images or
    audio in one request, not both.

    Args:
        model_id: The model's Hugging Face id.
        device: ``"cuda"``, ``"mps"`` or ``"cpu"``; ``None`` picks the first available.
    """
    import torch
    from transformers import AutoModel

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True, dtype=dtype).to(device)
    model.eval()
    lock = threading.Lock()  # one forward pass at a time

    def backend(
        state: Any, questions: Mapping[str, Any], *, assets: Mapping[str, Any] | None = None
    ) -> Mapping[str, Any]:
        images, audio = [], None
        for asset in (assets or {}).values():
            data = base64.b64decode(asset["data_base64"])
            if asset["type"] == "image":
                from PIL import Image

                images.append(Image.open(io.BytesIO(data)).convert("RGB"))
            elif asset["type"] == "audio":
                import soundfile

                audio, _rate = soundfile.read(io.BytesIO(data), dtype="int16")
            else:
                raise ValueError(f"{model_id} takes images and audio, not {asset['type']}")
        # The model's own question schema: a bare noul has no criteria, and a choice maps
        # each option to a description, which is the option itself when the rubric gives none.
        asked = {}
        for name, question in questions.items():
            question = dict(question)
            if question["type"] == "choice":
                question["criteria"] = {
                    option: description or option
                    for option, description in question["criteria"].items()
                }
            asked[name] = question
        with lock, torch.inference_mode():
            return model.system_one(state, asked, images=images or None, audio=audio)

    return backend


def serve(
    backend: Backend, *, host: str = "127.0.0.1", port: int = 8000, api_key: str | None = None
) -> ThreadingHTTPServer:
    """A System One server for ``backend``; call ``serve_forever()`` on the result.

    Args:
        backend: Answers each request (see ``Backend``).
        host: The interface to listen on. The default accepts local connections only.
        port: The port to listen on; ``0`` picks a free one (``server.server_address``).
        api_key: When set, a request must carry it as a bearer token, else it gets a 401.
    """

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, status: int, body: Mapping[str, Any]) -> None:
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:  # noqa: N802 - the name http.server calls
            if self.path != "/v1/systemone":
                self._answer(404, {"error": {"message": f"No endpoint at {self.path}"}})
                return
            if api_key is not None and self.headers.get("Authorization") != f"Bearer {api_key}":
                self._answer(401, {"error": {"message": "Missing or invalid API key"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0:
                    raise ValueError("negative Content-Length")
                request = json.loads(self.rfile.read(length))
                state, questions = request["state"], request["questions"]
            except (ValueError, KeyError, TypeError) as error:
                self._answer(400, {"error": {"message": f"Malformed request: {error!r}"}})
                return
            extra = {"assets": request["assets"]} if request.get("assets") else {}
            try:
                status, body = 200, dict(backend(state, questions, **extra))
            except ValueError as error:  # a request the model cannot take
                status, body = 422, {"error": {"message": str(error)}}
            except Exception as error:  # noqa: BLE001 - reported to the client as a 500
                status, body = 500, {"error": {"message": f"{type(error).__name__}: {error}"}}
            self._answer(status, body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass  # quiet; remove to log each request

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="LiquidAI/d1-omni-600M")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--api-key", default=None, help="require this bearer token")
    args = parser.parse_args()
    server = serve(
        d1_backend(args.model, args.device), host=args.host, port=args.port, api_key=args.api_key
    )
    print(f"Serving {args.model} at http://{args.host}:{args.port}/v1/systemone")
    server.serve_forever()


if __name__ == "__main__":
    main()
