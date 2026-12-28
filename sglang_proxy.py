"""Local OpenAI-compatible proxy that routes chat completions across Tailscale SGLang workers.

    python sglang_proxy.py --model qwen4-35b-a3b --port 30000

Defaults enable_thinking=False and the model's instruct sampling parameters from SGLangClient so
baselines that do not send chat_template_kwargs get clean responses while rotating across servers.
"""

import argparse
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
import uvicorn

from sglang_client import SGLangClient


def create_app(model: str, enable_thinking: bool) -> FastAPI:
    state: dict[str, SGLangClient] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        client = SGLangClient(model, enable_thinking=enable_thinking)
        state["client"] = client
        try:
            yield
        finally:
            await client.session.aclose()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def list_models():
        client = state["client"]
        return {"object": "list", "data": [{"id": client.model_name, "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        client = state["client"]
        body = await request.json()
        chat_template_kwargs = {"enable_thinking": client.enable_thinking}
        if client.enable_thinking:
            chat_template_kwargs["reasoning_effort"] = client.reasoning_effort
        if isinstance(body.get("chat_template_kwargs"), dict):
            chat_template_kwargs.update(body["chat_template_kwargs"])
        payload = {
            **client.sampling_params,
            **body,
            "model": client.model_name,
            "chat_template_kwargs": chat_template_kwargs,
        }
        try:
            return await client.post("v1/chat/completions", payload)
        except Exception as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--enable-thinking", action="store_true")
    args = parser.parse_args()

    app = create_app(args.model, args.enable_thinking)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
