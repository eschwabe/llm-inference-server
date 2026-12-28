"""An OpenAI-style completions endpoint with streaming."""

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import fastapi
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from core.request import Request
from server.engine import Engine


class StreamOptions(BaseModel):
    include_usage: bool = False


class CompletionBody(BaseModel):
    # An option we don't support is an error, not something to ignore quietly.
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    prompt: str | list[int]
    max_tokens: int = Field(16, ge=1)
    temperature: float = Field(1.0, ge=0)
    top_p: float = Field(1.0, gt=0, le=1)
    seed: int | None = Field(None, ge=-(2**63), lt=2**64)  # what PyTorch accepts
    stream: bool = False
    stream_options: StreamOptions = StreamOptions()
    ignore_eos: bool = False
    return_token_ids: bool = False


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "code": status}}, status)


async def follow(
    engine: Engine, request: Request, http: fastapi.Request
) -> AsyncIterator[tuple[int | None, str | None]]:
    """Yield what the engine emits. If the client goes away, cancel the request."""
    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()
    request.emit = lambda *event: loop.call_soon_threadsafe(events.put_nowait, event)

    async def watch_for_disconnect() -> None:
        while (await http.receive())["type"] != "http.disconnect":
            pass
        request.cancel()

    watcher = asyncio.create_task(watch_for_disconnect())
    engine.submit(request)
    try:
        while True:
            token, reason = await events.get()
            yield token, reason
            if reason:
                return
    finally:
        request.cancel()
        watcher.cancel()


def create_app(engine: Engine, tokenizer: Tokenizer, name: str, end_tokens=()) -> fastapi.FastAPI:
    vocab = engine.scheduler.model.config.vocab_size

    @asynccontextmanager
    async def lifespan(_):
        engine.start()
        yield
        await asyncio.to_thread(engine.stop)

    app = fastapi.FastAPI(title="llm-inference-server", lifespan=lifespan)

    @app.get("/health")
    def health():
        return error(503, "the engine stopped") if engine.failed else {"status": "ok"}

    @app.get("/stats")
    def stats():
        """Counts since the start or the last reset. See Scheduler.stats."""
        return dict(engine.scheduler.stats)

    @app.post("/stats/reset")
    def reset_stats():
        counts = engine.scheduler.stats
        for key in counts:
            counts[key] = 0
        return dict(counts)

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": name, "object": "model"}]}

    @app.post("/v1/completions")
    async def completions(body: CompletionBody, http: fastapi.Request):
        if body.model not in (None, name):
            return error(404, f"this server runs {name}")
        prompt = body.prompt
        if isinstance(prompt, str):
            # Off this thread, because a very long text would hold up everyone's tokens.
            prompt = (await asyncio.to_thread(tokenizer.encode, prompt)).ids
        if any(not 0 <= token < vocab for token in prompt):
            return error(400, f"token IDs must be from 0 to {vocab - 1}")
        request = Request(
            prompt=prompt,
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            top_p=body.top_p,
            seed=body.seed,
            end_tokens=frozenset() if body.ignore_eos else frozenset(end_tokens),
        )
        try:
            engine.check(request)
        except ValueError as problem:
            return error(400, str(problem))
        if engine.failed:
            return error(503, "the engine stopped")

        decoder = DecodeStream(skip_special_tokens=True)
        header = {
            "id": f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": name,
        }

        def choice(tokens: list[int], text: str, reason: str | None) -> dict:
            result = {"index": 0, "text": text, "finish_reason": reason}
            return result | ({"token_ids": tokens} if body.return_token_ids else {})

        def usage() -> dict:
            made = len(request.output)
            return {
                "prompt_tokens": len(prompt),
                "completion_tokens": made,
                "total_tokens": len(prompt) + made,
            }

        async def stream() -> AsyncIterator[str]:
            def line(data: dict) -> str:
                return f"data: {json.dumps(header | data)}\n\n"

            async for token, reason in follow(engine, request, http):
                if reason == "error":
                    yield f"data: {json.dumps({'error': {'message': 'the engine stopped'}})}\n\n"
                    return
                # A character can span tokens, so a token may add no text yet.
                text = (decoder.step(tokenizer, token) or "") if token is not None else ""
                tokens = [] if token is None else [token]
                yield line({"choices": [choice(tokens, text, reason)]})
            if body.stream_options.include_usage:
                yield line({"choices": [], "usage": usage()})
            yield "data: [DONE]\n\n"

        if body.stream:
            return StreamingResponse(stream(), media_type="text/event-stream")
        async for _ in follow(engine, request, http):
            pass
        reason = request.finish_reason
        if reason == "error":
            return error(500, "the engine stopped")
        return {
            **header,
            "choices": [choice(request.output, tokenizer.decode(request.output), reason)],
            "usage": usage(),
        }

    return app
