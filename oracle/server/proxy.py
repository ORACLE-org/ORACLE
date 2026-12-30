"""Forward one OpenAI-compatible request to a backend and report its token usage.

Streaming responses are passed through unchanged; ``stream_options.include_usage``
is switched on so the final chunk carries the usage block.  The text of the
response (content and tool calls) can be reported through ``on_output``: the
last response of a program is its final output, which verifiers that judge the
run itself need.
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Tuple

import httpx
from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

UsageCallback = Callable[[int, int], Awaitable[None]]  # (prompt_tokens, completion_tokens)
OutputCallback = Callable[[str], Awaitable[None]]  # the response's text
MAX_OUTPUT_CHARS = 200_000


def _usage(obj: Any) -> Optional[Tuple[int, int]]:
    """``(prompt_tokens, completion_tokens)`` from a response object, ``None`` if it carries no usable usage block."""
    if not isinstance(obj, dict):
        return None
    u = obj.get("usage")
    if not isinstance(u, dict) or not u:
        return None
    try:
        return int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
    except (TypeError, ValueError):
        return None


def _call_text(name: Any, arguments: Any) -> str:
    return "%s(%s)" % (name or "tool", arguments if isinstance(arguments, str) else json.dumps(arguments, default=str))


def response_text(obj: Any) -> Optional[str]:
    """The assistant's output in a (non-streaming) completion: content, then tool calls as ``name(arguments)``."""
    try:
        ch = obj["choices"][0]
    except (KeyError, IndexError, TypeError):
        return None
    if not isinstance(ch, dict):
        return None
    msg = ch.get("message")
    if not isinstance(msg, dict):
        t = ch.get("text")
        return t if isinstance(t, str) else None
    c = msg.get("content")
    parts = [c if isinstance(c, str) else ""]
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict):
            parts.append(_call_text(fn.get("name"), fn.get("arguments")))
    return "\n".join(p for p in parts if p)


class _StreamText:
    """Reassemble the assistant's output from streamed chunks (bounded in size)."""

    def __init__(self) -> None:
        self.content: list = []
        self.calls: Dict[int, list] = {}
        self.n = 0

    def add(self, obj: Any) -> None:
        if self.n >= MAX_OUTPUT_CHARS or not isinstance(obj, dict):
            return
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            d = ch.get("delta")
            if not isinstance(d, dict):
                t = ch.get("text")
                if isinstance(t, str):
                    self.content.append(t)
                    self.n += len(t)
                continue
            c = d.get("content")
            if isinstance(c, str):
                self.content.append(c)
                self.n += len(c)
            for tc in d.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                slot = self.calls.setdefault(int(tc.get("index") or 0), ["", ""])
                fn = tc.get("function")
                if isinstance(fn, dict):
                    for i, k in enumerate(("name", "arguments")):
                        if isinstance(fn.get(k), str):
                            slot[i] += fn[k]
                            self.n += len(fn[k])

    def text(self) -> str:
        parts = ["".join(self.content)] + [_call_text(n, a) for _, (n, a) in sorted(self.calls.items())]
        return "\n".join(p for p in parts if p)


def _error_body(text: bytes) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return {"error": text.decode(errors="replace")}


async def forward(client: httpx.AsyncClient, url: str, path: str, payload: Dict[str, Any], headers: Dict[str, str], on_usage: UsageCallback, on_done: Optional[Callable[[], Awaitable[None]]] = None, on_output: Optional[OutputCallback] = None, on_failed: Optional[Callable[[], Awaitable[None]]] = None):
    """Send ``payload`` to ``url + path``.  Calls ``on_usage`` once the usage is known,
    ``on_output`` with the response's text, and ``on_done`` when the response has
    fully left (streaming: after the last chunk).

    ``on_failed`` is called in place of ``on_output`` and ``on_done`` when the
    backend did not answer the request: an error status, or a stream that broke
    off (the backend or the client went away).  Such a request says nothing
    about the model's work.  Without ``on_failed`` those cases end in
    ``on_done`` as well.  A connection error raises 502 and calls neither.
    """
    stream = bool(payload.get("stream"))
    if stream:
        so = dict(payload.get("stream_options") or {})
        so["include_usage"] = True
        payload["stream_options"] = so
    if not stream:
        try:
            r = await client.post(f"{url}{path}", json=payload, headers=headers)
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"backend error: {e}") from e
        try:
            body = r.json()
        except ValueError:
            body = {"error": r.text}
        if r.status_code == 200:
            u = _usage(body)
            if u:
                await on_usage(*u)
            if on_output is not None:
                out = response_text(body)
                if out is not None:
                    await on_output(out[:MAX_OUTPUT_CHARS])
        if r.status_code != 200 and on_failed is not None:
            await on_failed()
        elif on_done is not None:
            await on_done()
        return JSONResponse(body, status_code=r.status_code)

    req = client.build_request("POST", f"{url}{path}", json=payload, headers=headers)
    try:
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"backend error: {e}") from e
    if resp.status_code != 200:
        text = await resp.aread()
        await resp.aclose()
        if on_failed is not None:
            await on_failed()
        elif on_done is not None:
            await on_done()
        return JSONResponse(_error_body(text), status_code=resp.status_code)

    async def gen() -> AsyncIterator[bytes]:
        usage: Optional[Tuple[int, int]] = None
        out = _StreamText() if on_output is not None else None
        buf = b""
        whole = False  # the stream ran to its end; False if the backend or the client broke it off
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if line.startswith(b"data:") and line != b"data: [DONE]":
                        try:
                            obj = json.loads(line[5:].strip())
                        except ValueError:  # not JSON (a comment, a partial line): keep streaming
                            continue
                        u = _usage(obj)
                        if u:
                            usage = u
                        if out is not None:
                            out.add(obj)
            whole = True
        finally:
            await resp.aclose()
            if usage:
                await on_usage(*usage)
            if whole or on_failed is None:
                if out is not None and on_output is not None:
                    await on_output(out.text())
                if on_done is not None:
                    await on_done()
            else:  # a partial response is not the program's output
                await on_failed()

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
