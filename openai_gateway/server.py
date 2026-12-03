"""OpenAI-compatible HTTP layer (aiohttp, no extra dependency).

Endpoints
---------
GET  /health
GET  /v1/models
POST /v1/chat/completions      (stream and non-stream)
POST /v1/completions           (legacy prompt API)
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any

from aiohttp import web

from src.logging import get_logger

from .prompt import estimate_tokens, render_prompt
from .session import (
    XiaozhiBusyError,
    XiaozhiConnectionError,
    XiaozhiError,
    XiaozhiSession,
    XiaozhiTimeoutError,
)
from .settings import GatewaySettings

logger = get_logger()

SETTINGS_KEY = web.AppKey("settings", GatewaySettings)
SESSION_KEY = web.AppKey("session", XiaozhiSession)
STREAM_KEY = web.RequestKey("stream_started", bool)

_JSON_DUMPS = lambda obj: json.dumps(obj, ensure_ascii=False)  # noqa: E731


def _openai_error(
    status: int,
    message: str,
    err_type: str = "invalid_request_error",
    code: str | None = None,
) -> web.Response:
    body = {
        "error": {"message": message, "type": err_type, "param": None, "code": code}
    }
    return web.json_response(body, status=status, dumps=_JSON_DUMPS)


def _now() -> int:
    return int(time.time())


def _new_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


#: 请求体解码的候选编码，按顺序尝试。
#: Windows 中文终端（cmd / MINGW64）里的 curl 常把中文按 GBK 发出去，
#: 若只按 UTF-8 解码会抛 UnicodeDecodeError，最终变成一个裸的 500。
_BODY_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030")


def _decode_body(raw: bytes) -> str:
    """尽力解码请求体，兼容错误的终端编码。"""
    for encoding in _BODY_ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


async def _read_json(request: web.Request) -> dict[str, Any]:
    """读取并解析 JSON 请求体，失败时抛 ValueError（由调用方转成 400）。"""
    raw = await request.read()
    if not raw:
        raise ValueError("请求体为空")
    try:
        payload = json.loads(_decode_body(raw))
    except json.JSONDecodeError as exc:
        raise ValueError(f"请求体不是合法 JSON（{exc.msg}）") from None
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")
    return payload


@web.middleware
async def error_middleware(request: web.Request, handler):
    """兜底：把未预期异常转成 OpenAI 格式的 JSON，而不是 HTML 500 页。"""
    try:
        return await handler(request)
    except web.HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - 兜底中间件必须捕获所有异常
        # 流式响应已经开始写了，就无法再换一个响应体，交给上层断开连接。
        if request.get(STREAM_KEY):
            raise
        logger.exception("处理 %s %s 时发生未预期异常", request.method, request.path)
        return _openai_error(
            500,
            f"网关内部错误: {exc}",
            "server_error",
            "internal_error",
        )


@web.middleware
async def cors_middleware(request: web.Request, handler):
    if request.method == "OPTIONS":
        response = web.Response(status=204)
    else:
        try:
            response = await handler(request)
        except web.HTTPException as exc:
            response = exc
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = (
        "Authorization, Content-Type, X-API-Key"
    )
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@web.middleware
async def auth_middleware(request: web.Request, handler):
    settings: GatewaySettings = request.app[SETTINGS_KEY]
    if (
        settings.api_key
        and request.path.startswith("/v1/")
        and request.method != "OPTIONS"
    ):
        provided = request.headers.get("X-API-Key", "")
        auth = request.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
        if provided != settings.api_key:
            return _openai_error(
                401,
                "API key 无效，请在 Authorization 头中提供正确密钥",
                "authentication_error",
                "invalid_api_key",
            )
    return await handler(request)


def _chat_payload(
    *,
    model: str,
    text: str,
    prompt_tokens: int,
    created: int,
    completion_id: str,
) -> dict[str, Any]:
    completion_tokens = estimate_tokens(text)
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _chunk(
    completion_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
    }


async def _stream_reply(
    request: web.Request,
    settings: GatewaySettings,
    prompt,
    model: str,
    prompt_tokens: int,
    include_usage: bool,
) -> web.StreamResponse:
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    await response.prepare(request)
    request[STREAM_KEY] = True

    completion_id = _new_id()
    created = _now()
    session: XiaozhiSession = request.app[SESSION_KEY]

    async def send(payload: dict[str, Any]) -> bool:
        try:
            await response.write(
                f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
            )
            return True
        except (ConnectionResetError, ConnectionAbortedError, asyncio.CancelledError):
            return False

    async def finish() -> None:
        try:
            await response.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, ConnectionAbortedError, asyncio.CancelledError):
            pass

    if not await send(
        _chunk(completion_id, created, model, {"role": "assistant", "content": ""})
    ):
        return response

    produced = False
    answer: list[str] = []
    try:
        async for sentence in session.chat_stream(prompt):
            produced = True
            answer.append(sentence)
            if not await send(
                _chunk(completion_id, created, model, {"content": sentence})
            ):
                return response
    except XiaozhiTimeoutError as exc:
        logger.warning("流式回复超时: %s", exc)
        await send(
            {
                "error": {
                    "message": str(exc),
                    "type": "timeout_error",
                    "code": "backend_timeout",
                }
            }
        )
        await finish()
        return response
    except (XiaozhiConnectionError, XiaozhiError) as exc:
        logger.warning("流式回复失败: %s", exc)
        await send(
            {
                "error": {
                    "message": str(exc),
                    "type": "server_error",
                    "code": "backend_error",
                }
            }
        )
        await finish()
        return response
    except Exception as exc:  # noqa: BLE001 - 流已开始，只能以 error chunk 收尾
        logger.exception("流式回复发生未预期异常")
        await send(
            {
                "error": {
                    "message": f"网关内部错误: {exc}",
                    "type": "server_error",
                    "code": "internal_error",
                }
            }
        )
        await finish()
        return response

    if not produced:
        await send(
            {
                "error": {
                    "message": "小智返回了空回复",
                    "type": "server_error",
                    "code": "empty_reply",
                }
            }
        )
        await finish()
        return response

    await send(_chunk(completion_id, created, model, {}, "stop"))
    if include_usage:
        usage_chunk = _chunk(completion_id, created, model, {})
        usage_chunk["choices"] = []
        completion_tokens = estimate_tokens("".join(answer))
        usage_chunk["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        await send(usage_chunk)
    await finish()
    return response


def _extract_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages 必须是非空数组")
    return [m for m in messages if isinstance(m, dict)]


async def handle_chat_completions(request: web.Request) -> web.Response:
    settings: GatewaySettings = request.app[SETTINGS_KEY]
    session: XiaozhiSession = request.app[SESSION_KEY]

    try:
        body = await _read_json(request)
    except ValueError as exc:
        return _openai_error(400, str(exc))

    try:
        messages = _extract_messages(body)
    except ValueError as exc:
        return _openai_error(400, str(exc))

    if int(body.get("n") or 1) != 1:
        return _openai_error(400, "仅支持 n=1")

    prompt = render_prompt(
        messages,
        max_chars=settings.max_history_chars,
        include_history=settings.include_history,
    )
    if not prompt.full.strip():
        return _openai_error(400, "消息内容为空")

    model = str(body.get("model") or settings.model_name)
    prompt_tokens = estimate_tokens(prompt.full)
    wants_stream = bool(body.get("stream"))
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

    if wants_stream:
        return await _stream_reply(
            request, settings, prompt, model, prompt_tokens, include_usage
        )

    try:
        parts = [chunk async for chunk in session.chat_stream(prompt)]
    except XiaozhiTimeoutError as exc:
        return _openai_error(504, str(exc), "timeout_error", "backend_timeout")
    except XiaozhiBusyError as exc:
        return _openai_error(429, str(exc), "rate_limit_error", "device_busy")
    except XiaozhiConnectionError as exc:
        return _openai_error(503, str(exc), "server_error", "backend_unavailable")
    except XiaozhiError as exc:
        return _openai_error(502, str(exc), "server_error", "backend_error")

    text = "".join(parts).strip()
    if not text:
        return _openai_error(502, "小智返回了空回复", "server_error", "empty_reply")

    return web.json_response(
        _chat_payload(
            model=model,
            text=text,
            prompt_tokens=prompt_tokens,
            created=_now(),
            completion_id=_new_id(),
        ),
        dumps=_JSON_DUMPS,
    )


async def handle_completions(request: web.Request) -> web.Response:
    """Legacy /v1/completions shim over the chat backend."""
    try:
        body = await _read_json(request)
    except ValueError as exc:
        return _openai_error(400, str(exc))

    prompt = body.get("prompt")
    if isinstance(prompt, list):
        prompt = "\n".join(str(p) for p in prompt)
    if not isinstance(prompt, str) or not prompt.strip():
        return _openai_error(400, "prompt 必须是非空字符串")

    settings: GatewaySettings = request.app[SETTINGS_KEY]
    session: XiaozhiSession = request.app[SESSION_KEY]
    rendered = render_prompt([{"role": "user", "content": prompt.strip()}])
    try:
        parts = [chunk async for chunk in session.chat_stream(rendered)]
    except XiaozhiTimeoutError as exc:
        return _openai_error(504, str(exc), "timeout_error", "backend_timeout")
    except XiaozhiBusyError as exc:
        return _openai_error(429, str(exc), "rate_limit_error", "device_busy")
    except XiaozhiError as exc:
        return _openai_error(502, str(exc), "server_error", "backend_error")

    text = "".join(parts).strip()
    completion_tokens = estimate_tokens(text)
    return web.json_response(
        {
            "id": f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "created": _now(),
            "model": str(body.get("model") or settings.model_name),
            "choices": [
                {"index": 0, "text": text, "logprobs": None, "finish_reason": "stop"}
            ],
            "usage": {
                "prompt_tokens": estimate_tokens(prompt),
                "completion_tokens": completion_tokens,
                "total_tokens": estimate_tokens(prompt) + completion_tokens,
            },
        },
        dumps=_JSON_DUMPS,
    )


async def handle_models(request: web.Request) -> web.Response:
    settings: GatewaySettings = request.app[SETTINGS_KEY]
    return web.json_response(
        {
            "object": "list",
            "data": [
                {
                    "id": settings.model_name,
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "xiaozhi",
                }
            ],
        },
        dumps=_JSON_DUMPS,
    )


async def handle_health(request: web.Request) -> web.Response:
    settings: GatewaySettings = request.app[SETTINGS_KEY]
    session: XiaozhiSession = request.app[SESSION_KEY]
    return web.json_response(
        {
            "status": "ok",
            "model": settings.model_name,
            "backend": session.describe(),
            "auth_required": bool(settings.api_key),
        },
        dumps=_JSON_DUMPS,
    )


async def handle_index(request: web.Request) -> web.Response:
    settings: GatewaySettings = request.app[SETTINGS_KEY]
    return web.json_response(
        {
            "name": "xiaozhi-openai-gateway",
            "base_url": f"http://{settings.host}:{settings.port}/v1",
            "model": settings.model_name,
            "endpoints": [
                "/v1/models",
                "/v1/chat/completions",
                "/v1/completions",
                "/health",
            ],
            "note": "小智免费后台的 OpenAI 兼容文本接口（不支持图像/音频/工具调用）",
        },
        dumps=_JSON_DUMPS,
    )


async def options_handler(request: web.Request) -> web.Response:
    return web.Response(status=204)


def create_app(settings: GatewaySettings, session: XiaozhiSession) -> web.Application:
    app = web.Application(
        middlewares=[cors_middleware, error_middleware, auth_middleware]
    )
    app[SETTINGS_KEY] = settings
    app[SESSION_KEY] = session
    app.router.add_get("/", handle_index)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_post("/v1/completions", handle_completions)
    app.router.add_route("OPTIONS", "/{tail:.*}", options_handler)
    return app
