"""OpenAI-compatible HTTP layer (aiohttp, no extra dependency).

Endpoints
---------
GET  /health
GET  /v1/models
POST /v1/chat/completions      (stream and non-stream)
POST /v1/completions           (legacy prompt API)
POST /v1/audio/transcriptions  (speech to text)
POST /v1/audio/speech          (text to speech)
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import time
import uuid
from typing import Any

from aiohttp import web

from src.logging import get_logger

from .audio import (
    AudioError,
    has_ffmpeg,
    opus_to_format,
    to_opus_packets,
    total_duration_ms,
)
from .controls import BRIGHTNESS_TOOL, THEME_TOOL, VOLUME_TOOL, DeviceState
from .controls import dispatch as dispatch_control
from .prompt import estimate_tokens, render_prompt
from .session import (
    XiaozhiBusyError,
    XiaozhiConnectionError,
    XiaozhiError,
    XiaozhiSession,
    XiaozhiTimeoutError,
)
from .settings import GatewaySettings
from .vision import (
    VisionError,
    VisionNotConfigured,
    expand_messages,
    has_media,
    recognize_text,
)

logger = get_logger()

SETTINGS_KEY = web.AppKey("settings", GatewaySettings)
SESSION_KEY = web.AppKey("session", XiaozhiSession)
DEVICE_KEY = web.AppKey("device", DeviceState)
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

    if has_media(messages):
        try:
            messages = await expand_messages(messages, settings)
        except VisionNotConfigured as exc:
            return _openai_error(
                400, str(exc), "invalid_request_error", "vision_not_configured"
            )
        except VisionError as exc:
            return _openai_error(502, str(exc), "server_error", "vision_error")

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
                    "id": name,
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "xiaozhi",
                }
                for name in settings.model_names
            ],
        },
        dumps=_JSON_DUMPS,
    )


# ------------------------------------------------------------------ 语音接口


def _session_error(exc: Exception) -> web.Response:
    """把小智侧异常映射成 OpenAI 风格的状态码。"""
    if isinstance(exc, XiaozhiTimeoutError):
        return _openai_error(504, str(exc), "timeout_error", "backend_timeout")
    if isinstance(exc, XiaozhiBusyError):
        return _openai_error(429, str(exc), "rate_limit_error", "device_busy")
    if isinstance(exc, XiaozhiConnectionError):
        return _openai_error(503, str(exc), "server_error", "backend_unavailable")
    if isinstance(exc, XiaozhiError):
        return _openai_error(502, str(exc), "server_error", "backend_error")
    return _openai_error(500, f"网关内部错误: {exc}", "server_error", "internal_error")


async def _read_upload(
    request: web.Request,
) -> tuple[bytes, str, dict[str, str]]:
    """接受 multipart（标准用法）或裸字节（curl 方便）。音视频和图片共用。"""
    content_type = (request.content_type or "").lower()
    if content_type.startswith("multipart/form-data"):
        try:
            form = await request.post()
        except Exception as exc:  # noqa: BLE001 - 上传解析失败就是 400
            raise ValueError(f"解析上传内容失败: {exc}") from None
        field = form.get("file")
        if field is None:
            raise ValueError("缺少 file 字段（上传音频文件）")
        if hasattr(field, "file"):
            data = field.file.read()
            filename = getattr(field, "filename", "") or ""
        else:
            data = str(field).encode("utf-8")
            filename = ""
        if isinstance(data, str):
            data = data.encode("utf-8")
        fields = {
            key: str(value)
            for key, value in form.items()
            if key != "file" and not hasattr(value, "file")
        }
        return data, filename, fields
    return await request.read(), "", {}


def _srt_timestamp(seconds: float) -> str:
    total = max(0, int(seconds * 1000))
    hours, rest = divmod(total, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _subtitle(text: str, duration: float, fmt: str) -> str:
    start = 0.0
    end = max(duration, 0.5)
    if fmt == "srt":
        return f"1\n{_srt_timestamp(start)} --> {_srt_timestamp(end)}\n{text}\n"
    return (
        "WEBVTT\n\n"
        f"1\n{_srt_timestamp(start).replace(',', '.')} --> "
        f"{_srt_timestamp(end).replace(',', '.')}\n{text}\n"
    )


async def handle_transcriptions(request: web.Request) -> web.Response:
    """OpenAI ``/v1/audio/transcriptions``: audio file in, transcript out."""
    settings: GatewaySettings = request.app[SETTINGS_KEY]
    session: XiaozhiSession = request.app[SESSION_KEY]

    try:
        data, _filename, fields = await _read_upload(request)
    except ValueError as exc:
        return _openai_error(400, str(exc))
    if not data:
        return _openai_error(400, "上传的音频为空")

    response_format = str(fields.get("response_format") or "json").lower()
    if response_format not in ("json", "text", "verbose_json", "srt", "vtt"):
        return _openai_error(
            400,
            f"不支持的 response_format: {response_format}"
            "（可选 json/text/verbose_json/srt/vtt）",
        )

    missing = _need_ffmpeg()
    if missing is not None:
        return missing

    try:
        packets = await to_opus_packets(
            data,
            sample_rate=session.input_sample_rate,
            frame_duration=session.frame_duration,
        )
    except AudioError as exc:
        return _openai_error(400, str(exc), "invalid_request_error", "invalid_audio")

    duration = total_duration_ms(packets) / 1000.0
    if duration > settings.max_asr_seconds:
        return _openai_error(
            400,
            f"音频 {duration:.1f}s 超过上限 {settings.max_asr_seconds}s",
            "invalid_request_error",
            "audio_too_long",
        )

    try:
        text = await session.transcribe(packets, speed=settings.asr_speed)
    except (
        XiaozhiTimeoutError,
        XiaozhiBusyError,
        XiaozhiConnectionError,
        XiaozhiError,
    ) as exc:
        return _session_error(exc)

    if response_format == "text":
        return web.Response(text=text, content_type="text/plain", charset="utf-8")
    if response_format in ("srt", "vtt"):
        return web.Response(
            text=_subtitle(text, duration, response_format),
            content_type="text/plain",
            charset="utf-8",
        )
    if response_format == "verbose_json":
        payload = {
            "task": "transcribe",
            "language": "zh",
            "duration": round(duration, 2),
            "text": text,
            "segments": [
                {
                    "id": 0,
                    "seek": 0,
                    "start": 0.0,
                    "end": round(duration, 2),
                    "text": text,
                    "tokens": [],
                    "temperature": 0.0,
                    "avg_logprob": 0.0,
                    "compression_ratio": 1.0,
                    "no_speech_prob": 0.0,
                }
            ],
        }
        return web.json_response(payload, dumps=_JSON_DUMPS)
    return web.json_response({"text": text}, dumps=_JSON_DUMPS)


def _need_ffmpeg() -> web.Response | None:
    if has_ffmpeg():
        return None
    return _openai_error(
        503,
        "服务器未安装 ffmpeg，无法处理音频。请安装后重启网关"
        "（Debian/Ubuntu: apt install ffmpeg，Windows: 把 ffmpeg 加入 PATH）",
        "server_error",
        "ffmpeg_missing",
    )


_SPEECH_CONTENT_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "ogg": "audio/ogg",
    "aac": "audio/aac",
    "m4a": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "application/octet-stream",
}


async def handle_speech(request: web.Request) -> web.Response:
    """OpenAI ``/v1/audio/speech``: text in, spoken audio out."""
    settings: GatewaySettings = request.app[SETTINGS_KEY]
    session: XiaozhiSession = request.app[SESSION_KEY]

    missing = _need_ffmpeg()
    if missing is not None:
        return missing

    try:
        body = await _read_json(request)
    except ValueError as exc:
        return _openai_error(400, str(exc))

    text = body.get("input")
    if not isinstance(text, str) or not text.strip():
        return _openai_error(400, "input 必须是非空字符串")
    text = text.strip()
    if len(text) > settings.max_tts_chars:
        return _openai_error(
            400,
            f"朗读文本 {len(text)} 字超过上限 {settings.max_tts_chars} 字",
            "invalid_request_error",
            "input_too_long",
        )

    fmt = str(body.get("response_format") or settings.tts_format).lower()
    if fmt not in _SPEECH_CONTENT_TYPES:
        return _openai_error(
            400,
            f"不支持的 response_format: {fmt}（可选 "
            + "/".join(_SPEECH_CONTENT_TYPES)
            + "）",
        )

    try:
        packets, sample_rate = await session.speak(text)
        controls = getattr(session, "controls", None)
        gain = controls.gain if controls is not None else 1.0
        audio = await opus_to_format(
            packets, sample_rate=sample_rate, fmt=fmt, gain=gain
        )
    except AudioError as exc:
        return _openai_error(502, str(exc), "server_error", "audio_convert_failed")
    except (
        XiaozhiTimeoutError,
        XiaozhiBusyError,
        XiaozhiConnectionError,
        XiaozhiError,
    ) as exc:
        return _session_error(exc)

    return web.Response(
        body=audio,
        headers={
            "Content-Type": _SPEECH_CONTENT_TYPES[fmt],
            "Content-Disposition": f'inline; filename="speech.{fmt}"',
            "Cache-Control": "no-store",
        },
    )


async def handle_ocr(request: web.Request) -> web.Response:
    """``POST /v1/ocr``: 图片进，文字出。

    手写输入用这条通道：只调视觉模型，不走设备对话，
    因此不消耗小智额度，也不占单设备的串行队列。
    """
    settings: GatewaySettings = request.app[SETTINGS_KEY]

    try:
        data, filename, fields = await _read_upload(request)
    except ValueError as exc:
        return _openai_error(400, str(exc))
    if not data:
        return _openai_error(400, "上传的图片为空")

    if not settings.vision_model:
        return _openai_error(
            400,
            "网关没有配置视觉模型，无法识别手写。"
            "请设置 XIAOZHI_OPENAI_VISION_MODEL（以及 BASE_URL / API_KEY），"
            "例如 deepseek-v4.1-flash 或智谱 glm-4v-flash。",
            "invalid_request_error",
            "vision_not_configured",
        )

    mime = _guess_image_mime(filename, data)
    prompt = str(fields.get("prompt") or "").strip() or None

    try:
        text = await recognize_text(data, settings, mime=mime, prompt=prompt)
    except VisionNotConfigured as exc:
        return _openai_error(
            400, str(exc), "invalid_request_error", "vision_not_configured"
        )
    except VisionError as exc:
        return _openai_error(502, str(exc), "server_error", "vision_error")

    return web.json_response({"text": text, "mime": mime, "bytes": len(data)})


def _guess_image_mime(filename: str, data: bytes) -> str:
    """按魔数判类型，比信任文件名可靠。"""
    head = data[:12]
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    guessed, _ = mimetypes.guess_type(filename or "")
    if guessed and guessed.startswith("image/"):
        return guessed
    return "image/png"


async def handle_unsupported(request: web.Request) -> web.Response:
    """明确告知做不到的端点，避免客户端拿到裸 404。"""
    path = request.path.rstrip("/")
    if path.endswith("/embeddings"):
        message = (
            "小智免费后台不提供向量化能力，/v1/embeddings 无法实现。"
            "如需 RAG，请另接一个本地或第三方 embedding 服务"
        )
        return _openai_error(501, message, "server_error", "not_implemented")
    if path.endswith("/translations"):
        message = (
            "小智后台只做语音转写，不做翻译。/v1/audio/translations 未实现，"
            "请改用 /v1/audio/transcriptions 后自行翻译"
        )
        return _openai_error(501, message, "server_error", "not_implemented")
    return _openai_error(404, f"未知接口: {request.path}", "invalid_request_error")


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
            "models": settings.model_names,
            "endpoints": [
                "/v1/models",
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/audio/transcriptions",
                "/v1/audio/speech",
                "/v1/device",
                "/v1/ocr",
                "/health",
            ],
            "capabilities": {
                "chat": True,
                "stream": True,
                "transcription": has_ffmpeg(),
                "speech": has_ffmpeg(),
                "embeddings": False,
                "vision": settings.vision_enabled,
                "video": settings.vision_enabled and has_ffmpeg(),
                "device_control": True,
                "ocr": settings.vision_enabled,
            },
            "note": "小智免费后台的 OpenAI 兼容接口：文本对话 + 语音识别 + 语音合成 + 识图/OCR",
            "device_tools": [
                "self.get_device_status",
                "self.audio_speaker.set_volume",
                "self.screen.set_brightness",
                "self.screen.set_theme",
            ],
        },
        dumps=_JSON_DUMPS,
    )


async def handle_device_get(request: web.Request) -> web.Response:
    """Expose the virtual device state (mirrors ``self.get_device_status``)."""
    settings: GatewaySettings = request.app[SETTINGS_KEY]
    session: XiaozhiSession = request.app[SESSION_KEY]
    state: DeviceState = request.app[DEVICE_KEY]
    return web.json_response(
        state.status(
            model=settings.model_name,
            connected=session.is_connected,
            vision=settings.vision_model,
        ),
        dumps=_JSON_DUMPS,
    )


async def handle_device_set(request: web.Request) -> web.Response:
    """Set volume / brightness / theme without going through the model."""
    settings: GatewaySettings = request.app[SETTINGS_KEY]
    session: XiaozhiSession = request.app[SESSION_KEY]
    state: DeviceState = request.app[DEVICE_KEY]

    try:
        body = await _read_json(request)
    except ValueError as exc:
        return _openai_error(400, str(exc))

    changes: list[str] = []
    if "volume" in body:
        changes.append(VOLUME_TOOL)
    if "brightness" in body:
        changes.append(BRIGHTNESS_TOOL)
    if "theme" in body:
        changes.append(THEME_TOOL)
    if not changes:
        return _openai_error(
            400, "请求体需包含 volume / brightness / theme 至少一项", "invalid_request_error"
        )

    for tool in changes:
        outcome = dispatch_control(tool, body, state)
        if outcome is not None and outcome.get("isError"):
            text = outcome["content"][0]["text"]
            return _openai_error(400, text, "invalid_request_error", "bad_argument")

    return web.json_response(
        {
            "ok": True,
            "state": state.status(
                model=settings.model_name,
                connected=session.is_connected,
                vision=settings.vision_model,
            ),
        },
        dumps=_JSON_DUMPS,
    )


async def options_handler(request: web.Request) -> web.Response:
    return web.Response(status=204)


def create_app(settings: GatewaySettings, session: XiaozhiSession) -> web.Application:
    app = web.Application(
        middlewares=[cors_middleware, error_middleware, auth_middleware],
        # 默认 1MB 会让所有音频上传直接 413
        client_max_size=settings.max_upload_mb * 1024 * 1024,
    )
    app[SETTINGS_KEY] = settings
    app[SESSION_KEY] = session
    state = getattr(session, "controls", None)
    if not isinstance(state, DeviceState):
        state = DeviceState()
        session.controls = state
    app[DEVICE_KEY] = state
    app.router.add_get("/", handle_index)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_post("/v1/completions", handle_completions)
    app.router.add_post("/v1/audio/transcriptions", handle_transcriptions)
    app.router.add_post("/v1/audio/speech", handle_speech)
    app.router.add_get("/v1/device", handle_device_get)
    app.router.add_post("/v1/device", handle_device_set)
    app.router.add_post("/v1/ocr", handle_ocr)
    app.router.add_post("/v1/embeddings", handle_unsupported)
    app.router.add_post("/v1/audio/translations", handle_unsupported)
    app.router.add_route("OPTIONS", "/{tail:.*}", options_handler)
    return app
