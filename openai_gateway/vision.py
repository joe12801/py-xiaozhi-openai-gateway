"""Image and video understanding for the gateway.

The free XiaoZhi backend is a text-only LLM behind a voice channel, so image
content never reaches a model that can see it.  The gateway therefore resolves
``image_url`` / ``video_url`` parts itself through any OpenAI-compatible vision
endpoint and hands the resulting text description to the device conversation.

XiaoZhi's own ``vision/explain`` endpoint is never called: it only returns a
``uuid`` plus "please call image_to_text", and the tool behind it lives on the
platform side.  Images and video frames alike go to the configured model —
by default ``deepseek-v4.1-flash``.

Videos are reduced to evenly spaced frames with ``ffmpeg`` before being sent to
the vision model, one description per frame, merged into a single paragraph.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import mimetypes
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any

import aiohttp

LOGGER = logging.getLogger(__name__)

DEFAULT_PROMPT = (
    "请用简体中文客观描述这张图片：主体、场景、动作、以及图中可见的文字。"
    "只描述你看到的内容，不要寒暄，不要反问。"
)
FRAME_PROMPT = (
    "这是同一个视频的第 {index}/{total} 帧（约 {seconds:.0f} 秒处）。"
    "请用一句简体中文客观描述这一帧的画面。"
)
DEFAULT_OCR_PROMPT = (
    "这是手写或印刷的文字图片。请把图中内容原样转写成文字，"
    "保留原有换行和标点。不要解释、不要翻译、不要加引号，只输出文字本身。\n"
    "如果图中没有可辨认的文字，只输出 NONE，不要编造、不要联想、不要补充任何内容。"
)
_OCR_EMPTY_MARKERS = ("none", "n/a", "无文字", "没有文字", "(none)")

# 深色像素占比低于这个值就当作白纸。一个 13px 的点约 0.03%，
# 一个短横约 0.5%，所以这个阈值能挡误触、放过真的字。
_BLANK_INK_RATIO = 0.002
IMAGE_PART_TYPES = ("image_url", "input_image")
VIDEO_PART_TYPES = ("video_url", "input_video")
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv")
_MAX_CACHE = 128
_CACHE: dict[str, str] = {}


class VisionError(RuntimeError):
    """Raised when the configured vision backend cannot resolve media."""


class VisionNotConfigured(VisionError):
    """Raised when a request carries media but no vision backend is set."""


@dataclass
class MediaRef:
    """A single piece of media extracted from an OpenAI content part."""

    kind: str
    source: str


def _split_data_uri(uri: str) -> tuple[str, bytes] | None:
    if not uri.startswith("data:"):
        return None
    header, _, payload = uri[5:].partition(",")
    if not payload:
        return None
    if header.endswith(";base64"):
        mime = header[: -len(";base64")] or "application/octet-stream"
        try:
            return mime, base64.b64decode(payload, validate=False)
        except (ValueError, TypeError) as exc:  # pragma: no cover - defensive
            raise VisionError(f"图片 base64 解码失败：{exc}") from exc
    return header or "text/plain", payload.encode("utf-8", "replace")


def _guess_mime(name: str, fallback: str) -> str:
    guessed, _ = mimetypes.guess_type(name.split("?")[0])
    return guessed or fallback


def _is_video_name(name: str) -> bool:
    return name.split("?")[0].lower().endswith(VIDEO_SUFFIXES)


def _part_media(part: dict[str, Any]) -> MediaRef | None:
    """Pull the media reference out of one content part."""
    ptype = part.get("type")
    if ptype in IMAGE_PART_TYPES:
        holder = part.get("image_url")
        if isinstance(holder, str):
            return MediaRef("image", holder)
        if isinstance(holder, dict) and isinstance(holder.get("url"), str):
            return MediaRef("image", holder["url"])
        return None
    if ptype in VIDEO_PART_TYPES:
        holder = part.get("video_url")
        if isinstance(holder, str):
            return MediaRef("video", holder)
        if isinstance(holder, dict) and isinstance(holder.get("url"), str):
            return MediaRef("video", holder["url"])
        return None
    return None


def collect_media(messages: list[dict[str, Any]]) -> list[MediaRef]:
    """Return every media reference in the conversation, in order."""
    found: list[MediaRef] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict):
                ref = _part_media(part)
                if ref is not None:
                    found.append(ref)
    return found


def has_media(messages: list[dict[str, Any]]) -> bool:
    return bool(collect_media(messages))


async def _fetch(session: aiohttp.ClientSession, source: str, max_bytes: int) -> tuple[bytes, str]:
    inline = _split_data_uri(source)
    if inline is not None:
        mime, data = inline
        if len(data) > max_bytes:
            raise VisionError(f"媒体超出大小上限（{len(data) / 1048576:.1f}MB）")
        return data, mime

    if not source.startswith(("http://", "https://")):
        raise VisionError("图片地址必须是 http(s) 链接或 data: URI")

    async with session.get(source) as response:
        if response.status != 200:
            raise VisionError(f"下载图片失败：HTTP {response.status}")
        chunks: list[bytes] = []
        total = 0
        async for chunk in response.content.iter_chunked(65536):
            total += len(chunk)
            if total > max_bytes:
                raise VisionError(f"媒体超出大小上限（{max_bytes / 1048576:.0f}MB）")
            chunks.append(chunk)
        mime = response.headers.get("Content-Type", "").split(";")[0].strip()
    data = b"".join(chunks)
    if not mime or mime == "application/octet-stream":
        mime = _guess_mime(source, "image/jpeg")
    return data, mime


def _run_ffmpeg(args: list[str], timeout: float = 60.0) -> bytes:
    completed = subprocess.run(
        args,
        capture_output=True,
        check=False,
        timeout=timeout,
    )
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace").strip()[:200]
        raise VisionError(f"ffmpeg 处理视频失败：{detail or completed.returncode}")
    return completed.stdout


def _video_duration(path: str) -> float:
    output = _run_ffmpeg(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        timeout=30.0,
    )
    try:
        return float(output.decode().strip())
    except ValueError as exc:
        raise VisionError("无法读取视频时长") from exc


def extract_frames(data: bytes, suffix: str, count: int) -> list[tuple[float, bytes]]:
    """Grab `count` evenly spaced JPEG frames from a video blob."""
    if count < 1:
        return []
    handle = tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False)
    try:
        handle.write(data)
        handle.close()
        duration = _video_duration(handle.name)
        if duration <= 0:
            raise VisionError("视频时长无效")
        frames: list[tuple[float, bytes]] = []
        for index in range(count):
            seconds = duration * (index + 0.5) / count
            jpeg = _run_ffmpeg(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    f"{seconds:.3f}",
                    "-i",
                    handle.name,
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "-q:v",
                    "4",
                    "-",
                ]
            )
            if jpeg:
                frames.append((seconds, jpeg))
        return frames
    finally:
        try:
            import os

            os.unlink(handle.name)
        except OSError:  # pragma: no cover - best effort cleanup
            pass


def _cache_key(data: bytes, prompt: str) -> str:
    digest = hashlib.sha256(data).hexdigest()
    return f"{digest}:{hashlib.sha256(prompt.encode()).hexdigest()[:16]}"


def _cache_get(key: str) -> str | None:
    return _CACHE.get(key)


def _cache_put(key: str, value: str) -> None:
    if len(_CACHE) >= _MAX_CACHE:
        for stale in list(_CACHE)[: _MAX_CACHE // 4]:
            _CACHE.pop(stale, None)
    _CACHE[key] = value


async def _describe(
    session: aiohttp.ClientSession,
    *,
    base_url: str,
    api_key: str,
    model: str,
    data: bytes,
    mime: str,
    prompt: str,
    timeout: float,
) -> str:
    key = _cache_key(data, prompt)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    uri = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    payload = {
        "model": model,
        "max_tokens": 512,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": uri}},
                ],
            }
        ],
    }
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        async with session.post(url, json=payload, headers=headers, timeout=timeout) as response:
            raw = await response.text()
            if response.status in (401, 403):
                raise VisionError(
                    f"视觉模型鉴权失败（HTTP {response.status}）："
                    "请检查 XIAOZHI_OPENAI_VISION_API_KEY 是否有效"
                )
            if response.status != 200:
                raise VisionError(
                    f"视觉模型返回 HTTP {response.status}：{raw.strip()[:200]}"
                )
    except asyncio.TimeoutError as exc:
        raise VisionError("视觉模型超时") from exc
    except aiohttp.ClientError as exc:
        raise VisionError(f"连接视觉模型失败：{exc}") from exc

    try:
        body = json.loads(raw)
        text = body["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise VisionError(f"视觉模型返回格式异常：{raw.strip()[:160]}") from exc
    if isinstance(text, list):
        text = "".join(
            str(item.get("text", "")) for item in text if isinstance(item, dict)
        )
    text = str(text or "").strip()
    if not text:
        raise VisionError("视觉模型返回了空描述")
    _cache_put(key, text)
    return text


async def _resolve_one(
    session: aiohttp.ClientSession,
    ref: MediaRef,
    settings,
) -> str:
    max_bytes = max(1, settings.vision_max_mb) * 1048576
    data, mime = await _fetch(session, ref.source, max_bytes)

    kind = ref.kind
    if kind == "image" and mime.startswith("video/"):
        kind = "video"
    if kind == "image" and _is_video_name(ref.source):
        kind = "video"

    if kind == "image":
        return await _describe(
            session,
            base_url=settings.vision_base_url,
            api_key=settings.vision_api_key or "",
            model=settings.vision_model,
            data=data,
            mime=mime,
            prompt=settings.vision_prompt or DEFAULT_PROMPT,
            timeout=settings.vision_timeout,
        )

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise VisionError("视频理解需要系统安装 ffmpeg（含 ffprobe）")
    suffix = "." + (ref.source.split("?")[0].rsplit(".", 1)[-1] or "mp4")
    if len(suffix) > 5:
        suffix = ".mp4"
    count = max(1, min(16, settings.vision_max_frames))
    frames = await asyncio.to_thread(extract_frames, data, suffix, count)
    if not frames:
        raise VisionError("没能从视频里抽到画面")

    descriptions: list[str] = []
    for index, (seconds, jpeg) in enumerate(frames, start=1):
        prompt = FRAME_PROMPT.format(index=index, total=len(frames), seconds=seconds)
        text = await _describe(
            session,
            base_url=settings.vision_base_url,
            api_key=settings.vision_api_key or "",
            model=settings.vision_model,
            data=jpeg,
            mime="image/jpeg",
            prompt=prompt,
            timeout=settings.vision_timeout,
        )
        descriptions.append(f"[第 {seconds:.0f} 秒] {text}")
    return "视频按时间顺序的关键画面：\n" + "\n".join(descriptions)


def ink_coverage(data: bytes) -> float | None:
    """Fraction of pixels darker than mid-grey, measured with ffmpeg.

    Blank paper makes VL models invent content (实测返回过一份 3D 打印材料清单),
    so the OCR path short-circuits images with almost no ink.  Returns ``None``
    when ffmpeg is missing or the blob is undecodable, in which case the caller
    skips the guard instead of failing the request.
    """
    if shutil.which("ffmpeg") is None:
        return None
    args = [
        "ffmpeg",
        "-v",
        "info",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        "-vf",
        "lutyuv=y='if(lt(val,128),255,0)',signalstats,metadata=mode=print",
        "-f",
        "null",
        "-",
    ]
    try:
        completed = subprocess.run(
            args, input=data, capture_output=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    match = re.search(rb"YAVG=([0-9.]+)", completed.stderr)
    if match is None:
        return None
    return float(match.group(1)) / 255.0


async def recognize_text(
    data: bytes,
    settings,
    *,
    mime: str = "image/png",
    prompt: str | None = None,
) -> str:
    """Transcribe the text in an image without involving the device conversation.

    Handwriting needs a vision model but must not burn a device turn: the caller
    gets the transcription in about a second, and the free quota stays untouched.
    """
    if not settings.vision_model:
        raise VisionNotConfigured(
            "网关没有配置视觉模型，无法识别手写。"
            "请设置 XIAOZHI_OPENAI_VISION_MODEL（默认 deepseek-v4.1-flash）"
            "以及 VISION_BASE_URL / VISION_API_KEY。"
        )
    max_bytes = max(1, settings.vision_max_mb) * 1048576
    if len(data) > max_bytes:
        raise VisionError(f"图片超出大小上限（{len(data) / 1048576:.1f}MB）")

    coverage = await asyncio.to_thread(ink_coverage, data)
    if coverage is not None and coverage < _BLANK_INK_RATIO:
        LOGGER.info("OCR 跳过空白图片（墨迹占比 %.4f%%）", coverage * 100)
        return ""

    timeout = aiohttp.ClientTimeout(total=settings.vision_timeout + 10)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        text = await _describe(
            session,
            base_url=settings.vision_base_url,
            api_key=settings.vision_api_key or "",
            model=settings.vision_model,
            data=data,
            mime=mime or "image/png",
            prompt=prompt or DEFAULT_OCR_PROMPT,
            timeout=settings.vision_timeout,
        )
    return _tidy_ocr(text)


_OCR_FENCE = ("```", "'''")
_OCR_QUOTE_PAIRS = {
    '"': '"',
    "'": "'",
    "“": "”",
    "‘": "’",
    "「": "」",
    "『": "』",
    "《": "》",
}


def _tidy_ocr(text: str) -> str:
    """Drop code fences and stray quoting that VL models like to add."""
    out = text.strip()
    for fence in _OCR_FENCE:
        if out.startswith(fence) and out.endswith(fence) and len(out) > len(fence) * 2:
            out = out[len(fence) : -len(fence)]
    out = out.strip()
    if len(out) > 1 and _OCR_QUOTE_PAIRS.get(out[0]) == out[-1]:
        out = out[1:-1]
    out = out.strip()
    if out.lower() in _OCR_EMPTY_MARKERS:
        return ""
    return out


async def expand_messages(messages: list[dict[str, Any]], settings) -> list[dict[str, Any]]:
    """Replace media parts with model-written descriptions.

    Returns a new message list; the input is never mutated.  Raises
    :class:`VisionNotConfigured` when media is present but no vision model is
    set, so the caller can answer with an actionable error.
    """
    refs = collect_media(messages)
    if not refs:
        return messages
    if not settings.vision_model:
        raise VisionNotConfigured(
            "请求里包含图片或视频，但网关没有配置视觉模型。"
            "请设置 XIAOZHI_OPENAI_VISION_MODEL（默认 deepseek-v4.1-flash）"
            "以及 VISION_BASE_URL / VISION_API_KEY。"
        )

    timeout = aiohttp.ClientTimeout(total=settings.vision_timeout + 30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        semaphore = asyncio.Semaphore(3)

        async def guarded(ref: MediaRef) -> str:
            async with semaphore:
                return await _resolve_one(session, ref, settings)

        descriptions = await asyncio.gather(
            *(guarded(ref) for ref in refs), return_exceptions=True
        )

    failures = [item for item in descriptions if isinstance(item, Exception)]
    if len(failures) == len(descriptions):
        first = failures[0]
        raise VisionError(f"媒体理解失败：{first}")
    for failure in failures:
        LOGGER.warning("媒体理解部分失败：%s", failure)

    queue = list(descriptions)
    placeholders = iter(queue)

    resolved: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            resolved.append(message)
            continue
        rebuilt: list[Any] = []
        for part in content:
            if isinstance(part, dict) and _part_media(part) is not None:
                outcome = next(placeholders, None)
                if isinstance(outcome, Exception):
                    label = "视频" if _part_media(part).kind == "video" else "图片"
                    rebuilt.append({"type": "text", "text": f"[{label}解析失败]"})
                else:
                    rebuilt.append({"type": "text", "text": f"[媒体内容]\n{outcome}"})
            else:
                rebuilt.append(part)
        resolved.append({**message, "content": rebuilt})
    return resolved
