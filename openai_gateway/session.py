"""A single XiaoZhi WebSocket conversation, exposed as a text stream.

Why the MCP detour
------------------
The official free backend only accepts 16 characters on ``listen/detect``
("Detect is only for wake words, do not send long texts."). Longer prompts are
therefore delivered through the device's MCP tool channel: a short utterance
asks the model to call ``get_user_message``, and the tool result carries the
full prompt (system + history + question). The model then answers from it.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator

from src.constants.constants import AbortReason, AudioConfig, ListeningMode
from src.logging import get_logger
from src.protocols.websocket_protocol import WebsocketProtocol
from src.utils.config_manager import ConfigManager

from .audio import packet_duration_ms
from .controls import CONTROL_TOOLS, DeviceState
from .controls import dispatch as dispatch_control
from .controls import tool_specs as control_tool_specs
from .prompt import RenderedPrompt, render_speech_prompt

logger = get_logger()

_CLOSED = object()
_EMOJI_ONLY = re.compile(r"^[^\w\u4e00-\u9fff]+$")
# 模型偶尔把工具调用名当正文吐出来（"% self.audio_speaker.set_volume..."）
_TOOL_ECHO = re.compile(r"self\.[A-Za-z_]+(?:\.[A-Za-z_]+)*", re.I)


def _clean_sentence(text: str) -> str:
    """Strip tool-call echoes that would otherwise be spoken by TTS."""
    cleaned = _TOOL_ECHO.sub(" ", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    cleaned = cleaned.strip("%$％＄· ")
    cleaned = re.sub(r"^(?:\.{2,}|…+)\s*", "", cleaned)
    return cleaned
_NON_WORD = re.compile(r"[\s\W_]+", re.UNICODE)


def _normalize_text(text: str) -> str:
    """去掉标点与空白，只留下可用于比对的正文字符。"""
    return _NON_WORD.sub("", text)


def _matching_segments(
    segments: list[tuple[str, list[bytes]]], target: str
) -> list[tuple[str, list[bytes]]]:
    """保留与目标文本互为子串的句子。

    小智后端按设备保留上下文，模型有时会先补一句自己的话再朗读，这里把
    不属于目标文本的句子（以及它们的音频）丢掉。
    """
    wanted = _normalize_text(target)
    if not wanted:
        return []
    chosen: list[tuple[str, list[bytes]]] = []
    for sentence, frames in segments:
        normalized = _normalize_text(sentence)
        if not normalized or not frames:
            continue
        if normalized in wanted or wanted in normalized:
            chosen.append((sentence, frames))
    return chosen


TOOL_NAME = "get_user_message"
DEFAULT_TRIGGER = "读取用户消息"

_TOOL_SPEC = {
    "name": TOOL_NAME,
    "description": (
        "读取用户本轮完整输入（包含系统设定、对话历史和当前问题）。"
        "当用户说“读取用户消息”时，必须先调用本工具，再严格依据返回内容中的"
        "【当前用户输入】作答，不要复述资料。"
    ),
    "inputSchema": {"type": "object", "properties": {}},
}


class XiaozhiError(RuntimeError):
    """Base class for gateway-facing backend errors."""


class XiaozhiConnectionError(XiaozhiError):
    """The WebSocket channel could not be established or was lost."""


class XiaozhiTimeoutError(XiaozhiError):
    """The backend did not produce a reply in time."""


class XiaozhiBusyError(XiaozhiError):
    """Too many concurrent requests are queued for the single device."""


class XiaozhiSession:
    """Serialized text chat and speech over one device WebSocket connection."""

    def __init__(
        self,
        config: ConfigManager,
        *,
        request_timeout: float = 120.0,
        first_chunk_timeout: float = 45.0,
        tool_timeout: float = 25.0,
        connect_timeout: float = 15.0,
        queue_timeout: float = 90.0,
        asr_timeout: float = 90.0,
        model_name: str = "xiaozhi",
        prompt_mode: str = "auto",
        trigger: str = DEFAULT_TRIGGER,
    ) -> None:
        self._config = config
        self._request_timeout = request_timeout
        self._first_chunk_timeout = first_chunk_timeout
        self._tool_timeout = tool_timeout
        self._connect_timeout = connect_timeout
        self._queue_timeout = queue_timeout
        self._asr_timeout = asr_timeout
        self._model_name = model_name
        self._prompt_mode = prompt_mode
        self._trigger = trigger

        self._audio_config = AudioConfig.from_config(config)
        self._protocol = WebsocketProtocol(
            config=config, audio_config=self._audio_config
        )
        self._protocol.on_incoming_json(self._on_json)
        self._protocol.on_incoming_audio(self._on_audio)
        self._protocol.on_audio_channel_closed(self._on_closed)

        self._queue: asyncio.Queue = asyncio.Queue()
        self._mcp_queue: asyncio.Queue = asyncio.Queue()
        self._mcp_task: asyncio.Task | None = None
        self._turn_lock = asyncio.Lock()
        self._connect_lock = asyncio.Lock()

        self._pending_prompt = ""
        self._tool_called = False

        # 虚拟设备的可控状态（音量/亮度/主题），与官方固件同名工具共享
        self.controls = DeviceState()

        # 语音合成时按句收集音频：[(句子文本, [opus 帧...]), ...]
        self._tts_segments: list[list] | None = None
        self._tts_sample_rate = 24000

    # ------------------------------------------------------------------ state

    @property
    def is_connected(self) -> bool:
        try:
            return bool(self._protocol.is_audio_channel_opened())
        except Exception:
            return False

    @property
    def session_id(self) -> str:
        return getattr(self._protocol, "session_id", "") or ""

    @property
    def frame_duration(self) -> int:
        """Opus frame length the device declared during the handshake."""
        return int(getattr(self._audio_config, "FRAME_DURATION", 20) or 20)

    @property
    def input_sample_rate(self) -> int:
        return int(getattr(self._audio_config, "INPUT_SAMPLE_RATE", 16000) or 16000)

    def _on_json(self, data: dict) -> None:
        # MCP handshakes must be answered even while no turn is running,
        # otherwise the server never learns our tool list.
        if data.get("type") == "mcp":
            self._mcp_queue.put_nowait(data)
            self._ensure_mcp_worker()
            return
        self._queue.put_nowait(data)

    def _on_audio(self, data: bytes) -> None:
        # 语音合成期间，把音频帧挂到当前句子下，便于按句筛选。
        if self._tts_segments and data:
            self._tts_segments[-1][1].append(data)

    def _ensure_mcp_worker(self) -> None:
        if self._mcp_task is None or self._mcp_task.done():
            self._mcp_task = asyncio.create_task(
                self._mcp_worker(), name="openai-gateway:mcp"
            )

    async def _mcp_worker(self) -> None:
        try:
            while True:
                message = await self._mcp_queue.get()
                await self._handle_mcp(message)
        except asyncio.CancelledError:
            return
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("MCP 处理循环异常: %s", exc)

    async def _on_closed(self) -> None:
        self._queue.put_nowait({"type": "__closed"})

    def _drain(self) -> None:
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return

    # -------------------------------------------------------------- lifecycle

    async def connect(self) -> None:
        if self.is_connected:
            return
        async with self._connect_lock:
            if self.is_connected:
                return
            try:
                opened = await asyncio.wait_for(
                    self._protocol.open_audio_channel(), timeout=self._connect_timeout
                )
            except asyncio.TimeoutError as exc:
                raise XiaozhiConnectionError("连接小智服务超时") from exc
            except Exception as exc:
                raise XiaozhiConnectionError(f"连接小智服务失败: {exc}") from exc
            if not opened:
                raise XiaozhiConnectionError(
                    "无法连接小智服务，请确认设备已绑定且网络可访问 OTA 服务"
                )
            self._ensure_mcp_worker()

    async def close(self) -> None:
        task, self._mcp_task = self._mcp_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        while not self._mcp_queue.empty():
            self._mcp_queue.get_nowait()
        try:
            await self._protocol.shutdown()
        except Exception as exc:  # pragma: no cover - best effort cleanup
            logger.debug("关闭小智连接时出错: %s", exc)

    async def restart(self) -> None:
        await self.close()
        await self.connect()

    # --------------------------------------------------------------- chat turn

    def _should_use_tools(self, prompt: RenderedPrompt) -> bool:
        if self._prompt_mode == "direct":
            return False
        if self._prompt_mode == "mcp":
            return True
        return not prompt.direct

    async def chat_stream(self, prompt: RenderedPrompt) -> AsyncIterator[str]:
        """Yield reply text sentence by sentence."""
        if not prompt.full.strip():
            raise XiaozhiError("消息内容为空")

        try:
            await asyncio.wait_for(
                self._turn_lock.acquire(), timeout=self._queue_timeout
            )
        except asyncio.TimeoutError:
            raise XiaozhiBusyError("设备正忙，排队超时，请稍后重试") from None

        try:
            await self.connect()
            self._drain()

            use_tools = self._should_use_tools(prompt)
            if not use_tools:
                async for sentence in self._run_turn(prompt.direct, use_tools=False):
                    yield sentence
                return

            for attempt in range(2):
                produced = False
                async for sentence in self._run_turn(prompt.full, use_tools=True):
                    produced = True
                    yield sentence
                if self._tool_called:
                    return
                if attempt == 0:
                    logger.warning("模型未调用 %s，重试一次", TOOL_NAME)
                    self._drain()
                    continue
                if produced:
                    return
                raise XiaozhiError("小智模型未读取完整输入（MCP 工具未被调用），请重试")
        finally:
            self._turn_lock.release()

    async def _run_turn(self, text: str, *, use_tools: bool) -> AsyncIterator[str]:
        self._pending_prompt = text
        self._tool_called = False
        if self._tts_segments is not None:
            self._tts_segments.clear()

        if not await self._protocol.send_start_listening(ListeningMode.MANUAL):
            raise XiaozhiConnectionError("发送 listen/start 失败")
        utterance = self._trigger if use_tools else text
        if not await self._protocol.send_wake_word_detected(utterance):
            raise XiaozhiConnectionError("发送文本消息失败")

        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + self._request_timeout
        tool_deadline = started + self._tool_timeout
        first_deadline = None
        waiting_tool = use_tools
        first_chunk = True
        fallback: list[str] = []
        finished = False

        try:
            while True:
                now = loop.time()
                if now >= deadline:
                    raise XiaozhiTimeoutError("小智回复超时")
                if waiting_tool:
                    limit = min(tool_deadline, deadline)
                    if now >= limit:
                        return
                else:
                    limit = min(first_deadline or deadline, deadline)
                    if now >= limit:
                        raise XiaozhiTimeoutError("等待小智开始回复超时")

                try:
                    message = await asyncio.wait_for(
                        self._queue.get(), timeout=limit - now
                    )
                except asyncio.TimeoutError:
                    if waiting_tool:
                        return
                    raise XiaozhiTimeoutError("等待小智开始回复超时") from None

                msg_type = message.get("type")
                if msg_type == "__closed":
                    if waiting_tool or first_chunk:
                        raise XiaozhiConnectionError("小智连接在回复前断开")
                    finished = True
                    break
                if msg_type == "__tool_called":
                    if waiting_tool:
                        waiting_tool = False
                        first_deadline = loop.time() + self._first_chunk_timeout
                    continue
                if msg_type == "error":
                    detail = message.get("message") or message.get("text") or message
                    raise XiaozhiError(f"小智返回错误: {detail}")
                if msg_type == "alert":
                    detail = message.get("message") or "服务端告警"
                    raise XiaozhiError(f"小智服务端提示: {detail}")
                if msg_type == "llm":
                    candidate = _clean_sentence(str(message.get("text") or "").strip())
                    if candidate and not _EMOJI_ONLY.match(candidate):
                        fallback.append(candidate)
                    continue
                if msg_type != "tts":
                    continue

                state = message.get("state")
                if state == "start":
                    rate = message.get("sample_rate")
                    if isinstance(rate, int) and rate > 0:
                        self._tts_sample_rate = rate
                    continue
                if state == "sentence_start":
                    if waiting_tool:
                        # Pre-tool chatter ("let me check...") is not the answer.
                        continue
                    sentence = _clean_sentence(str(message.get("text") or ""))
                    if sentence:
                        first_chunk = False
                        if self._tts_segments is not None:
                            self._tts_segments.append([sentence, []])
                        yield sentence
                elif state == "stop":
                    finished = True
                    break

            if first_chunk and fallback and not waiting_tool:
                first_chunk = False
                yield "".join(fallback)
        finally:
            if not finished:
                asyncio.create_task(self._safe_abort())

    async def _safe_abort(self) -> None:
        try:
            await self._protocol.send_abort_speaking(AbortReason.USER_INTERRUPTION)
        except Exception:
            pass

    # ----------------------------------------------------------------- speech

    async def transcribe(self, packets: list[bytes], *, speed: float = 1.0) -> str:
        """Stream Opus packets as microphone input and return the transcript.

        The device protocol has no "transcribe only" verb: audio is pushed as a
        normal listening session and the server replies with ``stt`` before it
        starts generating a spoken answer. We therefore abort right after the
        transcript arrives, so no tokens are spent on a reply we discard.
        """
        if not packets:
            raise XiaozhiError("音频为空，无法识别")

        try:
            await asyncio.wait_for(
                self._turn_lock.acquire(), timeout=self._queue_timeout
            )
        except asyncio.TimeoutError:
            raise XiaozhiBusyError("设备正忙，排队超时，请稍后重试") from None

        loop = asyncio.get_running_loop()
        finished = False
        try:
            await self.connect()
            self._drain()

            if not await self._protocol.send_start_listening(ListeningMode.MANUAL):
                raise XiaozhiConnectionError("发送 listen/start 失败")

            budget = await self._stream_audio(packets, speed=speed)
            if not await self._protocol.send_stop_listening():
                raise XiaozhiConnectionError("发送 listen/stop 失败")

            deadline = loop.time() + self._asr_timeout
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise XiaozhiTimeoutError(f"语音识别超时（音频 {budget:.1f}s）")
                try:
                    message = await asyncio.wait_for(
                        self._queue.get(), timeout=remaining
                    )
                except asyncio.TimeoutError:
                    raise XiaozhiTimeoutError(
                        f"语音识别超时（音频 {budget:.1f}s）"
                    ) from None

                msg_type = message.get("type")
                if msg_type == "stt":
                    finished = True
                    return str(message.get("text") or "").strip()
                if msg_type == "__closed":
                    raise XiaozhiConnectionError("小智连接在识别完成前断开")
                if msg_type == "error":
                    detail = message.get("message") or message.get("text") or message
                    raise XiaozhiError(f"小智返回错误: {detail}")
                if msg_type == "alert":
                    detail = message.get("message") or "服务端告警"
                    raise XiaozhiError(f"小智服务端提示: {detail}")
        finally:
            if not finished:
                asyncio.create_task(self._safe_abort())
            self._turn_lock.release()

    async def _stream_audio(self, packets: list[bytes], *, speed: float = 1.0) -> float:
        """Push packets at roughly playback speed; returns sent duration."""
        pace = 1.0 if speed <= 0 else speed
        sent_ms = 0.0
        for packet in packets:
            if not await self._protocol.send_audio(packet):
                raise XiaozhiConnectionError("发送音频失败，连接可能已断开")
            duration_ms = packet_duration_ms(packet)
            sent_ms += duration_ms
            if duration_ms > 0:
                await asyncio.sleep(duration_ms / 1000.0 / pace)
        return sent_ms / 1000.0

    async def speak(self, text: str) -> tuple[list[bytes], int]:
        """Read ``text`` aloud and return the captured Opus packets.

        The free backend has no TTS endpoint, so we ask the model to read the
        text verbatim and capture whatever audio the server synthesises. The
        backend keeps per-device conversation memory, so the model sometimes
        adds a sentence of its own; audio is therefore captured per sentence
        and only the sentences matching ``text`` are kept.
        """
        if not text.strip():
            raise XiaozhiError("朗读内容为空")

        prompt = RenderedPrompt(
            full=render_speech_prompt(text),
            direct="",  # force the tool path so the model never "answers"
            last_user=text,
        )
        self._tts_segments = []
        try:
            async for _ in self.chat_stream(prompt):
                pass
            segments = [
                (str(sentence or ""), list(frames))
                for sentence, frames in (self._tts_segments or [])
            ]
        finally:
            self._tts_segments = None

        selected = _matching_segments(segments, text)
        packets = [packet for _, frames in selected for packet in frames]
        if not packets:
            packets = [packet for _, frames in segments for packet in frames]
        if not packets:
            raise XiaozhiError("小智没有返回音频，请重试")
        return packets, self._tts_sample_rate

    # ------------------------------------------------------------------- MCP

    async def _handle_mcp(self, message: dict) -> None:
        payload = message.get("payload")
        if not isinstance(payload, dict):
            return
        method = payload.get("method")
        request_id = payload.get("id")
        if request_id is None:
            return
        params = payload.get("params") or {}

        if method == "initialize":
            result = {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "xiaozhi-openai-gateway", "version": "1.0.0"},
            }
        elif method == "tools/list":
            result = {"tools": [_TOOL_SPEC, *control_tool_specs()]}
        elif method == "tools/call":
            name = params.get("name")
            if name in CONTROL_TOOLS:
                outcome = dispatch_control(
                    name,
                    params.get("arguments") or {},
                    self.controls,
                    model=self._model_name,
                    connected=self.is_connected,
                )
                if outcome is not None:
                    logger.debug("设备控制工具：%s", name)
                    result = outcome
                else:  # pragma: no cover - CONTROL_TOOLS 与 dispatch 保持同步
                    result = {
                        "content": [{"type": "text", "text": "未实现的设备工具"}],
                        "isError": True,
                    }
            elif name == TOOL_NAME and self._pending_prompt:
                self._tool_called = True
                self._queue.put_nowait({"type": "__tool_called"})
                logger.debug(
                    "MCP 工具已携带完整输入（%d 字）", len(self._pending_prompt)
                )
                result = {
                    "content": [{"type": "text", "text": self._pending_prompt}],
                    "isError": False,
                }
            else:
                result = {
                    "content": [{"type": "text", "text": "当前没有可读取的用户输入"}],
                    "isError": True,
                }
        elif method == "ping":
            result = {}
        else:
            result = {}

        try:
            await self._protocol.send_mcp_message(
                {"jsonrpc": "2.0", "id": request_id, "result": result}
            )
        except Exception as exc:
            logger.debug("响应 MCP 请求失败: %s", exc)

    def describe(self) -> dict:
        return {
            "connected": self.is_connected,
            "session_id": self.session_id,
            "model": self._model_name,
            "prompt_mode": self._prompt_mode,
            "busy": self._turn_lock.locked(),
            "websocket_url": self._config.get_config(
                "SYSTEM_OPTIONS.NETWORK.WEBSOCKET_URL"
            ),
            "device_id": self._config.get_config("SYSTEM_OPTIONS.DEVICE_ID"),
            "uptime": time.time(),
        }
