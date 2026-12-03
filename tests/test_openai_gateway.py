"""Unit tests for the OpenAI-compatible gateway (no network required)."""

from __future__ import annotations

import json

import aiohttp
import pytest
from aiohttp.test_utils import TestClient, TestServer

from openai_gateway import audio, server
from openai_gateway.prompt import estimate_tokens, render_prompt
from openai_gateway.server import create_app
from openai_gateway.session import XiaozhiBusyError
from openai_gateway.settings import GatewaySettings


def test_render_short_single_message_is_direct():
    rendered = render_prompt([{"role": "user", "content": "什么是HTTP协议"}])
    assert rendered.direct == "什么是HTTP协议"
    assert rendered.last_user == "什么是HTTP协议"
    assert "什么是HTTP协议" in rendered.full


def test_render_long_message_needs_mcp():
    text = "请详细说明" + "向量数据库的索引结构，" * 5
    rendered = render_prompt([{"role": "user", "content": text}])
    assert rendered.direct == ""
    assert text in rendered.full


def test_render_system_and_history_block_direct():
    rendered = render_prompt(
        [
            {"role": "system", "content": "你是助手"},
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好呀"},
            {"role": "user", "content": "继续"},
        ]
    )
    assert rendered.direct == ""
    assert "【系统设定】" in rendered.full
    assert "【对话历史】" in rendered.full
    assert "助手：你好呀" in rendered.full
    assert "【当前用户输入】\n继续" in rendered.full


def test_render_truncates_oldest_history():
    messages = [{"role": "user", "content": f"第{i}条" + "内容" * 20} for i in range(8)]
    messages.append({"role": "user", "content": "最后一个问题"})
    rendered = render_prompt(messages, max_chars=400)
    assert "第0条" not in rendered.full
    assert "最后一个问题" in rendered.full
    assert len(rendered.full) <= 600


def test_render_multimodal_content_parts():
    rendered = render_prompt(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "描述这张图"},
                    {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
                ],
            }
        ]
    )
    assert "描述这张图" in rendered.full
    assert "不支持图像输入" in rendered.full


def test_estimate_tokens_grows_with_text():
    assert estimate_tokens("") == 0
    assert estimate_tokens("你好世界") >= 4
    assert estimate_tokens("hello world this is a test") > 3


def test_settings_validate_rejects_bad_prompt_mode():
    with pytest.raises(ValueError):
        GatewaySettings(prompt_mode="magic").validate()


class FakeSession:
    frame_duration = 20
    input_sample_rate = 16000
    asr_text = "这是一段测试语音"
    tts_rate = 24000

    def __init__(self, exc: Exception | None = None):
        self.exc = exc
        self.seen_prompts: list[str] = []
        self.seen_audio: list[bytes] = []
        self.seen_speech = ""

    async def chat_stream(self, prompt):
        if self.exc:
            raise self.exc
        self.seen_prompts.append(prompt.full)
        for sentence in ("你好，", "我是小智。"):
            yield sentence

    async def transcribe(self, packets, *, speed: float = 1.0) -> str:
        if self.exc:
            raise self.exc
        self.seen_audio = list(packets)
        return self.asr_text

    async def speak(self, text: str):
        if self.exc:
            raise self.exc
        self.seen_speech = text
        return [b"\xd8fake-opus-packet"], self.tts_rate

    def describe(self) -> dict:
        return {"connected": True, "model": "xiaozhi"}


def _settings(**kwargs) -> GatewaySettings:
    base = {"host": "127.0.0.1", "port": 8000, "model_name": "xiaozhi"}
    base.update(kwargs)
    return GatewaySettings(**base)


async def _client(app) -> TestClient:
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


async def test_chat_completion_non_stream():
    client = await _client(create_app(_settings(), FakeSession()))
    try:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "xiaozhi",
                "messages": [{"role": "user", "content": "你好"}],
            },
        )
        assert resp.status == 200
        body = await resp.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"] == "你好，我是小智。"
        assert body["usage"]["completion_tokens"] > 0
    finally:
        await client.close()


async def test_chat_completion_stream():
    client = await _client(create_app(_settings(), FakeSession()))
    try:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "xiaozhi",
                "stream": True,
                "messages": [{"role": "user", "content": "长" * 40}],
            },
        )
        assert resp.status == 200
        raw = await resp.text()
        assert "chat.completion.chunk" in raw
        assert '"content": "你好，"' in raw
        assert "data: [DONE]" in raw
    finally:
        await client.close()


async def test_auth_required_when_api_key_set():
    client = await _client(create_app(_settings(api_key="sk-test"), FakeSession()))
    try:
        resp = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "你好"}]},
        )
        assert resp.status == 401

        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-test"},
            json={"messages": [{"role": "user", "content": "你好"}]},
        )
        assert resp.status == 200
    finally:
        await client.close()


async def test_empty_messages_rejected():
    client = await _client(create_app(_settings(), FakeSession()))
    try:
        resp = await client.post("/v1/chat/completions", json={"messages": []})
        assert resp.status == 400
        body = await resp.json()
        assert body["error"]["type"] == "invalid_request_error"
    finally:
        await client.close()


async def test_busy_maps_to_429():
    client = await _client(
        create_app(_settings(), FakeSession(exc=XiaozhiBusyError("设备正忙")))
    )
    try:
        resp = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "你好"}]},
        )
        assert resp.status == 429
        body = await resp.json()
        assert body["error"]["code"] == "device_busy"
    finally:
        await client.close()


async def test_models_endpoint():
    client = await _client(
        create_app(_settings(model_name="xiaozhi-free"), FakeSession())
    )
    try:
        resp = await client.get("/v1/models")
        body = json.loads(await resp.text())
        assert body["data"][0]["id"] == "xiaozhi-free"
    finally:
        await client.close()


async def test_gbk_encoded_body_is_accepted():
    """Windows 中文终端的 curl 会按 GBK 发中文，不应变成 500。"""
    session = FakeSession()
    client = await _client(create_app(_settings(), session))
    try:
        raw = json.dumps(
            {"messages": [{"role": "user", "content": "你好，讲个笑话"}]},
            ensure_ascii=False,
        ).encode("gbk")
        resp = await client.post(
            "/v1/chat/completions",
            data=raw,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status == 200
        assert session.seen_prompts and "讲个笑话" in session.seen_prompts[0]
    finally:
        await client.close()


async def test_unexpected_error_returns_json_500():
    """未预期异常应返回 OpenAI 格式 JSON，而不是 aiohttp 的 HTML 500 页。"""
    client = await _client(
        create_app(_settings(), FakeSession(exc=RuntimeError("boom")))
    )
    try:
        resp = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "你好"}]},
        )
        assert resp.status == 500
        assert resp.content_type == "application/json"
        body = json.loads(await resp.text())
        assert body["error"]["code"] == "internal_error"
        assert "boom" in body["error"]["message"]
    finally:
        await client.close()


# --------------------------------------------------------------- 音频编解码


def _opus_packets(count: int = 50) -> list[bytes]:
    """每个包的 TOC 0xd8 表示 20ms 单帧，总时长 count*20ms。"""
    return [bytes([0xD8]) + b"\x11" * 8 for _ in range(count)]


def test_packet_duration_from_toc():
    assert audio.packet_duration_ms(bytes([0xD8])) == 20.0
    # code 1 = 两帧
    assert audio.packet_duration_ms(bytes([0xD9])) == 40.0
    assert audio.total_duration_ms(_opus_packets(10)) == pytest.approx(200.0)


def test_ogg_roundtrip_keeps_packets():
    packets = _opus_packets(3)
    ogg = audio.build_ogg_opus(packets)
    parsed = audio.strip_codec_headers(audio.parse_ogg_packets(ogg))
    assert parsed == packets


def test_ogg_headers_are_present():
    ogg = audio.build_ogg_opus(_opus_packets(1), sample_rate=24000)
    assert ogg.startswith(b"OggS")
    assert b"OpusHead" in ogg[:200]
    assert b"OpusTags" in ogg


# ------------------------------------------------------------------- 语音接口


async def _fake_to_opus(data: bytes, **_kwargs) -> list[bytes]:
    return _opus_packets(50)


async def test_transcription_multipart(monkeypatch):
    monkeypatch.setattr(server, "to_opus_packets", _fake_to_opus)
    monkeypatch.setattr(server, "has_ffmpeg", lambda: True)
    session = FakeSession()
    client = await _client(create_app(_settings(), session))
    try:
        form = aiohttp.FormData()
        form.add_field(
            "file", b"fake-audio", filename="a.wav", content_type="audio/wav"
        )
        form.add_field("model", "xiaozhi")
        resp = await client.post("/v1/audio/transcriptions", data=form)
        assert resp.status == 200
        body = json.loads(await resp.text())
        assert body["text"] == session.asr_text
        assert len(session.seen_audio) == 50
    finally:
        await client.close()


async def test_transcription_raw_body_and_text_format(monkeypatch):
    monkeypatch.setattr(server, "to_opus_packets", _fake_to_opus)
    monkeypatch.setattr(server, "has_ffmpeg", lambda: True)
    session = FakeSession()
    client = await _client(create_app(_settings(), session))
    try:
        resp = await client.post(
            "/v1/audio/transcriptions",
            data=b"raw-audio",
            headers={"Content-Type": "audio/wav"},
        )
        assert resp.status == 200
        assert (await resp.json())["text"] == session.asr_text
    finally:
        await client.close()


async def test_transcription_verbose_json(monkeypatch):
    monkeypatch.setattr(server, "to_opus_packets", _fake_to_opus)
    monkeypatch.setattr(server, "has_ffmpeg", lambda: True)
    client = await _client(create_app(_settings(), FakeSession()))
    try:
        form = aiohttp.FormData()
        form.add_field("file", b"fake", filename="a.wav", content_type="audio/wav")
        form.add_field("response_format", "verbose_json")
        resp = await client.post("/v1/audio/transcriptions", data=form)
        body = json.loads(await resp.text())
        assert body["task"] == "transcribe"
        assert body["duration"] == pytest.approx(1.0, abs=0.01)
        assert body["segments"][0]["text"] == FakeSession.asr_text
    finally:
        await client.close()


async def test_transcription_rejects_long_audio(monkeypatch):
    async def too_long(data: bytes, **_kwargs) -> list[bytes]:
        return _opus_packets(200)  # 4 秒

    monkeypatch.setattr(server, "to_opus_packets", too_long)
    monkeypatch.setattr(server, "has_ffmpeg", lambda: True)
    client = await _client(create_app(_settings(max_asr_seconds=2), FakeSession()))
    try:
        form = aiohttp.FormData()
        form.add_field("file", b"fake", filename="a.wav", content_type="audio/wav")
        resp = await client.post("/v1/audio/transcriptions", data=form)
        assert resp.status == 400
        assert (await resp.json())["error"]["code"] == "audio_too_long"
    finally:
        await client.close()


async def test_speech_endpoint(monkeypatch):
    async def fake_format(packets, **_kwargs) -> bytes:
        return b"ID3fake-mp3"

    monkeypatch.setattr(server, "opus_to_format", fake_format)
    monkeypatch.setattr(server, "has_ffmpeg", lambda: True)
    session = FakeSession()
    client = await _client(create_app(_settings(), session))
    try:
        resp = await client.post(
            "/v1/audio/speech",
            json={"model": "xiaozhi", "input": "今天天气不错", "voice": "alloy"},
        )
        assert resp.status == 200
        assert resp.content_type == "audio/mpeg"
        assert await resp.read() == b"ID3fake-mp3"
        assert session.seen_speech == "今天天气不错"
    finally:
        await client.close()


async def test_speech_rejects_long_input(monkeypatch):
    monkeypatch.setattr(server, "has_ffmpeg", lambda: True)
    client = await _client(create_app(_settings(max_tts_chars=5), FakeSession()))
    try:
        resp = await client.post(
            "/v1/audio/speech", json={"input": "这句话明显超过五个字"}
        )
        assert resp.status == 400
        assert (await resp.json())["error"]["code"] == "input_too_long"
    finally:
        await client.close()


async def test_ffmpeg_missing_returns_503(monkeypatch):
    monkeypatch.setattr(server, "has_ffmpeg", lambda: False)
    client = await _client(create_app(_settings(), FakeSession()))
    try:
        resp = await client.post("/v1/audio/speech", json={"input": "你好"})
        assert resp.status == 503
        assert (await resp.json())["error"]["code"] == "ffmpeg_missing"
    finally:
        await client.close()


async def test_embeddings_not_implemented():
    client = await _client(create_app(_settings(), FakeSession()))
    try:
        resp = await client.post("/v1/embeddings", json={"input": "你好"})
        assert resp.status == 501
        assert (await resp.json())["error"]["code"] == "not_implemented"
    finally:
        await client.close()


async def test_models_lists_aliases():
    client = await _client(
        create_app(
            _settings(model_name="xiaozhi", model_aliases="gpt-4o-mini,gpt-3.5-turbo"),
            FakeSession(),
        )
    )
    try:
        body = json.loads(await (await client.get("/v1/models")).text())
        ids = [item["id"] for item in body["data"]]
        assert ids == ["xiaozhi", "gpt-4o-mini", "gpt-3.5-turbo"]
    finally:
        await client.close()


def test_matching_segments_drops_backend_chatter():
    from openai_gateway.session import _matching_segments

    segments = [
        ("家里都有点浪费了", [b"a"]),
        ("你好，我是小智，很高兴认识你。", [b"b"]),
    ]
    chosen = _matching_segments(segments, "你好我是小智很高兴认识你")
    assert [text for text, _ in chosen] == ["你好，我是小智，很高兴认识你。"]


def test_matching_segments_keeps_all_when_text_is_split():
    from openai_gateway.session import _matching_segments

    segments = [("你好，", [b"a"]), ("我是小智。", [b"b"])]
    assert len(_matching_segments(segments, "你好，我是小智。")) == 2
