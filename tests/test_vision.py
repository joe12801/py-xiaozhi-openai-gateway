"""Tests for the gateway's image/video understanding layer."""

from __future__ import annotations

import base64

import pytest

from openai_gateway import vision
from openai_gateway.server import create_app
from openai_gateway.settings import GatewaySettings
from openai_gateway.vision import (
    VisionNotConfigured,
    _split_data_uri,
    collect_media,
    expand_messages,
    has_media,
)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8AAAwAB/AL+2wUAAAAASUVORK5CYII="
)
PNG_URI = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()


def _settings(**kwargs) -> GatewaySettings:
    base = {"host": "127.0.0.1", "port": 8000, "model_name": "xiaozhi"}
    base.update(kwargs)
    return GatewaySettings(**base)


def test_split_data_uri_decodes_base64():
    mime, data = _split_data_uri(PNG_URI)
    assert mime == "image/png"
    assert data == PNG_BYTES


def test_split_data_uri_returns_none_for_plain_url():
    assert _split_data_uri("https://example.com/a.png") is None


def test_collect_media_handles_string_and_object_forms():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "看图"},
                {"type": "image_url", "image_url": PNG_URI},
                {"type": "image_url", "image_url": {"url": "https://x/a.jpg"}},
                {"type": "video_url", "video_url": {"url": "https://x/a.mp4"}},
            ],
        }
    ]
    refs = collect_media(messages)
    assert [r.kind for r in refs] == ["image", "image", "video"]
    assert refs[1].source == "https://x/a.jpg"
    assert has_media(messages) is True


def test_plain_text_has_no_media():
    assert has_media([{"role": "user", "content": "你好"}]) is False


@pytest.mark.asyncio
async def test_expand_requires_vision_backend():
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": PNG_URI}]}]
    with pytest.raises(VisionNotConfigured):
        await expand_messages(messages, _settings())


@pytest.mark.asyncio
async def test_expand_replaces_image_with_description(monkeypatch):
    async def fake_describe(session, **kwargs):
        return f"一只猫（{kwargs['model']}）"

    monkeypatch.setattr(vision, "_describe", fake_describe)
    messages = [
        {"role": "system", "content": "你是助手"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "这是什么"},
                {"type": "image_url", "image_url": PNG_URI},
            ],
        },
    ]
    resolved = await expand_messages(messages, _settings(vision_model="glm-4v-flash"))
    assert resolved[0] == messages[0]
    parts = resolved[1]["content"]
    assert parts[0]["text"] == "这是什么"
    assert "一只猫" in parts[1]["text"]
    # 原消息不被就地修改
    assert messages[1]["content"][1]["type"] == "image_url"


@pytest.mark.asyncio
async def test_expand_video_uses_frames(monkeypatch):
    monkeypatch.setattr(
        vision, "extract_frames", lambda data, suffix, count: [(0.0, b"f1"), (4.0, b"f2")]
    )
    monkeypatch.setattr(vision.shutil, "which", lambda name: "/usr/bin/" + name)

    async def fake_describe(session, **kwargs):
        return "画面里有" + str(len(kwargs["data"]))

    monkeypatch.setattr(vision, "_describe", fake_describe)
    messages = [
        {"role": "user", "content": [{"type": "video_url", "video_url": {"url": PNG_URI}}]}
    ]
    resolved = await expand_messages(messages, _settings(vision_model="glm-4v-flash"))
    text = resolved[0]["content"][0]["text"]
    assert "第 0 秒" in text and "第 4 秒" in text


@pytest.mark.asyncio
async def test_expand_partial_failure_keeps_other_results(monkeypatch):
    calls = {"n": 0}

    async def flaky(session, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise vision.VisionError("boom")
        return "正常描述"

    monkeypatch.setattr(vision, "_describe", flaky)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": "data:image/png;base64," + base64.b64encode(b"a").decode()},
                {"type": "image_url", "image_url": "data:image/png;base64," + base64.b64encode(b"b").decode()},
            ],
        }
    ]
    resolved = await expand_messages(messages, _settings(vision_model="glm-4v-flash"))
    texts = [p["text"] for p in resolved[0]["content"]]
    assert any("解析失败" in t for t in texts)
    assert any("正常描述" in t for t in texts)


class _EchoSession:
    def __init__(self):
        self.seen = ""

    async def chat_stream(self, prompt, **_kwargs):
        self.seen = prompt.full
        for sentence in ("收到。",):
            yield sentence

    async def transcribe(self, packets, **_kwargs):  # pragma: no cover
        return ""

    async def speak(self, text):  # pragma: no cover
        return [], 24000

    def describe(self):
        return {"connected": True}


@pytest.mark.asyncio
async def test_chat_with_image_reports_missing_backend():
    from aiohttp.test_utils import TestClient, TestServer

    app = create_app(_settings(), _EchoSession())
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "xiaozhi",
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": PNG_URI}]}
                ],
            },
        )
        assert resp.status == 400
        body = await resp.json()
        assert body["error"]["code"] == "vision_not_configured"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_chat_with_image_reaches_device(monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    async def fake_describe(session, **kwargs):
        return "餐桌上有一个白色咖啡杯"

    monkeypatch.setattr(vision, "_describe", fake_describe)
    session = _EchoSession()
    app = create_app(_settings(vision_model="glm-4v-flash"), session)
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "xiaozhi",
                "messages": [
                    {"role": "user", "content": [{"type": "image_url", "image_url": PNG_URI}]}
                ],
            },
        )
        assert resp.status == 200
        assert "白色咖啡杯" in session.seen
    finally:
        await client.close()
