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
        await expand_messages(messages, _settings(vision_model=""))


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
    resolved = await expand_messages(messages, _settings(vision_model="deepseek-v4.1-flash"))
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
    resolved = await expand_messages(messages, _settings(vision_model="deepseek-v4.1-flash"))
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
    resolved = await expand_messages(messages, _settings(vision_model="deepseek-v4.1-flash"))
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

    app = create_app(_settings(vision_model=""), _EchoSession())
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
    app = create_app(_settings(vision_model="deepseek-v4.1-flash"), session)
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


# --------------------------------------------------------------------- OCR


def test_tidy_ocr_strips_fences_and_quotes():
    assert vision._tidy_ocr('```\n今天天气不错\n```') == "今天天气不错"
    assert vision._tidy_ocr('"今天天气不错"') == "今天天气不错"
    assert vision._tidy_ocr("「你好」") == "你好"
    assert vision._tidy_ocr("  保留  内部空格  ") == "保留  内部空格"


@pytest.mark.asyncio
async def test_ocr_without_backend_is_actionable():
    from aiohttp.test_utils import TestClient, TestServer

    app = create_app(_settings(vision_model=""), _EchoSession())
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        resp = await client.post(
            "/v1/ocr",
            data=PNG_BYTES,
            headers={"Content-Type": "image/png"},
        )
        assert resp.status == 400
        body = await resp.json()
        assert body["error"]["code"] == "vision_not_configured"
        assert "VISION_MODEL" in body["error"]["message"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ocr_returns_text_without_touching_device(monkeypatch):
    import aiohttp
    from aiohttp.test_utils import TestClient, TestServer

    seen_prompt = {}

    async def fake_describe(session, **kwargs):
        seen_prompt["prompt"] = kwargs["prompt"]
        seen_prompt["mime"] = kwargs["mime"]
        return "```\n你好世界\n```"

    monkeypatch.setattr(vision, "_describe", fake_describe)
    session = _EchoSession()
    app = create_app(_settings(vision_model="deepseek-v4.1-flash"), session)
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        form = aiohttp.FormData()
        form.add_field("file", PNG_BYTES, filename="ink.png", content_type="image/png")
        resp = await client.post("/v1/ocr", data=form)
        assert resp.status == 200
        body = await resp.json()
        assert body["text"] == "你好世界"
        assert body["mime"] == "image/png"
        # 只走视觉模型，不进设备对话
        assert session.seen == ""
        assert "手写" in seen_prompt["prompt"]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ocr_accepts_custom_prompt(monkeypatch):
    import aiohttp
    from aiohttp.test_utils import TestClient, TestServer

    captured = {}

    async def fake_describe(session, **kwargs):
        captured["prompt"] = kwargs["prompt"]
        return "1+1=2"

    monkeypatch.setattr(vision, "_describe", fake_describe)
    app = create_app(_settings(vision_model="deepseek-v4.1-flash"), _EchoSession())
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        form = aiohttp.FormData()
        form.add_field("file", PNG_BYTES, filename="ink.png", content_type="image/png")
        form.add_field("prompt", "这是数学公式，请转成 LaTeX")
        resp = await client.post("/v1/ocr", data=form)
        assert resp.status == 200
        assert captured["prompt"] == "这是数学公式，请转成 LaTeX"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_ocr_rejects_empty_upload():
    from aiohttp.test_utils import TestClient, TestServer

    app = create_app(_settings(vision_model="deepseek-v4.1-flash"), _EchoSession())
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        resp = await client.post(
            "/v1/ocr", data=b"", headers={"Content-Type": "image/png"}
        )
        assert resp.status == 400
        assert "为空" in (await resp.json())["error"]["message"]
    finally:
        await client.close()


def test_guess_image_mime_uses_magic_bytes():
    from openai_gateway.server import _guess_image_mime

    assert _guess_image_mime("x.bin", PNG_BYTES) == "image/png"
    assert _guess_image_mime("x.bin", b"\xff\xd8\xff\xe0junk") == "image/jpeg"
    assert _guess_image_mime("x.webp", b"RIFF0000WEBPVP8 ") == "image/webp"
    assert _guess_image_mime("shot.gif", b"GIF89a...") == "image/gif"


def test_ink_coverage_returns_none_without_ffmpeg(monkeypatch):
    monkeypatch.setattr(vision.shutil, "which", lambda name: None)
    assert vision.ink_coverage(PNG_BYTES) is None


@pytest.mark.asyncio
async def test_ocr_skips_blank_sheet(monkeypatch):
    calls = {"describe": 0}

    async def fake_describe(session, **kwargs):
        calls["describe"] += 1
        return "The following is a list of 3D printing materials"

    monkeypatch.setattr(vision, "_describe", fake_describe)
    monkeypatch.setattr(vision, "ink_coverage", lambda data: 0.0001)

    settings = _settings(vision_model="deepseek-v4.1-flash")
    assert await vision.recognize_text(PNG_BYTES, settings) == ""
    # 关键：空白图根本不该问模型，否则它会编出一整页内容
    assert calls["describe"] == 0


@pytest.mark.asyncio
async def test_ocr_runs_when_ink_present(monkeypatch):
    async def fake_describe(session, **kwargs):
        return "你好"

    monkeypatch.setattr(vision, "_describe", fake_describe)
    monkeypatch.setattr(vision, "ink_coverage", lambda data: 0.03)

    settings = _settings(vision_model="deepseek-v4.1-flash")
    assert await vision.recognize_text(PNG_BYTES, settings) == "你好"


@pytest.mark.asyncio
async def test_ocr_skips_guard_when_coverage_unknown(monkeypatch):
    """ffmpeg 不可用时不能因为检测不了就把请求打死。"""

    async def fake_describe(session, **kwargs):
        return "正常识别"

    monkeypatch.setattr(vision, "_describe", fake_describe)
    monkeypatch.setattr(vision, "ink_coverage", lambda data: None)

    settings = _settings(vision_model="deepseek-v4.1-flash")
    assert await vision.recognize_text(PNG_BYTES, settings) == "正常识别"


def test_tidy_ocr_drops_empty_markers():
    assert vision._tidy_ocr("NONE") == ""
    assert vision._tidy_ocr("none") == ""
    assert vision._tidy_ocr("无文字") == ""
    # 「空」本身是合法汉字，不能当空白标记
    assert vision._tidy_ocr("空") == "空"
