"""Tests for the virtual device control tools."""

from __future__ import annotations

import json

import pytest

from openai_gateway import server
from openai_gateway.controls import (
    BRIGHTNESS_TOOL,
    CONTROL_TOOLS,
    STATUS_TOOL,
    THEME_TOOL,
    VOLUME_TOOL,
    DeviceState,
    dispatch,
    tool_specs,
)
from openai_gateway.server import create_app
from openai_gateway.settings import GatewaySettings


def _settings(**kwargs) -> GatewaySettings:
    base = {"host": "127.0.0.1", "port": 8000, "model_name": "xiaozhi"}
    base.update(kwargs)
    return GatewaySettings(**base)


class _EchoSession:
    def __init__(self, connected: bool = True):
        self.seen = ""
        self.is_connected = connected
        self.controls = DeviceState()

    async def chat_stream(self, prompt, **_kwargs):
        self.seen = prompt.full
        yield "收到。"

    async def transcribe(self, packets, **_kwargs):  # pragma: no cover
        return ""

    async def speak(self, text):  # pragma: no cover
        self.seen = text
        return [b"\xd8fake"], 24000

    def describe(self):
        return {"connected": self.is_connected}


def test_specs_cover_all_control_tools():
    specs = tool_specs()
    assert {s["name"] for s in specs} == set(CONTROL_TOOLS)
    volume = next(s for s in specs if s["name"] == VOLUME_TOOL)
    assert volume["inputSchema"]["properties"]["volume"]["maximum"] == 100


def test_set_volume_clamps_and_mutes():
    state = DeviceState()
    out = dispatch(VOLUME_TOOL, {"volume": 150}, state)
    assert out["isError"] is False
    assert state.volume == 100
    assert state.gain == 1.0

    dispatch(VOLUME_TOOL, {"volume": 0}, state)
    assert state.muted is True
    assert state.gain == 0.0

    dispatch(VOLUME_TOOL, {"volume": 50}, state)
    assert state.gain == 0.5


def test_set_volume_rejects_non_numeric():
    state = DeviceState()
    out = dispatch(VOLUME_TOOL, {"volume": "大声点"}, state)
    assert out["isError"] is True
    assert state.volume == 100


def test_theme_and_brightness():
    state = DeviceState()
    out = dispatch(THEME_TOOL, {"theme": "Dark"}, state)
    assert out["isError"] is False
    assert state.theme == "dark"

    bad = dispatch(THEME_TOOL, {"theme": "blue"}, state)
    assert bad["isError"] is True

    dispatch(BRIGHTNESS_TOOL, {"brightness": 30}, state)
    assert state.brightness == 30


def test_status_payload_shape():
    state = DeviceState()
    state.volume = 40
    payload = json.loads(dispatch(STATUS_TOOL, {}, state, model="m", connected=True)["content"][0]["text"])
    assert payload["audio_speaker"]["volume"] == 40
    assert payload["screen"]["theme"] == "light"
    assert payload["battery"]["present"] is False
    assert payload["network"]["connected"] is True
    assert payload["system"]["model"] == "m"


def test_unknown_tool_returns_none():
    assert dispatch("self.camera.take_photo", {}, DeviceState()) is None


@pytest.mark.asyncio
async def test_device_endpoints():
    from aiohttp.test_utils import TestClient, TestServer

    session = _EchoSession()
    client = TestClient(TestServer(create_app(_settings(), session)))
    await client.start_server()
    try:
        resp = await client.get("/v1/device")
        assert resp.status == 200
        body = await resp.json()
        assert body["audio_speaker"]["volume"] == 100

        resp = await client.post("/v1/device", json={"volume": 25, "theme": "dark"})
        assert resp.status == 200
        assert (await resp.json())["state"]["audio_speaker"]["volume"] == 25
        assert session.controls.volume == 25

        resp = await client.post("/v1/device", json={"theme": "blue"})
        assert resp.status == 400

        resp = await client.post("/v1/device", json={})
        assert resp.status == 400
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_speech_applies_volume_gain(monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer

    captured = {}

    async def fake_format(packets, **kwargs):
        captured.update(kwargs)
        return b"audio"

    monkeypatch.setattr(server, "opus_to_format", fake_format)
    monkeypatch.setattr(server, "has_ffmpeg", lambda: True)

    session = _EchoSession()
    session.controls.volume = 50
    client = TestClient(TestServer(create_app(_settings(), session)))
    await client.start_server()
    try:
        resp = await client.post("/v1/audio/speech", json={"input": "你好", "response_format": "mp3"})
        assert resp.status == 200
        assert captured["gain"] == 0.5
        assert captured["fmt"] == "mp3"
    finally:
        await client.close()


def test_tool_echo_is_stripped_from_reply():
    from openai_gateway.session import _clean_sentence

    assert _clean_sentence("% self.audio_speaker.set_volume...音量已经调到30啦。") == "音量已经调到30啦。"
    assert _clean_sentence("self.get_device_status 当前音量是 30") == "当前音量是 30"
    assert _clean_sentence("正常的回答。") == "正常的回答。"
    assert _clean_sentence("self.screen.set_theme...") == ""
