"""Unit tests for the OpenAI-compatible gateway (no network required)."""

from __future__ import annotations

import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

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
    def __init__(self, exc: Exception | None = None):
        self.exc = exc
        self.seen_prompts: list[str] = []

    async def chat_stream(self, prompt):
        if self.exc:
            raise self.exc
        self.seen_prompts.append(prompt.full)
        for sentence in ("你好，", "我是小智。"):
            yield sentence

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
