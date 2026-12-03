"""Turn OpenAI messages into a XiaoZhi utterance.

Two shapes are produced:

* ``full``   – system prompt + history + current input, delivered through the
  MCP tool channel so it can be arbitrarily long.
* ``direct`` – the current input alone, only when the request is a single short
  user message that fits the 16-character ``listen/detect`` limit.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_WORD = re.compile(r"[A-Za-z0-9_]+")

MAX_DIRECT_CHARS = 16


def estimate_tokens(text: str) -> int:
    """Rough token estimate: CJK chars ≈ 1 token, latin words ≈ 1.3 tokens."""
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    words = _WORD.findall(text)
    other = max(0, len(text) - cjk - sum(len(w) for w in words))
    return max(1, cjk + math.ceil(len(words) * 1.3) + math.ceil(other / 4))


def content_to_text(content) -> str:
    """Flatten OpenAI message content (string or content-part list) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
                continue
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype in ("text", "input_text") and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif ptype in ("image_url", "input_image"):
                parts.append("[图片]")
            elif ptype in ("video_url", "input_video"):
                parts.append("[视频]")
            elif isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(p for p in parts if p)
    return str(content)


_ROLE_LABELS = {
    "user": "用户",
    "assistant": "助手",
    "tool": "工具结果",
    "function": "工具结果",
}


@dataclass
class RenderedPrompt:
    """Prompt variants for one chat request."""

    full: str
    direct: str
    last_user: str


def render_prompt(
    messages: list[dict],
    *,
    max_chars: int = 12000,
    include_history: bool = True,
) -> RenderedPrompt:
    systems: list[str] = []
    turns: list[tuple[str, str]] = []

    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        text = content_to_text(message.get("content")).strip()
        if not text:
            continue
        if role in ("system", "developer"):
            systems.append(text)
            continue
        turns.append((_ROLE_LABELS.get(role, role), text))

    last_user = ""
    for label, text in reversed(turns):
        if label == "用户":
            last_user = text
            break

    if not turns:
        full = "\n\n".join(systems)
        return RenderedPrompt(full=full, direct="", last_user="")

    if turns[-1][0] == "用户":
        current_label, current_text = turns[-1]
        history = turns[:-1] if include_history else []
    else:
        current_label, current_text = "用户", "请根据以上内容继续。"
        history = turns if include_history else []

    while history and len(_render(systems, history, current_text)) > max_chars:
        history.pop(0)

    full = _render(systems, history, current_text)

    can_go_direct = (
        not systems
        and not history
        and current_label == "用户"
        and current_text == last_user
        and len(current_text) <= MAX_DIRECT_CHARS
    )
    direct = current_text if can_go_direct else ""

    return RenderedPrompt(full=full, direct=direct, last_user=last_user)


def _render(
    systems: list[str], history: list[tuple[str, str]], current_text: str
) -> str:
    blocks: list[str] = []
    if systems:
        blocks.append("【系统设定】\n" + "\n".join(systems))
    if history:
        lines = [f"{label}：{text}" for label, text in history]
        blocks.append("【对话历史】\n" + "\n".join(lines))
    blocks.append("【当前用户输入】\n" + current_text)
    blocks.append("请直接回答【当前用户输入】，不要复述上面的对话，也不要调用工具。")
    return "\n\n".join(blocks)


def render_speech_prompt(text: str) -> str:
    """Prompt that makes the model read ``text`` out loud instead of answering."""
    return "\n\n".join(
        [
            "【系统设定】\n"
            "你是一个朗读器。你的唯一任务是逐字朗读给定文本："
            "不要回答问题，不要解释，不要总结，不要添加开场白或结束语，"
            "也不要改动任何字词。\n"
            "请忽略此前所有对话内容，不要回应它们，也不要接着之前的话题说下去。",
            "【当前用户输入】\n请原样朗读以下内容：\n" + text,
            "请直接朗读上面的原文，不要多说一个字，也不要调用工具。",
        ]
    )
