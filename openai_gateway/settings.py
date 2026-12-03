"""Runtime settings for the OpenAI-compatible XiaoZhi gateway."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_str(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env_str(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class GatewaySettings:
    """All knobs are overridable from CLI flags or environment variables."""

    host: str = "127.0.0.1"
    port: int = 8000
    api_key: str | None = None
    model_name: str = "xiaozhi"
    config_file: str | None = None
    ota_url: str | None = None
    request_timeout: float = 120.0
    first_chunk_timeout: float = 45.0
    tool_timeout: float = 25.0
    connect_timeout: float = 15.0
    queue_timeout: float = 90.0
    max_history_chars: int = 12000
    include_history: bool = True
    prompt_mode: str = "auto"
    verbose: bool = False

    @classmethod
    def from_env(cls) -> GatewaySettings:
        return cls(
            host=_env_str("XIAOZHI_OPENAI_HOST", "127.0.0.1") or "127.0.0.1",
            port=_env_int("XIAOZHI_OPENAI_PORT", 8000),
            api_key=_env_str("XIAOZHI_OPENAI_API_KEY"),
            model_name=_env_str("XIAOZHI_OPENAI_MODEL", "xiaozhi") or "xiaozhi",
            config_file=_env_str("XIAOZHI_CONFIG_FILE"),
            ota_url=_env_str("XIAOZHI_OTA_URL"),
            request_timeout=_env_float("XIAOZHI_OPENAI_TIMEOUT", 120.0),
            first_chunk_timeout=_env_float("XIAOZHI_OPENAI_FIRST_CHUNK_TIMEOUT", 45.0),
            tool_timeout=_env_float("XIAOZHI_OPENAI_TOOL_TIMEOUT", 25.0),
            connect_timeout=_env_float("XIAOZHI_OPENAI_CONNECT_TIMEOUT", 15.0),
            queue_timeout=_env_float("XIAOZHI_OPENAI_QUEUE_TIMEOUT", 90.0),
            max_history_chars=_env_int("XIAOZHI_OPENAI_MAX_HISTORY_CHARS", 12000),
            include_history=_env_str("XIAOZHI_OPENAI_INCLUDE_HISTORY", "1")
            not in ("0", "false", "False"),
            prompt_mode=_env_str("XIAOZHI_OPENAI_PROMPT_MODE", "auto") or "auto",
            verbose=_env_str("XIAOZHI_OPENAI_VERBOSE", "0") in ("1", "true", "True"),
        )

    def validate(self) -> None:
        if not (0 < self.port < 65536):
            raise ValueError(f"端口不合法: {self.port}")
        if self.request_timeout <= 0:
            raise ValueError("请求超时必须大于 0")
        if self.max_history_chars < 200:
            raise ValueError("历史字符预算过小（至少 200）")
        if self.prompt_mode not in ("auto", "mcp", "direct"):
            raise ValueError("prompt_mode 只能是 auto / mcp / direct")
