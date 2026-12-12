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
    asr_timeout: float = 90.0
    asr_speed: float = 1.0
    max_asr_seconds: int = 180
    max_upload_mb: int = 25
    max_tts_chars: int = 1200
    tts_format: str = "mp3"
    model_aliases: str = ""
    # 默认视觉后端：deepseek-v4.1-flash（OpenAI 兼容中转站）。
    # API Key 一律从环境变量/命令行给，不写进代码——仓库是公开的。
    vision_base_url: str = "https://quick.994938.xyz/v1"
    vision_api_key: str | None = None
    vision_model: str = "deepseek-v4.1-flash"
    vision_prompt: str | None = None
    vision_timeout: float = 60.0
    vision_max_frames: int = 4
    vision_max_mb: int = 12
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
            asr_timeout=_env_float("XIAOZHI_OPENAI_ASR_TIMEOUT", 90.0),
            asr_speed=_env_float("XIAOZHI_OPENAI_ASR_SPEED", 1.0),
            max_asr_seconds=_env_int("XIAOZHI_OPENAI_MAX_ASR_SECONDS", 180),
            max_upload_mb=_env_int("XIAOZHI_OPENAI_MAX_UPLOAD_MB", 25),
            max_tts_chars=_env_int("XIAOZHI_OPENAI_TTS_MAX_CHARS", 1200),
            tts_format=_env_str("XIAOZHI_OPENAI_TTS_FORMAT", "mp3") or "mp3",
            model_aliases=_env_str("XIAOZHI_OPENAI_MODEL_ALIASES", "") or "",
            vision_base_url=_env_str(
                "XIAOZHI_OPENAI_VISION_BASE_URL", "https://quick.994938.xyz/v1"
            )
            or "https://quick.994938.xyz/v1",
            vision_api_key=_env_str("XIAOZHI_OPENAI_VISION_API_KEY"),
            vision_model=_env_str("XIAOZHI_OPENAI_VISION_MODEL", "deepseek-v4.1-flash")
            or "",
            vision_prompt=_env_str("XIAOZHI_OPENAI_VISION_PROMPT"),
            vision_timeout=_env_float("XIAOZHI_OPENAI_VISION_TIMEOUT", 60.0),
            vision_max_frames=_env_int("XIAOZHI_OPENAI_VISION_MAX_FRAMES", 4),
            vision_max_mb=_env_int("XIAOZHI_OPENAI_VISION_MAX_MB", 12),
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
        if self.asr_timeout <= 0:
            raise ValueError("语音识别超时必须大于 0")
        if not (0 < self.asr_speed <= 8):
            raise ValueError("asr_speed 取值范围 (0, 8]")
        if self.max_upload_mb < 1:
            raise ValueError("上传大小上限至少 1MB")
        if self.max_asr_seconds < 1:
            raise ValueError("识别时长上限至少 1 秒")
        if self.max_tts_chars < 1:
            raise ValueError("朗读字数上限至少 1")
        if self.tts_format not in (
            "mp3",
            "opus",
            "ogg",
            "aac",
            "m4a",
            "flac",
            "wav",
            "pcm",
        ):
            raise ValueError("tts_format 只能是 mp3/opus/aac/flac/wav/pcm")
        if self.vision_timeout <= 0:
            raise ValueError("视觉模型超时必须大于 0")
        if not (1 <= self.vision_max_frames <= 16):
            raise ValueError("vision_max_frames 取值范围 1-16")
        if self.vision_max_mb < 1:
            raise ValueError("视觉媒体大小上限至少 1MB")
        if self.vision_model and not self.vision_base_url:
            raise ValueError("配置了 vision_model 时必须同时提供 vision_base_url")

    @property
    def vision_enabled(self) -> bool:
        """True when an external vision backend is configured."""
        return bool(self.vision_model)

    @property
    def model_names(self) -> list[str]:
        """Model ids advertised by ``/v1/models`` (primary first)."""
        names = [self.model_name]
        for raw in self.model_aliases.split(","):
            alias = raw.strip()
            if alias and alias not in names:
                names.append(alias)
        return names
