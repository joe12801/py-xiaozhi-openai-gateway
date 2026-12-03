"""Device-side control tools mirrored from the official XiaoZhi firmware.

The firmware registers five MCP tools; four of them are plain device controls
(volume, screen brightness, screen theme, status).  The gateway is a software
device, so it keeps the same tool names, argument schema and response shape the
official firmware exposes, letting the hosted model drive it unchanged.  The
fifth tool (``self.camera.take_photo``) lives in ``vision.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

VOLUME_TOOL = "self.audio_speaker.set_volume"
BRIGHTNESS_TOOL = "self.screen.set_brightness"
THEME_TOOL = "self.screen.set_theme"
STATUS_TOOL = "self.get_device_status"

CONTROL_TOOLS = (VOLUME_TOOL, BRIGHTNESS_TOOL, THEME_TOOL, STATUS_TOOL)
THEMES = ("light", "dark")


@dataclass
class DeviceState:
    """Mutable state of the virtual device.

    ``volume`` doubles as the output gain of ``/v1/audio/speech``: 100 means the
    captured audio is returned untouched, lower values attenuate it.  The screen
    has no pixels here, so brightness/theme are remembered and reported rather
    than rendered.
    """

    volume: int = 100
    muted: bool = False
    brightness: int = 80
    theme: str = "light"
    booted_at: float = field(default_factory=time.time)

    @property
    def gain(self) -> float:
        if self.muted:
            return 0.0
        return max(0, min(100, self.volume)) / 100.0

    def uptime(self) -> float:
        return max(0.0, time.time() - self.booted_at)

    def status(self, *, model: str = "", connected: bool = False, vision: str = "") -> dict:
        return {
            "audio_speaker": {"volume": self.volume, "muted": self.muted},
            "screen": {
                "present": False,
                "brightness": self.brightness,
                "theme": self.theme,
            },
            "battery": {"present": False},
            "camera": {"present": False, "vision_backend": vision or None},
            "network": {"type": "ethernet", "connected": connected},
            "system": {
                "name": "xiaozhi-openai-gateway",
                "model": model or None,
                "uptime_seconds": round(self.uptime(), 1),
                "last_restart_reason": "power_on",
            },
        }


def tool_specs() -> list[dict[str, Any]]:
    """MCP tool descriptors, matching the official firmware wording."""
    return [
        {
            "name": STATUS_TOOL,
            "description": (
                "Provides the real-time information of the device: audio speaker volume, "
                "screen brightness and theme, battery, network and the last restart reason. "
                "Use it when asked about the current condition of the device, or as the "
                "first step before changing the volume, brightness or theme."
            ),
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": VOLUME_TOOL,
            "description": (
                "Set the volume of the audio speaker. If the current volume is unknown, "
                "call `self.get_device_status` first."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "volume": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                        "description": "0-100，0 为静音",
                    }
                },
                "required": ["volume"],
            },
        },
        {
            "name": BRIGHTNESS_TOOL,
            "description": "Set the brightness of the screen.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "brightness": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 100,
                        "description": "0-100",
                    }
                },
                "required": ["brightness"],
            },
        },
        {
            "name": THEME_TOOL,
            "description": "Set the theme of the screen. The theme can be `light` or `dark`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "theme": {
                        "type": "string",
                        "enum": list(THEMES),
                        "description": "light 或 dark",
                    }
                },
                "required": ["theme"],
            },
        },
    ]


def _clamp(value: Any, low: int = 0, high: int = 100) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return max(low, min(high, number))


def _result(text: str, *, error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": error}


def dispatch(
    name: str,
    arguments: dict[str, Any] | None,
    state: DeviceState,
    *,
    model: str = "",
    connected: bool = False,
    vision: str = "",
) -> dict[str, Any] | None:
    """Run one control tool. Returns an MCP result dict, or None if unknown."""
    if name not in CONTROL_TOOLS:
        return None
    args = arguments or {}

    if name == STATUS_TOOL:
        import json

        payload = state.status(model=model, connected=connected, vision=vision)
        return _result(json.dumps(payload, ensure_ascii=False))

    if name == VOLUME_TOOL:
        value = _clamp(args.get("volume"))
        if value is None:
            return _result("volume 必须是 0-100 的整数", error=True)
        state.volume = value
        state.muted = value == 0
        return _result(
            f'{{"success":true,"volume":{value},'
            f'"note":"已应用到语音合成输出增益"}}'
        )

    if name == BRIGHTNESS_TOOL:
        value = _clamp(args.get("brightness"))
        if value is None:
            return _result("brightness 必须是 0-100 的整数", error=True)
        state.brightness = value
        return _result(
            f'{{"success":true,"brightness":{value},'
            f'"note":"本设备无物理屏幕，亮度仅记录并上报"}}'
        )

    if name == THEME_TOOL:
        theme = str(args.get("theme") or "").strip().lower()
        if theme not in THEMES:
            return _result("theme 只能是 light 或 dark", error=True)
        state.theme = theme
        return _result(
            f'{{"success":true,"theme":"{theme}",'
            f'"note":"本设备无物理屏幕，主题仅记录并上报"}}'
        )

    return None
