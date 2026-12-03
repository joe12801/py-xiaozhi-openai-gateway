"""Device side of the gateway: OTA config, binding (激活), local status."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import aiohttp

from src.activation.identity import DeviceIdentity
from src.activation.ota import OtaConfigClient
from src.constants.system import SystemConstants
from src.utils.config_manager import ConfigManager

DEFAULT_POLL_INTERVAL = 3.0
DEFAULT_POLL_TIMEOUT = 600.0


class BindingError(RuntimeError):
    """Raised when a device cannot be bound / activated."""


def load_config(settings) -> ConfigManager:
    """Load (or create) the same config file the desktop client uses."""
    config = (
        ConfigManager(settings.config_file) if settings.config_file else ConfigManager()
    )
    if settings.ota_url:
        config.update_config("SYSTEM_OPTIONS.NETWORK.OTA_VERSION_URL", settings.ota_url)
    return config


def _identity() -> DeviceIdentity:
    identity = DeviceIdentity()
    identity.init_paths()
    identity.ensure_efuse_file()
    return identity


async def refresh_ota(config: ConfigManager) -> dict:
    """Pull the latest WebSocket endpoint/token from the OTA service."""
    identity = _identity()
    ota = OtaConfigClient(config, identity)
    await ota.ensure_local_ip()
    ota.initialize_config()
    return await ota.fetch_ota_config()


def read_status(config: ConfigManager) -> dict:
    identity = _identity()
    efuse = identity.load_efuse_data()
    return {
        "device_id": config.get_config("SYSTEM_OPTIONS.DEVICE_ID"),
        "client_id": config.get_config("SYSTEM_OPTIONS.CLIENT_ID"),
        "serial_number": efuse.get("serial_number"),
        "activated": bool(efuse.get("activation_status", False)),
        "websocket_url": config.get_config("SYSTEM_OPTIONS.NETWORK.WEBSOCKET_URL"),
        "has_token": bool(
            config.get_config("SYSTEM_OPTIONS.NETWORK.WEBSOCKET_ACCESS_TOKEN")
        ),
        "ota_url": config.get_config("SYSTEM_OPTIONS.NETWORK.OTA_VERSION_URL"),
        "config_file": str(getattr(config, "config_file", "") or ""),
    }


def _activate_headers(config: ConfigManager, serial_number: str) -> dict:
    return {
        "Activation-Version": "2",
        "Serial-Number": serial_number,
        "Device-Id": config.get_config("SYSTEM_OPTIONS.DEVICE_ID"),
        "Client-Id": config.get_config("SYSTEM_OPTIONS.CLIENT_ID"),
        "User-Agent": (
            f"{SystemConstants.BOARD_TYPE}/"
            f"{SystemConstants.APP_NAME}-{SystemConstants.APP_VERSION}"
        ),
        "Accept-Language": "zh-CN",
        "Content-Type": "application/json",
    }


async def ensure_activated(
    config: ConfigManager,
    *,
    timeout: float = DEFAULT_POLL_TIMEOUT,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    on_code: Callable[[str, dict], None] | None = None,
) -> bool:
    """Run the OTA binding handshake until the device is authorized.

    Returns True when the device is already bound or becomes bound within
    ``timeout`` seconds. The 6-digit code has to be entered at xiaozhi.me.
    """
    identity = _identity()
    ota = OtaConfigClient(config, identity)
    await ota.ensure_local_ip()
    ota.initialize_config()
    await ota.fetch_ota_config()

    if not ota.activation_data:
        identity.set_activation_status(True)
        return True

    data = ota.activation_data
    code = str(data.get("code") or "")
    challenge = str(data.get("challenge") or "")
    if not code or not challenge:
        raise BindingError("OTA 返回的激活数据缺少 code/challenge")

    if on_code:
        on_code(code, data)

    serial_number = identity.get_serial_number()
    if not serial_number:
        raise BindingError("缺少设备序列号，无法完成绑定")
    signature = identity.generate_hmac_signature(challenge)
    if not signature:
        raise BindingError("无法生成 HMAC 签名，efuse 数据可能损坏")

    ota_url = config.get_config("SYSTEM_OPTIONS.NETWORK.OTA_VERSION_URL")
    activate_url = f"{str(ota_url).rstrip('/')}/activate"
    headers = _activate_headers(config, serial_number)
    payload = {
        "Payload": {
            "algorithm": "hmac-sha256",
            "serial_number": serial_number,
            "challenge": challenge,
            "hmac": signature,
        }
    }

    deadline = time.monotonic() + timeout
    last_error = ""
    timeout_cfg = aiohttp.ClientTimeout(total=10)
    async with aiohttp.ClientSession(timeout=timeout_cfg) as session:
        while time.monotonic() < deadline:
            try:
                async with session.post(
                    activate_url, headers=headers, json=payload
                ) as response:
                    if response.status == 200:
                        identity.set_activation_status(True)
                        await ota.fetch_ota_config()
                        return True
                    if response.status != 202:
                        last_error = (
                            f"HTTP {response.status}: {(await response.text())[:200]}"
                        )
                        await asyncio.sleep(5.0)
                        continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # network hiccup: keep polling
                last_error = str(exc)
                await asyncio.sleep(5.0)
                continue
            await asyncio.sleep(poll_interval)

    detail = f"，最后一次错误: {last_error}" if last_error else ""
    raise BindingError(f"等待绑定超时（{int(timeout)} 秒）{detail}")
