"""CLI: ``python -m openai_gateway {serve,activate,status}``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow ``python openai_gateway/__main__.py``
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiohttp import web  # noqa: E402

from openai_gateway.audio import has_ffmpeg  # noqa: E402
from openai_gateway.device import (  # noqa: E402
    BindingError,
    ensure_activated,
    load_config,
    read_status,
    refresh_ota,
)
from openai_gateway.server import create_app  # noqa: E402
from openai_gateway.session import XiaozhiSession  # noqa: E402
from openai_gateway.settings import GatewaySettings  # noqa: E402

BIND_URL = "https://xiaozhi.me"


def _safe_print(text: str = "") -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:  # very old Windows console
        print(text.encode("gbk", "replace").decode("gbk"), flush=True)


def _print_code(code: str, data: dict) -> None:
    _safe_print("")
    _safe_print("=" * 52)
    _safe_print(f"  绑定验证码：{code}")
    _safe_print(f"  打开 {BIND_URL} → 控制台 → 添加设备 → 输入验证码")
    _safe_print(f"  设备提示：{data.get('message', '')}")
    _safe_print("=" * 52)
    _safe_print("")


def _settings_from_args(args: argparse.Namespace) -> GatewaySettings:
    settings = GatewaySettings.from_env()
    for attr in (
        "host",
        "port",
        "api_key",
        "model_name",
        "config_file",
        "ota_url",
        "request_timeout",
        "first_chunk_timeout",
        "connect_timeout",
        "queue_timeout",
        "max_history_chars",
        "prompt_mode",
        "asr_timeout",
        "asr_speed",
        "max_asr_seconds",
        "max_upload_mb",
        "max_tts_chars",
        "tts_format",
        "model_aliases",
        "vision_base_url",
        "vision_api_key",
        "vision_model",
        "vision_prompt",
        "vision_timeout",
        "vision_max_frames",
        "vision_max_mb",
        "verbose",
    ):
        value = getattr(args, attr, None)
        if value is not None:
            setattr(settings, attr, value)
    if getattr(args, "no_history", False):
        settings.include_history = False
    settings.validate()
    return settings


async def _cmd_activate(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    config = load_config(settings)

    _safe_print("正在向小智 OTA 服务申请设备绑定…")
    data = await refresh_ota(config)
    if not data.get("activation"):
        _safe_print("设备已绑定，无需重新激活。")
        _safe_print(json.dumps(read_status(config), ensure_ascii=False, indent=2))
        return 0

    _safe_print("等待绑定中，请在收到验证码后前往控制台输入（Ctrl+C 取消）…")
    ok = await ensure_activated(config, timeout=args.bind_timeout, on_code=_print_code)
    if not ok:
        _safe_print("绑定失败。")
        return 1

    _safe_print("绑定成功！已刷新 WebSocket 凭据。")
    _safe_print(json.dumps(read_status(config), ensure_ascii=False, indent=2))
    return 0


async def _cmd_status(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    config = load_config(settings)
    if args.refresh:
        await refresh_ota(config)
    _safe_print(json.dumps(read_status(config), ensure_ascii=False, indent=2))
    return 0


async def _cmd_serve(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    config = load_config(settings)

    _safe_print("正在拉取小智 OTA 配置…")
    data = await refresh_ota(config)
    if data.get("activation"):
        _safe_print("设备尚未绑定，先完成绑定：")
        ok = await ensure_activated(
            config, timeout=args.bind_timeout, on_code=_print_code
        )
        if not ok:
            _safe_print("绑定失败，服务未启动。")
            return 1
        await refresh_ota(config)

    status = read_status(config)
    if not status.get("websocket_url"):
        _safe_print("缺少 WebSocket 地址，请检查 OTA 配置。")
        return 1

    session = XiaozhiSession(
        config,
        request_timeout=settings.request_timeout,
        first_chunk_timeout=settings.first_chunk_timeout,
        tool_timeout=settings.tool_timeout,
        connect_timeout=settings.connect_timeout,
        queue_timeout=settings.queue_timeout,
        asr_timeout=settings.asr_timeout,
        model_name=settings.model_name,
        prompt_mode=settings.prompt_mode,
    )

    try:
        await session.connect()
        _safe_print(f"已连接小智服务（session={session.session_id}）")
    except Exception as exc:
        _safe_print(f"预热连接失败（服务仍会启动，首个请求时重试）: {exc}")

    app = create_app(settings, session)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, settings.host, settings.port)
    await site.start()

    base_url = f"http://{settings.host}:{settings.port}/v1"
    _safe_print("")
    _safe_print("小智 OpenAI 兼容网关已启动")
    _safe_print(f"  Base URL : {base_url}")
    _safe_print(f"  Models   : {', '.join(settings.model_names)}")
    _safe_print(f"  API Key  : {settings.api_key or '（未设置，任何密钥均可）'}")
    _safe_print(f"  Device   : {status.get('device_id')}")
    if has_ffmpeg():
        _safe_print(f"  语音接口 : 已启用（默认输出 {settings.tts_format}）")
    else:
        _safe_print("  语音接口 : 不可用——未找到 ffmpeg，请先安装")
    if settings.vision_enabled:
        note = "" if settings.vision_api_key else "（未设置 API Key，带图请求会 401）"
        _safe_print(f"  视觉模型 : {settings.vision_model} @ {settings.vision_base_url}{note}")
    else:
        _safe_print("  视觉模型 : 已关闭（图片/视频理解不可用）")
    _safe_print("")
    _safe_print("调用示例：")
    _safe_print(
        f'  curl {base_url}/chat/completions -H "Content-Type: application/json" '
        f'-d \'{{"model":"{settings.model_name}","messages":[{{"role":"user","content":"你好"}}]}}\''
    )
    _safe_print("")

    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        pass
    finally:
        await runner.cleanup()
        await session.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openai_gateway",
        description="把 py-xiaozhi 的小智免费后台包装成 OpenAI 兼容接口",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--config", dest="config_file", help="py-xiaozhi 的 config.json 路径"
        )
        p.add_argument("--ota-url", dest="ota_url", help="覆盖 OTA 地址")
        p.add_argument("--verbose", action="store_true", help="输出调试日志")

    p_serve = sub.add_parser("serve", help="启动 OpenAI 兼容 HTTP 服务")
    add_common(p_serve)
    p_serve.add_argument("--host", help="监听地址（默认 127.0.0.1）")
    p_serve.add_argument("--port", type=int, help="监听端口（默认 8000）")
    p_serve.add_argument("--api-key", help="访问密钥；不设置则不校验")
    p_serve.add_argument("--model", dest="model_name", help="对外暴露的主模型名")
    p_serve.add_argument(
        "--model-alias",
        dest="model_aliases",
        help="额外模型别名，逗号分隔；它们和主模型名一样路由到当前绑定模型",
    )
    p_serve.add_argument(
        "--asr-timeout", type=float, help="语音识别等待结果的最长时间（秒）"
    )
    p_serve.add_argument(
        "--asr-speed",
        type=float,
        help="音频推送倍速（1=按播放速度，2=两倍速推，上限 8）",
    )
    p_serve.add_argument(
        "--max-asr-seconds", type=int, help="单次识别允许的最长音频时长（秒）"
    )
    p_serve.add_argument("--max-upload-mb", type=int, help="音频上传大小上限（MB）")
    p_serve.add_argument(
        "--tts-format",
        choices=["mp3", "opus", "aac", "flac", "wav", "pcm"],
        help="语音合成默认输出格式",
    )
    p_serve.add_argument("--max-tts-chars", type=int, help="单次朗读的字数上限")
    p_serve.add_argument(
        "--timeout", dest="request_timeout", type=float, help="单轮回复总超时（秒）"
    )
    p_serve.add_argument(
        "--first-chunk-timeout", type=float, help="等待首个句子的超时（秒）"
    )
    p_serve.add_argument(
        "--queue-timeout", type=float, help="并发请求排队的最长等待（秒）"
    )
    p_serve.add_argument(
        "--max-history-chars", type=int, help="拼进提示词的历史字符上限"
    )
    p_serve.add_argument(
        "--prompt-mode",
        choices=["auto", "mcp", "direct"],
        help="auto=短句直发/长文走 MCP；mcp=始终走工具注入；direct=只用 16 字内文本通道",
    )
    p_serve.add_argument(
        "--vision-base-url",
        help="视觉模型的 OpenAI 兼容地址（默认 https://quick.994938.xyz/v1）",
    )
    p_serve.add_argument("--vision-api-key", help="视觉模型 API Key")
    p_serve.add_argument(
        "--vision-model",
        help="视觉模型名（默认 deepseek-v4.1-flash）；传空字符串则关闭图片/视频理解",
    )
    p_serve.add_argument("--vision-timeout", type=float, help="单次视觉推理超时（秒）")
    p_serve.add_argument(
        "--vision-max-frames", type=int, help="视频抽帧数量（1-16，默认 4）"
    )
    p_serve.add_argument("--vision-max-mb", type=int, help="图片/视频大小上限（MB）")
    p_serve.add_argument(
        "--no-history", action="store_true", help="忽略请求里的历史消息"
    )
    p_serve.add_argument(
        "--bind-timeout", type=float, default=600.0, help="等待设备绑定的最长时间（秒）"
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_act = sub.add_parser("activate", help="绑定设备（输出 6 位验证码并等待）")
    add_common(p_act)
    p_act.add_argument(
        "--bind-timeout", type=float, default=600.0, help="等待绑定的最长时间（秒）"
    )
    p_act.set_defaults(func=_cmd_activate)

    p_status = sub.add_parser("status", help="查看设备绑定与连接配置")
    add_common(p_status)
    p_status.add_argument("--refresh", action="store_true", help="先从 OTA 刷新一次")
    p_status.set_defaults(func=_cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = build_parser().parse_args(argv)
    if getattr(args, "verbose", False):
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        return asyncio.run(args.func(args))
    except KeyboardInterrupt:
        _safe_print("\n已停止。")
        return 130
    except BindingError as exc:
        _safe_print(f"绑定失败: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
