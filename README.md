# py-xiaozhi-openai-gateway

把 [py-xiaozhi](https://github.com/huangjunsen0406/py-xiaozhi) 所用的**免费小智 AI 后台**
（`api.tenclass.net`）封装成标准 **OpenAI 接口**。任意 OpenAI 客户端——ChatBox、NextChat、
Cherry Studio、LangChain、openai SDK——填上 Base URL 就能直接对话，不需要额外的 API 额度。

```
OpenAI 客户端  ──HTTP/SSE──▶  openai_gateway  ──WSS──▶  小智后台  ──▶  大模型
              /v1/chat/completions        xiaozhi/v1/
```

> **本仓库是衍生版本**：主体代码来自上游 py-xiaozhi（MIT 许可），本仓库仅新增
> `openai_gateway/` 模块。语音助手本身的完整说明见 [README.zh.md](README.zh.md)，
> 网关的实现细节与排查表见 [openai_gateway/README.md](openai_gateway/README.md)。

---

## 快速开始

### 1. 安装依赖

只需要 5 个轻量包，**不需要**装上游那套音频/视觉依赖：

```bash
python3 -m venv .venv
.venv/bin/pip install aiohttp websockets psutil py-machineid platformdirs
```

Windows 用 `.venv\Scripts\pip.exe`。

> 不要用 `pip install -e .`——那会把 numpy、sherpa-onnx、opencv、sounddevice、pynput
> 全部拉下来，在无桌面环境的 Linux 上 `pynput` 还会因为缺 X11 直接装失败。
> 网关是纯文本链路，用不到这些。

### 2. 首次绑定设备

```bash
.venv/bin/python -m openai_gateway activate
```

首次运行会自动在 `~/.local/share/py-xiaozhi/config/` 生成 `efuse.json`，
其中 `mac_address` 取自本机网卡，`serial_number` / `hmac_key` 由主机名与 machine-id 派生。
**换一台机器就是一台全新设备**，与原有设备互不影响。

如果服务端返回激活数据，日志会打印 6 位验证码，去 <https://xiaozhi.me> 输入即可。
若日志显示 `无激活数据，设备已授权`，说明该设备已被直接放行，不需要验证码。

### 3. 启动

```bash
.venv/bin/python -m openai_gateway serve \
    --host 0.0.0.0 --port 8000 --api-key sk-your-key
```

看到以下输出即就绪：

```
小智 OpenAI 兼容网关已启动
  Base URL : http://0.0.0.0:8000/v1
  Model    : xiaozhi
  API Key  : sk-your-key
  Device   : xx:xx:xx:xx:xx:xx
```

---

## 客户端接入

| 配置项 | 值 |
| --- | --- |
| Base URL | `http://<服务器IP>:8000/v1` |
| API Key | 启动时 `--api-key` 指定的值 |
| Model | `xiaozhi` |

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-your-key" \
  -d '{"model":"xiaozhi","messages":[{"role":"user","content":"什么是HTTP协议"}]}'
```

流式（SSE，`stream_options.include_usage` 会附带 token 统计）：

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-your-key" \
  -d '{"model":"xiaozhi","stream":true,"messages":[{"role":"user","content":"讲个笑话"}]}'
```

Python SDK 直接替换 `base_url` 即可：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-your-key")
print(client.chat.completions.create(
    model="xiaozhi",
    messages=[{"role": "user", "content": "你好"}],
).choices[0].message.content)
```

---

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/v1/chat/completions` | 文本对话，支持 `stream`、`stream_options.include_usage`、`n=1` |
| POST | `/v1/completions` | 旧版 prompt 接口，内部转 chat |
| POST | `/v1/audio/transcriptions` | 语音识别，mp3/wav/m4a/webm/ogg/flac 输入，输出 json/text/srt/vtt |
| POST | `/v1/audio/speech` | 语音合成，输出 mp3/opus/aac/flac/wav/pcm |
| GET | `/v1/models` | 返回主模型与别名 |
| GET | `/health` | 连接状态、设备号、是否繁忙 |
| GET | `/` | 能力清单与接口列表 |
| POST | `/v1/embeddings` | 后端无向量能力，固定 501 |
| POST | `/v1/audio/translations` | 后端只转写不翻译，固定 501 |

语音接口需要服务器上有 `ffmpeg`（Debian/Ubuntu: `apt install ffmpeg`）。
没有它时文本接口照常工作，语音接口返回 `503 ffmpeg_missing`。

错误统一为 OpenAI 结构：

```json
{"error":{"message":"...","type":"server_error","param":null,"code":"backend_error"}}
```

状态码：`400` 参数错误 · `401` 密钥错误 · `429` 设备排队超时 · `501` 能力不支持 ·
`502` 后端异常 · `503` 连接失败或缺少 ffmpeg · `504` 回复/识别超时 · `500` 内部错误。

---

## 核心实现：为什么长文本要绕一圈

官方服务端对 `listen/detect` 的 `text` 字段有 **16 字符硬上限**，超长会返回：

```json
{"type":"alert","status":"ERROR","message":"Detect is only for wake words, do not send long texts."}
```

实测 16 字通过、18 字被拒；穷举 `type=text/chat/message/stt/llm/input`、
`listen/start+text` 等 9 种候选消息类型**全部静默无响应**。这是服务端限制，协议层面绕不过去。

因此网关改用**协议自带的 MCP 工具通道**：注册一个 `get_user_message` 工具，
提示词要求模型在回答前先调用它取回完整输入，工具返回真正的长提示词。
系统提示词、多轮历史、长文档都能通过这条路送进去。

实现上有个容易踩的坑：MCP 的 `initialize` / `tools/list` 是在预热连接时下发的，
若与普通消息共用队列，会被每轮开头的清空逻辑丢掉，导致模型永远不知道有工具存在。
所以必须按 `type == "mcp"` 单独分流到常驻工作协程。

短句（≤16 字、无系统提示、无历史）会走直发路径，省掉一次工具往返，延迟更低。

---

## 部署到 Linux 服务器

整套跑起来约 **45 MB**（依赖 42 MB + 代码 2 MB），树莓派、ARM 小主机、普通 VPS 都能跑。

`assets`(48M)、`models`(18M)、`libs`(9.6M)、`documents`(3.4M) 是语音与图形资源，
纯文本网关用不到，可以直接删。删完从 124 MB 降到 45 MB。

无 root 权限时用 `crontab` 做守护（`systemctl --user` 需要 `loginctl enable-linger`，要 sudo）：

```bash
# ~/start_gateway.sh —— 幂等，已在运行则直接退出
#!/bin/bash
set -u
APPDIR=$HOME/apps/py-xiaozhi-openai-gateway
LOG=$HOME/serve.log
if pgrep -f "[o]penai_gateway serve" >/dev/null 2>&1; then exit 0; fi
cd "$APPDIR" || exit 1
setsid .venv/bin/python -m openai_gateway serve \
    --host 0.0.0.0 --port 8000 --api-key sk-your-key \
    >> "$LOG" 2>&1 < /dev/null &
disown 2>/dev/null || true
```

```bash
chmod +x ~/start_gateway.sh
( crontab -l 2>/dev/null | grep -v start_gateway.sh
  echo '@reboot '"$HOME"'/start_gateway.sh'
  echo '* * * * * '"$HOME"'/start_gateway.sh' ) | crontab -
```

`@reboot` 负责开机拉起，每分钟那条负责崩溃自愈。

---

## 已知限制

1. **不是逐 token 流式**。小智是 TTS 架构，按句子下发文本，网关只能一句一句转发。
   首字延迟约 3–8 秒，打字机效果是「一句一句蹦」而不是「一个字一个字蹦」。
2. **单设备串行**。一台设备同一时刻只能跑一轮对话，并发请求排队（默认 90 秒），
   超时返回 `429 device_busy`。要并发得绑多台设备做池子。语音识别也占这一轮。
3. **模型不能按请求切换**。用小智 Lite 还是 Qwen / DeepSeek / 豆包，是在
   `xiaozhi.me` 控制台的「模型与记忆」里选的，协议层没有切换入口。网关的
   `model` 字段只做回显，`--model-alias` 也只是让客户端能选到多个名字。
4. **语音识别是「实时推流」**。音频要按设备协议逐帧推送，10 秒音频大约耗时
   10 秒 + 1~2 秒处理时间；`--asr-speed 2` 可加速，过高会丢帧。
5. **语音合成音色固定**。`voice` / `speed` 参数无效，音色与语速由后台角色决定。
6. **不支持**：向量化、翻译、图像输入、tool calling、`logprobs`、`n>1`。
   `image_url` 会被替换成占位文本；`/v1/embeddings` 与 `/v1/audio/translations` 返回 501。
7. **依赖官方免费服务**。可用性、模型能力、限流都取决于小智后台，随时可能变。
8. **请勿高频压测**。用的是官方免费额度，遵守小智服务条款，账号风险自负。

---

## 目录结构

```
openai_gateway/
├── __main__.py   # CLI：serve / activate / status
├── server.py     # aiohttp 路由、SSE 流式、鉴权、统一错误结构
├── session.py    # 小智 WSS 会话、16 字直发、MCP 工具注入、语音收发、排队与超时
├── audio.py      # ffmpeg 桥接：任意音频 ↔ Opus 包、Ogg 封装与解封装
├── prompt.py     # messages → 提示词渲染、历史截断、token 估算
├── device.py     # OTA 刷新、设备绑定、本地状态
├── settings.py   # 配置项与环境变量
└── README.md     # 详细文档：原理、参数、排查表
```

其余目录（`src/`、`main.py`、`assets/` 等）来自上游 py-xiaozhi。

测试：

```bash
.venv/bin/pip install pytest pytest-asyncio ruff
.venv/bin/python -m pytest tests/test_openai_gateway.py -q   # 29 个用例，不访问网络
.venv/bin/ruff check openai_gateway
```

---

## 上游与许可

- 上游项目：[huangjunsen0406/py-xiaozhi](https://github.com/huangjunsen0406/py-xiaozhi)
- 本项目在 MIT 许可下分发，原始版权归 Junsen 所有，详见 [LICENSE](LICENSE)
- 上游是跨平台多模态 AI 交互框架，支持实时语音、视觉理解、MCP 插件、IoT 控制；
  若需要语音助手功能本身，请阅读 [README.zh.md](README.zh.md) 或上游文档

> 本项目与小米、小智官方无隶属关系，仅复用其公开协议。请遵守服务条款。
