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
| POST | `/v1/chat/completions` | 文本对话，支持 `stream`、`stream_options.include_usage`、`n=1`，以及配置视觉模型后的 `image_url` / `video_url` |
| POST | `/v1/completions` | 旧版 prompt 接口，内部转 chat |
| POST | `/v1/audio/transcriptions` | 语音识别，mp3/wav/m4a/webm/ogg/flac 输入，输出 json/text/srt/vtt |
| POST | `/v1/audio/speech` | 语音合成，输出 mp3/opus/aac/flac/wav/pcm |
| GET | `/v1/device` | 读取虚拟设备状态（音量、亮度、主题、网络、运行时长） |
| POST | `/v1/device` | 直接设置 `volume` / `brightness` / `theme`，不用经过模型 |
| POST | `/v1/ocr` | 图片进、文字出：手写/印刷体转写，只调视觉模型，不占设备 |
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

## 图片与视频理解

免费的 `api.tenclass.net` 后端是**纯文本**模型，视觉是平台内测能力，设备侧接不进去。
协议层可以看到这一点：官方固件 `Esp32Camera::Explain()` 把 vision 端点的 HTTP 响应体**原样**
当作工具结果返回，而 `api.xiaozhi.me/vision/explain` 只回一个 `uuid` 加一句
`Please call the tool image_to_text`——那个工具注册在平台侧，免费账号没有。

所以网关自己补这一层：收到 `image_url` / `video_url` 后，先把媒体交给外部视觉模型转成文字，
再把文字拼进提示词送进小智对话。小智本身始终只看到文本，其余接口行为不变。

### 开启方式

默认后端是 `deepseek-v4.1-flash`（OpenAI 兼容中转站，支持图片输入，1M 上下文），
**只需要给一个 Key**，地址和模型名都有默认值：

```bash
export XIAOZHI_OPENAI_VISION_API_KEY=你的key
```

换别的视觉模型时，三个变量一起改：

```bash
export XIAOZHI_OPENAI_VISION_BASE_URL=https://你的中转站/v1
export XIAOZHI_OPENAI_VISION_MODEL=你的视觉模型名
export XIAOZHI_OPENAI_VISION_API_KEY=你的key
```

`BASE_URL` 要写到 `/v1`，网关自己在后面拼 `/chat/completions`；换模型只改这三个
环境变量再重启进程，代码一行都不用动。完整变量清单见仓库根目录的 `.env.example`。

Key 只从环境变量或 `--vision-api-key` 读，不写进仓库；缺 Key 时启动横幅会提示
「未设置 API Key」，带图请求返回 `401` 并说明原因。

### 手写/OCR 通道

`POST /v1/ocr` 是给输入法、扫描类应用准备的捷径：图片直接换成文字，
**不经过设备对话**，所以不消耗语音额度、也不占单设备串行队列，一次约 1 秒。

```bash
curl -X POST http://127.0.0.1:8000/v1/ocr \
  -H "Authorization: Bearer sk-xiaozhi-test" \
  -F "file=@note.png"
# {"text": "会议室在三楼东侧", "mime": "image/png", "bytes": 18093}
```

裸字节（`Content-Type: image/png`）和 multipart 都收；可选用 `prompt` 字段
覆盖默认提示词（比如让它输出 LaTeX）。图片几乎全白时网关直接返回 `""`，
不会去问模型——空白纸会让视觉模型编出一整页无关内容，这条守卫是必要的。

也可以用命令行参数：

```bash
xiaozhi-openai serve --vision-api-key 你的key
```

换成 OpenAI / 通义 / 硅基流动只需改 `BASE_URL` 与 `MODEL`，接口形状一致。
**`VISION_MODEL` 传空字符串时该能力关闭**，带图请求会返回 `400 vision_not_configured` 并说明怎么配。

### 用法

图片直接传 URL 或 base64：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-xiaozhi-test" -H "Content-Type: application/json" \
  -d '{"model":"xiaozhi","messages":[{"role":"user","content":[
        {"type":"text","text":"这是什么？"},
        {"type":"image_url","image_url":{"url":"https://example.com/cat.jpg"}}]}]}'
```

视频用 `video_url`（mp4/mov/webm 等），网关用 `ffmpeg` 按时间均匀抽帧，
默认 4 帧，逐帧描述后带时间戳合并。抽出来的帧走**同一个**视觉模型
（默认 `deepseek-v4.1-flash`），不调用小智官方的 `vision/explain` 接口——
那个接口只回一个 `uuid` 加一句 "please call image_to_text"，工具在平台侧。

```bash
{"type":"video_url","video_url":{"url":"https://example.com/clip.mp4"}}
```

| 环境变量 | 默认 | 说明 |
| --- | --- | --- |
| `XIAOZHI_OPENAI_VISION_MODEL` | `deepseek-v4.1-flash` | 视觉模型名，设空则关闭 |
| `XIAOZHI_OPENAI_VISION_BASE_URL` | `https://quick.994938.xyz/v1` | OpenAI 兼容基址（写到 `/v1`） |
| `XIAOZHI_OPENAI_VISION_API_KEY` | 空 | 视觉模型 key，必填 |
| `XIAOZHI_OPENAI_VISION_MAX_FRAMES` | 4 | 视频抽帧数（1-16） |
| `XIAOZHI_OPENAI_VISION_MAX_MB` | 12 | 单张图/单个视频大小上限 |
| `XIAOZHI_OPENAI_VISION_TIMEOUT` | 60 | 单次推理超时（秒） |

视频抽帧需要 `ffmpeg` **和** `ffprobe`；只传图片不需要。
同一张图（内容哈希相同）会命中内存缓存，重复提问不重复计费。

---

## 设备控制

官方固件向模型暴露 5 个设备端工具。网关把自己伪装成设备，因此复刻了其中 4 个
控制类工具，**名字、参数区间、返回结构都和固件一致**（见 `main/mcp_tools.cc`）：

| 工具 | 参数 | 在本网关上的效果 |
| --- | --- | --- |
| `self.get_device_status` | 无 | 返回 JSON：音量、亮度、主题、网络、运行时长、视觉后端 |
| `self.audio_speaker.set_volume` | `volume` 0–100 | **真实生效**：作为 `/v1/audio/speech` 的输出增益 |
| `self.screen.set_brightness` | `brightness` 0–100 | 无物理屏幕，记录并上报 |
| `self.screen.set_theme` | `theme` = `light`/`dark` | 无物理屏幕，记录并上报 |
| `self.camera.take_photo` | `question` | 见「图片与视频理解」一节 |

所以直接对话就能控制：

```
你：把音量调到 30
小智：（调用 self.audio_speaker.set_volume）音量已调到30啦。
```

不想经过模型时，用 REST 直接改：

```bash
curl http://127.0.0.1:8000/v1/device -H "Authorization: Bearer sk-xiaozhi-test"

curl -X POST http://127.0.0.1:8000/v1/device \
  -H "Authorization: Bearer sk-xiaozhi-test" -H "Content-Type: application/json" \
  -d '{"volume":40,"theme":"dark"}'
```

体积小但有用的一点：`volume` 会影响语音合成的响度（`-af volume=` 增益），
0 等于静音；`opus`/`ogg` 是 Opus 裸流直通，不做增益。

模型偶尔会把工具名当正文吐出来（`% self.audio_speaker.set_volume...`），
网关在流式输出前会过滤这类残留，避免被 TTS 念出来。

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
6. **图像/视频理解要自带视觉 key**。小智免费后端没有视觉能力（见上一节），
   网关是靠外部视觉模型先把媒体转成文字。没配 `VISION_MODEL` 时带图请求返回
   `400 vision_not_configured`。视觉那一步延迟 2–10 秒，视频按帧数线性叠加。
7. **OCR 依赖视觉 key**。`/v1/ocr` 与 `image_url` 共用同一个视觉后端，
   没配 `VISION_MODEL` 时返回 `400 vision_not_configured`。空白检测需要
   `ffmpeg`，没有时跳过检测（仍会调用模型，可能产生幻觉内容）。
8. **不支持**：向量化、翻译、tool calling、`logprobs`、`n>1`。
   `/v1/embeddings` 与 `/v1/audio/translations` 返回 501。
9. **依赖官方免费服务**。可用性、模型能力、限流都取决于小智后台，随时可能变。
10. **请勿高频压测**。用的是官方免费额度，遵守小智服务条款，账号风险自负。

---

## 目录结构

```
openai_gateway/
├── __main__.py   # CLI：serve / activate / status
├── server.py     # aiohttp 路由、SSE 流式、鉴权、统一错误结构
├── session.py    # 小智 WSS 会话、16 字直发、MCP 工具注入、语音收发、排队与超时
├── audio.py      # ffmpeg 桥接：任意音频 ↔ Opus 包、Ogg 封装与解封装
├── vision.py     # 图片/视频 → 外部视觉模型 → 文字；含 OCR、抽帧、空白守卫、缓存
├── controls.py   # 复刻固件的 4 个设备控制工具（音量/亮度/主题/状态）
├── prompt.py     # messages → 提示词渲染、历史截断、token 估算
├── device.py     # OTA 刷新、设备绑定、本地状态
├── settings.py   # 配置项与环境变量
└── README.md     # 详细文档：原理、参数、排查表
```

其余目录（`src/`、`main.py`、`assets/` 等）来自上游 py-xiaozhi。

测试：

```bash
.venv/bin/pip install pytest pytest-asyncio ruff
.venv/bin/python -m pytest tests/test_openai_gateway.py tests/test_vision.py tests/test_controls.py -q
.venv/bin/ruff check openai_gateway
```

用例不访问网络、不需要 ffmpeg（相关调用都打了桩）。

---

## 上游与许可

- 上游项目：[huangjunsen0406/py-xiaozhi](https://github.com/huangjunsen0406/py-xiaozhi)
- 本项目在 MIT 许可下分发，原始版权归 Junsen 所有，详见 [LICENSE](LICENSE)
- 上游是跨平台多模态 AI 交互框架，支持实时语音、视觉理解、MCP 插件、IoT 控制；
  若需要语音助手功能本身，请阅读 [README.zh.md](README.zh.md) 或上游文档

> 本项目与小米、小智官方无隶属关系，仅复用其公开协议。请遵守服务条款。
