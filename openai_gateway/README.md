# 小智 OpenAI 兼容网关

把 [py-xiaozhi](https://github.com/huangjunsen0406/py-xiaozhi) 使用的**小智免费后台**
包装成标准的 OpenAI 接口（`/v1/chat/completions`、`/v1/audio/transcriptions`、
`/v1/audio/speech`、`/v1/models`），可以直接接入 Cherry Studio、ChatBox、
Open WebUI、LobeChat、Dify 等任何支持自定义 OpenAI 端点的客户端。

| 能力 | 状态 | 说明 |
| --- | --- | --- |
| 文本对话 | ✅ | 支持流式、系统提示词、多轮历史 |
| 语音识别 | ✅ | `/v1/audio/transcriptions`，走设备自己的 ASR 通道 |
| 语音合成 | ✅ | `/v1/audio/speech`，采集服务端下发的 TTS 音频 |
| 向量化 | ❌ | 后端没有 embedding 能力，返回 501 |
| 图片理解 | ⚠️ | 服务端在 MCP 握手里下发了 `vision` 能力，尚未接入 |

网关不开新的模型账号，也不抓包破解：它复用小智客户端自己的设备身份（`efuse.json`）
和 OTA 下发的 WebSocket 凭据，把 HTTP 请求翻译成小智协议里的文本对话与音频流。

---

## 为什么需要 MCP 工具注入

官方免费后台的文本入口有一条硬限制：

```
{"type":"alert","status":"ERROR",
 "message":"Detect is only for wake words, do not send long texts."}
```

实测 `listen/detect` 的 `text` **最多 16 个字符**（16 通过，18 拒绝），
所以系统提示词、多轮历史、长问题都无法直接塞进去。

本网关的做法：

| 场景 | 通道 |
| --- | --- |
| 单条用户消息、≤16 字 | 直接 `listen/detect`，最快 |
| 更长 / 带系统提示词 / 带历史 | 先说一句「读取用户消息」，模型会调用设备工具 `get_user_message`，工具返回值就是完整提示词（长度只受模型上下文限制） |

工具通道是协议自带的 MCP 能力（服务端会主动下发 `mcp initialize` / `tools/list`），
不是漏洞，也不需要抓包。实测模型能稳定调用并基于长文本作答。

---

## 快速开始

```bash
# 1. 安装依赖（项目根目录）
pip install -e .

# 2. 语音接口需要 ffmpeg（只用文本对话可跳过）
#    Windows: 下载后把 ffmpeg.exe 所在目录加入 PATH
#    Debian/Ubuntu: sudo apt install ffmpeg
ffmpeg -version

# 3. 绑定设备（首次使用，输出 6 位验证码）
python -m openai_gateway activate
#    打开 https://xiaozhi.me → 控制台 → 添加设备 → 输入验证码

# 4. 启动网关
python -m openai_gateway serve --port 8000
```

看到下面的输出就绪：

```
小智 OpenAI 兼容网关已启动
  Base URL : http://127.0.0.1:8000/v1
  Models   : xiaozhi
  API Key  : （未设置，任何密钥均可）
  Device   : xx:xx:xx:xx:xx:xx
  语音接口 : 已启用（默认输出 mp3）
```

没装 ffmpeg 时这一行会显示「不可用」，文本对话不受影响。

验证：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"xiaozhi","messages":[{"role":"user","content":"什么是HTTP协议"}]}'
```

流式：

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"xiaozhi","stream":true,
       "messages":[{"role":"system","content":"你是简洁的技术助手"},
                   {"role":"user","content":"用三句话解释向量数据库"}]}'
```

客户端里这样填：

- Base URL：`http://127.0.0.1:8000/v1`
- API Key：没设置 `--api-key` 时随便填
- Model：`xiaozhi`

---

## 命令

```bash
python -m openai_gateway serve     # 启动 HTTP 服务（未绑定时会先走绑定流程）
python -m openai_gateway activate  # 只做绑定
python -m openai_gateway status    # 查看设备/激活/WS 配置
```

安装后也可以直接用 `xiaozhi-openai serve`。

### serve 常用参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--host` | `127.0.0.1` | 监听地址；对外提供服务时务必配 `--api-key` |
| `--port` | `8000` | 监听端口 |
| `--api-key` | 无 | 设置后要求 `Authorization: Bearer <key>` 或 `X-API-Key` |
| `--model` | `xiaozhi` | 对外暴露的主模型名 |
| `--model-alias` | 无 | 额外模型别名（逗号分隔），都路由到当前绑定模型 |
| `--prompt-mode` | `auto` | `auto` 短句直发/长文走 MCP；`mcp` 始终走工具；`direct` 只用 16 字文本通道 |
| `--timeout` | `120` | 单轮总超时（秒） |
| `--first-chunk-timeout` | `45` | 等待首个句子的超时（秒） |
| `--queue-timeout` | `90` | 并发请求排队上限，超时返回 429 |
| `--max-history-chars` | `12000` | 历史拼进提示词的字符预算 |
| `--no-history` | 关 | 忽略客户端传来的历史消息 |
| `--asr-timeout` | `90` | 语音识别等待结果的最长时间（秒） |
| `--asr-speed` | `1.0` | 音频推送倍速，`1`=按播放速度；越大越快，上限 8 |
| `--max-asr-seconds` | `180` | 单次识别允许的最长音频时长（秒） |
| `--max-upload-mb` | `25` | 音频上传大小上限（MB） |
| `--tts-format` | `mp3` | 语音合成默认输出格式 |
| `--max-tts-chars` | `1200` | 单次朗读字数上限 |
| `--config` | 用户目录 | 指定 py-xiaozhi 的 `config.json` |
| `--ota-url` | `https://api.tenclass.net/xiaozhi/ota/` | 覆盖 OTA 地址 |

对应环境变量：`XIAOZHI_OPENAI_HOST/PORT/API_KEY/MODEL/MODEL_ALIASES/PROMPT_MODE/TIMEOUT/
FIRST_CHUNK_TIMEOUT/QUEUE_TIMEOUT/MAX_HISTORY_CHARS/ASR_TIMEOUT/ASR_SPEED/
MAX_ASR_SECONDS/MAX_UPLOAD_MB/TTS_FORMAT/TTS_MAX_CHARS`、`XIAOZHI_CONFIG_FILE`、
`XIAOZHI_OTA_URL`、`XIAOZHI_FFMPEG`。

---

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/v1/chat/completions` | 支持 `stream`、`stream_options.include_usage`、`n=1` |
| POST | `/v1/completions` | 旧版 prompt 接口，内部转 chat |
| POST | `/v1/audio/transcriptions` | 语音识别，接受 mp3/wav/m4a/webm/ogg/flac 等 |
| POST | `/v1/audio/speech` | 语音合成，输出 mp3/opus/aac/flac/wav/pcm |
| GET | `/v1/models` | 返回主模型与所有别名 |
| GET | `/health` | 连接状态、设备号、是否繁忙 |
| GET | `/` | 能力清单与接口列表 |
| POST | `/v1/embeddings` | 后端没有向量能力，固定返回 `501` |
| POST | `/v1/audio/translations` | 后端只转写不翻译，固定返回 `501` |

### 语音识别

标准 multipart 上传，字段名 `file`：

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer sk-xiaozhi-test" \
  -F "file=@speech.mp3" \
  -F "model=xiaozhi" \
  -F "response_format=json"
# {"text": "今天天气不错。"}
```

也支持直接把音频字节当请求体 POST（`Content-Type: audio/wav`），方便 `--data-binary`。

`response_format` 可选 `json`（默认）、`text`、`verbose_json`（带 `duration` 和
`segments`）、`srt`、`vtt`。`language` 会接收但被忽略——后端 ASR 自动判语种。

实现方式：音频先由 ffmpeg 转成 16 kHz 单声道，再切成一帧一个 Opus 包，按设备协议
`listen/start → 音频帧 → listen/stop` 推送，等服务端回 `stt` 后立刻 `abort`，
避免把额度花在随后生成的那条回复上。

### 语音合成

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H "Authorization: Bearer sk-xiaozhi-test" \
  -H "Content-Type: application/json" \
  -d '{"model":"xiaozhi","input":"你好，我是小智。","response_format":"mp3"}' \
  -o speech.mp3
```

后端没有 TTS 接口，所以网关的做法是：让模型「逐字朗读」这段文本，把服务端下发的
Opus 音频按句收集起来。因为后端按设备保留上下文，模型偶尔会先补一句自己的话，
所以音频是按句切分后再筛出与原文匹配的句子——不匹配的整句丢弃。

`voice` 与 `speed` 参数会被接收但无效（音色由设备角色决定，语速由后端决定）。

---

错误遵循 OpenAI 结构：

```json
{"error":{"message":"...","type":"server_error","param":null,"code":"backend_error"}}
```

状态码：`400` 参数错误、`401` 密钥错误、`429` 设备排队超时、`501` 后端不具备该能力、
`502` 后端异常、`503` 连接失败或缺少 ffmpeg、`504` 回复/识别超时。

---

## 部署到 Linux 服务器

网关只依赖 5 个纯 Python 包（`aiohttp`、`websockets`、`psutil`、`py-machineid`、
`platformdirs`），**不需要**项目里音频相关的那堆重依赖（numpy / sherpa-onnx / opencv /
sounddevice），所以树莓派、ARM 小主机、普通 VPS 都能直接跑。
语音接口额外需要一个 **ffmpeg 可执行文件**（不是 Python 包）。

### 1. 只装必要依赖

```bash
python3 -m venv .venv
.venv/bin/pip install aiohttp websockets psutil py-machineid platformdirs

# 语音接口需要它（纯文本可跳过）
sudo apt install -y ffmpeg
ffmpeg -version
```

不用 `pip install -e .`，那样会把 GUI 和音频依赖全拉下来，在无桌面环境上还会因为
`pynput`（需要 X11）安装失败。

### 2. 目录可以裁掉一大半

| 目录 | 大小 | 网关是否需要 |
| --- | --- | --- |
| `assets` | 48 MB | 否（提示音） |
| `models` | 18 MB | 否（语音识别模型） |
| `libs` | 9.6 MB | 否（opus 原生库） |
| `.venv` | 42 MB | 是 |
| `src` + `openai_gateway` | 2 MB | 是 |

删掉前三项后，整个部署约 **45 MB**。

### 3. 用 cron 做守护（无需 root）

```bash
# ~/start_gateway.sh  —— 已在运行则直接退出，可重复执行
#!/bin/bash
set -u
APPDIR=$HOME/apps/py-xiaozhi
LOG=$HOME/serve.log
if pgrep -f "[o]penai_gateway serve" >/dev/null 2>&1; then exit 0; fi
cd "$APPDIR" || exit 1
setsid .venv/bin/python -m openai_gateway serve \
    --host 0.0.0.0 --port 8000 --api-key <你的密钥> \
    >> "$LOG" 2>&1 < /dev/null &
disown 2>/dev/null || true
```

```bash
chmod +x ~/start_gateway.sh
( crontab -l 2>/dev/null | grep -v start_gateway.sh
  echo '@reboot /home/<user>/start_gateway.sh'
  echo '* * * * * /home/<user>/start_gateway.sh' ) | crontab -
```

`@reboot` 负责开机拉起，每分钟那条负责崩溃自愈。用 `crontab` 而不是
`systemctl --user`，是因为后者需要 `loginctl enable-linger`（要 sudo）。

### 4. 关于设备绑定

首次运行会自动生成 `~/.local/share/py-xiaozhi/config/efuse.json`，
其中 `mac_address` 取自**服务器网卡**，`serial_number` / `hmac_key` 由主机名和
machine-id 派生——所以换台机器就是一台**全新设备**，与原来那台互不影响。

如果 OTA 返回了 `activation` 字段，`serve` 会在日志里打印 6 位验证码，去
`https://xiaozhi.me` 输入即可；如果像常见情况那样直接返回 token（日志显示
`无激活数据，设备已授权`），说明该设备已被服务端放行，**不需要任何验证码**。

想强制重新绑定：删掉整个 `~/.local/share/py-xiaozhi/config/` 目录，重启服务会
生成新身份并重新走激活流程。

---

## 限制

1. **单设备串行**：一个设备只能同时进行一轮对话，并发请求会排队（默认 90 秒）。
   语音识别也占这一轮，识别期间聊天请求会排队。
2. **不是逐 token 流式**：小智按 TTS 句子下发文本，网关一句一句转发，首字延迟约 3–8 秒。
3. **人设来自小智后台**：模型行为由 xiaozhi.me 上绑定的智能体决定；客户端传的
   `system` 提示词只能作为文本附加，不能替换后台人设。
4. **模型名不生效**：`model` 字段只做回显。用哪个模型（小智 Lite / Qwen / DeepSeek /
   豆包）是**在 xiaozhi.me 控制台的「模型与记忆」里选的**，协议层没有切换入口，
   网关无法按请求改变。`--model-alias` 只是让客户端里能选到多个名字，实际都走同一个。
5. **语音识别有代价**：音频要按设备协议逐帧推送（1 倍速意味着 10 秒音频推 10 秒），
   加上 ASR 处理，大约「音频时长 + 1~2 秒」。`--asr-speed 2` 可以快一倍，过高可能丢帧。
6. **语音合成的音色固定**：`voice` 参数无效，音色由设备角色决定；`speed` 也无效。
7. **不支持**：图像输入、工具/函数调用、`logprobs`、`n>1`、`/v1/embeddings`
   （返回 501）、`/v1/audio/translations`（返回 501）。
8. **账号风险自负**：使用的是官方免费额度，请遵守小智服务条款，不要高频压测。

---

## 排查

| 现象 | 处理 |
| --- | --- |
| `无法连接小智服务` | 先跑 `python -m openai_gateway status --refresh`，确认已绑定、WS 地址存在 |
| 提示需要激活 | 跑 `activate`，或直接 `serve` 按提示输入验证码 |
| 回复与问题无关 | 后台模型没调用工具：用 `--prompt-mode mcp` 并查看 `--verbose` 日志 |
| 首字很慢 | 后台要先合成 TTS 音频才下发文本，属正常现象 |
| 429 | 同时发起的请求太多，降低并发或调大 `--queue-timeout` |
| 语音接口返回 503 `ffmpeg_missing` | 服务器没装 ffmpeg。Debian/Ubuntu `apt install ffmpeg`；或设 `XIAOZHI_FFMPEG` 指向可执行文件 |
| 识别结果为空 | 音频太短或全是静音；也可能是音频格式 ffmpeg 解不开，本地跑 `ffmpeg -i your.mp3` 验证 |
| 识别超时 504 | 音频太长（默认上限 180 秒），或网络抖动。调大 `--asr-timeout`，或分段识别 |
| 合成音频里多出别的话 | 后端残留了上下文。网关已按句筛选，若仍出现可调大 `--max-tts-chars` 之外的措辞，或先在控制台重置角色对话 |
| 500 且日志有 `UnicodeDecodeError` | 终端把中文按 GBK 发出去了。网关已兼容 gb18030，若仍报错可先执行 `chcp 65001` 切到 UTF-8 |
| 500 `Server got itself in trouble` | 旧版本会返回 aiohttp 的 HTML 错误页；现已统一改为 OpenAI 格式的 JSON，看日志里的 traceback 定位 |

> Windows 上 curl 发中文的坑：cmd / MINGW64 默认代码页是 936（GBK），
> `-d '{"content":"你好"}'` 发出去的字节是 GBK。网关按 utf-8 → gb18030 顺序回退解码，
> 两种编码都能正常收。**但如果是程序对接，请确保按 UTF-8 发送**，回退只是兜底。

---

## 代码结构

```
openai_gateway/
├── __main__.py   # CLI：serve / activate / status
├── server.py     # aiohttp 路由、SSE、鉴权、OpenAI 错误格式
├── session.py    # 小智 WS 会话、16 字直发、MCP 工具注入、语音收发、超时与重连
├── audio.py      # ffmpeg 桥接：任意音频 ↔ Opus 包、Ogg 封装与解封装
├── prompt.py     # messages → 提示词渲染与 token 估算
├── device.py     # OTA 刷新、设备绑定、本地状态
└── settings.py   # 配置与环境变量
```

测试：`pytest tests/test_openai_gateway.py`（29 个用例，不访问网络、不依赖 ffmpeg）。
