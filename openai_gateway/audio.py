"""Audio bridge between OpenAI's file formats and XiaoZhi's Opus frames.

XiaoZhi's device protocol exchanges raw Opus packets (16 kHz mono in,
24 kHz mono out), one packet per WebSocket binary message. OpenAI's audio
endpoints take and return whole files (mp3/wav/webm/...), so every request
goes through ``ffmpeg``:

    upload bytes ──ffmpeg──▶ Ogg Opus ──demux──▶ [raw packet, ...]

    [raw packet, ...] ──mux──▶ Ogg Opus ──ffmpeg──▶ mp3/wav/...

Opus packets are self-describing enough (TOC byte) that frame durations can
be derived without decoding, which keeps the Ogg muxer honest about granule
positions. Only ``ffmpeg`` is required; no Python audio dependency is used.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import struct

FFMPEG_ENV = "XIAOZHI_FFMPEG"
DEFAULT_FFMPEG = "ffmpeg"

# Ogg/Opus constants.
_OGG_CAPTURE = b"OggS"
_OPUS_HEAD_MAGIC = b"OpusHead"
_OPUS_TAGS_MAGIC = b"OpusTags"
_OPUS_PRE_SKIP = 312  # libopus default lookahead at 48 kHz
_OPUS_RATE = 48000

# OpenAI: 2.5/5/10/20/40/60 ms, grouped by coding mode.
_FRAME_MS = (
    (10.0, 20.0, 40.0, 60.0),  # SILK NB
    (10.0, 20.0, 40.0, 60.0),  # SILK MB
    (10.0, 20.0, 40.0, 60.0),  # SILK WB
    (10.0, 20.0),  # Hybrid SWB
    (10.0, 20.0),  # Hybrid FB
    (2.5, 5.0, 10.0, 20.0),  # CELT NB
    (2.5, 5.0, 10.0, 20.0),  # CELT WB
    (2.5, 5.0, 10.0, 20.0),  # CELT SWB
    (2.5, 5.0, 10.0, 20.0),  # CELT FB
)


class AudioError(RuntimeError):
    """Raised when audio could not be converted or the file is unusable."""


# --------------------------------------------------------------------- ffmpeg


def ffmpeg_binary() -> str:
    """Locate ffmpeg, honouring ``XIAOZHI_FFMPEG``."""
    custom = os.environ.get(FFMPEG_ENV)
    if custom:
        if os.path.isfile(custom) and os.access(custom, os.X_OK):
            return custom
        raise AudioError(f"{FFMPEG_ENV}={custom} 不可执行")
    found = shutil.which(DEFAULT_FFMPEG)
    if not found:
        raise AudioError(
            "未找到 ffmpeg，语音识别/合成需要它。"
            "请安装后重试（Debian: apt install ffmpeg），"
            f"或用环境变量 {FFMPEG_ENV} 指定路径"
        )
    return found


def has_ffmpeg() -> bool:
    try:
        ffmpeg_binary()
    except AudioError:
        return False
    return True


async def _run_ffmpeg(
    args: list[str], payload: bytes, *, timeout: float = 90.0
) -> bytes:
    """Feed ``payload`` on stdin, collect stdout as bytes."""
    binary = ffmpeg_binary()
    proc = await asyncio.create_subprocess_exec(
        binary,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(payload), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise AudioError("ffmpeg 处理音频超时") from None
    if proc.returncode != 0:
        detail = err.decode("utf-8", "replace").strip().splitlines()
        message = detail[-1] if detail else f"退出码 {proc.returncode}"
        raise AudioError(f"音频解码失败：{message}")
    if not out:
        raise AudioError("音频解码结果为空，请确认文件包含有效音轨")
    return out


# ---------------------------------------------------------------- opus packet


def packet_duration_ms(packet: bytes) -> float:
    """Frame duration of a single Opus packet, derived from its TOC byte."""
    if not packet:
        return 0.0
    toc = packet[0]
    config = toc >> 3
    if config >= len(_FRAME_MS) * 4:
        config = 0
    base = _FRAME_MS[config >> 2][config & 0x03]
    code = toc & 0x03
    if code == 0:
        return base
    if code in (1, 2):
        return base * 2
    # code 3: arbitrary number of frames in the low 6 bits of the next byte.
    if len(packet) < 2:
        return base
    frames = packet[1] & 0x3F
    return base * max(frames, 1)


def total_duration_ms(packets: list[bytes]) -> float:
    return sum(packet_duration_ms(p) for p in packets)


# ------------------------------------------------------------- ogg container


def _crc_table() -> list[int]:
    table = []
    for index in range(256):
        value = index << 24
        for _ in range(8):
            value = (
                ((value << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
                if value & 0x80000000
                else (value << 1) & 0xFFFFFFFF
            )
        table.append(value)
    return table


_CRC_TABLE = None


def _ogg_crc(data: bytes) -> int:
    global _CRC_TABLE
    if _CRC_TABLE is None:
        _CRC_TABLE = _crc_table()
    crc = 0
    for byte in data:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _CRC_TABLE[((crc >> 24) & 0xFF) ^ byte]
    return crc


def _build_page(
    *, serial: int, sequence: int, granule: int, header_type: int, segments: list[bytes]
) -> bytes:
    lacing: list[int] = []
    body = bytearray()
    for segment in segments:
        remaining = len(segment)
        while remaining >= 255:
            lacing.append(255)
            remaining -= 255
        lacing.append(remaining)
        body += segment
    header = bytearray()
    header += _OGG_CAPTURE
    header += b"\x00"
    header += bytes([header_type])
    header += struct.pack("<q", granule)
    header += struct.pack("<I", serial)
    header += struct.pack("<I", sequence)
    header += b"\x00\x00\x00\x00"  # checksum placeholder
    header += bytes([len(lacing)])
    header += bytes(lacing)
    page = bytes(header) + bytes(body)
    checksum = _ogg_crc(page)
    return page[:22] + struct.pack("<I", checksum) + page[26:]


def parse_ogg_packets(stream: bytes) -> list[bytes]:
    """Return every packet stored in an Ogg stream."""
    packets: list[bytes] = []
    pending = bytearray()
    offset = 0
    total = len(stream)
    while offset + 27 <= total:
        if stream[offset : offset + 4] != _OGG_CAPTURE:
            # Resync: a truncated page tail should not poison the whole stream.
            nxt = stream.find(_OGG_CAPTURE, offset + 1)
            if nxt < 0:
                break
            offset = nxt
            continue
        page_segments = stream[offset + 26]
        header_len = 27 + page_segments
        if offset + header_len > total:
            break
        lacing = stream[offset + 27 : offset + header_len]
        body_start = offset + header_len
        body_len = sum(lacing)
        if body_start + body_len > total:
            break
        cursor = body_start
        for size in lacing:
            pending += stream[cursor : cursor + size]
            cursor += size
            if size < 255:
                packets.append(bytes(pending))
                pending.clear()
        offset = body_start + body_len
    return packets


def build_ogg_opus(
    packets: list[bytes], *, sample_rate: int = 24000, channels: int = 1
) -> bytes:
    """Wrap raw Opus packets into a playable Ogg Opus stream."""
    if not packets:
        raise AudioError("没有可封装的 Opus 音频")
    serial = 0x5A17C0DE
    pages: list[bytes] = []
    head = bytearray()
    head += _OPUS_HEAD_MAGIC
    head += b"\x01"  # version
    head += bytes([channels])
    head += struct.pack("<H", _OPUS_PRE_SKIP)
    head += struct.pack("<I", sample_rate)
    head += struct.pack("<h", 0)  # output gain
    head += b"\x00"  # channel mapping family
    pages.append(
        _build_page(
            serial=serial,
            sequence=0,
            granule=0,
            header_type=0x02,
            segments=[bytes(head)],
        )
    )

    vendor = b"xiaozhi-openai-gateway"
    tags = _OPUS_TAGS_MAGIC + struct.pack("<I", len(vendor)) + vendor
    tags += struct.pack("<I", 0)
    pages.append(
        _build_page(
            serial=serial, sequence=1, granule=0, header_type=0, segments=[tags]
        )
    )

    # One packet per page keeps granule accounting trivial and page size small.
    granule = 0
    for index, packet in enumerate(packets):
        granule += int(round(packet_duration_ms(packet) * _OPUS_RATE / 1000))
        is_last = index == len(packets) - 1
        pages.append(
            _build_page(
                serial=serial,
                sequence=2 + index,
                granule=granule,
                header_type=0x04 if is_last else 0x00,
                segments=[packet],
            )
        )
    return b"".join(pages)


def strip_codec_headers(packets: list[bytes]) -> list[bytes]:
    """Drop OpusHead/OpusTags when a demuxed stream still carries them."""
    audio: list[bytes] = []
    for packet in packets:
        if packet.startswith(_OPUS_HEAD_MAGIC) or packet.startswith(_OPUS_TAGS_MAGIC):
            continue
        if packet:
            audio.append(packet)
    return audio


# --------------------------------------------------------------- conversions


async def to_opus_packets(
    data: bytes,
    *,
    sample_rate: int = 16000,
    frame_duration: int = 20,
    bitrate: str = "24k",
) -> list[bytes]:
    """Decode any audio file into 16 kHz mono Opus packets."""
    if not data:
        raise AudioError("音频内容为空")
    if frame_duration not in (10, 20, 40, 60):
        frame_duration = 20
    ogg = await _run_ffmpeg(
        [
            "-i",
            "pipe:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "libopus",
            "-b:a",
            bitrate,
            "-vbr",
            "on",
            "-application",
            "voip",
            "-frame_duration",
            str(frame_duration),
            "-f",
            "ogg",
            "pipe:1",
        ],
        data,
    )
    packets = strip_codec_headers(parse_ogg_packets(ogg))
    if not packets:
        raise AudioError("未能从小智音频参数中解析出 Opus 帧")
    return packets


async def opus_to_format(
    packets: list[bytes],
    *,
    sample_rate: int = 24000,
    fmt: str = "mp3",
    gain: float = 1.0,
) -> bytes:
    """Transcode captured Opus packets into the requested container.

    ``gain`` (0.0-1.0) applies the virtual device volume as an ffmpeg volume
    filter.  ``opus``/``ogg`` are returned as the untouched Ogg stream, so the
    gain does not apply there.
    """
    fmt = (fmt or "mp3").lower()
    ogg = build_ogg_opus(packets, sample_rate=sample_rate)
    if fmt in ("opus", "ogg"):
        return ogg
    args = ["-i", "pipe:0", "-vn"]
    if 0.0 <= gain < 0.999:
        args += ["-af", f"volume={max(gain, 0.0):.3f}"]
    if fmt == "mp3":
        args += ["-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3"]
    elif fmt == "wav":
        args += ["-c:a", "pcm_s16le", "-f", "wav"]
    elif fmt == "flac":
        args += ["-c:a", "flac", "-f", "flac"]
    elif fmt in ("aac", "m4a"):
        args += ["-c:a", "aac", "-b:a", "64k", "-f", "adts"]
    elif fmt == "pcm":
        args += ["-c:a", "pcm_s16le", "-ar", str(sample_rate), "-f", "s16le"]
    else:
        raise AudioError(f"不支持的输出格式: {fmt}")
    args += ["pipe:1"]
    return await _run_ffmpeg(args, ogg)
