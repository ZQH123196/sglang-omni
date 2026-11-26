#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MOSS-TTS 压测客户端：对 sglang-omni 的 OpenAI 兼容语音端点做固定并发压测。

端点：POST {base_url}/v1/audio/speech，非流式，响应体是 WAV 二进制。
参考用法：apps/supportProject/sglang-omni/docs/cookbook/moss_tts.md

只依赖 Python 3.10+ 标准库，不需要在部署机上装任何第三方包。

用法示例
--------
    # 默认：64 并发、持续 900 秒、80% 长文本 6000 字 + 20% 短文本 200-500 字
    python3 stress_client.py

    # 压测容器内服务：32 并发跑 5 分钟，结果写到指定文件
    python3 stress_client.py \\
        --concurrency 32 --duration-s 300 --out /tmp/stress-32c-300s.json

    # 参数自检（不需要真实服务）
    python3 stress_client.py --help

结果判定
--------
- 成功：HTTP 200 且响应体能按 WAV 解析出音频时长。
- 失败：HTTP 非 200、连接错误、请求超时、响应体不是 WAV。失败不重试，只记录。
- 0 秒音频：请求成功，但解析出的音频时长等于 0 秒。它单独计数，不计入失败。
  这类结果通常意味服务端合成出了空音频，不是客户端问题。

退出码：0 压测结束并写出结果；2 启动期校验失败；130 被 Ctrl-C 提前中断但已写出结果。
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import random
import statistics
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

# ---------------------------------------------------------------- 常量

# 未在参数中暴露的请求字段，取值与 cookbook 文档一致
MODEL_ID = "OpenMOSS-Team/MOSS-TTS-v1.5"
VOICE_ID = "default"
SPEECH_PATH = "/v1/audio/speech"
HEALTH_PATH = "/health"

# 内置中文散文语料（约 490 字，原创）。长文本由它重复填充到目标长度。
CORPUS = (
    "清晨的雾气还没有散尽，河面上浮着一层薄薄的白纱。"
    "岸边那排柳树垂着长长的枝条，叶子被露水压得微微低头。"
    "镇上的石板路被夜里的潮气浸得发亮，走在上面能听见细碎的回声。"
    "卖早点的铺子已经开了门，蒸笼里冒出的热气顺着屋檐往上爬，混着米粥的香味一直飘到巷子深处。"
    "老人们在桥头摆开棋盘，两个人对坐，几个人围着看，谁输了也不着急，只是慢慢地把棋子重新摆好。"
    "孩子们背着书包从桥上跑过，脚步声惊起一群麻雀，它们掠过水面，落在对岸的竹林里。"
    "日头渐渐升高，雾气一点点退到远山的背后，屋瓦的颜色变得清晰起来。"
    "巷口那棵老槐树下摆着几张矮桌，几位老人一边喝茶一边说话，说的都是些琐碎的家常。"
    "午后下了一场短促的小雨，屋檐下挂起细密的水线，青石板被冲刷得干干净净。"
    "菜市场里的人少了，卖豆腐的摊子还留着半板，老板娘坐在小凳上摇着蒲扇，偶尔同过路的人打个招呼。"
    "放学的孩子踩着水洼往家走，裤脚上溅了泥点也不在意。"
    "傍晚时分，炊烟从各家屋顶升起，饭菜的味道混着草木的清香，在巷子里慢慢散开。"
    "天色一点点暗下去，路灯亮了，映着湿漉漉的地面，像铺了一层浅浅的金色。"
    "夜深以后，镇上只剩下虫鸣和远处河水的声响，一切都安静下来。"
)

SHORT_TEXT_MIN_CHARS = 200
SHORT_TEXT_MAX_CHARS = 500

# 响应体分块读取：大 WAV 只保留前缀（WAV 头在几百字节内），不整块进内存
READ_CHUNK_BYTES = 1 << 20
WAV_PREFIX_CAP_BYTES = 1 << 16
ERROR_BODY_CAP_BYTES = 1 << 12
ERROR_BODY_TEXT_CHARS = 800
HEALTH_BODY_CAP_BYTES = 4096
HEALTH_BODY_TEXT_CHARS = 200

HEALTH_TIMEOUT_S = 30.0
PROGRESS_INTERVAL_S = 15.0
POLL_INTERVAL_S = 0.2
COLLECTOR_JOIN_TIMEOUT_S = 10.0

# 全项目日历时间一律北京时间：压测机时区可能是 UTC，这里显式固定 +08:00
BEIJING_TZ = timezone(timedelta(hours=8))

# 失败原因分类（写入 JSON 的 failure_by_reason 键）
REASON_TIMEOUT = "timeout"
REASON_CONNECTION = "connection_error"
REASON_HTTP_4XX = "http_4xx"
REASON_HTTP_5XX = "http_5xx"
REASON_HTTP_OTHER = "http_other"
REASON_WAV_PARSE = "wav_parse_error"
REASON_UNEXPECTED = "unexpected_error"


# ---------------------------------------------------------------- 数据结构


@dataclass
class AttemptResult:
    """单次 HTTP 请求的结果。失败时 failure_reason 非空。"""

    http_status: int | None = None
    response_bytes: int = 0
    audio_seconds: float | None = None
    audio_seconds_source: str | None = None
    failure_reason: str | None = None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.failure_reason is None


@dataclass
class RequestRecord:
    """逐请求明细，原样写入 JSON 的 requests 数组。"""

    seq: int
    kind: str  # "long" / "short"
    text_chars: int
    started_at: str  # 北京时间 ISO 8601
    started_epoch_s: float
    elapsed_s: float
    http_status: int | None
    response_bytes: int
    audio_seconds: float | None
    audio_seconds_source: str | None  # "wav_header" / "byte_count"
    success: bool
    failure_reason: str | None
    error_type: str | None
    error_message: str | None


@dataclass(frozen=True)
class RequestTemplate:
    """一次压测内不变的请求构造参数。"""

    speech_url: str
    request_timeout_s: float
    short_ratio: float
    long_body_bytes: bytes
    long_text_chars: int
    corpus: str
    model: str
    voice: str


# ---------------------------------------------------------------- 文本与请求体


def build_long_text(corpus: str, target_chars: int) -> str:
    """把语料重复填充到目标字数。"""
    if target_chars <= 0:
        raise ValueError(f"目标字数必须为正数：{target_chars}")
    repeats = target_chars // len(corpus) + 1
    text = (corpus * repeats)[:target_chars]
    # 截断点常落在逗号上，换成句号让请求文本以完整句子结束
    if text and not text.endswith("。"):
        text = text[:-1] + "。"
    return text


def slice_short_text(corpus: str, rng: random.Random) -> str:
    """从语料中随机截取 200-500 字的短文本。"""
    length = rng.randint(SHORT_TEXT_MIN_CHARS, SHORT_TEXT_MAX_CHARS)
    if length >= len(corpus):
        return build_long_text(corpus, length)
    start = rng.randint(0, len(corpus) - length)
    return corpus[start : start + length]


def encode_speech_body(model: str, voice: str, text: str) -> bytes:
    """按文档构造请求体；中文直接走 UTF-8，不做 ASCII 转义。"""
    payload = {"model": model, "voice": voice, "input": text}
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def build_opener(use_env_proxy: bool) -> urllib.request.OpenerDirector:
    """构造 opener。默认绕过代理环境变量，避免压测流量被代理接管。"""
    if use_env_proxy:
        return urllib.request.build_opener()
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


# ---------------------------------------------------------------- 响应解析


def read_body_prefix(response) -> tuple[bytes, int]:
    """分块读响应体：返回（前缀字节，总字节数）。前缀只留 WAV 头。

    response 只需提供 read(n) 方法，因此不标注具体响应类型。
    """
    prefix = bytearray()
    total_bytes = 0
    while True:
        chunk = response.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        missing = WAV_PREFIX_CAP_BYTES - len(prefix)
        if missing > 0:
            prefix.extend(chunk[:missing])
    return bytes(prefix), total_bytes


def measure_wav_seconds(wav_prefix: bytes, total_bytes: int) -> tuple[float, str]:
    """从 WAV 前缀解析音频时长（秒），返回（时长，来源）。

    优先用头部声明的帧数。头部帧数为 0（未知长度的流式 WAV）时，
    改用总字节数反推，避免把正常音频误判成 0 秒。
    """
    try:
        with wave.open(io.BytesIO(wav_prefix), "rb") as reader:
            channels = reader.getnchannels()
            sample_width = reader.getsampwidth()
            frame_rate = reader.getframerate()
            frame_count = reader.getnframes()
    except (wave.Error, EOFError, ValueError) as exc:
        raise ValueError(f"响应体不是可解析的 WAV：{exc}") from exc

    if frame_rate <= 0:
        raise ValueError(f"WAV 采样率非法：{frame_rate}")
    if frame_count > 0:
        return frame_count / float(frame_rate), "wav_header"

    frame_size = channels * sample_width
    data_offset = wav_prefix.find(b"data")
    if frame_size <= 0 or data_offset < 0:
        raise ValueError("WAV 头部声明 0 帧，且找不到 data 块")
    payload_bytes = total_bytes - (data_offset + 8)
    if payload_bytes <= 0:
        return 0.0, "wav_header"  # 确实没有音频数据，真 0 秒
    return payload_bytes / float(frame_size * frame_rate), "byte_count"


def classify_http_status(status: int) -> str:
    """把非 200 状态码分成 4xx / 5xx / 其他三类。"""
    if 400 <= status < 500:
        return REASON_HTTP_4XX
    if 500 <= status < 600:
        return REASON_HTTP_5XX
    return REASON_HTTP_OTHER


def one_line(text: str, max_chars: int) -> str:
    """压成单行并截断，用于错误消息与健康检查响应。"""
    collapsed = " ".join(text.split())
    return collapsed[:max_chars]


def read_error_body(exc: urllib.error.HTTPError) -> tuple[str, int]:
    """读非 200 响应体作为人读证据；读失败不掩盖原始失败。"""
    try:
        raw = exc.read(ERROR_BODY_CAP_BYTES) or b""
    except Exception:  # 错误体读失败时只丢证据，原始失败照常记录
        return "", 0
    return one_line(raw.decode("utf-8", errors="replace"), ERROR_BODY_TEXT_CHARS), len(raw)


def send_speech_request(
    opener: urllib.request.OpenerDirector,
    template: RequestTemplate,
    body_bytes: bytes,
) -> AttemptResult:
    """发送一次合成请求并解析响应。不重试，任何异常都转成分类结果。"""
    request = urllib.request.Request(
        template.speech_url,
        data=body_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(request, timeout=template.request_timeout_s) as response:
            status = response.status
            wav_prefix, total_bytes = read_body_prefix(response)
    except urllib.error.HTTPError as exc:
        detail, error_bytes = read_error_body(exc)
        message = f"HTTP {exc.code} {exc.reason}"
        if detail:
            message = f"{message}：{detail}"
        return AttemptResult(
            http_status=exc.code,
            response_bytes=error_bytes,
            failure_reason=classify_http_status(exc.code),
            error_type=type(exc).__name__,
            error_message=message,
        )
    except urllib.error.URLError as exc:
        # 连接阶段超时被包装成 URLError(reason=TimeoutError)
        reason = REASON_TIMEOUT if isinstance(exc.reason, TimeoutError) else REASON_CONNECTION
        return _attempt_from_exception(reason, exc)
    except TimeoutError as exc:
        # 读阶段超时直接抛 TimeoutError（socket.timeout 在 3.10+ 即 TimeoutError）
        return _attempt_from_exception(REASON_TIMEOUT, exc)
    except OSError as exc:
        return _attempt_from_exception(REASON_CONNECTION, exc)
    except Exception as exc:  # 兜底：分类细节见 error_type / error_message
        return _attempt_from_exception(REASON_UNEXPECTED, exc)

    if status != 200:
        return AttemptResult(
            http_status=status,
            response_bytes=total_bytes,
            failure_reason=classify_http_status(status),
            error_type="HTTPStatus",
            error_message=f"HTTP {status}",
        )

    try:
        audio_seconds, source = measure_wav_seconds(wav_prefix, total_bytes)
    except ValueError as exc:
        return AttemptResult(
            http_status=status,
            response_bytes=total_bytes,
            failure_reason=REASON_WAV_PARSE,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
    return AttemptResult(
        http_status=status,
        response_bytes=total_bytes,
        audio_seconds=audio_seconds,
        audio_seconds_source=source,
    )


def _attempt_from_exception(reason: str, exc: BaseException) -> AttemptResult:
    """把异常转成失败结果，保留异常类型与消息。"""
    return AttemptResult(
        failure_reason=reason,
        error_type=type(exc).__name__,
        error_message=one_line(str(exc), ERROR_BODY_TEXT_CHARS),
    )


def format_beijing(epoch_seconds: float) -> str:
    """格式化为北京时间 ISO 8601（带 +08:00 偏移）。"""
    return datetime.fromtimestamp(epoch_seconds, BEIJING_TZ).isoformat(timespec="milliseconds")


def check_health(base_url: str, opener: urllib.request.OpenerDirector) -> dict:
    """压测前探活。服务不通就没有压测价值，直接抛错中止（Fail Fast）。"""
    url = base_url.rstrip("/") + HEALTH_PATH
    started_monotonic = time.monotonic()
    try:
        with opener.open(url, timeout=HEALTH_TIMEOUT_S) as response:
            status = response.status
            body = response.read(HEALTH_BODY_CAP_BYTES)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"健康检查失败：GET {url} 返回 HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"健康检查失败：GET {url} 不可达（{exc}）") from exc
    except Exception as exc:  # 读响应体失败等其他异常同样按启动失败处理
        raise RuntimeError(f"健康检查失败：GET {url} 异常（{exc}）") from exc
    if status != 200:
        raise RuntimeError(f"健康检查失败：GET {url} 返回 HTTP {status}")
    return {
        "url": url,
        "http_status": status,
        "elapsed_s": round(time.monotonic() - started_monotonic, 3),
        "body_head": one_line(body.decode("utf-8", errors="replace"), HEALTH_BODY_TEXT_CHARS),
    }


# ---------------------------------------------------------------- 并发组件


class RequestSequencer:
    """线程安全的请求序号分配器；同时提供已发请求数。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = 0

    def next(self) -> int:
        with self._lock:
            self._value += 1
            return self._value

    def issued(self) -> int:
        with self._lock:
            return self._value


class ResultCollector(threading.Thread):
    """从队列收集逐请求记录。收集线程是唯一写者，读取时加锁。"""

    def __init__(self, results_queue: queue.Queue) -> None:
        super().__init__(name="stress-result-collector", daemon=True)
        self._queue = results_queue
        self._lock = threading.Lock()
        self._records: list[RequestRecord] = []
        self._success_count = 0
        self._failure_count = 0

    def run(self) -> None:
        while True:
            record = self._queue.get()
            if record is None:  # 结束哨兵
                return
            with self._lock:
                self._records.append(record)
                if record.success:
                    self._success_count += 1
                else:
                    self._failure_count += 1

    def counters(self) -> tuple[int, int, int]:
        """返回（已完成，成功，失败）。"""
        with self._lock:
            return len(self._records), self._success_count, self._failure_count

    def snapshot(self) -> list[RequestRecord]:
        with self._lock:
            return list(self._records)


class SpeechStressWorker(threading.Thread):
    """一个固定并发 worker：循环发请求，直到停止信号或时长耗尽。"""

    def __init__(
        self,
        worker_id: int,
        template: RequestTemplate,
        opener: urllib.request.OpenerDirector,
        stop_event: threading.Event,
        deadline_monotonic: float,
        sequencer: RequestSequencer,
        results_queue: queue.Queue,
    ) -> None:
        super().__init__(name=f"stress-worker-{worker_id}", daemon=True)
        self._template = template
        self._opener = opener
        self._stop_event = stop_event
        self._deadline_monotonic = deadline_monotonic
        self._sequencer = sequencer
        self._results_queue = results_queue

    def run(self) -> None:
        # 每个 worker 自带随机源，避免共享 Random 的状态竞争
        rng = random.Random()
        while not self._stop_event.is_set() and time.monotonic() < self._deadline_monotonic:
            self._results_queue.put(self._execute_one_request(rng))

    def _execute_one_request(self, rng: random.Random) -> RequestRecord:
        seq = self._sequencer.next()
        if rng.random() < self._template.short_ratio:
            kind = "short"
            text = slice_short_text(self._template.corpus, rng)
            body_bytes = encode_speech_body(self._template.model, self._template.voice, text)
            text_chars = len(text)
        else:
            kind = "long"
            body_bytes = self._template.long_body_bytes
            text_chars = self._template.long_text_chars

        started_epoch_s = time.time()
        started_monotonic = time.monotonic()
        attempt = send_speech_request(self._opener, self._template, body_bytes)
        elapsed_s = time.monotonic() - started_monotonic

        return RequestRecord(
            seq=seq,
            kind=kind,
            text_chars=text_chars,
            started_at=format_beijing(started_epoch_s),
            started_epoch_s=round(started_epoch_s, 3),
            elapsed_s=round(elapsed_s, 3),
            http_status=attempt.http_status,
            response_bytes=attempt.response_bytes,
            audio_seconds=None
            if attempt.audio_seconds is None
            else round(attempt.audio_seconds, 6),
            audio_seconds_source=attempt.audio_seconds_source,
            success=attempt.succeeded,
            failure_reason=attempt.failure_reason,
            error_type=attempt.error_type,
            error_message=attempt.error_message,
        )


def wait_for_workers(
    workers: list[SpeechStressWorker],
    stop_event: threading.Event,
    started_monotonic: float,
    duration_s: float,
    sequencer: RequestSequencer,
    collector: ResultCollector,
) -> tuple[bool, bool]:
    """主线程等待 worker 结束，期间定期打印进度。

    返回（是否被 Ctrl-C 中断，是否等完了所有在途请求）。第一次 Ctrl-C 只停止派发，
    等待在途请求返回；第二次 Ctrl-C 立刻放弃在途请求。
    """
    next_progress_at = started_monotonic + PROGRESS_INTERVAL_S
    interrupted = False
    drained = True
    try:
        while any(worker.is_alive() for worker in workers):
            if time.monotonic() >= next_progress_at:
                _print_progress(started_monotonic, duration_s, sequencer, collector)
                next_progress_at += PROGRESS_INTERVAL_S
            time.sleep(POLL_INTERVAL_S)
    except KeyboardInterrupt:
        interrupted = True
        stop_event.set()
        print(
            "\n[中断] 收到 Ctrl-C：停止派发新请求，等待在途请求结束（再按一次 Ctrl-C 强制结束）",
            flush=True,
        )
        try:
            while any(worker.is_alive() for worker in workers):
                time.sleep(POLL_INTERVAL_S)
        except KeyboardInterrupt:
            drained = False
            print("[中断] 再次收到 Ctrl-C：放弃在途请求，用已收集的结果写报告", flush=True)
    return interrupted, drained


def _print_progress(
    started_monotonic: float,
    duration_s: float,
    sequencer: RequestSequencer,
    collector: ResultCollector,
) -> None:
    elapsed_s = time.monotonic() - started_monotonic
    issued = sequencer.issued()
    collected, success, failure = collector.counters()
    in_flight = max(0, issued - collected)
    rate = collected / elapsed_s if elapsed_s > 0 else 0.0
    print(
        f"[进度] {elapsed_s:6.1f}s / {duration_s:.0f}s | 已发 {issued} | "
        f"完成 {collected}（成功 {success} 失败 {failure}）| 在途 {in_flight} | "
        f"吞吐 {rate:.2f} req/s",
        flush=True,
    )


# ---------------------------------------------------------------- 统计


def summarize_records(records: list[RequestRecord]) -> dict:
    """生成总体统计与长/短文本分开的统计。"""
    long_records = [record for record in records if record.kind == "long"]
    short_records = [record for record in records if record.kind == "short"]
    return {
        "totals": describe_records(records),
        "by_kind": {
            "long": describe_records(long_records),
            "short": describe_records(short_records),
        },
    }


def describe_records(records: list[RequestRecord]) -> dict:
    """对一组请求记录做统计。"""
    successes = [record for record in records if record.success]
    failures = [record for record in records if not record.success]
    audio_values = sorted(
        record.audio_seconds for record in successes if record.audio_seconds is not None
    )
    # 0 秒音频会把最小值永久压成 0，这里另给一份只看正时长的分布
    audio_nonzero_values = sorted(value for value in audio_values if value > 0.0)
    elapsed_all = sorted(record.elapsed_s for record in records)
    rtf_values = sorted(
        record.elapsed_s / record.audio_seconds
        for record in successes
        if record.audio_seconds is not None and record.audio_seconds > 0.0
    )

    status_counts: dict[str, int] = {}
    for record in records:
        key = "none" if record.http_status is None else str(record.http_status)
        status_counts[key] = status_counts.get(key, 0) + 1

    reason_counts: dict[str, int] = {}
    for record in failures:
        reason = record.failure_reason or REASON_UNEXPECTED
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    return {
        "count": len(records),
        "success": len(successes),
        "failure": len(failures),
        "success_ratio": round(len(successes) / len(records), 4) if records else None,
        "zero_duration_count": sum(
            1
            for record in successes
            if record.audio_seconds is not None and record.audio_seconds <= 0.0
        ),
        "duration_from_byte_count": sum(
            1 for record in successes if record.audio_seconds_source == "byte_count"
        ),
        "failure_by_reason": dict(sorted(reason_counts.items())),
        "http_status_counts": dict(sorted(status_counts.items())),
        "audio_seconds": describe_numbers(audio_values),
        "audio_seconds_nonzero": describe_numbers(audio_nonzero_values),
        "elapsed_s_all": describe_numbers(elapsed_all),
        "rtf": describe_numbers(rtf_values),
        "response_bytes_total": sum(record.response_bytes for record in records),
    }


def describe_numbers(sorted_values: list[float]) -> dict:
    """最小 / 中位 / p95 / 最大；空集返回全 None。"""
    if not sorted_values:
        return {"count": 0, "min": None, "median": None, "p95": None, "max": None}
    return {
        "count": len(sorted_values),
        "min": round(sorted_values[0], 4),
        "median": round(statistics.median(sorted_values), 4),
        "p95": round(percentile(sorted_values, 95.0), 4),
        "max": round(sorted_values[-1], 4),
    }


def percentile(sorted_values: list[float], pct: float) -> float:
    """最近秩法分位数，输入必须已升序。"""
    if len(sorted_values) == 1:
        return sorted_values[0]
    index = int(round(pct / 100.0 * (len(sorted_values) - 1)))
    return sorted_values[max(0, min(index, len(sorted_values) - 1))]


# ---------------------------------------------------------------- 控制台输出


def display_width(text: str) -> int:
    """终端显示宽度，中日韩全角字符按 2 列算。"""
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)


def pad(text: str, width: int) -> str:
    return text + " " * max(0, width - display_width(text))


def print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    """打印等宽表格（按显示宽度对齐）。"""
    widths = [display_width(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], display_width(cell))

    def render(row: list[str]) -> str:
        return "  ".join(pad(cell, widths[index]) for index, cell in enumerate(row)).rstrip()

    print(title)
    print(render(headers))
    print("-" * (sum(widths) + 2 * (len(widths) - 1)))
    for row in rows:
        print(render(row))
    print()


def format_number(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def summary_row(label: str, stats: dict) -> list[str]:
    """把一组统计压成表格一行。"""
    return [
        label,
        str(stats["count"]),
        str(stats["success"]),
        str(stats["failure"]),
        "-" if stats["success_ratio"] is None else f"{stats['success_ratio'] * 100:.1f}%",
        str(stats["zero_duration_count"]),
        format_number(stats["audio_seconds"]["min"]),
        format_number(stats["audio_seconds"]["median"]),
        format_number(stats["audio_seconds"]["max"]),
        format_number(stats["elapsed_s_all"]["median"]),
        format_number(stats["rtf"]["median"]),
    ]


def print_summary(params: dict, run_info: dict, summary: dict, report_path: str) -> None:
    """打印摘要表格。"""
    totals = summary["totals"]
    print()
    print("=" * 78)
    print("MOSS-TTS 压测摘要")
    print("=" * 78)
    print(f"目标      POST {params['base_url']}{SPEECH_PATH}")
    print(f"模型      {params['model']}    音色 {params['voice']}")
    print(
        f"并发      {params['concurrency']}    "
        f"时长计划 {params['duration_s']:g}s / 实际 {run_info['wall_seconds']:g}s"
    )
    print(
        f"请求      已发 {run_info['issued_requests']}，收集 {run_info['collected_requests']}"
        f"（成功 {totals['success']}，失败 {totals['failure']}）"
    )
    if run_info["interrupted"]:
        drained_note = "已在途请求全部返回" if run_info["drained"] else "强制中断，未等在途请求"
        print(f"中断      收到 Ctrl-C（{drained_note}）")
    if run_info["uncollected_requests"]:
        print(f"丢失      {run_info['uncollected_requests']} 条在途请求未收集到结果")
    print()

    print_table(
        "按文本类型统计（时长单位：秒；RTF = 耗时 / 音频时长）",
        ["分组", "请求数", "成功", "失败", "成功率", "0秒音频", "音频最小", "音频中位", "音频最大", "延迟中位", "RTF中位"],
        [
            summary_row("长文本", summary["by_kind"]["long"]),
            summary_row("短文本", summary["by_kind"]["short"]),
            summary_row("合计", totals),
        ],
    )

    reason_rows = [
        [reason, str(count)] for reason, count in totals["failure_by_reason"].items()
    ]
    if reason_rows:
        print_table("失败原因分类", ["原因", "次数"], reason_rows)

    status_rows = [
        [status, str(count)] for status, count in totals["http_status_counts"].items()
    ]
    print_table("HTTP 状态码分布", ["状态码", "次数"], status_rows)

    print(f"结果文件  {report_path}")
    print("=" * 78)


# ---------------------------------------------------------------- 文件读写


def prepare_output_path(path: str) -> str:
    """启动期确认结果文件可写，避免跑完后才发现写不进去。返回绝对路径。"""
    absolute_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
    probe_path = absolute_path + ".write-probe"
    with open(probe_path, "w", encoding="utf-8") as probe:
        probe.write("")
    os.remove(probe_path)
    return absolute_path


def write_report(absolute_path: str, report: dict) -> None:
    """先写临时文件再改名，避免中途失败留下半个结果文件。"""
    temp_path = absolute_path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temp_path, absolute_path)


# ---------------------------------------------------------------- 参数与入口


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MOSS-TTS 压测客户端：对 sglang-omni 的 /v1/audio/speech 做固定并发压测。",
        epilog=(
            "示例：\n"
            "  python3 stress_client.py\n"
            "  python3 stress_client.py --concurrency 32 --duration-s 300 --out stress-32c.json\n"
            "  python3 stress_client.py --long-chars 3000 --short-ratio 0.5\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000",
                        help="服务根地址（默认 http://127.0.0.1:8000）")
    parser.add_argument("--model", default=MODEL_ID, help=f"请求体 model 字段（默认 {MODEL_ID}）")
    parser.add_argument("--voice", default=VOICE_ID, help=f"请求体 voice 字段（默认 {VOICE_ID}）")
    parser.add_argument("--concurrency", type=int, default=64, help="固定并发 worker 数（默认 64）")
    parser.add_argument("--duration-s", type=float, default=900.0,
                        help="压测持续时长，秒（默认 900）")
    parser.add_argument("--long-chars", type=int, default=6000,
                        help="长文本目标字数（默认 6000）")
    parser.add_argument("--short-ratio", type=float, default=0.2,
                        help="短文本占比，其余为长文本（默认 0.2，即 80%% 长文本）")
    parser.add_argument("--out", default="stress-result.json",
                        help="结果 JSON 路径（默认 stress-result.json）")
    parser.add_argument("--request-timeout-s", type=float, default=300.0,
                        help="单请求超时，秒（默认 300）")
    parser.add_argument("--use-env-proxy", action="store_true",
                        help="沿用 HTTP(S)_PROXY 环境变量；默认直连，容器内压 127.0.0.1 不应走代理")
    args = parser.parse_args(argv)

    if args.concurrency < 1:
        parser.error("--concurrency 必须 >= 1")
    if args.duration_s <= 0:
        parser.error("--duration-s 必须 > 0")
    if args.long_chars < 1:
        parser.error("--long-chars 必须 >= 1")
    if not 0.0 <= args.short_ratio <= 1.0:
        parser.error("--short-ratio 必须在 [0, 1] 之间")
    if args.request_timeout_s <= 0:
        parser.error("--request-timeout-s 必须 > 0")
    args.base_url = args.base_url.rstrip("/")
    return args


def run_stress(args: argparse.Namespace) -> int:
    """执行一次压测并写出结果，返回退出码。"""
    long_text = build_long_text(CORPUS, args.long_chars)
    template = RequestTemplate(
        speech_url=args.base_url + SPEECH_PATH,
        request_timeout_s=args.request_timeout_s,
        short_ratio=args.short_ratio,
        long_body_bytes=encode_speech_body(args.model, args.voice, long_text),
        long_text_chars=len(long_text),
        corpus=CORPUS,
        model=args.model,
        voice=args.voice,
    )

    print(f"[命令] {' '.join(sys.argv)}")
    print(f"[目标] POST {template.speech_url}    model={args.model} voice={args.voice}")
    print(
        f"[负载] 并发 {args.concurrency}，持续 {args.duration_s:g}s，"
        f"长文本 {template.long_text_chars} 字（{len(template.long_body_bytes)} 字节），"
        f"短文本 {SHORT_TEXT_MIN_CHARS}-{SHORT_TEXT_MAX_CHARS} 字，"
        f"短文本占比 {args.short_ratio:.0%}"
    )
    print(f"[超时] 单请求 {args.request_timeout_s:g}s   结果文件 {args.out}", flush=True)

    try:
        report_path = prepare_output_path(args.out)
    except OSError as exc:
        print(f"[启动失败] 结果文件不可写：{args.out}（{exc}）", file=sys.stderr)
        return 2

    opener = build_opener(args.use_env_proxy)
    try:
        preflight = check_health(args.base_url, opener)
    except RuntimeError as exc:
        print(f"[启动失败] {exc}", file=sys.stderr)
        return 2
    print(
        f"[健康检查] {preflight['http_status']} {preflight['elapsed_s']}s "
        f"{preflight['body_head']}",
        flush=True,
    )

    results_queue: queue.Queue = queue.Queue()
    collector = ResultCollector(results_queue)
    collector.start()
    sequencer = RequestSequencer()
    stop_event = threading.Event()

    started_epoch_s = time.time()
    started_monotonic = time.monotonic()
    deadline_monotonic = started_monotonic + args.duration_s
    workers = [
        SpeechStressWorker(
            worker_id=worker_id,
            template=template,
            opener=opener,
            stop_event=stop_event,
            deadline_monotonic=deadline_monotonic,
            sequencer=sequencer,
            results_queue=results_queue,
        )
        for worker_id in range(1, args.concurrency + 1)
    ]
    for worker in workers:
        worker.start()
    print(f"[压测] {args.concurrency} 个 worker 已启动", flush=True)

    interrupted, drained = wait_for_workers(
        workers, stop_event, started_monotonic, args.duration_s, sequencer, collector
    )
    finished_epoch_s = time.time()

    # 结束哨兵：worker 全部结束后放入，收集线程读到后退出
    results_queue.put(None)
    collector.join(timeout=COLLECTOR_JOIN_TIMEOUT_S)

    records = sorted(collector.snapshot(), key=lambda record: record.seq)
    issued_requests = sequencer.issued()
    run_info = {
        "started_at": format_beijing(started_epoch_s),
        "started_epoch_s": round(started_epoch_s, 3),
        "finished_at": format_beijing(finished_epoch_s),
        "finished_epoch_s": round(finished_epoch_s, 3),
        "wall_seconds": round(finished_epoch_s - started_epoch_s, 3),
        "interrupted": interrupted,
        "drained": drained,
        "issued_requests": issued_requests,
        "collected_requests": len(records),
        "uncollected_requests": max(0, issued_requests - len(records)),
    }
    summary = summarize_records(records)

    params = {
        "base_url": args.base_url,
        "model": args.model,
        "voice": args.voice,
        "concurrency": args.concurrency,
        "duration_s": args.duration_s,
        "long_chars": args.long_chars,
        "long_text_chars": template.long_text_chars,
        "short_ratio": args.short_ratio,
        "short_chars_range": [SHORT_TEXT_MIN_CHARS, SHORT_TEXT_MAX_CHARS],
        "request_timeout_s": args.request_timeout_s,
        "out": args.out,
        "use_env_proxy": args.use_env_proxy,
    }
    report = {
        "script": "docs/research/sglang-omni-retract-recovery/stress_client.py",
        "generated_at": format_beijing(finished_epoch_s),
        "argv": sys.argv,
        "params": params,
        "preflight": preflight,
        "run": run_info,
        "summary": summary,
        "requests": [asdict(record) for record in records],
    }

    write_report(report_path, report)
    print_summary(params, run_info, summary, report_path)
    return 130 if interrupted else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run_stress(args)
    except KeyboardInterrupt:
        print("\n[中断] 收到 Ctrl-C，压测被提前结束", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
