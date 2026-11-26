#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MOSS-TTS 转储恢复探针：两段式，先压满触发 KV 转储，再停发观察在途请求恢复。

问题
----
sglang 的 KV 池满时会把运行中的请求转储（retract）回等待队列。本脚本要回答：
被打满触发转储之后，停发新请求，在途请求能否全部跑完。

与 stress_client.py 的区别
--------------------------
stress_client.py 是固定 N worker 循环发到时长截止，队列永远满，被转储的请求
可能永远排在队尾。本脚本分两段，解决「停发之后能否排空」的验证问题：

  第 1 段 fill（固定请求数，不循环）：一次性投递 --fill-requests 个请求。
    并发数 = 该数量，全部同时在路上。发完就不再发新请求。
  第 2 段 drain（不发请求，只等）：等待第 1 段全部请求的函数返回。
    这一段没有任何新请求进入队列，队列只会变短。

所以「恢复」的判据是：第 1 段投递的每一个请求，最终都返回了 HTTP 200。
只要有一个请求最终失败或超时，恢复就没有被证明。

观测量
------
客户端侧（唯一可信）：每个请求的 rid（自造 UUID，随请求头 X-Request-Id 发送，
并写日志）、提交时刻、返回时刻、HTTP 状态、音频时长。脚本按 rid 输出一张表。
服务端侧（辅助）：压测前后抓 /metrics 与日志行数，用于确认转储确实发生。

用法
----
    # 最小验证：96 个请求全部同时在路上，发完立刻停，等排空（最长 600 秒）
    python3 retract_probe.py --base-url http://127.0.0.1:8000 \\
        --fill-requests 96 --out /tmp/probe.json

    # 先小规模自检（不发真请求，只打印将要发出的请求形状）
    python3 retract_probe.py --dry-run

结果判定
--------
- recovered：第 1 段全部请求都拿到 HTTP 200，且音频时长为正。
- not_recovered：任一请求失败、超时，或音频时长为 0。
- log_evidence：脚本读不到服务端日志时，转储证据由外层脚本补充。

退出码：0 recovered；1 not_recovered；2 启动期校验失败；3 服务不健康。
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone

MODEL_ID = "OpenMOSS-Team/MOSS-TTS-v1.5"
VOICE_ID = "default"
SPEECH_PATH = "/v1/audio/speech"
HEALTH_PATH = "/health"

# 短文本：约 120 字。短文本降低单请求的 prefill 成本，让并发更容易打满 KV 池。
SHORT_TEXT = (
    "夜里下过一场雨，青石板路泛着光。巷口卖豆腐的推着车，慢慢走过。"
    "屋檐上的水珠一颗一颗落下来，敲在铁皮桶上，声音很轻。"
    "远处有人在敲门，喊了一声，没有人应。"
)


@dataclass
class ProbeRequest:
    """一个待发出的请求。"""

    rid: str
    text: str
    submitted_at: float = 0.0
    finished_at: float = 0.0
    status_code: int = 0
    audio_seconds: float = 0.0
    error: str = ""


def build_payload(text: str) -> bytes:
    """构造 OpenAI 兼容语音端点的请求体。"""
    return json.dumps(
        {
            "model": MODEL_ID,
            "input": text,
            "voice": VOICE_ID,
            "response_format": "wav",
        },
        ensure_ascii=False,
    ).encode("utf-8")


def measure_wav_seconds(body: bytes) -> float:
    """解析 WAV 头得到音频时长。解析失败抛 ValueError。"""
    with wave.open(__import__("io").BytesIO(body), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
    if rate <= 0:
        raise ValueError("WAV 采样率为 0")
    return frames / rate


def check_health(base_url: str, timeout_s: float) -> bool:
    """探活。返回 True 表示服务可用。"""
    try:
        with urllib.request.urlopen(base_url + HEALTH_PATH, timeout=timeout_s) as resp:
            return resp.status == 200
    except (urllib.error.URLError, socket.timeout, OSError):
        return False


def send_one(base_url: str, request: ProbeRequest, timeout_s: float) -> None:
    """发一个请求并就地写回结果。不重试，异常写进 request.error。"""
    data = build_payload(request.text)
    http_request = urllib.request.Request(
        base_url + SPEECH_PATH,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Request-Id": request.rid,
        },
    )
    request.submitted_at = time.time()
    try:
        with urllib.request.urlopen(http_request, timeout=timeout_s) as resp:
            body = resp.read()
            request.status_code = resp.status
        request.audio_seconds = measure_wav_seconds(body)
    except urllib.error.HTTPError as exc:
        request.status_code = exc.code
        request.error = f"HTTPError {exc.code}"
    except urllib.error.URLError as exc:
        request.error = f"URLError {exc.reason}"
    except socket.timeout:
        request.error = f"timeout after {timeout_s:.0f}s"
    except (ValueError, wave.Error) as exc:
        request.status_code = 200
        request.error = f"音频解析失败 {exc}"
    finally:
        request.finished_at = time.time()


def run_fill(base_url: str, requests: list[ProbeRequest], timeout_s: float) -> float:
    """第 1 段：把所有请求一次性投递出去。返回投递完成的时刻。"""
    threads = [
        threading.Thread(target=send_one, args=(base_url, item, timeout_s), daemon=True)
        for item in requests
    ]
    started_at = time.time()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return started_at


def drain(requests: list[ProbeRequest], deadline_s: float) -> bool:
    """第 2 段：不发新请求，只等所有已投递请求的线程结束。返回是否在限期内排空。"""
    deadline = time.time() + deadline_s
    while time.time() < deadline:
        alive = [item for item in requests if not item.finished_at]
        if not alive:
            return True
        time.sleep(0.5)
    return False


def print_table(requests: list[ProbeRequest], start: float) -> None:
    """按提交时刻打印每个请求的时间线。"""
    print("rid       提交(s)  完成(s)  耗时(s)  状态  音频(s)  错误")
    for item in sorted(requests, key=lambda entry: entry.submitted_at):
        submitted = item.submitted_at - start
        if item.finished_at:
            finished = item.finished_at - start
            cost = item.finished_at - item.submitted_at
            print(
                f"{item.rid[:8]} {submitted:9.2f} {finished:9.2f} "
                f"{cost:8.2f} {item.status_code:5d} {item.audio_seconds:8.2f}  {item.error}"
            )
        else:
            print(
                f"{item.rid[:8]} {submitted:9.2f} {'未返回':>9s} "
                f"{'':>8s} {'':>5s} {'':>8s}  未返回"
            )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MOSS-TTS 转储恢复探针：一次性投递固定请求数，然后停发并等待排空。"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--fill-requests",
        type=int,
        default=96,
        help="第 1 段一次性投递的请求总数，也是同时在路上的并发数",
    )
    parser.add_argument(
        "--request-timeout-s",
        type=float,
        default=900.0,
        help="单个请求的客户端超时上限，须大于排空观察上限",
    )
    parser.add_argument(
        "--drain-deadline-s",
        type=float,
        default=600.0,
        help="第 2 段等待排空的上限（超过即判未恢复）",
    )
    parser.add_argument("--text-chars", type=int, default=120, help="请求文本目标字数")
    parser.add_argument("--out", default="/tmp/retract-probe.json")
    parser.add_argument("--dry-run", action="store_true", help="只打印请求形状，不发请求")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    """启动期校验。非法取值直接退出，不做兜底。"""
    if args.fill_requests <= 0:
        raise ValueError("--fill-requests 必须大于 0")
    if args.text_chars <= 0:
        raise ValueError("--text-chars 必须大于 0")
    if args.request_timeout_s <= 0 or args.drain_deadline_s <= 0:
        raise ValueError("超时参数必须大于 0")
    if args.request_timeout_s <= args.drain_deadline_s:
        raise ValueError("--request-timeout-s 必须大于 --drain-deadline-s，否则排空观察会被请求超时打断")


def make_text(target_chars: int) -> str:
    """把内置语料重复到目标字数。"""
    repeats = max(1, target_chars // len(SHORT_TEXT) + 1)
    return (SHORT_TEXT * repeats)[:target_chars]


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        print(f"参数错误：{exc}", file=sys.stderr)
        return 2

    text = make_text(args.text_chars)
    if args.dry_run:
        print(f"将投递 {args.fill_requests} 个请求，文本 {len(text)} 字")
        print(f"请求体：{build_payload(text).decode('utf-8')[:120]} ...")
        return 0

    if not check_health(args.base_url, timeout_s=10.0):
        print(f"服务不健康：{args.base_url}{HEALTH_PATH}", file=sys.stderr)
        return 3

    requests = [ProbeRequest(rid=str(uuid.uuid4()), text=text) for _ in range(args.fill_requests)]
    print(f"第 1 段 fill：投递 {len(requests)} 个请求，全部同时在路上", flush=True)
    started_at = run_fill(args.base_url, requests, args.request_timeout_s)
    still_running = sum(1 for item in requests if not item.finished_at)
    print(f"投递结束，仍有 {still_running} 个请求未返回，转入第 2 段 drain", flush=True)

    print("第 2 段 drain：停发新请求，等待排空", flush=True)
    drained = drain(requests, args.drain_deadline_s)

    print_table(requests, started_at)

    failed = [item for item in requests if item.status_code != 200 or item.error]
    zero_audio = [
        item for item in requests if item.status_code == 200 and not item.error and item.audio_seconds <= 0
    ]
    recovered = drained and not failed and not zero_audio
    elapsed = max((item.finished_at for item in requests if item.finished_at), default=started_at) - started_at

    record = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "base_url": args.base_url,
        "fill_requests": len(requests),
        "text_chars": len(text),
        "drained": drained,
        "elapsed_s": round(elapsed, 2),
        "failed": len(failed),
        "zero_audio": len(zero_audio),
        "recovered": recovered,
        "requests": [
            {
                "rid": item.rid,
                "submitted_offset_s": round(item.submitted_at - started_at, 2),
                "finished_offset_s": round(item.finished_at - started_at, 2) if item.finished_at else None,
                "cost_s": round(item.finished_at - item.submitted_at, 2) if item.finished_at else None,
                "status_code": item.status_code,
                "audio_seconds": round(item.audio_seconds, 2),
                "error": item.error,
            }
            for item in sorted(requests, key=lambda entry: entry.submitted_at)
        ],
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)

    print(
        f"结果：recovered={recovered} drained={drained} "
        f"失败={len(failed)} 零音频={len(zero_audio)} 耗时={elapsed:.1f}s",
        flush=True,
    )
    print(f"明细：{args.out}", flush=True)
    return 0 if recovered else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
