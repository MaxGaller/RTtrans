#!/usr/bin/env python3
"""M1 验收测试客户端: 模拟客户端把音频推给服务器，打印流式字幕事件。

源模式:
  file <wav/mp3/...>   文件音频（ffmpeg 转 16k mono 后按实时速率推流）
  say <text>           macOS TTS（say -v Kyoko）边生成边推流（日语测试）
  mic                  麦克风实时推流

用法:
  uv run python scripts/test_client.py file test.wav [--lang auto] [--target zh]
  uv run python scripts/test_client.py say "今夜は月が綺麗ですね。明日も晴れるといいですね。"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import websockets

FRAME_MS = 100
SAMPLES_PER_FRAME = 160  # 16k * 100ms / 1000
SEQ = 0


def next_seq() -> bytes:
    global SEQ
    SEQ = (SEQ + 1) & 0xFFFFFFFF
    return struct.pack(">I", SEQ)


async def connect_and_hello(uri: str, token: str, args) -> websockets.WebSocketClientProtocol:
    ws = await websockets.connect(uri, max_size=None)
    hello = {
        "type": "hello",
        "token": token,
        "session": {
            "source_lang": args.lang,
            "target_lang": args.target,
            "llm_profile": args.profile,
            "audio_format": "pcm16",
            "glossary": [{"src": "月", "dst": "月亮"}] if args.glossary else [],
        },
    }
    await ws.send(json.dumps(hello, ensure_ascii=False))
    ack = json.loads(await ws.recv())
    print(f"← hello_ack: {ack}")
    return ws


async def printer(ws: websockets.WebSocketClientProtocol, stop: asyncio.Event):
    """下行事件打印（直到 stop 或连接关闭）。"""
    latencies: list[int] = []
    try:
        # 直接 await recv()——不用 wait_for 轮询（取消 recv 会破坏 websockets
        # 内部状态导致挂死）。stop 由主流程 close() 连接触发 ConnectionClosed。
        while not stop.is_set():
            raw = await ws.recv()
            if isinstance(raw, bytes):
                continue
            ev = json.loads(raw)
            t = ev.get("type")
            if t == "asr_partial":
                print(f"\r[partial #{ev['seg_id']}] {ev['text']}", end="", flush=True)
            elif t == "asr_final":
                print(
                    f"\n[final   #{ev['seg_id']}] ({ev.get('lang')}) {ev['text'] or '∅'}"
                )
            elif t == "translation":
                if ev.get("delta"):
                    print(f"\r[trans   #{ev['seg_id']}] {ev['delta']}", end="", flush=True)
                if ev.get("done"):
                    lat = ev.get("latency_ms")
                    if lat is not None:
                        latencies.append(lat)
                    print(f"\n[译完    #{ev['seg_id']}] {ev['text']}  ({lat}ms)")
            elif t == "status":
                print(f"\n[status] {ev.get('state')} {ev.get('detail') or ''}")
            elif t == "error":
                print(f"\n[ERROR] {ev.get('code')}: {ev.get('msg')}", file=sys.stderr)
    except websockets.ConnectionClosed:
        print("\n[连接关闭]")
    finally:
        if latencies:
            latencies.sort()
            p90 = latencies[int(len(latencies) * 0.9) - 1 if len(latencies) > 1 else 0]
            print(f"\n== 翻译延迟: n={len(latencies)}, p50={latencies[len(latencies)//2]}ms, p90={p90}ms")


async def stream_audio(ws, gen_frames, stop: asyncio.Event):
    """按实时节奏推 100ms PCM16 帧。"""
    t0 = time.monotonic()
    sent = 0
    try:
        for chunk in gen_frames:  # bytes of pcm16 mono 16k, 100ms
            if stop.is_set():
                return
            await ws.send(next_seq() + chunk)
            sent += 1
            # 实时节拍
            target = t0 + sent * FRAME_MS / 1000
            ahead = target - time.monotonic()
            if ahead > 0:
                await asyncio.sleep(ahead)
    except websockets.ConnectionClosed:
        pass
    finally:
        print(f"\n== 已发送 {sent} 帧 ({sent * FRAME_MS / 1000:.1f}s 音频)")


def frames_from_file(path: Path, ffmpeg: str):
    """ffmpeg 解码任意音频 → pcm16 mono 16k 生成器。"""
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        while True:
            # 管道 read 是"至多 N 字节"——必须填满整帧，否则 pacing 失真
            buf = proc.stdout.read(SAMPLES_PER_FRAME * 2)
            while buf and len(buf) < SAMPLES_PER_FRAME * 2:
                more = proc.stdout.read(SAMPLES_PER_FRAME * 2 - len(buf))
                if not more:
                    break
                buf += more
            if not buf:
                break
            yield buf
    finally:
        # 消费端提前退出时优雅终止 ffmpeg，避免 Broken pipe 噪音
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()


def frames_from_say(text: str, voice: str):
    """say TTS → AIFF 管道实时读（-o - 输出 AIFF 容器，需 ffmpeg 转裸 PCM）。"""
    cmd = ["say", "-v", voice, "--data-format=LEI16@16000", "-o", "-", text]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    conv = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "-",
         "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", "-"],
        stdin=proc.stdout, stdout=subprocess.PIPE,
    )
    try:
        while True:
            buf = conv.stdout.read(SAMPLES_PER_FRAME * 2)
            while buf and len(buf) < SAMPLES_PER_FRAME * 2:
                more = conv.stdout.read(SAMPLES_PER_FRAME * 2 - len(buf))
                if not more:
                    break
                buf += more
            if not buf:
                break
            yield buf
    finally:
        for p in (conv, proc):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    p.kill()


def _mic_cmd() -> list[str]:
    """麦克风抓音命令：优先 sox，缺失时回退 ffmpeg(avfoundation)。"""
    import shutil

    if shutil.which("sox"):
        return ["sox", "-d", "-t", "s16", "-r", "16000", "-c", "1", "-"]
    if shutil.which("ffmpeg"):
        # :0 = 默认麦克风（avfoundation 输入设备号，`ffmpeg -f avfoundation -list_devices -i ""` 可查）
        # volume=32dB：蓝牙耳麦默认输入音量常极低，抬高增益保证 VAD 能起
        return ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-i", ":0",
                "-af", "volume=32dB",
                "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    raise SystemExit(
        "麦克风抓音需要 sox 或 ffmpeg（brew install sox / brew install ffmpeg）"
    )


def frames_from_mic():
    """麦克风 16k 推流（sox rec / ffmpeg avfoundation）。"""
    proc = subprocess.Popen(_mic_cmd(), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    try:
        while True:
            buf = proc.stdout.read(SAMPLES_PER_FRAME * 2)
            while buf and len(buf) < SAMPLES_PER_FRAME * 2:
                more = proc.stdout.read(SAMPLES_PER_FRAME * 2 - len(buf))
                if not more:
                    break
                buf += more
            if not buf:
                break
            yield buf
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()


def frames_from_system(device: str):
    """系统音频推流：BlackHole 回环（前提：BlackHole 已安装且
    系统输出已切到它；听声需开多输出或用系统设置切回）。

    -i :device 抓该输入设备的原始输出镜像。
    """
    import shutil

    if not shutil.which("ffmpeg"):
        raise SystemExit("sys 模式需要 ffmpeg（brew install ffmpeg）")
    cmd = ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-i", f":{device}",
           "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    try:
        while True:
            buf = proc.stdout.read(SAMPLES_PER_FRAME * 2)
            while buf and len(buf) < SAMPLES_PER_FRAME * 2:
                more = proc.stdout.read(SAMPLES_PER_FRAME * 2 - len(buf))
                if not more:
                    break
                buf += more
            if not buf:
                break
            yield buf
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()


def list_audio_inputs() -> None:
    """列出 avfoundation 可用输入设备（帮用户找 BlackHole 编号）。"""
    subprocess.run(["ffmpeg", "-f", "avfoundation", "-list_devices",
                    "true", "-i", ""], capture_output=True)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["file", "say", "mic", "sys"])
    ap.add_argument("source", nargs="?", default="",
                    help="文件路径 / TTS 文本 / avfoundation 设备号(sys, 缺省 1)")
    ap.add_argument("--uri", default="ws://127.0.0.1:8010/stream")
    ap.add_argument("--token", default="", help="缺省时自动读 server_config.json")
    ap.add_argument("--lang", default="auto")
    ap.add_argument("--target", default="zh")
    ap.add_argument("--profile", default="fast")
    ap.add_argument("--voice", default="Kyoko")
    ap.add_argument("--glossary", action="store_true")
    args = ap.parse_args()

    if not args.token:
        cfgp = Path(__file__).resolve().parents[1] / "server_config.json"
        if cfgp.exists():
            args.token = json.loads(cfgp.read_text()).get("token", "")

    ws = await connect_and_hello(args.uri, args.token, args)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    print_task = asyncio.create_task(printer(ws, stop))

    if args.mode == "file":
        gen = frames_from_file(Path(args.source), "ffmpeg")
    elif args.mode == "say":
        gen = frames_from_say(args.source, args.voice)
    elif args.mode == "sys":
        device = args.source or "1"
        gen = frames_from_system(device)
    else:
        gen = frames_from_mic()

    await stream_audio(ws, gen, stop)
    # 发完音频: 主动 flush（切段出 final+译文），再等下行排空
    try:
        await ws.send(json.dumps({"type": "control", "action": "flush"}))
    except websockets.ConnectionClosed:
        pass
    await asyncio.sleep(12)  # 等 final ASR（整段重解）+ 翻译流完成
    stop.set()
    print_task.cancel()
    await ws.close()


if __name__ == "__main__":
    asyncio.run(main())
