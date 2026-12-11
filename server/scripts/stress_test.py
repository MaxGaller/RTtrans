#!/usr/bin/env python3
"""M1 稳定性压测: 实时速率循环推流 N 分钟，同时读下行事件，输出延迟/RSS 统计。

用法: uv run python scripts/stress_test.py [--minutes 10]
验收（§5.5）: 零崩溃、服务器 RSS 无增长、译文延迟平稳。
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

ROOT = Path(__file__).resolve().parents[1]


def rss_mb(pid: int) -> float:
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
        return int(out) / 1024 if out else 0.0
    except Exception:
        return 0.0


def server_pids() -> tuple[int | None, int | None]:
    def pgrep(pat: str) -> int | None:
        out = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
        pids = [int(p) for p in out.stdout.split()]
        return pids[0] if pids else None

    return pgrep("uvicorn rttrans_server"), pgrep("mlx_lm.server")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=10)
    ap.add_argument("--uri", default="ws://127.0.0.1:8010/stream")
    args = ap.parse_args()

    cfg = json.loads((ROOT / "server_config.json").read_text())

    # 预转测试音频（日+英循环），每段语音后插 800ms 静音，让 VAD 正常关段
    for name in ("ja", "en"):
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-i", str(ROOT / f"tests/audio/{name}_test.wav"),
             "-f", "s16le", "-ac", "1", "-ar", "16000", f"/tmp/{name}_stress.pcm"],
            check=True,
        )
    chunks: list[bytes] = []
    silence = b"\x00\x00" * 320 * 8  # 800ms 静音 @16k s16le
    for name in ("ja", "en"):
        d = (Path("/tmp") / f"{name}_stress.pcm").read_bytes()
        frames = [d[i : i + 3200] for i in range(0, len(d) - 3200, 3200)]
        chunks += frames + [silence] * 8  # 段间静音
    total_audio = len(chunks) * 0.1
    print(f"素材: {len(chunks)} 帧 = {total_audio:.1f}s/轮（日+英分段+间隔）")

    ws = await websockets.connect(args.uri, max_size=None)
    await ws.send(json.dumps({
        "type": "hello", "token": cfg["token"],
        "session": {"source_lang": "auto", "target_lang": "zh",
                    "llm_profile": "fast", "audio_format": "pcm16", "glossary": []},
    }))
    await ws.recv()
    print("已连接")

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    stats = {"finals": 0, "partials": 0, "trans_done": 0,
             "lat_sum": 0, "lat_max": 0, "errors": 0, "frames_in": 0,
             "lat_list": []}

    async def reader():
        """直接 await recv()——绝不用 wait_for 轮询（超时取消会破坏
        websockets 内部状态 → recv 挂死 → 服务端 emit 背压卡死）。
        退出靠主动 close() 触发 ConnectionClosed。"""
        try:
            while True:
                raw = await ws.recv()
                if isinstance(raw, bytes):
                    continue
                ev = json.loads(raw)
                t = ev.get("type")
                if t == "asr_final":
                    stats["finals"] += 1
                elif t == "asr_partial":
                    stats["partials"] += 1
                elif t == "translation" and ev.get("done"):
                    stats["trans_done"] += 1
                    lat = ev.get("latency_ms") or 0
                    stats["lat_sum"] += lat
                    stats["lat_max"] = max(stats["lat_max"], lat)
                    stats["lat_list"].append(lat)
                elif t == "error":
                    stats["errors"] += 1
                    print("  [error]", ev.get("code"), ev.get("msg", "")[:80])
        except websockets.ConnectionClosed as e:
            print("连接关闭:", e)
            stop.set()

    reader_task = asyncio.create_task(reader())

    uv_pid, mlm_pid0 = server_pids()
    rss0_u = rss_mb(uv_pid) if uv_pid else 0
    rss0_m = rss_mb(mlm_pid0) if mlm_pid0 else 0
    print(f"RSS 起始: server={rss0_u:.0f}MB mlx_lm={rss0_m:.0f}MB")

    t0 = time.monotonic()
    deadline = t0 + args.minutes * 60
    seq = 0
    next_report = t0 + 60
    try:
        while time.monotonic() < deadline and not stop.is_set():
            for c in chunks:
                if time.monotonic() >= deadline or stop.is_set():
                    break
                seq += 1
                stats["frames_in"] += 1
                await ws.send(struct.pack(">I", seq) + c)
                # 实时节拍（累进调度防漂移）
                target = t0 + seq * 0.1
                ahead = target - time.monotonic()
                if ahead > 0:
                    await asyncio.sleep(min(ahead, 0.5))
            if time.monotonic() >= next_report:
                el = time.monotonic() - t0
                _, mlm_now = server_pids()
                avg = stats["lat_sum"] / stats["trans_done"] if stats["trans_done"] else 0
                print(
                    f"[{el/60:.1f}min] frames={stats['frames_in']} "
                    f"partials={stats['partials']} finals={stats['finals']} "
                    f"译完={stats['trans_done']} 平均延迟={avg:.0f}ms "
                    f"最大={stats['lat_max']}ms errors={stats['errors']} "
                    f"RSS: server={rss_mb(uv_pid):.0f}MB mlx_lm={rss_mb(mlm_now):.0f}MB"
                )
                next_report += 60
    finally:
        try:
            await ws.send(json.dumps({"type": "control", "action": "flush"}))
        except Exception:
            pass
        # 等 flush 的尾部译文排空（reader 持续消费，不 cancel）
        await asyncio.sleep(10)
        stop.set()
        await ws.close()  # 触发 reader 的 ConnectionClosed，自然退出
        try:
            await asyncio.wait_for(reader_task, timeout=3)
        except (asyncio.TimeoutError, websockets.ConnectionClosed):
            reader_task.cancel()

    el = time.monotonic() - t0
    _, mlm_end = server_pids()
    lats = sorted(stats["lat_list"])
    n = len(lats)
    p90 = lats[max(0, int(n * 0.9) - 1)] if n else 0
    avg = stats["lat_sum"] / stats["trans_done"] if stats["trans_done"] else 0
    print(f"\n== 结果: {el/60:.1f}min 推流 {stats['frames_in']/10:.0f}s 音频")
    print(f"   finals={stats['finals']} 译完={stats['trans_done']} "
          f"译延迟 p50={lats[n//2] if n else 0:.0f}ms p90={p90:.0f}ms "
          f"最大={stats['lat_max']}ms errors={stats['errors']}")
    print(f"   RSS 变化: server {rss0_u:.0f}→{rss_mb(uv_pid):.0f}MB "
          f"mlx_lm {rss0_m:.0f}→{rss_mb(mlm_end):.0f}MB")
    if not stop.is_set():
        print("== PASS: 全程无崩溃")
    else:
        print("== 提前终止（见上方原因）")


if __name__ == "__main__":
    asyncio.run(main())
