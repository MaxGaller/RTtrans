"""文件源测试模式: 跳过设备捕获，读音频文件按实时节奏喂 WS。

用途: 无回环设备的机器（如本机无 BlackHole 的 macOS）上验证全链路，
以及 Windows 上不做设备配置的冒烟测试。
"""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

FRAME_BYTES = 3200  # 1600 samples * 2B


class FileCapture:
    """ffmpeg 解码任意音频 → 100ms PCM16 帧，按实时节奏回调。"""

    def __init__(self, path: Path, speed: float = 1.0) -> None:
        self.path = path
        self.speed = speed
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None
        self.on_ended = None   # 推完回调（asyncio 线程）: 客户端借此发 control:flush

    def start(self, on_frame) -> None:
        async def _run():
            proc = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(self.path),
                 "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", "-"],
                stdout=subprocess.PIPE,
            )
            interval = 0.1 / self.speed
            loop = asyncio.get_running_loop()
            import time
            t0 = time.monotonic()
            sent = 0
            try:
                while not self._stop.is_set():
                    buf = await loop.run_in_executor(None, proc.stdout.read, FRAME_BYTES)
                    while buf and len(buf) < FRAME_BYTES:
                        more = await loop.run_in_executor(
                            None, proc.stdout.read, FRAME_BYTES - len(buf))
                        if not more:
                            break
                        buf += more
                    if not buf:
                        break
                    on_frame(buf)
                    sent += 1
                    target = t0 + sent * interval
                    ahead = target - time.monotonic()
                    if ahead > 0:
                        await asyncio.sleep(ahead)
                # 文件推完: 通知客户端切段（VAD 需要 600ms 静音或 flush 才出 final）
                if self.on_ended:
                    await self.on_ended()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()

        self._task = asyncio.get_running_loop().create_task(_run(), name="file-capture")

    def stop(self) -> None:
        self._stop.set()
