"""RTtrans M2 MVP 客户端入口。

线程模型（PyQt 硬要求: Qt 对象只在其创建线程操作）:
- 主线程: Qt 事件循环 + 悬浮窗 + QTimer 刷新（读 store 快照）;
- 后台线程: asyncio loop（WS 收发 + 音频发送队列）;
- 音频回调线程: capture 设备回调 → ws.feed_pcm()（put_nowait，无锁单操作）。

事件从 asyncio 线程进入 store（纯 Python 对象，QTimer 读时持 GIL，MVP 可接受）;
UI 每 100ms 从 store.render() 取快照刷新。

用法:
  uv run pymvp                        # 默认: WASAPI loopback（Win）/ 默认输入设备
  uv run pymvp --list-devices         # 列出音频设备
  uv run pymvp --device 2             # 指定设备索引
  uv run pymvp --uri ws://192.168.x.x:8010/stream --token XXX
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import threading
from pathlib import Path

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from .capture import create_capture, list_devices
from .overlay import SubtitleOverlay
from .subtitle_store import SubtitleStore
from .ws_client import WsClient

log = logging.getLogger("pymvp")


def find_server_token() -> str:
    """优先用本仓库 server_config.json 的 token（一体式调试）。

    server_root = 仓库根/server（本文件在 clients/pymvp/src/pymvp/ 下，上 4 级到仓库根）。
    """
    repo = Path(__file__).resolve().parents[4]
    for p in (repo / "server", repo, Path.home()):
        cfg = p / "server_config.json"
        if cfg.exists():
            try:
                return json.loads(cfg.read_text()).get("token", "")
            except Exception:  # noqa: BLE001
                pass
    return ""


class App:
    def __init__(self, args) -> None:
        self.args = args
        self.store = SubtitleStore()
        self.overlay: SubtitleOverlay | None = None
        self.ws: WsClient | None = None
        self.capture = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._status_text = "连接中…"
        self._store_lock = threading.Lock()
        self._snap_src = ""
        self._snap_dst = ""
        self._snap_status = "连接中…"

    # ------------------------------------------------------------------ asyncio side

    async def run_async(self) -> None:
        session_cfg = {
            "source_lang": self.args.source_lang,
            "target_lang": self.args.target_lang,
            "llm_profile": self.args.profile,
            "audio_format": "pcm16",
            "glossary": [],
        }
        self.ws = WsClient(self.args.uri, self.args.token, session_cfg, self._on_event)
        await self.ws.start()

        # 捕获在 asyncio 线程启动（回调线程由驱动库创建）
        if self.args.file:
            from .file_capture import FileCapture
            self.capture = FileCapture(Path(self.args.file).expanduser(), speed=self.args.speed)
            self.capture.on_ended = self._on_source_ended
        else:
            self.capture = create_capture(self.args.capture, self.args.device)
        self.capture.start(self.on_audio_frame)

        while True:
            await asyncio.sleep(3600)

    async def _on_event(self, ev: dict) -> None:
        """asyncio 线程: 更新 store 与状态。"""
        t = ev.get("type")
        if t == "asr_partial":
            self.store.on_partial(ev["seg_id"], ev["text"])
        elif t == "asr_final":
            self.store.on_final(ev["seg_id"], ev.get("text", ""))
        elif t == "translation":
            self.store.on_translation(
                ev["seg_id"], ev["seq"], ev.get("delta"),
                ev.get("text"), ev.get("done", False),
            )
        elif t == "status":
            st = ev.get("state", "")
            if st == "reset":
                self.store.on_reset()
            self._status_text = st
        elif t == "error":
            self._status_text = f"错误: {ev.get('code')}"
        with self._store_lock:
            self._snap_src, self._snap_dst = self.store.render()
            conn = "已连接" if (self.ws and self.ws.connected.is_set()) else "未连接"
            self._snap_status = f"{conn} · {self._status_text}" if self.args.show_status else ""

    def on_audio_frame(self, pcm16: bytes) -> None:
        """音频回调线程 → WS 发送队列。"""
        if self.ws:
            self.ws.feed_pcm(pcm16)

    async def _on_source_ended(self) -> None:
        """文件源推完: 手动切段，让悬挂段出 final + 译文（设备源靠 VAD 静音）。"""
        if self.ws:
            await self.ws.send_control({"type": "control", "action": "flush"})
            log.info("source ended, flush sent")

    # ------------------------------------------------------------------ qt side

    def _refresh_ui(self) -> None:
        """Qt 线程定时器: 取快照刷新字幕。"""
        with self._store_lock:
            src, dst, status = self._snap_src, self._snap_dst, self._snap_status
        self.overlay.set_text(src, dst, status)

    def run(self) -> None:
        app = QApplication(sys.argv)
        self.overlay = SubtitleOverlay()
        self.overlay.show()
        self.overlay.set_text("RTtrans 启动中…", "", "")

        timer = QTimer()
        timer.timeout.connect(self._refresh_ui)
        timer.start(100)

        self._loop = asyncio.new_event_loop()

        def _loop_main() -> None:
            asyncio.set_event_loop(self._loop)
            try:
                self._loop.run_until_complete(self.run_async())
            except (RuntimeError, asyncio.CancelledError):
                pass  # 退出时 stop() 打断
            except Exception:  # noqa: BLE001
                log.exception("asyncio loop crashed")

        threading.Thread(target=_loop_main, name="asyncio", daemon=True).start()

        try:
            app.exec()
        finally:
            if self.capture:
                self.capture.stop()
            if self.ws and self._loop.is_running():
                fut = asyncio.run_coroutine_threadsafe(self.ws.stop(), self._loop)
                try:
                    fut.result(timeout=3)
                except Exception:  # noqa: BLE001
                    pass
            self._loop.call_soon_threadsafe(self._loop.stop)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    ap = argparse.ArgumentParser(prog="pymvp")
    ap.add_argument("--uri", default="ws://127.0.0.1:8010/stream")
    ap.add_argument("--token", default="", help="缺省时自动读仓库 server_config.json")
    ap.add_argument("--source-lang", default="auto")
    ap.add_argument("--target-lang", default="zh")
    ap.add_argument("--profile", default="fast", choices=["fast", "quality"])
    ap.add_argument("--capture", default="auto", choices=["auto", "wasapi", "sounddevice"])
    ap.add_argument("--device", type=int, default=None, help="输入/回环设备索引")
    ap.add_argument("--file", default="", help="文件源测试模式（跳过设备捕获）")
    ap.add_argument("--speed", type=float, default=1.0, help="文件源播放倍速")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--show-status", action="store_true", help="字幕窗显示连接状态")
    args = ap.parse_args()

    if args.list_devices:
        for d in list_devices():
            print(f"[{d['index']:>2}] {'*' if d['default'] else ' '} "
                  f"{d['hostapi']:<12} {d['name']}")
        return

    if not args.token:
        args.token = find_server_token()
        if args.token:
            log.info("token auto-loaded from server_config.json")

    App(args).run()


if __name__ == "__main__":
    main()
