"""WebSocket 会话: hello 握手、音频发送、事件分发、断线重连。

压测教训（server/docs/M1-压测问题清单.md 根因 1）:
  reader 必须直接 ``await ws.recv()``，禁止 ``wait_for(recv, timeout)`` 轮询 ——
  取消 recv 会破坏 websockets 内部状态导致永久挂起。退出靠 close() 触发
  ConnectionClosed。
"""
from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
from typing import Awaitable, Callable

import websockets

log = logging.getLogger("pymvp.ws")

FRAME_MS = 100
SAMPLES_PER_FRAME = 160          # 16k * 100ms


class WsClient:
    """与推理服务器的单条 WS 会话（active 角色）。"""

    def __init__(
        self,
        uri: str,
        token: str,
        session_cfg: dict,
        on_event: Callable[[dict], Awaitable[None]],
    ) -> None:
        self.uri = uri
        self.token = token
        self.session_cfg = session_cfg
        self.on_event = on_event
        self.ws: websockets.WebSocketClientProtocol | None = None
        self._seq = 0
        self._audio_q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=400)
        self._tasks: list[asyncio.Task] = []
        self.connected = asyncio.Event()
        self.closed = False
        # 统计
        self.frames_sent = 0
        self.frames_dropped = 0

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        self._tasks = [
            asyncio.create_task(self._run(), name="ws-run"),
            asyncio.create_task(self._audio_sender(), name="audio-sender"),
        ]

    async def stop(self) -> None:
        self.closed = True
        # 唤醒 sender 退出
        try:
            self._audio_q.put_nowait(None)
        except asyncio.QueueFull:
            pass
        if self.ws:
            await self.ws.close()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    async def send_control(self, obj: dict) -> None:
        if self.ws:
            try:
                await self.ws.send(json.dumps(obj, ensure_ascii=False))
            except websockets.ConnectionClosed:
                pass

    # ------------------------------------------------------------------ audio in

    def feed_pcm(self, pcm16: bytes) -> None:
        """音频线程调用: 100ms PCM16 mono 16k 帧入队（非阻塞，满了丢弃最旧）。"""
        if self.closed:
            return
        try:
            self._audio_q.put_nowait(pcm16)
        except asyncio.QueueFull:
            # 队列满 = 网络/事件循环卡了 >40s，丢最旧保实时
            try:
                self._audio_q.get_nowait()
                self.frames_dropped += 1
                self._audio_q.put_nowait(pcm16)
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass

    async def _audio_sender(self) -> None:
        """按实时节奏发帧（协议要求: 不要囤积突发）。"""
        t0 = time.monotonic()
        sent = 0
        while True:
            pcm = await self._audio_q.get()
            if pcm is None or self.closed:
                return
            # 重连后连接刚建立: 重置节拍基点，避免瞬间追赶
            if sent == 0:
                t0 = time.monotonic()
            self._seq = (self._seq + 1) & 0xFFFFFFFF
            try:
                await self.ws.send(struct.pack(">I", self._seq) + pcm)
            except (websockets.ConnectionClosed, AttributeError):
                # 未连接: 丢帧保实时（音频晚到没有价值）
                continue
            sent += 1
            self.frames_sent = sent
            target = t0 + sent * FRAME_MS / 1000
            ahead = target - time.monotonic()
            if ahead > 0:
                await asyncio.sleep(ahead)

    # ------------------------------------------------------------------ run / reconnect

    async def _run(self) -> None:
        backoff = 1.0
        while not self.closed:
            try:
                async with websockets.connect(self.uri, max_size=None) as ws:
                    self.ws = ws
                    await self._hello(ws)
                    backoff = 1.0
                    log.info("connected: %s", self.uri)
                    # reader: 直接 await recv()（见模块 docstring 的压测教训）
                    while True:
                        raw = await ws.recv()
                        if isinstance(raw, bytes):
                            continue
                        ev = json.loads(raw)
                        if ev.get("type") == "error":
                            log.error("server error: %s %s", ev.get("code"), ev.get("msg"))
                            if ev.get("code") in ("auth_failed", "audio_busy", "not_ready"):
                                # 这些错误重连也不会好: 停止重连，让 UI 提示
                                self.closed = True
                        await self.on_event(ev)
            except (websockets.ConnectionClosed, OSError, asyncio.CancelledError) as e:
                if isinstance(e, asyncio.CancelledError) or self.closed:
                    return
                log.warning("connection lost (%s), reconnect in %.1fs", e, backoff)
                self.connected.clear()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
            finally:
                self.ws = None
                self.connected.clear()

    async def _hello(self, ws) -> None:
        hello = {"type": "hello", "token": self.token, "session": self.session_cfg}
        await ws.send(json.dumps(hello, ensure_ascii=False))
        ack = json.loads(await ws.recv())
        if ack.get("type") == "error":
            raise ConnectionError(f"handshake rejected: {ack.get('code')} {ack.get('msg')}")
        if ack.get("type") != "hello_ack":
            raise ConnectionError(f"unexpected first message: {ack}")
        log.info("hello_ack: server=%s mt=%s profile=%s role=%s",
                 ack.get("server"), ack.get("mt_model"), ack.get("mt_profile"), ack.get("role"))
        self.connected.set()
