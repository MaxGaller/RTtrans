"""ASR 引擎：mlx-qwen3-asr 流式（partial）+ 离线两遍重解（final）。

线程模型（§5.4）: MLX 非线程安全 → 所有推理经单线程 executor 串行；
事件循环只做调度。partial 通道直接用库内 StreamingState（stable_text 单调，
不需要自造 LCS 对齐——审核意见 §一）。

幻觉/无意义段抑制（审核意见 §4.5 改法）: 不再猜"音乐段"，而是用定稿结果
本身的置信度特征过滤——空文本/过短纯标点直接不发 asr_final。
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .config import ASRConfig
from .protocol import lang_code

log = logging.getLogger("rttrans.asr")


@dataclass
class FinalResult:
    text: str
    lang: str          # ISO 短码
    elapsed_ms: int


class ASREngine:
    """持有 Session（模型常驻），所有调用串行于单工作线程。"""

    def __init__(self, model_path: Path, cfg: ASRConfig) -> None:
        self.cfg = cfg
        self.model_path = str(model_path)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
        self._session = None          # mlx_qwen3_asr.Session
        self._loop_lang: Optional[str] = None  # 检测后锁定的 canonical 名
        self.ready = asyncio.Event()
        # stable 前缀起点: 默认 2 chunks(2s) 后才有 stable_text，实测首 partial
        # 会缺段首字符；1 即 1s 后出 stable 且日英长音频验证单调无损
        self._unfixed_chunks = 1

    # ------------------------------------------------------------------ startup

    async def start(self) -> None:
        """在工作线程加载模型（Metal 缓冲常驻）。"""

        def _load():
            from mlx_qwen3_asr import Session

            sess = Session(self.model_path)
            return sess

        loop = asyncio.get_running_loop()
        self._session = await loop.run_in_executor(self._executor, _load)
        self.ready.set()
        log.info("ASR model loaded: %s", self.model_path)

    async def stop(self) -> None:
        self.ready.clear()
        await asyncio.to_thread(self._executor.shutdown, wait=True)

    # ------------------------------------------------------------------ streaming

    def _forced_lang(self) -> Optional[str]:
        """锁定语言 → canonical 名；auto 且未锁定 → None（模型自检）。"""
        if self._loop_lang:
            return self._loop_lang
        lang = (self.cfg.language or "auto").strip()
        if lang and lang.lower() != "auto":
            from mlx_qwen3_asr.tokenizer import canonicalize_language

            return canonicalize_language(lang)
        return None

    def lock_language(self, canonical_name: str) -> None:
        """首段检测出语言后锁定，防后续漂移。"""
        self._loop_lang = canonical_name
        log.info("ASR language locked: %s", canonical_name)

    async def new_stream(self, context: str = ""):
        """创建一个流式状态（每个语音段独立流）。"""
        session = self._session
        assert session is not None
        lang = self._forced_lang()

        def _init():
            return session.init_streaming(
                context=context or "",
                language=lang,
                chunk_size_sec=self.cfg.chunk_size_sec,
                max_context_sec=self.cfg.max_context_sec,
                unfixed_chunk_num=self._unfixed_chunks,
            )

        return await asyncio.to_thread(_init)  # init 极轻，可走公共线程池

    async def feed_stream(self, state, pcm: np.ndarray):
        """喂音频（在工作线程执行，可能触发一次窗口解码）。"""
        session = self._session
        assert session is not None
        loop = asyncio.get_running_loop()

        def _feed():
            return session.feed_audio(pcm=pcm, state=state)

        return await loop.run_in_executor(self._executor, _feed)

    async def finish_stream(self, state) -> tuple[str, str]:
        """结束流式，返回 (stable_text, canonical_lang)。"""
        session = self._session
        assert session is not None
        loop = asyncio.get_running_loop()

        def _finish():
            session.finish_streaming(state=state)
            return state.stable_text, state.language

        return await loop.run_in_executor(self._executor, _finish)

    # ------------------------------------------------------------------ final pass

    async def transcribe_final(self, pcm: np.ndarray, context: str = "") -> FinalResult:
        """定稿通道：整段离线重解（two-pass，审核意见 §五 livecaption 经验）。

        首段自动检测语言并在之后锁定。
        """
        import time

        session = self._session
        assert session is not None
        lang = self._forced_lang()
        t0 = time.perf_counter()

        def _run():
            return session.transcribe(
                pcm,
                context=context or "",
                language=lang,
                verbose=False,
            )

        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(self._executor, _run)
        elapsed = int((time.perf_counter() - t0) * 1000)

        detected = res.language or ""
        if self._loop_lang is None and detected and detected.lower() != "unknown":
            self.lock_language(detected)

        return FinalResult(
            text=res.text.strip(),
            lang=lang_code(detected) if detected else "unknown",
            elapsed_ms=elapsed,
        )

    # ------------------------------------------------------------------ misc

    async def rtf_probe(self, dur_sec: float, elapsed_ms: int) -> float:
        """由一次定稿耗时估算 RTF（信息展示用）。"""
        if dur_sec <= 0:
            return 0.0
        return round(elapsed_ms / 1000 / dur_sec, 3)
