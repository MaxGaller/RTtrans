"""会话管道：VAD → 流式 ASR（partial）→ 段关闭两遍定稿（final）→ 分句 → 流式翻译。

并发结构:
- 音频帧到达 → VAD（CPU，轻）→ 若开段则喂 MLX 流式（单线程 executor 串行）;
- 段关闭 → 定稿整句重解（两遍法）→ asr_final → 分句 → 翻译队列;
- 翻译 worker 消费队列，逐句流式下发 delta/done。
- 背压（审核意见 §4.1）: 不跳句。积压 ≥max_pending 发 status:lagging 降档告警;
  ≥drop_pending 丢弃整条未译队列并重置（宁可少一行，不可错位）。
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import numpy as np

from .asr import ASREngine
from .config import ServerConfig
from .glossary import Glossary
from .protocol import HelloSession, StatusEvent, lang_cn_name
from .segmenter import SentenceSegmenter
from .translate import MTTranslate
from .vad import VAD, SpeechSegment

log = logging.getLogger("rttrans.pipeline")


class Pipeline:
    """一个活跃会话的状态与任务。非活跃（只读）连接不创建。"""

    def __init__(
        self,
        cfg: ServerConfig,
        asr: ASREngine,
        mt: MTTranslate,
        session: HelloSession,
        emit,  # async emit(dict) — 由 main 提供的下行发送
        vad_model_path: Path,
    ) -> None:
        self.cfg = cfg
        self.asr = asr
        self.mt = mt
        self.sess = session
        self.emit = emit

        self.glossary = Glossary(
            [e for e in cfg.glossary]  # 配置常驻术语
        )
        self.glossary.update(session.glossary)

        self.vad = VAD(vad_model_path, cfg.vad)
        self.segmenter = SentenceSegmenter()

        self._stream_state = None          # mlx 流式状态（开段时创建）
        self._partial_last = ""            # 上次下发的 stable 前缀
        self._seg_id = 0                   # 当前段 id（协议 seg_id 单调）
        self._prev_finals: list[str] = []  # 最近 final 原文（ASR context 注入）
        self._ctx_pairs: list[tuple[str, str]] = []  # 翻译滑动上文（双语）
        self.background = cfg.translate.background_text
        self.target_lang = session.target_lang
        self.profile = session.llm_profile

        self._translate_q: asyncio.Queue = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._seq = 0
        self._audio_samples = 0            # 服务端样本时钟
        self._closed = False
        self._translating_lang = "auto"

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        self._worker = asyncio.create_task(self._translate_loop(), name="translate-worker")
        if not self.mt.ready.is_set():
            await self.emit(StatusEvent(state="llm_loading").model_dump())
        log.info("pipeline started")

    async def close(self) -> None:
        self._closed = True
        if self._worker:
            self._worker.cancel()
            try:
                await self._worker  # 等 worker 退出，避免 "Task destroyed" 警告
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._worker = None
        # 清空未消费队列（会话已结束，积压句无意义）
        dropped = 0
        while not self._translate_q.empty():
            try:
                self._translate_q.get_nowait()
                dropped += 1
            except asyncio.QueueEmpty:
                break
        if dropped:
            log.info("pipeline closed, dropped %d pending sentences", dropped)
        log.info("pipeline closed")

    # ------------------------------------------------------------------ audio in

    async def feed_audio(self, pcm: np.ndarray) -> list[dict]:
        """喂入一帧 16k mono float32；返回要下发的事件列表（段定稿等）。

        流式接线: VAD 判定 speaking → 创建 MLX 流并持续喂入（内嵌块解码）；
        partial 事件由 main 的周期任务读取 stable_text 下发（节流统一）。
        """
        events: list[dict] = []
        was_speaking = self.vad.speaking
        start_ms = int(self._audio_samples * 1000 / 16000)
        self._audio_samples += len(pcm)
        end_ms = int(self._audio_samples * 1000 / 16000)

        self.vad.feed(pcm, end_ms)

        if self.vad.speaking and not was_speaking:
            # 刚开段: 分配 seg_id，建流（context 注入最近 final + 热词）
            self._seg_id += 1
            context = " ".join(self._prev_finals[-self.cfg.asr.final_context_sentences :])
            if self.cfg.asr.context_hotwords:
                context = (self.cfg.asr.context_hotwords + " " + context).strip()
            self._stream_state = await self.asr.new_stream(context=context)
            self._partial_last = ""
            events.append({"type": "_internal_vad_open"})  # main 转成 status:speaking

        if self.vad.speaking and self._stream_state is not None:
            self._stream_state = await self.asr.feed_stream(self._stream_state, pcm)

        seg = self.vad.pop_segment()
        if seg is not None:
            events.extend(await self._finalize_segment(seg))
            events.append({"type": "_internal_vad_close"})  # main 转成 status:listening
        return events

    async def pump_partial(self) -> dict | None:
        """周期任务调用: 流式 stable 前缀有更新则返回 partial 事件。"""
        if self._stream_state is None:
            return None
        stable = self._stream_state.stable_text
        if stable and stable != self._partial_last:
            self._partial_last = stable
            return {
                "type": "asr_partial",
                "t": int(self._audio_samples * 1000 / 16000),
                "seg_id": self._seg_id,
                "text": stable,
            }
        return None

    # ------------------------------------------------------------------ final (two-pass)

    async def _finalize_segment(self, seg: SpeechSegment) -> list[dict]:
        self._seg_id = seg.seg_id
        dur_sec = len(seg.pcm) / 16000
        # 两遍定稿 context: 热词 + 最近 final 原文（专有名词一致性）
        context = " ".join(self._prev_finals[-self.cfg.asr.final_context_sentences :])
        if self.cfg.asr.context_hotwords:
            context = (self.cfg.asr.context_hotwords + " " + context).strip()

        # 1) 流式通道收尾（丢弃——定稿以两遍重解为准）
        if self._stream_state is not None:
            try:
                await self.asr.finish_stream(self._stream_state)
            except Exception:  # noqa: BLE001
                pass
            self._stream_state = None
        self._partial_last = ""

        # 2) 两遍定稿: 整段离线重解
        try:
            final = await self.asr.transcribe_final(seg.pcm, context=context)
        except Exception as e:  # noqa: BLE001
            log.exception("final ASR failed")
            return [
                {
                    "type": "error",
                    "code": "asr_failed",
                    "msg": str(e)[:200],
                }
            ]

        rtf = round(final.elapsed_ms / 1000 / max(dur_sec, 0.1), 3)
        text = final.text
        events: list[dict] = [
            {
                "type": "asr_final",
                "t": seg.end_ms,
                "seg_id": seg.seg_id,
                "lang": final.lang,
                "text": text,  # 空文本=清除该 seg 残影（幻觉/无意义段）
            }
        ]
        self._translating_lang = final.lang or self._translating_lang

        if not text or len(text.strip("。．，、！？!?. 　")) < 1:
            return events  # 无有效文本，不入翻译

        # 3) 分句 → 翻译队列
        self._prev_finals.append(text)
        for sent in self.segmenter.push(text):
            await self._translate_q.put(
                {
                    "text": sent,
                    "seg_id": seg.seg_id,
                    "t_in": time.monotonic(),
                    "src_lang": final.lang,
                }
            )
        await self._check_backpressure(events)
        return events

    # ------------------------------------------------------------------ flush / reset

    async def flush(self) -> list[dict]:
        """手动切段: 强制关闭当前段 + 清空分句残部 + 重置翻译上文。"""
        events: list[dict] = []
        if self._stream_state is not None:
            try:
                await self.asr.finish_stream(self._stream_state)
            except Exception:  # noqa: BLE001
                pass
            self._stream_state = None
        self._partial_last = ""
        seg = self.vad.force_flush()
        if seg is not None:
            events.extend(await self._finalize_segment(seg))
        for sent in self.segmenter.flush():
            await self._translate_q.put(
                {"text": sent, "seg_id": self._seg_id, "t_in": time.monotonic(),
                 "src_lang": self._translating_lang}
            )
        self._prev_finals.clear()
        self._ctx_pairs.clear()
        await self.emit(StatusEvent(state="reset").model_dump())
        return events

    # ------------------------------------------------------------------ backpressure

    def _pending_count(self) -> int:
        return self._translate_q.qsize() + (1 if self._worker_busy else 0)

    _worker_busy = False

    async def _check_backpressure(self, events: list[dict]) -> None:
        n = self._pending_count()
        cfg = self.cfg.translate
        if n >= cfg.drop_pending:
            # 丢整队 + 重对齐（审核意见 §4.1: 宁可少一行，不可错位）
            dropped = 0
            while not self._translate_q.empty():
                try:
                    self._translate_q.get_nowait()
                    dropped += 1
                except asyncio.QueueEmpty:
                    break
            log.warning("translate queue overflow: dropped %d sentences", dropped)
            events.append(
                StatusEvent(state="lagging", detail=f"dropped {dropped}", queue=0).model_dump()
            )
            self.segmenter.reset()
        elif n >= cfg.max_pending:
            events.append(
                StatusEvent(state="lagging", detail="queue backlog", queue=n).model_dump()
            )

    # ------------------------------------------------------------------ translate worker

    async def _translate_loop(self) -> None:
        while not self._closed:
            try:
                item = await self._translate_q.get()
            except asyncio.CancelledError:
                return
            self._worker_busy = True
            try:
                await self._translate_one(item)
            except asyncio.CancelledError:
                return
            except Exception as e:  # noqa: BLE001
                log.exception("translate failed")
                try:
                    await self.emit(
                        {"type": "error", "code": "mt_failed", "msg": str(e)[:200]}
                    )
                except Exception:  # noqa: BLE001
                    # 下行已不可用（慢消费者断开等）: 退出 worker，
                    # 队列清理由 close() 完成
                    log.warning("emit failed in translate worker — exiting")
                    return
            finally:
                self._worker_busy = False
                self._translate_q.task_done()

    def _source_lang_for_prompt(self, src: str) -> str:
        if src and src != "unknown":
            return src
        return "auto"

    async def _translate_one(self, item: dict) -> None:
        prompt = self.mt.build_prompt(
            text=item["text"],
            source_lang=self._source_lang_for_prompt(item.get("src_lang") or ""),
            target_lang=self.target_lang,
            glossary=self.glossary,
            context_pairs=self._ctx_pairs,
            background=self.background,
            style=self.cfg.translate.style,
        )
        max_tokens = self.mt.estimate_max_tokens(item["text"])
        t0 = time.monotonic()

        chunks: list[str] = []
        try:
            async for delta in self.mt.stream_translate(prompt, max_tokens):
                chunks.append(delta)
                self._seq += 1
                await self.emit(
                    {
                        "type": "translation",
                        "t": int(self._audio_samples * 1000 / 16000),
                        "seg_id": item["seg_id"],
                        "seq": self._seq,
                        "profile": self.profile,
                        "delta": delta,
                        "done": False,
                    }
                )
        except Exception:
            if chunks:
                # 已有部分输出，降级为完整事件缺失——上报错误但不重试（实时场景过期即弃）
                raise
            raise

        full = "".join(chunks).strip()
        latency = int((time.monotonic() - item["t_in"]) * 1000)
        self._seq += 1
        await self.emit(
            {
                "type": "translation",
                "t": int(self._audio_samples * 1000 / 16000),
                "seg_id": item["seg_id"],
                "seq": self._seq,
                "profile": self.profile,
                "text": full,
                "done": True,
                "latency_ms": latency,
            }
        )
        # 滑动上文（有界，审核意见 §4.6: 不做事后摘要）
        self._ctx_pairs.append((item["text"], full))
        if len(self._ctx_pairs) > self.cfg.translate.context_sentences:
            self._ctx_pairs = self._ctx_pairs[-self.cfg.translate.context_sentences :]

    # ------------------------------------------------------------------ stats

    def stats(self) -> dict:
        return {
            "seg_id": self._seg_id,
            "audio_sec": round(self._audio_samples / 16000, 1),
            "pending": self._pending_count(),
            "vad": self.vad.state,
            "seq": self._seq,
        }
