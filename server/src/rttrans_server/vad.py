"""silero-vad v5 (ONNX) 封装 + 语音段状态机（§4.3.1，参数按审核意见 §4.5 可调）。

状态机输出两级事件:
- speaking / listening 状态切换（供 status 事件与 partial 循环启停）;
- 关闭的语音段（含 preroll 回灌），交给 ASR 定稿。

帧率 512 样本（32ms @16k），与 silero v5 官方一致。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .config import VADConfig

FRAME_SAMPLES = 512  # silero v5 @16k


@dataclass
class SpeechSegment:
    """一个关闭的语音段（float32 mono 16k）。"""

    pcm: np.ndarray
    start_ms: int
    end_ms: int
    seg_id: int


class VAD:
    def __init__(self, model_path: Path, cfg: VADConfig) -> None:
        self.cfg = cfg
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)  # 上一帧尾部 64 样本
        self._reset()

    def _reset(self) -> None:
        self._state[:] = 0
        self._context[:] = 0
        self._buf = np.array([], dtype=np.float32)
        self.speaking = False
        self._hi_run = 0          # 连续超开段阈值的帧数
        self._lo_run = 0          # 连续低于关段阈值的帧数
        self._seg_frames: deque[np.ndarray] = deque()
        self._seg_samples = 0
        self._seg_start_ms: int | None = None
        self._last_voice_ms: int | None = None
        self._preroll: deque[np.ndarray] = deque(maxlen=10)  # ~320ms 滚动预卷
        self._closed: deque[SpeechSegment] = deque()
        self._next_seg_id = 1
        self._pending_open = False

    # ------------------------------------------------------------------ public

    def reset(self) -> None:
        """会话/手动 flush 后清空段状态。"""
        self._reset()

    def feed(self, pcm: np.ndarray, clock_ms: int) -> None:
        """送入任意长度 float32 16k 音频；用 clock_ms 标注当前时间轴位置。

        clock_ms 应为这段音频**末尾**的时间戳。
        """
        self._buf = np.concatenate([self._buf, pcm])
        n_frames = len(self._buf) // FRAME_SAMPLES
        for i in range(n_frames):
            frame = self._buf[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
            # 帧内末尾时间戳近似: 按帧序线性内插
            frame_end_ms = clock_ms - int((n_frames - 1 - i) * FRAME_SAMPLES / 16)
            self._step(frame, frame_end_ms)
        self._buf = self._buf[n_frames * FRAME_SAMPLES :]

    def pop_segment(self) -> SpeechSegment | None:
        """取走一个已关闭的语音段（无则 None）。"""
        if self._closed:
            return self._closed.popleft()
        return None

    @property
    def state(self) -> str:
        return "speaking" if self.speaking else "listening"

    # ----------------------------------------------------------------- internal

    def _step(self, frame: np.ndarray, frame_end_ms: int) -> None:
        x = np.concatenate([self._context, frame.reshape(1, -1)], axis=1)
        out, self._state = self.sess.run(
            None,
            {"input": x, "state": self._state, "sr": np.array(16000, dtype=np.int64)},
        )
        self._context = frame[-64:].reshape(1, -1)
        prob = float(out[0][0])

        self._preroll.append(frame.copy())

        if self.speaking:
            self._seg_frames.append(frame.copy())
            self._seg_samples += FRAME_SAMPLES
            if prob >= self.cfg.end_prob:
                self._lo_run = 0
            else:
                self._lo_run += 1

            seg_ms = self._seg_samples * 1000 // 16000
            if self._lo_run * FRAME_SAMPLES * 1000 // 16000 >= self.cfg.end_ms:
                self._close_segment(frame_end_ms)
            elif seg_ms >= self.cfg.max_seg_ms:
                self._close_segment(frame_end_ms)  # 超长强切（音乐段防丢）
        else:
            if prob >= self.cfg.start_prob:
                self._hi_run += 1
                if (
                    not self._pending_open
                    and self._hi_run * FRAME_SAMPLES * 1000 // 16000
                    >= self.cfg.start_ms
                ):
                    self._open_segment()
            else:
                self._hi_run = 0

    def _open_segment(self) -> None:
        self.speaking = True
        self._pending_open = False
        self._lo_run = 0
        self._seg_frames.clear()
        self._seg_samples = 0
        # 回灌 preroll（上限),首音不截断
        pre = list(self._preroll)[
            -max(1, self.cfg.preroll_ms * 16000 // 1000 // FRAME_SAMPLES) :
        ]
        for f in pre:
            self._seg_frames.append(f.copy())
            self._seg_samples += len(f)
        self._seg_start_ms = None  # 关闭时按样本量回推

    def _close_segment(self, now_ms: int) -> None:
        pcm = np.concatenate(list(self._seg_frames)) if self._seg_frames else None
        self.speaking = False
        self._lo_run = 0
        self._seg_frames.clear()
        if pcm is None:
            return
        dur_ms = len(pcm) * 1000 // 16000
        start_ms = now_ms - dur_ms
        self._last_voice_ms = now_ms
        if dur_ms >= self.cfg.min_seg_ms:
            self._closed.append(
                SpeechSegment(
                    pcm=pcm.astype(np.float32),
                    start_ms=start_ms,
                    end_ms=now_ms,
                    seg_id=self._next_seg_id,
                )
            )
            self._next_seg_id += 1

    def force_flush(self) -> SpeechSegment | None:
        """手动 flush：若正在说话立即关段（不足 min_seg 也保留——用户明确要求）。"""
        if not self.speaking:
            return None
        pcm = np.concatenate(list(self._seg_frames)) if self._seg_frames else None
        self.speaking = False
        self._lo_run = 0
        self._seg_frames.clear()
        if pcm is None or len(pcm) == 0:
            return None
        seg = SpeechSegment(
            pcm=pcm.astype(np.float32),
            start_ms=0,
            end_ms=len(pcm) * 1000 // 16000,
            seg_id=self._next_seg_id,
        )
        self._next_seg_id += 1
        return seg
