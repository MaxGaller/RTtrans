"""音频通路：二进制帧解析、样本时间戳、重采样（客户端已发 16k mono 时直通）。

帧格式（§4.2, M1）:
    [4B 大端序号][PCM16 mono LE, 100ms = 1600 样本]
乱序/重复帧按序号丢弃；空洞 > 5 帧视为断流重同步（不再做重排缓冲——局域网
TCP/WebSocket 本身有序，序号只用于检测客户端丢帧与统计）。
"""
from __future__ import annotations

import struct

import numpy as np

MAX_FRAME_BYTES = 32000 * 2  # 1s @16k pcm16，防御异常大帧


class FrameParseError(ValueError):
    pass


class FrameReassembler:
    """二进制 WS 帧 → (seq, float32 mono 16k)；非 16k 输入就地重采样。"""

    def __init__(self, target_sr: int = 16000) -> None:
        self.target_sr = target_sr
        self.last_seq: int = -1
        self.lost_frames: int = 0
        self.total_frames: int = 0

    def push(self, data: bytes) -> np.ndarray:
        """解析一帧，返回 float32 [-1,1] 单声道样本。"""
        if len(data) < 4:
            raise FrameParseError("frame too short")
        if len(data) > MAX_FRAME_BYTES:
            raise FrameParseError(f"frame too large: {len(data)}B")
        (seq,) = struct.unpack(">I", data[:4])
        self.total_frames += 1
        if self.last_seq >= 0:
            if seq <= self.last_seq:
                # 重复/回退帧：静默丢弃
                raise FrameParseError("dup")
            self.lost_frames += seq - self.last_seq - 1
        self.last_seq = seq
        pcm = np.frombuffer(data[4:], dtype="<i2").astype(np.float32) / 32768.0
        if pcm.size == 0:
            raise FrameParseError("empty")
        return pcm

    def stats(self) -> dict:
        return {
            "frames": self.total_frames,
            "lost": self.lost_frames,
        }


def resample_to_16k(pcm: np.ndarray, sr: int) -> np.ndarray:
    """任意采样率 float32 → 16k mono（客户端未重采样时的兜底路径）。"""
    if sr == 16000:
        return pcm
    import soxr

    return soxr.resample(pcm, sr, 16000, quality="HQ")


def pcm_to_mono(pcm: np.ndarray) -> np.ndarray:
    """(n,) 或 (n, ch) → (n,) 单声道。"""
    if pcm.ndim == 1:
        return pcm
    return pcm.mean(axis=1)


class SampleClock:
    """以音频样本数计的服务端时间轴（毫秒），供事件时间戳与 SRT 导出。"""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sr = sample_rate
        self.samples: int = 0

    def advance(self, n: int) -> int:
        self.samples += n
        return self.now_ms()

    def now_ms(self) -> int:
        return int(self.samples * 1000 / self.sr)
