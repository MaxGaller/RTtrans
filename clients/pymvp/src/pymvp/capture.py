"""系统音频捕获 → 16k mono PCM16。

Windows: PyAudioWPatch（WASAPI loopback，共享模式，免虚拟声卡）
macOS/其他: sounddevice（配 BlackHole 等回环设备，或麦克风调试）

抽象: CaptureSource.start(callback) / stop()，callback(bytes of pcm16 mono 16k)。
"""
from __future__ import annotations

import logging
import threading

import numpy as np
import soxr

log = logging.getLogger("pymvp.capture")

TARGET_SR = 16000


def list_devices() -> list[dict]:
    """列出可用输入/回环设备（UI 设备选择用）。"""
    out: list[dict] = []
    try:
        import sounddevice as sd
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                out.append({"index": i, "name": d["name"],
                            "hostapi": sd.query_hostapis(d["hostapi"])["name"],
                            "default": i == sd.default.device[0]})
    except Exception as e:  # noqa: BLE001
        log.warning("sounddevice listing failed: %s", e)
    return out


class Resampler:
    """设备流 (n, ch) float32 @ device_sr → 100ms 帧 PCM16 mono 16k。

    内部维护残样缓冲，保证输出帧长精确（pacing 不失真，压测教训）。
    """

    def __init__(self, device_sr: int, channels: int, frame_samples: int = 1600) -> None:
        self.device_sr = device_sr
        self.channels = channels
        self.frame_samples = frame_samples
        self._resid = np.zeros((0,), dtype=np.float32)
        self._resampler = None
        if device_sr != TARGET_SR:
            self._resampler = soxr.ResampleStream(device_sr, TARGET_SR, 1, dtype="float32")

    def push(self, block: np.ndarray) -> list[bytes]:
        """喂一个设备块，返回若干整帧 pcm16 bytes。"""
        if block.ndim == 1:
            block = block.reshape(-1, 1)
        mono = block.mean(axis=1).astype(np.float32)
        if self._resampler is not None:
            mono = self._resampler.resample_chunk(mono)
        # 注意: mono.size==0 不能提前返回——soxr 延迟输出靠后续块吐出，
        # 残样缓冲仍要参与拼接，否则输出越落越后
        buf = np.concatenate([self._resid, mono])
        frames: list[bytes] = []
        n = len(buf) // self.frame_samples * self.frame_samples
        self._resid = buf[n:]          # 无论是否凑满一帧都要保留余样（否则持续丢样）
        if n:
            out = buf[:n]
            # 切成整帧（服务端按样本计时间轴，帧长必须精确）
            for i in range(0, n, self.frame_samples):
                chunk = out[i:i + self.frame_samples]
                frames.append((np.clip(chunk, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        return frames


class LoopbackCapture:
    """Windows WASAPI loopback（PyAudioWPatch）。

    打开默认输出设备的回环，按设备原生采样率/声道读取，
    经 Resampler 转 16k mono PCM16 后回调。
    """

    def __init__(self, device_index: int | None = None, block_sec: float = 0.1) -> None:
        self.device_index = device_index
        self.block_sec = block_sec
        self._proc = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self, on_frame) -> None:
        import pyaudiowpatch as pw

        self._stop.clear()
        audio = pw.PyAudio()
        wasapi = audio.get_host_api_info_by_type(pw.paWASAPI)
        default_speakers = audio.get_device_info_by_index(
            wasapi["defaultOutputDevice"] if self.device_index is None else self.device_index
        )
        if not default_speakers.get("isLoopbackDevice", False):
            # 默认输出不是回环设备 → 找它对应的 loopback
            for loopback in audio.get_loopback_device_info_generator():
                if default_speakers["name"] in loopback["name"]:
                    default_speakers = loopback
                    break

        sr = int(default_speakers["defaultSampleRate"])
        ch = int(default_speakers["maxInputChannels"])
        log.info("WASAPI loopback: %s (%d Hz, %d ch)", default_speakers["name"], sr, ch)
        resamp = Resampler(sr, ch)

        self._proc = audio.open(
            format=pw.paInt16,   # 官方 loopback 示例用 Int16（Float32 部分设备不支持）
            channels=ch,
            rate=sr,
            input=True,
            input_device_index=default_speakers["index"],
            frames_per_buffer=int(sr * self.block_sec),
        )
        self._audio = audio

        def _run():
            try:
                while not self._stop.is_set():
                    data = self._proc.read(int(sr * self.block_sec), exception_on_overflow=False)
                    block = np.frombuffer(data, dtype=np.int16).reshape(-1, ch)
                    for frame in resamp.push(block.astype(np.float32) / 32768.0):
                        on_frame(frame)
            except Exception as e:  # noqa: BLE001
                log.error("capture loop crashed: %s", e)
            finally:
                try:
                    self._proc.stop_stream()
                    self._proc.close()
                    self._audio.terminate()
                except Exception:  # noqa: BLE001
                    pass

        self._thread = threading.Thread(target=_run, name="capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)


class SoundDeviceCapture:
    """跨平台 fallback: sounddevice（BlackHole / 麦克风）。"""

    def __init__(self, device_index: int | None = None, block_sec: float = 0.1) -> None:
        import sounddevice as sd
        if device_index is None:
            device_index = sd.default.device[0]
        info = sd.query_devices(device_index)
        self.device_index = device_index
        self.sr = int(info["default_samplerate"]) or 48000
        self.ch = min(2, int(info["max_input_channels"]))
        self.block_sec = block_sec
        self._stream = None
        self._resamp: Resampler | None = None
        self._q: list = []
        self._timer = None

    def start(self, on_frame) -> None:
        import sounddevice as sd

        self._resamp = Resampler(self.sr, self.ch)
        self._q = []
        lock = threading.Lock()

        def _cb(indata, frames, time_info, status):
            if status:
                log.warning("capture overflow: %s", status)
            with lock:
                for frame in self._resamp.push(indata.copy()):
                    self._q.append(frame)

        self._stream = sd.InputStream(
            device=self.device_index, samplerate=self.sr, channels=self.ch,
            dtype="float32", blocksize=int(self.sr * self.block_sec), callback=_cb,
        )
        self._stream.start()

        # 100ms 定时器把整帧交给回调（保持"实时节奏"由音频时钟驱动）
        def _drain():
            if self._stream.active:
                with lock:
                    frames, self._q = self._q, []
                for f in frames:
                    on_frame(f)
                threading.Timer(0.1, _drain).start()

        _drain()

    def stop(self) -> None:
        try:
            if self._stream:
                self._stream.stop()
                self._stream.close()
        except Exception:  # noqa: BLE001
            pass


def create_capture(platform: str, device_index: int | None = None):
    """platform: 'auto' | 'wasapi' | 'sounddevice'"""
    import sys
    if platform == "auto":
        platform = "wasapi" if sys.platform == "win32" else "sounddevice"
    if platform == "wasapi":
        return LoopbackCapture(device_index)
    return SoundDeviceCapture(device_index)
