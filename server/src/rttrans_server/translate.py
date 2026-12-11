"""翻译通路：mlx-lm server（Hy-MT3）子进程托管 + OpenAI 兼容流式调用。

- 子进程崩溃自动重启（§3.1）；健康探测 /health。
- prompt 按 Hy-MT3 官方模板（审核意见 §3.2）：术语表/风格/背景/上文 单轮指令，
  静态前缀在前、增量在后，靠 mlx-lm 内建 prompt cache 吃前缀复用（M0 验证项 #5）。
- 背压（审核意见 §4.1 改法）: 不跳句。积压 → 降档告警 → 超限丢整队 + status:lagging。
- 采样参数用官方推荐值（配置可覆盖）。
"""
from __future__ import annotations

import asyncio
import json
import logging
import signal
import time
from pathlib import Path
from typing import AsyncIterator, Optional

import httpx

from .config import LLMConfig
from .glossary import Glossary
from .protocol import lang_cn_name

log = logging.getLogger("rttrans.mt")

SYSTEM_TMPL = (
    "你是一名专业的影视字幕翻译。将{source}翻译成{target}，"
    "只输出翻译结果，不要任何解释或额外内容。"
)


class MTTranslate:
    def __init__(self, cfg: LLMConfig, root_dir: Path) -> None:
        self.cfg = cfg
        self.root_dir = root_dir  # 项目根: 相对模型路径以此为基准
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._client: Optional[httpx.AsyncClient] = None
        self.ready = asyncio.Event()
        self._starting = False
        self._profile_path: str = ""
        self._model_name: str = ""

    # ------------------------------------------------------------------ process

    def _model_path(self, profile: str) -> Path:
        p = self.cfg.profiles[profile]
        path = Path(p.model_path)
        return path if path.is_absolute() else self.root_dir / path

    async def start(self, profile: Optional[str] = None) -> None:
        """启动（或热切换到）指定 profile 的 mlx-lm server。"""
        prof = profile or self.cfg.profile
        if prof not in self.cfg.profiles:
            raise ValueError(f"unknown llm profile: {prof}")
        model_path = self._model_path(prof)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MT model not found: {model_path} (运行 scripts/download_models.sh)"
            )
        if self._proc and self._profile_path == str(model_path) and self.ready.is_set():
            return
        self.ready.clear()
        self._starting = True
        await self._stop_proc()

        cmd = [
            "mlx_lm.server",
            "--model", str(model_path),
            "--host", self.cfg.host,
            "--port", str(self.cfg.port),
        ]
        log.info("starting mlx_lm.server (%s) ...", prof)
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        self._profile_path = str(model_path)
        self._model_name = model_path.name
        asyncio.create_task(self._pump_logs())

        # 探活等待
        deadline = time.monotonic() + self.cfg.startup_timeout_sec
        async with httpx.AsyncClient() as probe:
            while time.monotonic() < deadline:
                if self._proc.returncode is not None:
                    self._starting = False
                    raise RuntimeError(
                        f"mlx_lm.server exited code={self._proc.returncode} (见日志)"
                    )
                try:
                    r = await probe.get(
                        f"http://{self.cfg.host}:{self.cfg.port}/health", timeout=2.0
                    )
                    if r.status_code == 200:
                        self._client = httpx.AsyncClient(
                            base_url=f"http://{self.cfg.host}:{self.cfg.port}",
                            timeout=httpx.Timeout(120.0, read=300.0),
                        )
                        self.ready.set()
                        self._starting = False
                        log.info("mlx_lm.server ready (%s)", self._model_name)
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.5)
        self._starting = False
        raise TimeoutError("mlx_lm.server 启动超时")

    async def _stop_proc(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
        if self._proc and self._proc.returncode is None:
            try:
                self._proc.send_signal(signal.SIGTERM)
                await asyncio.wait_for(self._proc.wait(), timeout=10)
            except (asyncio.TimeoutError, ProcessLookupError):
                self._proc.kill()
        self._proc = None

    async def stop(self) -> None:
        await self._stop_proc()

    async def _pump_logs(self) -> None:
        proc = self._proc
        if not proc or not proc.stdout:
            return
        async for line in proc.stdout:
            text = line.decode(errors="replace").rstrip()
            if text:
                log.debug("[mlx_lm] %s", text)

    def info(self) -> dict:
        return {
            "profile": self.cfg.profile,
            "model": self._model_name,
            "ready": self.ready.is_set(),
            "port": self.cfg.port,
        }

    # ------------------------------------------------------------------ prompt

    def build_prompt(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        glossary: Glossary,
        context_pairs: list[tuple[str, str]],
        background: str = "",
        style: str = "",
    ) -> str:
        """Hy-MT3 单轮指令模板。静态部分（语言对/术语/风格/背景）前置吃缓存，
        上文与待译句按时间追加。"""
        src = lang_cn_name(source_lang)
        tgt = lang_cn_name(target_lang)
        parts: list[str] = [SYSTEM_TMPL.format(source=src, target=tgt)]
        g = glossary.render(source_lang, target_lang)
        if g:
            parts.append(g)
        if style:
            parts.append(f"翻译的风格要严格符合【{style}】。")
        if background:
            parts.append(f"背景信息：{background.strip()}")
        if context_pairs:
            lines = [f"原文：{s}\n译文：{d}" for s, d in context_pairs[-3:]]
            parts.append("参考上文译文保持人称与术语一致：\n" + "\n".join(lines))
        parts.append(f"待翻译文本：{text}")
        return "\n".join(parts)

    # ------------------------------------------------------------------ translate

    async def stream_translate(
        self,
        prompt: str,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """流式翻译，yield 文本增量。"""
        if not self.ready.is_set() or not self._client:
            raise RuntimeError("MT server not ready")
        body = {
            # mlx_lm server 约定: "default_model" 映射到 CLI --model 启动参数；
            # 其他值会被当作 Hub repo id 按请求加载（本服务不用该特性）
            "model": "default_model",
            "stream": True,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "top_k": self.cfg.top_k,
            "repetition_penalty": self.cfg.repetition_penalty,
            "max_tokens": max_tokens,
        }
        async with self._client.stream(
            "POST", "/v1/chat/completions", json=body
        ) as resp:
            if resp.status_code != 200:
                detail = (await resp.aread())[:300].decode(errors="replace")
                raise RuntimeError(f"mlx_lm {resp.status_code}: {detail}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                choice = (obj.get("choices") or [{}])[0]
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    yield delta

    @staticmethod
    def estimate_max_tokens(text: str) -> int:
        """按句长动态预算（§5.4: ≈原文 token×2+40，CJK 近似 1 字 1 token）。"""
        return min(512, max(48, len(text) * 2 + 40))
