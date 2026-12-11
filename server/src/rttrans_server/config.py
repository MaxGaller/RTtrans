"""服务端配置：server_config.json 加载、默认值与 token 管理。

约定:
- 模型路径相对 server 根目录（配置文件所在目录）解析；
- token 为局域网 WebSocket 鉴权密钥，缺省时随机生成并回写配置文件。
"""
from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class GlossaryEntry(BaseModel):
    src: str
    dst: str


class ASRConfig(BaseModel):
    model_path: str = "models/Qwen3-ASR-1.7B-8bit"
    language: str = "auto"            # "auto" = 首段检测后锁定；或强制（"Japanese"/"ja"）
    chunk_size_sec: float = 1.0       # 流式解码块长，决定 partial 节奏（官方默认 2.0）
    max_context_sec: float = 30.0     # 流式解码窗口上限（强切段长）
    final_context_sentences: int = 2  # 两遍定稿时注入的最近 N 句 final 原文
    context_hotwords: str = ""        # 作品名/长期热词，注入 ASR context


class VADConfig(BaseModel):
    start_prob: float = 0.5           # 开段阈值
    start_ms: int = 150               # 连续超阈值时长 → 开段
    end_prob: float = 0.35            # 关段阈值
    end_ms: int = 600                 # 连续低于阈值时长 → 关段
    min_seg_ms: int = 300             # 短于此的段直接丢弃（咳嗽等）
    max_seg_ms: int = 30000           # 强切上限
    preroll_ms: int = 500             # 开段前回灌音频，防首音截断（TTS 实测 300ms 丢首字）


class LLMProfile(BaseModel):
    model_path: str
    ctx_tokens: int = 4096


class LLMConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8012
    profile: str = "fast"             # 默认快速档（审核意见 §3.3）
    profiles: dict[str, LLMProfile] = Field(
        default_factory=lambda: {
            "fast": LLMProfile(model_path="models/Hy-MT3-1.8B-MLX-8bit"),
            "quality": LLMProfile(model_path="models/Hy-MT3-7B-MLX-4bit"),
        }
    )
    # Hy-MT3 官方推荐采样参数（审核意见 §3.2: 以官方值为基线，可 A/B 调低）
    temperature: float = 0.7
    top_p: float = 0.6
    top_k: int = 20
    repetition_penalty: float = 1.05
    startup_timeout_sec: int = 300    # 模型加载超时（7B 冷加载可能较慢）


class TranslateConfig(BaseModel):
    target_lang: str = "zh"
    style: str = "口语化、简洁，适合作为视频字幕单行显示"
    max_pending: int = 3              # 积压到此深度 → status: lagging 告警
    drop_pending: int = 5             # 积压到此深度 → 丢弃整条队列（宁可少一行，不可错位）
    context_sentences: int = 3        # 滑动上文句数（不做事后摘要，审核意见 §4.6）
    background_text: str = ""         # 用户手填的作品简介/角色表


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"           # 默认仅本机（一体式）；分离式改 0.0.0.0
    port: int = 8010
    token: str = ""                   # 空 = 免鉴权（仅建议本地调试）
    sample_rate: int = 16000
    frame_ms: int = 100
    asr: ASRConfig = Field(default_factory=ASRConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    translate: TranslateConfig = Field(default_factory=TranslateConfig)
    glossary: list[GlossaryEntry] = Field(default_factory=list)


def load_config(path: Path) -> tuple[ServerConfig, bool]:
    """读取配置；token 缺失时生成并回写。返回 (config, token_generated)。"""
    cfg: Optional[ServerConfig] = None
    token_generated = False
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        cfg = ServerConfig(**data)
    if cfg is None:
        cfg = ServerConfig()
    if not cfg.token:
        cfg.token = secrets.token_urlsafe(24)
        token_generated = True
        _save(path, cfg)
    return cfg, token_generated


def _save(path: Path, cfg: ServerConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cfg.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
