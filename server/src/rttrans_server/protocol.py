"""字幕事件协议（§4.5 + 审核意见修订）。

语义约定:
- ``seg_id`` 单调递增，标识一个 VAD 语音段；
- ``asr_final`` 携带完整定稿文本（两遍重解结果），客户端以其整体替换该 seg 的
  所有已渲染 partial；
- ``translation`` 事件带会话级单调 ``seq``，同一 seg 的 delta 按到达顺序拼接；
- ``t`` 为服务端时间戳（毫秒），按音频样本数换算（samples / 16），可直接用于
  回放对齐与 SRT 导出。
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel

# 模型 canonical 语言名 → ISO 639-1 短码（客户端展示用）
_LANG_CODES = {
    "japanese": "ja", "english": "en", "korean": "ko", "chinese": "zh",
    "cantonese": "yue", "german": "de", "french": "fr", "spanish": "es",
    "portuguese": "pt", "italian": "it", "russian": "ru", "arabic": "ar",
    "hindi": "hi", "thai": "th", "vietnamese": "vi", "indonesian": "id",
    "malay": "ms", "turkish": "tr", "dutch": "nl", "polish": "pl",
}


def lang_code(name: Optional[str]) -> str:
    """canonical 语言名 → 短码；未知则返回小写原名，None → "unknown"。"""
    if not name:
        return "unknown"
    key = name.casefold()
    return _LANG_CODES.get(key, name.lower())


# 翻译 prompt 中目标/源语言的中文名
_LANG_CN = {
    "zh": "中文", "en": "英语", "ja": "日语", "ko": "韩语",
    "yue": "粤语", "de": "德语", "fr": "法语", "es": "西班牙语",
    "ru": "俄语", "it": "意大利语", "pt": "葡萄牙语",
}


def lang_cn_name(code_or_name: Optional[str]) -> str:
    """语言标识 → prompt 用的中文名（日语/中文…），未知则原样返回。"""
    if not code_or_name:
        return "原文"
    key = code_or_name.casefold()
    if key in _LANG_CN:
        return _LANG_CN[key]
    return _LANG_CN.get(_LANG_CODES.get(key, ""), code_or_name)


# ---------------------------------------------------------------- client → server

class GlossaryPair(BaseModel):
    src: str
    dst: str


class HelloSession(BaseModel):
    source_lang: str = "auto"     # "auto" 或强制语言（"Japanese"/"ja"）
    target_lang: str = "zh"
    llm_profile: str = "fast"
    audio_format: str = "pcm16"   # M1 仅支持 pcm16（Opus 随客户端 M2/M3 引入）
    glossary: list[GlossaryPair] = []


class HelloMsg(BaseModel):
    type: Literal["hello"]
    token: str = ""
    session: HelloSession = HelloSession()


class ControlMsg(BaseModel):
    type: Literal["control"]
    action: Literal["flush", "set"]
    k: Optional[str] = None       # set: target_lang / source_lang / llm_profile /
                                  #       background_text / glossary
    v: Optional[Any] = None


# ---------------------------------------------------------------- server → client

class HelloAck(BaseModel):
    type: Literal["hello_ack"] = "hello_ack"
    server: str = "rttrans/0.1"
    sample_rate: int
    asr_model: str
    mt_model: str
    mt_profile: str
    role: Literal["active", "passive"] = "active"


class ASRPartial(BaseModel):
    type: Literal["asr_partial"] = "asr_partial"
    t: int
    seg_id: int
    text: str


class ASRFinal(BaseModel):
    type: Literal["asr_final"] = "asr_final"
    t: int
    seg_id: int
    lang: str                     # ISO 短码
    text: str                     # 完整定稿文本；空串 = 清除该 seg 残影


class Translation(BaseModel):
    type: Literal["translation"] = "translation"
    t: int
    seg_id: int
    seq: int                      # 会话级单调，客户端据此丢弃过期 delta
    profile: str
    delta: Optional[str] = None   # 流式增量
    text: Optional[str] = None    # done=true 时的完整译文
    done: bool = False
    latency_ms: Optional[int] = None  # 句子入队 → 译完


class StatusEvent(BaseModel):
    type: Literal["status"] = "status"
    state: str                    # listening / speaking / music / lagging /
                                  # llm_loading / llm_ready / reset
    detail: Optional[str] = None
    rtf: Optional[float] = None
    queue: Optional[int] = None


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    code: str                     # auth_failed / audio_busy / bad_frame /
                                  # not_ready / mt_failed / asr_failed ...
    msg: str = ""
