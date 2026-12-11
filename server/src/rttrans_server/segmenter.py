"""分句装配（§4.4.1）：final 原文按标点切句，无标点长句强制断。

翻译单位 = 句。段内多句依次入队；段边界即硬边界（不同 seg 不合并）。
"""
from __future__ import annotations

import re

# 中日韩 + 西文终止标点；省略号/破折号也视为终止
_SENT_END = re.compile(r"[。．！？!?…♪☆⚙→⇒]+[」』）)\]】》”]*|[.](?:\s|$)")
_MAX_SENT_CHARS = 40  # 无标点时的强制断句长度


class SentenceSegmenter:
    """把连续到达的 final 文本切成句子；flush() 清空尾部残句。"""

    def __init__(self, max_chars: int = _MAX_SENT_CHARS) -> None:
        self.max_chars = max_chars
        self._buf = ""

    def push(self, text: str) -> list[str]:
        """追加定稿文本，返回本次切出的完整句（可能有 0~n 句）。"""
        self._buf += text.strip()
        out: list[str] = []
        while True:
            sent = self._pop_one()
            if sent is None:
                break
            out.append(sent)
        return out

    def flush(self) -> list[str]:
        """取出残余 buf（不足一句也算一句）。"""
        rest = self._buf.strip()
        self._buf = ""
        return [rest] if rest else []

    def reset(self) -> None:
        self._buf = ""

    def _pop_one(self) -> str | None:
        s = self._buf
        if not s:
            return None
        m = _SENT_END.search(s)
        if m:
            end = m.end()
            return self._take(s[:end])
        if len(s) >= self.max_chars:
            # 无标点强制断：尽量在空格/助词附近切，最后才硬切
            cut = self._soft_cut(s, self.max_chars)
            return self._take(s[:cut])
        return None

    def _take(self, sent: str) -> str:
        self._buf = self._buf[len(sent) :]
        return sent.strip()

    @staticmethod
    def _soft_cut(s: str, max_chars: int) -> int:
        # 从 max_chars 往前找最近的自然切点
        window = s[max_chars - 12 : max_chars + 4]
        for i, ch in enumerate(reversed(window)):
            if ch in "、，, 　）)」":
                return max_chars + 4 - i
        return max_chars
