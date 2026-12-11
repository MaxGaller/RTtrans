"""术语表：客户端 hello 下发 + 配置文件常驻，拼接进翻译 prompt（Hy-MT3 术语模板）。"""
from __future__ import annotations

from .config import GlossaryEntry
from .protocol import GlossaryPair


class Glossary:
    def __init__(self, entries: list[GlossaryEntry] | None = None) -> None:
        self._map: dict[str, str] = {}
        for e in entries or []:
            if e.src and e.dst:
                self._map[e.src] = e.dst

    def update(self, pairs: list[GlossaryPair]) -> None:
        for p in pairs:
            if p.src and p.dst:
                self._map[p.src] = p.dst

    def clear(self) -> None:
        self._map.clear()

    def render(self, source_lang: str, target_lang: str) -> str:
        """Hy-MT3 官方术语模板行；空表返回空串。

        形如: 以下为术语对照表：かぐや 翻译成 辉夜；提督 翻译成 提督
        """
        if not self._map:
            return ""
        items = "；".join(f"{s} 翻译成 {d}" for s, d in self._map.items())
        return f"以下为术语对照表：{items}。"

    def hit_stats(self, text: str) -> tuple[int, int]:
        """(命中数, 总数)——验收指标『术语表命中率 100%』用。"""
        if not self._map:
            return (0, 0)
        hits = sum(1 for s in self._map if s in text)
        return (hits, len(self._map))

    def __len__(self) -> int:
        return len(self._map)
