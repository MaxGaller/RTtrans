"""字幕状态机: 把服务端事件流装配成"当前字幕行"渲染模型。

协议语义（docs/协议.md）:
- partial: 稳定前缀，单调增长，按 seg_id 直接渲染;
- final:   完整定稿，**整体替换**该 seg 已渲染的所有 partial（text 为空串 = 清除残影）;
- translation: 同 seg 的 delta 按 seq 顺序拼接; done=true 事件带完整 text，以其为准;
  seq 会话级单调 —— 低于水位的迟到 delta 直接丢弃（宁可少一行，不可错位）。

一个 VAD 段可能被分句器切成多句 → 同一 seg_id 会有多句译文。
渲染模型: 每段 = 已完成句块列表 + 一条进行中的流式缓冲；done 到达时把
缓冲（或 done 的完整 text）固化为句块。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SegState:
    """一个 VAD 段的渲染状态。"""
    seg_id: int
    source_text: str = ""          # partial 累积（final 到达后整体替换）
    blocks: list[str] = field(default_factory=list)  # 已完成句（done=true）
    current: str = ""              # 进行中句（delta 流式拼接）


class SubtitleStore:
    """维护最近几个 seg 的状态，供悬浮窗双行渲染。"""

    def __init__(self, max_segs: int = 2) -> None:
        self.max_segs = max_segs
        self.segs: dict[int, SegState] = {}
        self._order: list[int] = []
        self.last_seq = 0            # 会话级 seq 水位
        self.version = 0             # 每次变更 +1，UI 可据此决定是否重画

    # ------------------------------------------------------------------ events

    def on_partial(self, seg_id: int, text: str) -> None:
        seg = self._seg(seg_id)
        seg.source_text = text       # 协议保证单调，直接覆盖
        self._touch()

    def on_final(self, seg_id: int, text: str) -> None:
        seg = self._seg(seg_id)
        seg.source_text = text       # 空串 = 清除该 seg 残影
        self._touch()

    def on_translation(self, seg_id: int, seq: int, delta: str | None,
                       text: str | None, done: bool) -> None:
        # 过期/乱序 delta: 直接丢
        if seq <= self.last_seq:
            return
        seg = self._seg(seg_id)
        if done:
            # done 带完整 text: 以它为准结束本句（即使中途 delta 丢失也对）
            full = (text or seg.current).strip()
            if full:
                seg.blocks.append(full)
            seg.current = ""
        elif delta:
            seg.current += delta
        self.last_seq = seq
        self._touch()

    def on_reset(self) -> None:
        """control:flush / status:reset —— 清屏，避免旧字幕与新语境混淆。"""
        self.segs.clear()
        self._order.clear()
        # last_seq 保留: 旧会话的迟到 delta 依然要被丢弃
        self._touch()

    # ------------------------------------------------------------------ render

    def render(self) -> tuple[str, str]:
        """返回 (原文行, 译文行)。拼接最近 max_segs 个段。"""
        src_parts: list[str] = []
        dst_parts: list[str] = []
        for sid in self._order[-self.max_segs:]:
            seg = self.segs[sid]
            if seg.source_text:
                src_parts.append(seg.source_text)
            parts = seg.blocks + ([seg.current] if seg.current else [])
            if parts:
                dst_parts.append(" ".join(parts))
        return " ".join(src_parts), "  ".join(dst_parts)

    # ------------------------------------------------------------------ internal

    def _seg(self, seg_id: int) -> SegState:
        if seg_id not in self.segs:
            self.segs[seg_id] = SegState(seg_id=seg_id)
            self._order.append(seg_id)
            # 只保留最近几个 seg（渲染只看 max_segs 个，多留 2 个防抖）
            while len(self._order) > self.max_segs + 2:
                old = self._order.pop(0)
                self.segs.pop(old, None)
        return self.segs[seg_id]

    def _touch(self) -> None:
        self.version += 1
