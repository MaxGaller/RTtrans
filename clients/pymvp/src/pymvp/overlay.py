"""悬浮字幕窗: PyQt6 无边框置顶 + 双行双语 + 点击穿透 + 拖拽记忆。

M2 MVP 范围: 丑但能用 —— 样式预设（白/黄字黑边）、字号、位置记忆、穿透开关。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QPoint
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import QApplication, QLabel, QWidget, QMenu

SETTINGS_PATH = Path.home() / ".rttrans_pymvp.json"


class SubtitleOverlay(QWidget):
    """始终置顶的无边框字幕窗。"""

    def __init__(self) -> None:
        super().__init__()
        self._drag: QPoint | None = None
        self._click_through = False
        self._src_h = 60        # 字号设置后会重算（set_font_size）
        self._dst_h = 84
        self._settings = self._load_settings()

        # 无边框 + 置顶 + 不进任务栏（点击穿透在 set_click_through 里按平台实现）
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        self.label_status = QLabel(self)   # 连接/错误小状态条（--show-status）
        self.label_src = QLabel(self)
        self.label_dst = QLabel(self)
        for lbl, size, color in (
            (self.label_status, 12, QColor(160, 160, 160)),
            (self.label_src, 16, QColor(230, 230, 230)),
            (self.label_dst, 24, QColor(255, 214, 90)),
        ):
            lbl.setWordWrap(True)
            lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            f = QFont("Microsoft YaHei" if sys.platform == "win32" else "PingFang SC")
            f.setPixelSize(size)
            lbl.setFont(f)
            # 黑描边效果: 用带 shadow 的富文本（M2 简化：深色底半透明即可）
            lbl.setStyleSheet(
                f"color: rgb({color.red()},{color.green()},{color.blue()});"
                "background-color: rgba(0,0,0,110);"
                "padding: 2px 10px; border-radius: 4px;"
            )
        self.label_status.setVisible(False)

        lay_w = 900
        self.setFixedWidth(lay_w)

        # 右键菜单
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)

        self._apply_geo()
        self.setWindowTitle("RTtrans 字幕")

    # ------------------------------------------------------------------ public

    def set_text(self, src: str, dst: str, status: str = "") -> None:
        """status 非空时在顶部显示小状态条（原文照常）。"""
        self.label_status.setText(status)
        self.label_status.setVisible(bool(status))
        self.label_src.setText(src)
        self.label_src.setVisible(bool(src))
        self.label_dst.setText(dst)
        self.label_dst.setVisible(bool(dst))
        self._resize_to_content()

    def set_click_through(self, on: bool) -> None:
        self._click_through = on
        if sys.platform == "win32":
            import ctypes
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x80000
            WS_EX_TRANSPARENT = 0x20
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style |= WS_EX_LAYERED
            if on:
                style |= WS_EX_TRANSPARENT
            else:
                style &= ~WS_EX_TRANSPARENT
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        elif sys.platform == "darwin":
            self._mac_click_through(on)

    def _mac_click_through(self, on: bool) -> None:
        """macOS: 经 pyobjc 找到本窗口的 NSWindow，setIgnoresMouseEvents。"""
        try:
            import AppKit
            app = AppKit.NSApplication.sharedApplication()
            for w in app.windows():
                if w.title() == "RTtrans 字幕":
                    w.setIgnoresMouseEvents_(on)
                    break
        except Exception as e:  # noqa: BLE001
            print(f"mac click-through failed: {e}")

    # ------------------------------------------------------------------ qt events

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag = ev.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, ev):
        if self._drag is not None and ev.buttons() & Qt.MouseButton.LeftButton:
            self.move(ev.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, ev):
        self._drag = None
        self._settings["x"], self._settings["y"] = self.x(), self.y()
        self._save_settings()

    def paintEvent(self, ev):
        pass  # 子 QLabel 自绘

    # ------------------------------------------------------------------ menu

    def _menu(self, pos):
        m = QMenu(self)
        m.addAction("点击穿透" + ("（开）" if self._click_through else "（关）"),
                    lambda: self.set_click_through(not self._click_through))
        m.addSeparator()
        for name, dst_px in (("小字", (14, 20)), ("中字", (16, 24)), ("大字", (20, 30))):
            m.addAction(name, lambda s=dst_px: self._set_font_size(*s))
        m.addSeparator()
        m.addAction("退出", QApplication.quit)
        m.exec(self.mapToGlobal(pos))

    def _set_font_size(self, src_px: int, dst_px: int) -> None:
        for lbl, px in ((self.label_src, src_px), (self.label_dst, dst_px)):
            f = lbl.font()
            f.setPixelSize(px)
            lbl.setFont(f)
        # 行高 = 字号 × 1.5 + padding，容纳 2 行换行
        self._src_h = src_px * 3 + 12
        self._dst_h = dst_px * 3 + 12
        self._settings["font"] = [src_px, dst_px]
        self._save_settings()
        self._resize_to_content()

    # ------------------------------------------------------------------ settings

    def _apply_geo(self) -> None:
        s = self._settings
        screen_geo = self.screen().availableGeometry() if self.screen() else None
        x = s.get("x", (screen_geo.center().x() - 450) if screen_geo else 100)
        y = s.get("y", (screen_geo.bottom() - 160) if screen_geo else 600)
        self.move(int(x), int(y))
        font = s.get("font", [16, 24])
        self._set_font_size(*font)

    def _resize_to_content(self) -> None:
        """固定宽度字幕带: 状态条(可选)/原文/译文自上而下堆叠。
        无任何内容时缩成细带不隐藏（避免 wordWrap 尺寸抖动）。"""
        rows = [(self.label_status, 26)] if self.label_status.isVisible() else []
        rows += [(self.label_src, self._src_h), (self.label_dst, self._dst_h)]
        any_text = any(lbl.isVisible() and lbl.text() for lbl, _ in rows)
        if not any_text:
            self.setFixedSize(self.width(), 8)
            return
        if not self.isVisible():
            self.show()
        y = 0
        for lbl, h in rows:
            lbl.setGeometry(0, y, self.width(), h)
            y += h
        self.setFixedSize(self.width(), y + 2)

    # ------------------------------------------------------------------ persistence

    def _load_settings(self) -> dict:
        try:
            return json.loads(SETTINGS_PATH.read_text())
        except Exception:  # noqa: BLE001
            return {}

    def _save_settings(self) -> None:
        try:
            SETTINGS_PATH.write_text(json.dumps(self._settings))
        except Exception:  # noqa: BLE001
            pass
