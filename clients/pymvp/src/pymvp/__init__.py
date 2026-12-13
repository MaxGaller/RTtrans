"""RTtrans M2 Python MVP 客户端。

模块:
- ws_client: WebSocket 会话（hello/重连/事件分发/音频发送）
- subtitle_store: 字幕状态机（partial/final/translation 渲染模型）
- overlay: PyQt6 无边框置顶悬浮字幕窗（可拖拽/点击穿透）
- capture: 系统音频捕获（Windows WASAPI loopback / 其他平台 sounddevice）
- resample: 任意设备采样率 → 16k mono PCM16
"""
