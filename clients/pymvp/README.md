# RTtrans M2 MVP 客户端（Python）

PyAudioWPatch（WASAPI loopback）+ PyQt6 悬浮字幕窗。Windows 主场景，macOS 可用
sounddevice + BlackHole 调试。"丑但能用"的链路验证客户端，正式客户端见 M3 Tauri。

## 快速开始

```bash
cd clients/pymvp
UV_HTTP_TIMEOUT=120 uv sync    # 国内网络建议加大 HTTP 超时

# 列出音频设备（找回环/BlackHole 的索引）
uv run pymvp --list-devices

# 连接推理服务器（一体式: 先在 server/ 启动 uvicorn）
uv run pymvp --show-status

# 分离式: 指定 Mac mini 地址与 token
uv run pymvp --uri ws://192.168.1.20:8010/stream --token XXX --device 2

# 文件源测试模式（无回环设备也能验证全链路; 推完自动 flush 切段）
uv run pymvp --file ../../server/tests/audio/ja_test.wav --show-status
```

悬浮窗: 左键拖拽移动（位置记忆），右键菜单 = 点击穿透 / 字号 / 退出。
字幕带三行: 状态条（--show-status 时，小灰字）/ 原文（白）/ 译文（黄）。

## 音频源说明

| 平台 | 方式 | 前提 |
|---|---|---|
| Windows | `--capture wasapi`（默认） | 无，WASAPI loopback 共享模式，免虚拟声卡。播放器若开了"独占模式"需关闭 |
| macOS | `--capture sounddevice --device N` | 安装 [BlackHole 2ch](https://existential.audio/)，系统输出切到 BlackHole（或多输出设备），`--list-devices` 找到它的索引 |

> Windows 上 `--list-devices` 列出的是输入设备；WASAPI loopback 默认抓系统默认输出
> 设备，多音响场景用 `--device` 指定其他输出对应的 loopback。

## 模块

```
src/pymvp/
├─ __main__.py      入口: 参数、Qt/asyncio 双线程组装、设备列出
├─ ws_client.py     WS 会话: hello/重连/实时节奏发帧/事件分发
├─ subtitle_store.py 字幕状态机: partial/final/translation → 双行渲染模型
├─ overlay.py       悬浮字幕窗: 置顶/拖拽/穿透/字号/位置记忆
├─ capture.py       音频捕获: WASAPI loopback / sounddevice + 重采样 16k mono
└─ file_capture.py  文件源测试模式（推完自动 flush）
```

## 协议对齐要点（docs/协议.md）

- 二进制帧 `[4B BE seq][PCM16 mono 16k]`，100ms/帧，按实时节奏发送；
- reader 直接 `await recv()`，不轮询取消（M1 压测教训）；
- `asr_final` 整体替换该 seg 的 partial；`translation` 的 `done` 事件以完整 `text`
  为准；`seq` 水位丢弃过期 delta；
- `status: reset`（flush）清空字幕屏。

## 已知限制（M2 范围）

- macOS 点击穿透依赖 pyobjc（Cocoa `setIgnoresMouseEvents`），失败则静默降级；
- 音频仅 PCM16（Opus 通道随 M3）；
- 无 mDNS 发现，手动 `--uri`；无系统托盘（M3 Tauri 内建）；
- asyncio Queue 的跨线程投递在 CPython 下非严格线程安全（MVP 可接受，
  正式客户端在 Rust 侧用 channel 解决）。
