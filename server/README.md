# RTtrans 推理服务器（M1）

局域网实时字幕推理服务：系统音频流 → VAD → 流式 ASR → 分句 → 流式翻译 → 字幕事件。

技术栈（审核意见 v2 修订）:

| 组件 | 选型 | 说明 |
|---|---|---|
| ASR | Qwen3-ASR-1.7B（MLX，8bit） | 原生流式，`stable_text` 单调前缀免 LCS 对齐；快速档 0.6B 同栈 |
| 翻译 | Hy-MT3-1.8B（mlx-lm server，8bit） | 专用 MT；质量档 Hy-MT3-7B-4bit 热切换 |
| VAD | silero-vad v5（ONNX，CPU） | 150ms 开段 / 600ms 关段 / 30s 强切 |

## 快速开始

```bash
# 1. 依赖 + 模型（~4GB minimal）
uv sync
./scripts/download_models.sh minimal

# 2. 启动（默认 127.0.0.1:8010；局域网分离式用 --host 0.0.0.0）
uv run python -m uvicorn rttrans_server.main:app --host 127.0.0.1 --port 8010

# 3. 健康检查（两个模型 ready 后 status=ok）
curl http://127.0.0.1:8010/healthz

# 4. 端到端测试（日语 TTS 文件 → 字幕事件）
uv run python scripts/test_client.py file tests/audio/ja_test.wav
uv run python scripts/test_client.py say "今夜は月が綺麗ですね"   # say TTS 实时源
uv run python scripts/test_client.py mic                          # 麦克风（需 sox）
```

首次启动自动生成 `server_config.json`（含随机 token，测试客户端自动读取）。

## 配置（server_config.json）

```jsonc
{
  "host": "127.0.0.1",      // 分离式改 "0.0.0.0"
  "port": 8010,
  "token": "…",             // 空 = 免鉴权（仅本地调试）
  "asr": {
    "model_path": "models/Qwen3-ASR-1.7B-8bit",
    "language": "auto",     // auto = 首段检测后锁定；或 "Japanese"
    "chunk_size_sec": 1.0   // partial 节奏（官方默认 2.0）
  },
  "llm": {
    "profile": "fast",      // fast=1.8B / quality=7B
    "port": 8012
  },
  "vad": { "end_ms": 600 }, // 关段灵敏度（激进低延迟 400）
  "glossary": [{ "src": "かぐや", "dst": "辉夜" }]
}
```

## 协议（WS /stream）

见 `docs/协议.md`（项目根）与 `src/rttrans_server/protocol.py`。

- C→S 文本: `hello`（鉴权+会话参数）、`control`（flush / set target_lang、llm_profile、glossary…）
- C→S 二进制: `[4B BE 序号][PCM16 mono 16k]`（100ms/帧建议）
- S→C: `hello_ack`、`asr_partial`（稳定前缀）、`asr_final`（两遍定稿整句）、
  `translation`（流式 delta + done 汇总，带会话级 `seq`）、`status`、`error`

连接策略: 同一时刻 1 路 active（推音频），其余连接 hello 里 `source_lang="__passive__"`
即为只读镜像（多方同看一副字幕）。

## 模块

```
src/rttrans_server/
├─ main.py        FastAPI 入口: WS 会话/鉴权/active-passive/healthz
├─ pipeline.py    会话管道: VAD→流式ASR→两遍定稿→分句→翻译队列→背压
├─ asr.py         mlx-qwen3-asr 封装（单线程 executor 串行化）
├─ translate.py   mlx-lm server 子进程托管 + OpenAI SSE 流式 + Hy-MT3 模板
├─ vad.py         silero-vad 状态机（preroll 回灌 / 最短段过滤 / 强切）
├─ segmenter.py   分句（标点切分 + 40 字强制断）
├─ glossary.py    术语表（Hy-MT3 术语模板）
├─ audio.py       帧解析/序号/样本时钟
├─ protocol.py    事件模型（pydantic）
└─ config.py      server_config.json
```

## 设计要点（对应审核意见）

- **两遍定稿**（partial 流式 + final 整段重解）: 翻译只吃 final 结果——livecaption 验证过的做法；
- **背压不跳句**: 积压≥3 发 `status:lagging`，≥5 丢整队+重对齐（宁可少一行，不可错位）;
- **无摘要机制**: 滑动上文 3 句 + 用户手填 `background_text`；
- **语言锁定**: 首段 auto 检测后锁定，防音乐段漂移；
- **幻觉抑制**: VAD 门控为主，定稿空文本/纯标点直接不下发（无"音乐段"猜测）。

## 已知限制（M1 范围）

- 音频格式仅 PCM16（Opus 通道随 M2/M3 客户端引入）;
- 未做 launchd plist 与 mDNS（M3/M4）;
- `final flush` 在 ASR 忙时最长等 15s（单用户串行推理的固有约束）。
