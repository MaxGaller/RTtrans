# RTtrans —— 实时语音识别 + 翻译悬浮字幕系统 技术方案

> 目标：在 PC 上看"生肉"视频（无字幕或外文原声）时，实时捕获系统播放的音频，本地完成语音识别（ASR）与翻译，以悬浮双语字幕形式叠加显示。
> 推理硬件：Mac mini（Apple Silicon，24GB 统一内存）。客户端平台：Windows（必须）+ macOS（应支持）。

---

## 1. 需求分析与关键决策

### 1.1 核心场景

| 项 | 内容 |
|---|---|
| 输入 | PC 正在播放的音频（视频音轨、浏览器、播放器），**不含麦克风** |
| 源语言 | 以日语、英语、韩语为主（生肉动漫/剧集/YouTube），需自动检测 |
| 目标语言 | 以中文为主，用户可切换 |
| 输出 | 始终置顶的悬浮字幕窗口：原文 + 译文双行显示 |
| 延迟 | 原文临时字幕 ≤ 1.5s，最终译文 ≤ 3s（见 §5.6 延迟预算） |
| 部署 | ASR 与翻译模型全部本地运行，无云端依赖 |

### 1.2 关键架构决策：推理服务器 + 轻客户端

模型跑在 Mac mini 上，观看端是 Windows/Mac 电脑，天然是**局域网 C/S 架构**：

```
观看 PC（Windows/Mac）                Mac mini（24GB, Apple Silicon）
┌─────────────────────┐   WebSocket   ┌──────────────────────────┐
│ 客户端应用           │ ──音频流──▶   │ 推理服务器                │
│  · 系统音频回环捕获  │ ◀─字幕事件──  │  · VAD → ASR → 翻译      │
│  · 悬浮字幕窗口      │               │  · whisper.cpp + llama.cpp│
└─────────────────────┘               └──────────────────────────┘
```

这个架构同时覆盖两种使用形态：

- **分离式（主场景）**：Windows 上看视频，Mac mini 做推理盒，走局域网。
- **一体式**：直接在 Mac mini 上看视频，客户端连 `localhost`，零网络开销。

> 附注：推理服务器本身是平台无关的 Python 服务。将来若想在 Windows 本机跑（有 NVIDIA GPU），只需换 whisper.cpp/llama.cpp 的 CUDA 后端，架构与客户端不变。

### 1.3 为什么不用现成方案

| 现成方案 | 不满足点 |
|---|---|
| Windows Live Captions / macOS 实时字幕 | 翻译能力弱或不可控，无法接自定义模型/术语表 |
| Pot/OCR 类翻译工具 | 走"截图 OCR"路线，对**无内嵌字幕的生肉**无效（本需求是 ASR 路线） |
| 各类云端实时翻译（飞书妙记等） | 云端依赖、隐私、按量计费，且字幕不可悬浮叠加 |

---

## 2. 模型选型

### 2.1 ASR（语音识别）选型

#### 候选对比

| 模型 | 参数量 | 语言 | 流式能力 | Apple Silicon 适配 | 评价 |
|---|---|---|---|---|---|
| **Whisper large-v3-turbo** | 809M | 99 种（日/韩/英/中全覆盖），自带标点 | 需自行切流（见 §5.3） | ✅ whisper.cpp + Metal，速度约为 large-v3 的 8 倍 | **推荐主力**：多语言质量/速度最平衡 |
| Whisper small / base | 244M / 74M | 同上 | 同上 | ✅ | 降级选项，质量明显下降（日语音译错误增多） |
| SenseVoice-Small | 234M | zh/en/ja/ko/yue | 非流式 | ✅（FunASR，CPU 即可） | 极快（官方称比 Whisper-large 快 15 倍），但语言面窄、需指定语言，作为**快速档备选** |
| Parakeet TDT 0.6B v3 | 600M | 25 种（以欧洲语言为主，**无中日韩**） | 原生流式（TDT 结构） | ✅（parakeet-mlx，有 realtime 示例） | 流式体验最佳，但不覆盖日语动漫场景，故不选主力 |
| Moonshine tiny/base | 很小 | 仅英语 | 非流式 | ✅ | 英语场景轻量备选 |

#### 结论：`whisper.cpp` + `ggml-large-v3-turbo`（Q5_0 量化）

理由：

1. **语言覆盖是硬需求**：生肉以日语为主、英语其次，turbo 对 99 种语言（含 ja/ko/zh/en）都有接近 large-v3 的准确率，且输出自带标点（对下游分句和翻译至关重要）。
2. **速度足够实时**：turbo 在 Apple Silicon Metal 加速下实时率（RTF）约 0.03–0.1（即 10s 音频 0.3–1s 算完，M6 只会更快，以实测为准）。"VAD 分段 + 滚动重识别"的伪流式方案（§5.3）完全跑得动。
3. **工程成熟**：whisper.cpp 是 C/C++ 实现，Metal/CoreML 后端、量化、`initial_prompt`、语言锁定、温度回退一应俱全，有 Python 绑定（pywhispercpp）可嵌入服务端。
4. **量化后极省内存**：Q5_0 约 550MB，运行时峰值 1.5–2GB。

配置要点：

- 量化档：`Q5_0`（质量≈fp16，速度更快）。追求极致速度可用 `Q4_0`，差异可接受。
- `temperature=0` + beam=1 贪心解码（字幕场景要稳定，不要发散）。
- 语言：前几个 segment 用 `auto` 检测，检测到后**锁定语言**，避免音乐段来回漂移。
- `initial_prompt`：注入"最近两句 final 文本 + 领域提示（如：动漫对话，日文）"，显著改善专有名词一致性、抑制幻觉。

### 2.2 翻译模型选型

#### 候选对比

| 模型 | 参数量 | Q4 体积 | 翻译特点 | 评价 |
|---|---|---|---|---|
| **Qwen3-8B** | 8.2B | ~5GB | 119 语种，CJK 极强，指令跟随好 | **推荐主力**：质量档 |
| **Qwen3-4B** | 4B | ~2.5GB | 同上，能力略降 | **推荐快速档**：字幕短句场景质量损失很小 |
| Gemma-3-4B/12B | 4B/12B | ~3.3/8GB | 多语言不错 | 可用备选 |
| GLM-4-9B | 9B | ~6GB | 中英强，其他语种一般 | 备选 |
| NLLB-200-distilled-1.3B | 1.3B | ~1.3GB | 专用 MT，200 语种 | 不推荐：按句孤立翻译、无上下文纠错能力，2022 年水准 |
| TowerInstruct-7B | 7B | ~4.5GB | 翻译专用微调 | 不推荐主力：语种覆盖以欧洲语言为主，日文支持弱 |

#### 结论：`llama.cpp (llama-server)` + `Qwen3-8B Q4_K_M`（质量档）/ `Qwen3-4B Q4_K_M`（快速档）

理由：

1. **"用小参数量 LLM 做翻译"的正确选型就是 Qwen3 系列**：中/日/韩/英互译质量在同尺寸里业界领先，24GB 内存跑 Q4 的 8B 毫无压力。
2. **LLM 翻译相对专用 MT 的独特优势，恰好是字幕场景刚需**：
   - 能利用**上文双语对照**保持代词、称谓、术语一致（"彼女"上一句译成"她"就不会漂移）；
   - 能**纠正 ASR 错误**（同音字、音译人名，结合语境可自动修正）；
   - 能控制**译文风格**（口语化、长度约束，适合字幕一行显示）。
3. **llama.cpp 的前缀 KV 缓存**：system prompt + 上文前缀在多句间复用，翻译延迟主要只花在生成译文字符本身，短句 0.6–1s 内出结果。
4. 部署简单：`llama-server` 自带 OpenAI 兼容 API，也可换 `ollama`（`qwen3:8b`）作为更省事的替代，代价是对缓存控制略弱。

### 2.3 辅助模型：VAD

- **silero-vad v5**（ONNX，约 2MB，CPU 单核占用极低）。
- 作用：切分语音段、抑制 Whisper 在音乐/静音段的幻觉。业界实时字幕方案的事实标准。

### 2.4 内存预算（Mac mini 24GB）

| 组件 | 常驻内存 |
|---|---|
| macOS 系统 + 桌面 | ~4GB |
| llama-server + Qwen3-8B Q4（ctx 8k） | ~6.5GB |
| whisper.cpp turbo Q5（含 Metal 缓冲） | ~2GB |
| silero-vad + FastAPI 服务 | ~0.5GB |
| **合计** | **~13GB，余量充足** |

> 余量说明：还可以开"极客质量档"Qwen3-14B Q4（~9GB，总占用 ~16GB）或 32B-Q3（紧张，不建议）。默认 8B 是延迟与质量的最优平衡点。

### 2.5 性能预估（M6 按 ≥ M4 Pro 保守估算，部署时以实测为准）

| 推理 | 单次耗时 |
|---|---|
| turbo Q5 识别 6s 滚动窗口 | 200–600ms |
| turbo Q5 识别整段（5–15s 语音） | 300ms–1.5s |
| Qwen3-8B Q4 首 token | 150–300ms |
| Qwen3-8B Q4 生成 30 token 短句 | 0.6–1s（流式逐字显示） |
| Qwen3-4B Q4 同上 | 约减半 |

---

## 3. 部署方案（Mac mini 推理服务器）

### 3.1 运行时栈

```
launchd 常驻服务
 └─ Python 3.11+（uv 管理虚拟环境）
     ├─ FastAPI + uvicorn（WebSocket 服务，局域网监听）
     ├─ pywhispercpp（whisper.cpp 绑定，Metal 后端，多线程安全调用）
     ├─ onnxruntime + silero-vad（CPU）
     └─ HTTP 调用 llama-server（llama.cpp，Metal，--cache-prompt）
```

- **ASR 进程内嵌**：whisper.cpp 通过 C API 绑定进 Python 进程，避免每次调用起进程；Metal context 常驻。
- **LLM 独立进程**：`llama-server` 作为子进程托管（崩溃自动重启），服务端通过 OpenAI 兼容接口调用，天然支持流式输出与前缀缓存。
  ```bash
  llama-server -m models/Qwen3-8B-Q4_K_M.gguf \
    -ngl 99 -c 8192 --cache-prompt -fa \
    --host 127.0.0.1 --port 8012
  ```
- 模型文件（`models/` 目录，gitignore）：
  - `ggml-large-v3-turbo-q5_0.bin`（~550MB，HuggingFace `openai/whisper-large-v3-turbo` 的 ggml 版）
  - `Qwen3-8B-Q4_K_M.gguf` / `Qwen3-4B-Q4_K_M.gguf`（~5GB / ~2.5GB，`Qwen/Qwen3-8B-GGUF`）
  - `silero_vad.onnx`（~2MB）
  - 下载脚本走 HF 官方或 `HF_ENDPOINT=https://hf-mirror.com` 镜像（国内网络）。

### 3.2 服务化与网络

| 项 | 方案 |
|---|---|
| 常驻 | launchd plist（`Deploy/com.rttrans.server.plist`），开机自启、崩溃重启、日志轮转 |
| 发现 | mDNS/Bonjour 广播 `_rttrans._tcp`，客户端自动发现局域网内的 Mac mini |
| 安全 | WebSocket 握手带 token（配置文件随机生成）；仅局域网可达，绑定明确接口 |
| 并发 | 单字幕流串行推理（硬件只服务一个人看视频）；多客户端连接只允许 1 路音频活跃，其余只读（多方同看一副字幕） |
| 健康检查 | `/healthz`：各模型就绪状态、内存占用、当前会话统计 |

### 3.3 模型热切换

配置文件声明两个 profile，运行时可切：

```jsonc
// server_config.json
{
  "asr": { "model": "models/ggml-large-v3-turbo-q5_0.bin", "lang": "auto-then-lock" },
  "llm": {
    "profiles": {
      "quality": { "model": "models/Qwen3-8B-Q4_K_M.gguf", "ctx": 8192 },
      "fast":    { "model": "models/Qwen3-4B-Q4_K_M.gguf", "ctx": 4096 }
    }
  }
}
```

---

## 4. 系统架构设计

### 4.1 总体数据流

```mermaid
flowchart LR
  subgraph Client["客户端（Windows / macOS）"]
    A[系统音频回环捕获<br/>WASAPI loopback / ScreenCaptureKit] --> B[重采样 16k mono PCM]
    B --> C[Opus 编码 可选]
    C --> D[WebSocket 发送]
    E[悬浮字幕窗口渲染<br/>原文/译文/样式]
  end
  subgraph Server["推理服务器（Mac mini）"]
    F[WS 会话/鉴权/抖动缓冲] --> G[Silero VAD]
    G --> H[ASR 引擎 whisper.cpp turbo<br/>滚动partial + 段级final]
    H --> I[分句装配]
    I --> J[LLM 翻译 Qwen3<br/>前缀缓存 + 流式]
    J --> K[字幕事件下发]
  end
  D --> F
  K --> E
```

### 4.2 音频通路

- 客户端采集系统输出（通常 44.1/48kHz float 立体声）→ 客户端侧完成**重采样到 16kHz 单声道 PCM16**（ASR 标准输入，带宽需求从 1.5Mbps 降到 256kbps）。
- 传输默认 PCM16 分帧（每帧 100ms，带 4 字节序号的轻量头）；Wi-Fi 环境差时可切 Opus 20ms 帧（ monocase 16k，再省 80% 带宽，解码后同样送 VAD/ASR）。
- 服务端维护 500ms 抖动缓冲 + 乱序重排，按需丢帧保实时（音频晚到 1s 以上直接丢）。

### 4.3 流式 ASR 算法（核心设计）

whisper.cpp 无原生流式，采用业界实时字幕方案通行的 **"VAD 分段 + 滚动窗口重识别 + 前缀稳定化"** 策略：

1. **VAD 切段**：silero-vad 每 30ms 输出语音概率。
   - 开始说话：连续 ~150ms 概率 > 0.5 → 打开 segment；
   - 结束说话：连续 **600ms 概率 < 0.35** → 关闭 segment（最短 300ms 过滤咳嗽，最长 30s 强切防丢）。
2. **说话中（partial 通道）**：维护最近 ~6s 滚动缓冲，每 1s 跑一次 turbo（贪心、温度 0）。将新结果与上次 partial 做序列对齐（LCS/difflib）：**稳定前缀**（本次与上次一致的部分）立即作为 partial 事件下发，抖动的尾部不下发。→ 用户在开口后约 1–1.5s 看到逐步增长的原文。
3. **静默后（final 通道）**：segment 关闭触发，对完整段重跑一次（带 `initial_prompt` = 最近两句 final 原文 + 领域/术语提示），得到带标点的 final 原文 → 事件下发并送入翻译。
4. **幻觉抑制**（Whisper 在音乐/噪声段的通病）：
   - VAD 门控（根本手段：非语音不进 ASR）；
   - `no_speech_prob` 阈值 + 温度回退策略（whisper.cpp 内建）；
   - 重复 n-gram 检测（"谢谢观看"式复读）直接丢弃；
   - 音乐检测（段长 > 20s 且 partial 无变化）静默该段。
5. **进阶替换项**（不阻塞主线，二期可换）：faster-whisper + SimulStreaming（LocalAgreement 策略）可把 partial 延迟压到 ~500ms，但其 CTranslate2 后端在 Mac 上无 Metal 加速；当前方案在 Apple Silicon 上更快、更可控。

### 4.4 翻译通路

1. **触发**：final 文本按标点（。．！？.!? …）分句；一句完成（或累计 40 字仍无标点则强制断）→ 入翻译队列。**翻译单位 = 句**。
2. **Prompt 组装**（利用 llama.cpp 前缀缓存，静态部分只算一次 KV）：

   ```
   [system / 静态前缀，命中 KV 缓存]
   你是专业字幕译者。将{源语言}的语音识别文本译成{目标语言}：
   - 忠实原意，口语化，译文长度尽量不超过原文的 1.3 倍（字幕单行显示）
   - 识别文本可能同音有误，结合上下文合理纠正
   - 遵守【术语表】；人名/专有名词按术语表译
   - 只输出译文本身

   [上文，每句追加，命中增量缓存]
   【术语表】かぐや=辉夜, 提督=提督
   【上文】原文：… 译文：…
   【待译】(ASR)今夜は月が綺麗ですね
   ```

3. **流式下发**：LLM token 流式产出，翻译事件逐 token 转发，客户端字幕"打字机式"更新，体感延迟 = 首 token 延迟（150–300ms）而非整句完成。
4. **上下文管理**：滑动保留最近 2–3 句双语对照；对话每 30 句生成一次 50 字剧情摘要替换远端历史（防上下文窗口漂移、控 KV 内存）。
5. **可选 partial 翻译**（激进低延迟模式）：用 4B 快速档对 partial 稳定前缀每 2s 增量翻译一次，final 到达后覆盖。默认关闭（质量抖动）。
6. **背压与丢弃**：翻译队列深度 > 3 句时，合并/跳过最旧未译句（观众已看过的历史不值得补译），保证不越积越落后。

### 4.5 字幕事件协议（WebSocket JSON）

```jsonc
// C→S 文本帧
{ "type": "hello", "token": "…",
  "session": { "source_lang": "auto", "target_lang": "zh",
               "llm_profile": "quality", "audio_format": "pcm16",
               "glossary": [{ "src": "かぐや", "dst": "辉夜" }] } }
{ "type": "control", "action": "flush" }          // 手动切段
{ "type": "control", "action": "set", "k": "target_lang", "v": "en" }

// C→S 二进制帧：[4B 序号][PCM16 mono 16k，100ms]

// S→C
{ "type": "asr_partial", "t": 1719, "text": "今夜は月が綺麗", "seg_id": 42 }
{ "type": "asr_final",   "t": 2840, "seg_id": 42, "lang": "ja",
  "text": "今夜は月が綺麗ですね。" }
{ "type": "translation", "seg_id": 42, "profile": "quality",
  "delta": "今晚", "done": false }                 // 流式增量
{ "type": "translation", "seg_id": 42, "profile": "quality",
  "text": "今晚月色真美。", "done": true, "latency_ms": 780 }
{ "type": "status", "state": "listening|speaking|music", "rtf": 0.06 }
{ "type": "error", "code": "asr_lag", "msg": "…" }
```

语义约定：`seg_id` 单调递增；`asr_final` 到达后客户端清除该 seg 的 partial 残影；翻译 delta 按 seg 顺序拼接。

### 4.6 延迟预算（端到端）

| 环节 | partial 原文 | final 译文 |
|---|---|---|
| 采集 + 重采样 | 50ms | 50ms |
| 网络（LAN） | 5–20ms | 5–20ms |
| VAD 静默判定 | — | 600ms（固有，可调 400ms 激进档） |
| ASR（1s 周期 / 整段） | ~1s（含周期等待） | 300ms–1s |
| LLM 翻译（流式首字） | — | 150–300ms |
| **合计（p90 目标）** | **≈1.2–1.5s** | **≈1.7–2.8s** |

> 与人工字幕组延迟（数小时～数天）和手机同传 App（2–5s）相比，该指标对"看生肉"完全够用；原文 partial 先行保证了"听不懂但跟得上"的体验。

### 4.7 客户端模块设计

**技术选型：Tauri v2（Rust + 系统 WebView）**，备选 Electron（重但生态熟）；**MVP 阶段用 Python 客户端先验证链路**（见 §6 里程碑 M2）。

选 Tauri 的理由：悬浮字幕窗要求极低资源占用（视频全屏时不能抢解码资源），Tauri 安装包 ~10MB、内存 ~80MB，且透明置顶窗、全局快捷键、托盘均为内建能力；Rust 侧同时承担音频捕获与 WebSocket，无 Node 中间层。

```
┌─ Tauri 客户端 ──────────────────────────────┐
│ Rust 核心                                   │
│  · capture: WASAPI loopback (Win) / SCK (mac)│
│  · resample: 48k stereo f32 → 16k mono i16  │
│  · ws: 连接/重连/心跳、事件总线             │
│ WebView UI（字幕窗 + 设置窗）               │
│  · 字幕窗: 原文行+译文行, CSS 动画          │
│  · 设置: 源/目标语言、样式、术语表、延迟档  │
└─────────────────────────────────────────────┘
```

#### 平台音频捕获（差异最大的一层，抽象成 trait）

| 平台 | 方案 | 说明 |
|---|---|---|
| **Windows** | **WASAPI loopback**（共享模式） | 系统音频捕获的标准做法，**无需装虚拟声卡驱动**。Rust 用 `wasapi` crate 或 `miniaudio`；可指定捕获"默认输出设备"或任一播放设备（多音响场景）。48kHz float32 流。 |
| **macOS** | **ScreenCaptureKit**（macOS 13+） | 可按**单个应用**捕获其音频（如只抓播放器，不抓系统提示音），需用户授予"屏幕录制"权限（TCC），首启向导引导。Rust 经 `objc2-screencapturekit` 绑定，或独立 Swift 小助手进程。 |
| macOS 备选 | BlackHole 2ch 虚拟声卡 | 零权限但要把系统输出切到 Multi-Output Device，全局生效（抓所有声音）。作为 SCK 不可用时的兜底开关。 |

#### 悬浮字幕窗

- 无边框、透明、始终置顶、不抢焦点（`skip_taskbar` + 不激活）、可开关"点击穿透"（追剧时鼠标直接穿透到播放器）；
- 双行布局：上原文（小、半透明）、下译文（大、高亮）；双语可各自开关；自动换行最多 2 行 + 淡出滚动；
- 可调：字号/字体/颜色/描边/背景不透明度/屏幕位置（默认底部居中，拖拽记忆）；样式预设（白字黑边适合亮场景 / 黄字黑边）；
- 全局快捷键：显隐字幕、锁屏穿透切换、手动 flush；
- 托盘常驻：状态（已连接 Mac mini / 延迟 / 当前语言）。

---

## 5. 落地实现计划

### 5.1 里程碑

| 阶段 | 内容 | 产出/验收 | 工期（单人） |
|---|---|---|---|
| **M0 原理验证** | Mac mini 上命令行管道：视频文件 → 分块喂 whisper.cpp → Qwen3 翻译 → 生成双语 SRT | 验证 turbo 日语识别质量、翻译质量与单次延迟；确定量化档 | 2–4 天 |
| **M1 推理服务器** | FastAPI + WS 流式管道（VAD→ASR→分句→翻译→事件）；`scripts/` 里用 ffmpeg/麦克风做测试源 | CLI 测试客户端看到流式 partial/final/翻译事件；1 小时压测内存稳定 | 1–2 周 |
| **M2 Windows MVP** | Python 客户端：PyAudioWPatch（WASAPI loopback）+ PyQt 无边框置顶悬浮窗 | Windows 上看本地视频，全链路字幕跑通（丑但能用） | 3–5 天 |
| **M3 正式客户端（Tauri）** | Rust 捕获模块、WS、字幕窗/设置窗/托盘/快捷键、mDNS 自动发现 | Windows 安装包；延迟达 §4.6 指标；样式可用 | 2–4 周 |
| **M4 macOS 客户端** | ScreenCaptureKit 捕获 + 权限向导；打包 .dmg；一体式（localhost）模式验证 | mac 双形态可用 | 1–2 周 |
| **M5 打磨** | 术语表管理 UI、partial 翻译低延迟档、双语 SRT 回放导出、断句/幻觉调优、长时间运行回归 | "看一季动漫"级稳定性 | 持续 |

> 关键路径提示：M0 一天内就能给出"这套模型组合行不行"的结论，**先做 M0 再投入客户端开发**。

### 5.2 仓库结构

```
rttrans/
├─ server/                     # 推理服务器（Python）
│  ├─ app/
│  │  ├─ main.py               # FastAPI WS 入口、会话/鉴权
│  │  ├─ audio.py              # 分帧、重采样、抖动缓冲
│  │  ├─ vad.py                # silero-vad 封装、段状态机
│  │  ├─ asr.py                # whisper.cpp 封装 + §4.3 滚动算法
│  │  ├─ segmenter.py          # 分句、段装配
│  │  ├─ translate.py          # llama-server 客户端、prompt 组装、流式
│  │  ├─ glossary.py           # 术语表
│  │  └─ protocol.py           # 事件模型（pydantic）
│  ├─ scripts/download_models.sh
│  ├─ deploy/com.rttrans.server.plist
│  └─ pyproject.toml           # uv 管理
├─ clients/
│  ├─ tauri/                   # 正式客户端（Rust + WebView）
│  │  ├─ src-tauri/src/capture/{mod.rs, wasapi.rs, sck.rs}
│  │  ├─ src-tauri/src/ws.rs
│  │  └─ src/                  # 字幕窗/设置窗 UI
│  └─ pymvp/                   # M2 验证客户端
├─ docs/
│  └─ 协议.md
└─ RTtrans-技术方案.md
```

### 5.3 服务端核心伪码（M1 骨架）

```python
# app/main.py（骨架，展示数据流与并发结构）
async def stream(ws: WebSocket):
    session = await handshake(ws)                 # hello + token
    pipeline = Pipeline(session)                  # 持有 vad/asr/translator 状态
    async for msg in ws.iter_bytes():             # 二进制音频帧
        pcm = jitter_buffer.push(msg)             # 重排/丢帧
        partial_or_final = pipeline.vad.feed(pcm) # 返回 None/partial 事件/关闭段
        if ev := partial_or_final:
            await ws.send_json(ev)
        if seg := pipeline.vad.pop_closed():      # 段关闭 → final ASR
            final = await asyncio.to_thread(pipeline.asr.transcribe, seg,
                                            prompt=pipeline.prompt())
            await ws.send_json({"type": "asr_final", **final})
            pipeline.segmenter.push(final.text)
            for sent in pipeline.segmenter.drain():      # 完整句子 → 翻译
                async for delta in pipeline.translate.stream(sent):
                    await ws.send_json(delta)             # 流式译文
    # 心超时/断开 → pipeline.reset()（回收 KV、清上下文）

# app/asr.py：partial 通道（1s 周期任务）
async def partial_loop(ws, pipeline):
    while pipeline.speaking:
        text = await asyncio.to_thread(
            pipeline.asr.transcribe, pipeline.rolling_window(6.0), greedy=True)
        stable = align_stable_prefix(text, pipeline.last_partial)  # LCS 稳定化
        if stable != pipeline.last_partial:
            pipeline.last_partial = stable
            await ws.send_json({"type": "asr_partial", "text": stable})
        await asyncio.sleep(1.0)
```

### 5.4 关键工程细节清单

- **whisper.cpp 调用**：`pywhispercpp` 绑定常驻 Metal context；partial 与 final 共用 context（whisper.cpp 的 context 非线程安全，服务端用单工作线程 + 队列串行化，天然满足"单用户独占"）。
- **llama-server 参数**：`-ngl 99`（全量 GPU 层）、`--cache-prompt`（前缀复用）、`-fa`（flash attention）、`-c 8192`；`max_tokens` 按句长动态设置（≈ 原文 token×2+40），temperature 0.2。
- **长时间运行**：llama KV 按"滑动上文"天然有界；whisper context 无状态泄漏；每日定时 `healthz` 自检 + 模型自动重载；日志按大小轮转。
- **重采样**：客户端 Rust 侧用 `rubato`（高质量 sinc）；MVP Python 用 `soxr`。
- **时钟**：字幕事件带服务端相对时间戳（音频样本数换算），客户端按播放对齐，方便日后导出 SRT。

### 5.5 测试与验收

| 项 | 指标 |
|---|---|
| 延迟 | 语音开始→partial ≤1.5s（p90）；静默→译文 ≤3s（p90） |
| ASR 质量 | 5 段不同源（日/英动漫、YouTube、访谈）人工评分，可懂度 ≥4/5；音乐段无幻觉字幕输出 |
| 翻译质量 | 术语表命中率 100%；上文代词一致性抽查无漂移 |
| 稳定性 | 1 集剧（24min）连续运行零崩溃；服务器 RSS 无增长；网络闪断 5s 内自动恢复 |
| 平台 | Windows 10/11（含无管理员权限安装）；macOS 13+（一体式 + 分离式） |

---

## 6. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| Whisper 在音乐/静音段幻觉 | 屏幕刷"感谢观看" | VAD 门控 + no_speech 阈值 + 重复 n-gram 检测（§4.3.4），实测中这是最大质量变量，M0 专项调参 |
| 翻译延迟尖刺（长句/口胡） | 字幕滞后越积越多 | 流式输出 + 背压丢弃旧句（§4.4.6）+ 4B 快速档一键切换 |
| 生肉音质差（压缩/背景乐/角色音） | ASR 错误率高 | 可选前置降噪（RNNoise）；initial_prompt 注入作品背景；术语表纠偏；实在差再考虑云端大模型 fallback（可插拔接口预留） |
| Wi-Fi 抖动 | 音频断续 | Opus 通道 + 抖动缓冲 + 丢帧保实时（§4.2） |
| macOS 屏幕录制权限劝退 | 一体式体验 | 首启引导 + BlackHole 兜底开关 |
| Windows 独占模式音频设备 | 捕获无声 | 统一用共享模式 loopback；文档注明"关闭播放器独占输出" |
| 上下文漂移/主题切换 | 翻译风格跑偏 | 滑动窗口 + 周期摘要（§4.4.4）；手动 flush 重置上下文快捷键 |

---

## 7. 扩展路线（本期不做，接口预留）

- 云端 fallback：翻译/ASR 接口抽象成 provider，可切 DeepL / GPT / Deepgram（质量上限更高，牺牲隐私）。
- 双语 SRT / ASS 导出：事件已带时间戳，回放生成字幕文件。
- 多目标语言同时输出（如同时译中英）。
- 浏览器插件形态：直接抓标签页音频（`chrome.tabCapture`），省掉本地客户端。

---

## 8. 参考资料

- whisper.cpp（Metal/量化/服务器/流式示例）：https://github.com/ggml-org/whisper.cpp
- Whisper large-v3-turbo（809M，8× 加速）：https://huggingface.co/openai/whisper-large-v3-turbo
- Qwen3 系列（多语言，119 语种）：https://huggingface.co/Qwen/Qwen3-8B 及 GGUF 版本
- llama.cpp / llama-server（前缀缓存、Metal）：https://github.com/ggml-org/llama.cpp
- silero-vad：https://github.com/snakers4/silero-vad
- SimulStreaming（流式 Whisper，LocalAgreement，进阶替换项）：https://github.com/ufal/whisper_streaming
- SenseVoice-Small（快速档备选）：https://github.com/FunAudioLLM/SenseVoice
- parakeet-mlx（原生流式，欧洲语言）：https://github.com/awni/mlx-parakeet
- ScreenCaptureKit（macOS 应用级音频捕获）：Apple Developer 文档
- WASAPI loopback（Windows 系统音频捕获）：Microsoft 文档 / PyAudioWPatch

> 注：文中性能数字（RTF、tok/s、内存）为基于 M4 级 Apple Silicon 的保守估计，M6 实测只会更好；M0 阶段第一时间实测校准。
