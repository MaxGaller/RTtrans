#!/usr/bin/env bash
# RTtrans 推理服务器模型下载脚本（全 MLX 统一部署版）
#
# 部署栈（全部 Apple Silicon / MLX）:
#   ASR: mlx-qwen3-asr   ← mlx-community/Qwen3-ASR-*-8bit (safetensors)
#   MT : mlx-lm server   ← netprojects/Hy-MT3-*-MLX-*     (safetensors)
#   VAD: onnxruntime     ← silero_vad.onnx
#
# 用法:
#   ./download_models.sh all        # ASR 1.7B+0.6B, MT 1.8B+7B, VAD（~8GB）
#   ./download_models.sh minimal    # ASR 1.7B + MT 1.8B + VAD（~4GB, M0 最小集）
#   ./download_models.sh asr|mt
#
# 网络（三档，自动探测）:
#   1. 设 PROXY=http://127.0.0.1:7890  → 走代理直连 huggingface.co（最快，实测 5MB/s+）
#   2. 无代理设 USE_HF=1              → 直连 huggingface.co（海外网络）
#   3. 默认                           → hf-mirror.com（国内无代理时）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="$ROOT/models"
mkdir -p "$MODELS_DIR"

# --- 网络通道决策 ---
PROXY="${PROXY:-}"
USE_HF="${USE_HF:-0}"

if [ -n "$PROXY" ]; then
  # 显式指定代理: 直连 HF 官方
  export https_proxy="$PROXY" http_proxy="$PROXY"
  export HF_ENDPOINT="https://huggingface.co"
  export NO_PROXY="localhost,127.0.0.1"
  echo "[net] 经代理 $PROXY 直连 huggingface.co"
elif [ "$USE_HF" != "1" ]; then
  # 自动探测常见本地代理端口 (Clash 7890 / V2Ray 10809 / Surge 6152)
  for p in 7890 10809 6152 1087; do
    if curl -s -m 3 -o /dev/null --proxy "http://127.0.0.1:$p" \
         "https://huggingface.co/api/models?limit=1" 2>/dev/null; then
      PROXY="http://127.0.0.1:$p"
      export https_proxy="$PROXY" http_proxy="$PROXY" NO_PROXY="localhost,127.0.0.1"
      export HF_ENDPOINT="https://huggingface.co"
      echo "[net] 自动探测到本地代理 $PROXY, 直连 huggingface.co"
      break
    fi
  done
fi

if [ -z "$PROXY" ] && [ "$USE_HF" != "1" ]; then
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  echo "[net] 未发现本地代理, 走 hf-mirror.com (若速度慢, 设 PROXY=http://127.0.0.1:7890 重跑)"
fi

hf_download() {  # $1=repo_id  $2=本地目录名  [$3..=allow_patterns]
  local repo="$1" dir="$2"; shift 2
  if [ -d "$MODELS_DIR/$dir" ] && [ -n "$(ls -A "$MODELS_DIR/$dir" 2>/dev/null)" ]; then
    echo "  [skip] $dir 已存在"; return
  fi
  echo "  下载 $repo → $MODELS_DIR/$dir (via ${HF_ENDPOINT:-huggingface.co})"
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" "${@:-}" --local-dir "$MODELS_DIR/$dir"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --local-dir "$MODELS_DIR/$dir" "$@"
  else
    python3 -c "
import sys
from huggingface_hub import snapshot_download
repo, local_dir = sys.argv[1], sys.argv[2]
allow = [a for a in sys.argv[3:] if a]
snapshot_download(repo, local_dir=local_dir, allow_patterns=(allow or None))
" "$repo" "$MODELS_DIR/$dir" "$@"
  fi
}

dl_silero() {
  [ -s "$MODELS_DIR/silero_vad.onnx" ] && { echo "== silero-vad [skip] 已存在"; return; }
  echo "== silero-vad v5 (ONNX, ~2MB)"
  # GitHub raw 国内经常超时: 依次尝试 代理直连 → gh-proxy 镜像 → GitHub raw
  local src=""
  if [ -n "$PROXY" ] || curl -s -m 8 -o /dev/null -w '%{http_code}' \
      'https://github.com' 2>/dev/null | grep -q 200; then
    src="https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
  else
    src="https://gh-proxy.com/https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
  fi
  curl -sSL --retry 3 -o "$MODELS_DIR/silero_vad.onnx" "$src" \
    || curl -sSL --retry 3 -o "$MODELS_DIR/silero_vad.onnx" \
      "https://gh-proxy.com/https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
}

dl_asr() {
  echo "== ASR 质量档: Qwen3-ASR-1.7B 8bit MLX (~2GB)"
  hf_download "mlx-community/Qwen3-ASR-1.7B-8bit" "Qwen3-ASR-1.7B-8bit"
  echo "== ASR 快速档: Qwen3-ASR-0.6B 8bit MLX (~0.8GB)"
  hf_download "mlx-community/Qwen3-ASR-0.6B-8bit" "Qwen3-ASR-0.6B-8bit"
}

dl_mt() {
  echo "== MT 默认档: Hy-MT3-1.8B MLX 8bit (~1.9GB)"
  hf_download "netprojects/Hy-MT3-1.8B-MLX-8bit" "Hy-MT3-1.8B-MLX-8bit"
  echo "== MT 质量档: Hy-MT3-7B MLX 4bit (~4.2GB)"
  hf_download "netprojects/Hy-MT3-7B-MLX-4bit" "Hy-MT3-7B-MLX-4bit"
}

case "${1:-all}" in
  all)     dl_silero; dl_asr; dl_mt ;;
  minimal) dl_silero; hf_download "mlx-community/Qwen3-ASR-1.7B-8bit" "Qwen3-ASR-1.7B-8bit"; hf_download "netprojects/Hy-MT3-1.8B-MLX-8bit" "Hy-MT3-1.8B-MLX-8bit" ;;
  asr)     dl_asr ;;
  mt)      dl_mt ;;
  *) echo "用法: $0 {all|minimal|asr|mt}"; exit 1 ;;
esac

echo ""
echo "✔ 完成, 模型位于 $MODELS_DIR :"
du -sh "$MODELS_DIR"/* 2>/dev/null | sort -h
echo ""
echo "下一步验证（M0 前置检查）:"
echo "  1. ASR:  pip install mlx-qwen3-asr && mlx-qwen3-asr --model $MODELS_DIR/Qwen3-ASR-1.7B-8bit test.wav --language Japanese"
echo "  2. MT :  pip install mlx-lm && mlx_lm.server --model $MODELS_DIR/Hy-MT3-1.8B-MLX-8bit"
echo "     curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \\"
echo "       -d '{\"messages\":[{\"role\":\"user\",\"content\":\"将以下文本翻译为中文，只需要输出翻译后的结果：今夜は月が綺麗ですね\"}]}'"