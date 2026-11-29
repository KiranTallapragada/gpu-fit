#!/usr/bin/env bash
# Calibrate gpu-fit's extensible-KV-cache model (vLLM >= 0.34) on one GPU.
# Runs on the GPU host. Public models only. Writes results/<gpu>-vllm<ver>.tsv.
#
#   bash calibrate-034.sh            # install vLLM 0.34.x into ~/vllm034 if needed, then measure
#
# Measures dense models across widths (Qwen3 4B/8B/14B), an FP8 checkpoint, an MoE and a
# multimodal model, at --max-num-seqs 32 and 256, so CUDA context, transient peak and the
# persistent overhead can be separated. Each server is stopped before the next starts.
set -uo pipefail
cd "$(dirname "$0")"

VENV=${VENV:-$HOME/vllm034}
if [ ! -x "$VENV/bin/vllm" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q "vllm>=0.34,<0.35"
fi
ver=$("$VENV/bin/python" -c 'import vllm;print(vllm.__version__)')
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | awk '{print tolower($NF)}')
out="results/${gpu}-vllm${ver}.tsv"
echo "vLLM $ver on $gpu -> $out"

export VLLM="$VENV/bin/vllm" KV_DTYPES=auto CONTEXT=32768
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$mem" -gt 40000 ]; then   # L40S / A100 / H100 class
  MAX_NUM_SEQS=32  bash measure.sh "$out" Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-8B-FP8 \
    Qwen/Qwen3-30B-A3B-FP8 Qwen/Qwen2.5-VL-7B-Instruct
  MAX_NUM_SEQS=256 bash measure.sh "$out" Qwen/Qwen3-8B Qwen/Qwen3-14B
  KV_DTYPES=fp8 MAX_NUM_SEQS=32 bash measure.sh "$out" Qwen/Qwen3-8B
else                            # 24 GB class (L4, A10G)
  MAX_NUM_SEQS=32  bash measure.sh "$out" Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B-FP8 \
    Qwen/Qwen2.5-VL-3B-Instruct
  MAX_NUM_SEQS=256 bash measure.sh "$out" Qwen/Qwen3-4B Qwen/Qwen3-8B-FP8
  KV_DTYPES=fp8 MAX_NUM_SEQS=32 bash measure.sh "$out" Qwen/Qwen3-4B
fi
echo CALIBRATION_DONE
