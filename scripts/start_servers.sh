#!/usr/bin/env bash
# Start the policy model (vLLM) and the PRM server on one GPU.
#   bash scripts/start_servers.sh <gpu> <policy model> <template> [gen port] [prm port]
#   bash scripts/start_servers.sh 0 Qwen/Qwen2.5-7B-Instruct qwen2.5 10030 10040
# templates: qwen2.5 (Qwen/Qwen2.5-7B-Instruct), llama3.1 (meta-llama/Llama-3.1-8B-Instruct),
#            granite3.3 (ibm-granite/granite-3.3-8b-instruct)
set -euo pipefail
GPU=${1:?gpu}; MODEL=${2:?policy model}; TEMPLATE=${3:?template}; GEN_PORT=${4:-10030}; PRM_PORT=${5:-10040}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p "$ROOT/logs"

# PRM first (about 16 GB in float16), then the generator with half of the GPU memory.
CUDA_VISIBLE_DEVICES=$GPU nohup python -m evidence_search.prm_server --model Qwen/Qwen2.5-Math-PRM-7B \
    --dtype float16 --port "$PRM_PORT" --tokens-per-batch 32768 > "$ROOT/logs/prm_gpu$GPU.log" 2>&1 &
CUDA_VISIBLE_DEVICES=$GPU nohup vllm serve "$MODEL" --host 127.0.0.1 --port "$GEN_PORT" \
    --chat-template "$ROOT/templates/$TEMPLATE.jinja" --max-model-len 16384 --gpu-memory-utilization 0.50 \
    --dtype bfloat16 --disable-cascade-attn > "$ROOT/logs/gen_gpu$GPU.log" 2>&1 &

echo "waiting for the servers (logs in $ROOT/logs) ..."
until curl -sf "http://127.0.0.1:$PRM_PORT/" > /dev/null; do sleep 10; done
until curl -sf "http://127.0.0.1:$GEN_PORT/health" > /dev/null; do sleep 10; done
echo "ready: generator :$GEN_PORT, PRM :$PRM_PORT"
