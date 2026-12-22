#!/usr/bin/env bash
# Full run on one GPU: serve an open coding model with vLLM, then 9 tasks x 20 layouts for all three methods.
set -eo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}
pip install -q "vllm>=0.6.4"
python run_eval.py --oracle --seeds 20 --workers 16
vllm serve "$MODEL" --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90 > out/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -sf localhost:8000/v1/models >/dev/null && break; sleep 10; done
python run_eval.py --seeds 20 --workers 16 --base-url http://localhost:8000/v1 --model "$MODEL"
kill %1 || true
