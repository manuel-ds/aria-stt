#!/usr/bin/env bash
# End-to-end Runpod script for the Aria-STT Phase 2 pilot (~60h balanced Italian + FLEURS test).
# Usage on a Runpod GPU pod (e.g. 1x RTX 4090 / A40 / L40S):
#   bash scripts/pod_pilot.sh
# Environment overrides:
#   DATA_DIR=/workspace/data/pilot  RUN_DIR=/workspace/runs/pilot_v0
#   PILOT_HOURS=60                  EPOCHS=40
#   SOURCE_HOURS="common_voice=25,mls=20,voxpopuli=15"
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-/workspace/data/pilot}"
RUN_DIR="${RUN_DIR:-/workspace/runs/pilot_v0}"
PILOT_HOURS="${PILOT_HOURS:-60}"
SOURCE_HOURS="${SOURCE_HOURS:-common_voice=25,mls=20,voxpopuli=15}"
EPOCHS="${EPOCHS:-40}"
VOCAB_SIZE="${VOCAB_SIZE:-512}"

cd "${REPO_DIR}"

echo "==> 1. Syncing Python environment (with data group)"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
fi
uv sync --group data

echo "==> 2. Downloading balanced Italian pilot dataset -> ${DATA_DIR}"
uv run python -m aria_stt.dataset download \
    --out "${DATA_DIR}" \
    --sources common_voice,mls,voxpopuli,fleurs \
    --max-hours "${PILOT_HOURS}" \
    --source-hours "${SOURCE_HOURS}" \
    --val-hours 1.5 \
    --test-hours 2.0

echo "==> 3. Preparing tokenizer (BPE ${VOCAB_SIZE}) and global Mel stats"
uv run python -m aria_stt.dataset prepare \
    --data "${DATA_DIR}" \
    --vocab-size "${VOCAB_SIZE}"

uv run python -m aria_stt.dataset summary --data "${DATA_DIR}"

echo "==> 4. Training Aria-STT pilot (~10.9M FastConformer + Self-Conditioned InterCTC)"
uv run python -m aria_stt.train \
    --data "${DATA_DIR}" \
    --out "${RUN_DIR}" \
    --epochs "${EPOCHS}" \
    --batch-seconds 180 \
    --max-batch-size 32 \
    --lr 1.5e-3 \
    --warmup-steps 1500 \
    --interctc-layers 4,8 \
    --silence-prob 0.04 \
    --workers 4 \
    --resume

echo "==> 5. Evaluating best checkpoint on held-out test splits (CPU 1 thread for RTFx)"
for src in common_voice mls voxpopuli fleurs; do
    uv run python -m aria_stt.eval \
        --model "${RUN_DIR}/best.safetensors" \
        --data "${DATA_DIR}" \
        --split test \
        --source "${src}" \
        --device cpu \
        --threads 1 \
        --report "${RUN_DIR}/eval_${src}.json" || true
done

echo "==> Done! Best weights and reports saved in ${RUN_DIR}"
