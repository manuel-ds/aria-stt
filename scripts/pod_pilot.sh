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
RUN_PHONEME_ABLATION="${RUN_PHONEME_ABLATION:-true}"
ARIA_TTS_COMMIT="${ARIA_TTS_COMMIT:-ec5ba4dfa8d2060a811323d2024b03f4783923df}"
USE_SYSTEM_PYTHON="${USE_SYSTEM_PYTHON:-false}"

cd "${REPO_DIR}"

if [[ "${USE_SYSTEM_PYTHON}" == "true" ]]; then
    PY=(python3)
    echo "==> 1. Using pre-configured system Python ($(python3 --version))"
else
    echo "==> 1. Syncing Python environment (with data group)"
    if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="${HOME}/.local/bin:${PATH}"
    fi
    uv sync --group data
    if [[ "${RUN_PHONEME_ABLATION}" == "true" ]]; then
        echo "==> 1b. Installing aria-tts phonemizer (--no-deps) for 2-stage InterCTC ablation"
        uv pip install --no-deps -q "https://github.com/manuel-ds/aria-tts/archive/${ARIA_TTS_COMMIT}.tar.gz"
    fi
    PY=(uv run python)
fi

echo "==> 2. Downloading balanced Italian pilot dataset -> ${DATA_DIR}"
"${PY[@]}" -m aria_stt.dataset download \
    --out "${DATA_DIR}" \
    --sources common_voice,mls,voxpopuli,fleurs \
    --max-hours "${PILOT_HOURS}" \
    --source-hours "${SOURCE_HOURS}" \
    --val-hours 1.5 \
    --test-hours 2.0

if [[ ! -f "${DATA_DIR}/tokenizer.json" || ! -f "${DATA_DIR}/mel_stats.json" ]]; then
    echo "==> 3. Preparing tokenizer (BPE ${VOCAB_SIZE}) and global Mel stats"
    "${PY[@]}" -m aria_stt.dataset prepare \
        --data "${DATA_DIR}" \
        --vocab-size "${VOCAB_SIZE}"
else
    echo "==> 3. Reusing existing tokenizer.json & mel_stats.json in ${DATA_DIR}"
fi

if [[ "${RUN_PHONEME_ABLATION}" == "true" ]]; then
    if ! grep -q '"phonemes"' "${DATA_DIR}/manifest.jsonl"; then
        "${PY[@]}" -m aria_stt.dataset phonemes --data "${DATA_DIR}"
    else
        echo "==> 3b. Reusing existing phoneme annotations in ${DATA_DIR}/manifest.jsonl"
    fi
fi

"${PY[@]}" -m aria_stt.dataset summary --data "${DATA_DIR}"

echo "==> 4. Training Aria-STT pilot baseline (pilot_v0: standard Self-Conditioned InterCTC)"
"${PY[@]}" -m aria_stt.train \
    --data "${DATA_DIR}" \
    --out "${RUN_DIR}" \
    --epochs "${EPOCHS}" \
    --batch-seconds 240 \
    --max-batch-size 48 \
    --lr 1.0e-3 \
    --warmup-steps 1000 \
    --grad-clip 1.0 \
    --interctc-layers 4,8 \
    --silence-prob 0.04 \
    --workers 10 \
    --resume

echo "==> 5. Evaluating pilot_v0 on held-out test splits (CPU 1 thread for RTFx)"
for src in common_voice mls voxpopuli fleurs; do
    "${PY[@]}" -m aria_stt.eval \
        --model "${RUN_DIR}/best.safetensors" \
        --data "${DATA_DIR}" \
        --split test \
        --source "${src}" \
        --device cpu \
        --threads 1 \
        --report "${RUN_DIR}/eval_${src}.json" || true
done

if [[ "${RUN_PHONEME_ABLATION}" == "true" ]]; then
    PH_RUN_DIR="${RUN_DIR}_phonemes"
    echo "==> 6. Ablation A: 2-stage InterCTC (layer 4 = Aria phonemes -> layers 8 & 12 = BPE)"
    "${PY[@]}" -m aria_stt.train \
        --data "${DATA_DIR}" \
        --out "${PH_RUN_DIR}" \
        --epochs "${EPOCHS}" \
        --batch-seconds 240 \
        --max-batch-size 48 \
        --lr 1.0e-3 \
        --warmup-steps 1000 \
        --grad-clip 1.0 \
        --interctc-layers 4,8 \
        --phoneme-interctc \
        --silence-prob 0.04 \
        --workers 10 \
        --resume

    for src in common_voice mls voxpopuli fleurs; do
        "${PY[@]}" -m aria_stt.eval \
            --model "${PH_RUN_DIR}/best.safetensors" \
            --data "${DATA_DIR}" \
            --split test \
            --source "${src}" \
            --device cpu \
            --threads 1 \
            --report "${PH_RUN_DIR}/eval_${src}.json" || true
    done
fi

echo "==> Done! Best weights and reports saved in ${RUN_DIR}"
