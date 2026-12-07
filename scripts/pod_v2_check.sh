#!/usr/bin/env bash
# Phase 2 quick verification (~$0.50 on 1x A40):
#   Warm-start v1_final -> O(1) causal streaming (causal_shift + Dynamic Chunk left_chunks) on 60h
#   WITHOUT CR-CTC (~15 min GPU training), then evaluate offline vs streaming 640ms on FLEURS & MInDS-14.
#
# Prerequisites on pod:
#   Upload runs/v1_final/{best.safetensors,best.json,tokenizer.json,mel_stats.json,lm_4gram.binary,unigrams.txt}
#   to /workspace/v1_final/ (or override V1_DIR).
#
# Usage:
#   bash scripts/pod_v2_check.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
V1_DIR="${V1_DIR:-/workspace/v1_final}"
DATA_DIR="${DATA_DIR:-/workspace/data/v2_check_60h}"
RUN_DIR="${RUN_DIR:-/workspace/runs/v2_check_stream}"
EPOCHS="${EPOCHS:-15}"
LR="${LR:-4e-4}"
ARIA_TTS_COMMIT="${ARIA_TTS_COMMIT:-ec5ba4dfa8d2060a811323d2024b03f4783923df}"
PY=(python3)

cd "${REPO_DIR}"

if [[ ! -f "${V1_DIR}/best.safetensors" || ! -f "${V1_DIR}/tokenizer.json" || ! -f "${V1_DIR}/mel_stats.json" ]]; then
    echo "ERROR: Missing v1 artifacts in ${V1_DIR} (need best.safetensors, best.json, tokenizer.json, mel_stats.json)" >&2
    exit 1
fi

echo "==> 1. Downloading 60h verification split + FLEURS & MInDS-14 test -> ${DATA_DIR}"
"${PY[@]}" -m aria_stt.dataset download \
    --out "${DATA_DIR}" \
    --sources common_voice,mls,voxpopuli,fleurs,minds14 \
    --max-hours 60 \
    --source-hours "common_voice=25,mls=20,voxpopuli=15" \
    --val-hours 1.5 \
    --test-hours 2.0

echo "==> 2. Reusing v1 tokenizer (BPE 1024) & Mel stats for exact warm-start compatibility"
cp "${V1_DIR}/tokenizer.json" "${DATA_DIR}/tokenizer.json"
cp "${V1_DIR}/mel_stats.json" "${DATA_DIR}/mel_stats.json"

if ! grep -q '"phonemes"' "${DATA_DIR}/manifest.jsonl"; then
    echo "==> 2b. Annotating Aria MIT phonemes"
    if ! "${PY[@]}" -c "import aria.phonemes" 2>/dev/null; then
        pip install -q --no-deps "https://github.com/manuel-ds/aria-tts/archive/${ARIA_TTS_COMMIT}.tar.gz"
    fi
    "${PY[@]}" -m aria_stt.dataset phonemes --data "${DATA_DIR}"
fi

"${PY[@]}" -m aria_stt.dataset summary --data "${DATA_DIR}"

echo "==> 3. Warm-start v1 -> O(1) causal streaming (${EPOCHS} epochs, lr=${LR}, NO CR-CTC)"
"${PY[@]}" -m aria_stt.train \
    --data "${DATA_DIR}" \
    --out "${RUN_DIR}" \
    --epochs "${EPOCHS}" \
    --batch-seconds 200 \
    --max-batch-size 40 \
    --lr "${LR}" \
    --min-lr 1e-5 \
    --warmup-steps 300 \
    --grad-clip 1.0 \
    --interctc-layers 4,8 \
    --phoneme-interctc \
    --dual-speed \
    --causal-conv \
    --warm-start "${V1_DIR}/best.safetensors" \
    --warm-start-conv causal_shift \
    --dynamic-chunk \
    --chunk-sizes 4,8,16 \
    --left-chunks-range 2,8 \
    --full-context-prob 0.4 \
    --eval-chunk-size 8 \
    --eval-left-chunks 4 \
    --ema-decay 0.9995 \
    --silence-prob 0.04 \
    --workers 8 \
    --resume

echo "==> 4. Evaluating offline vs streaming (640 ms, L=4) on FLEURS & MInDS-14"
for src in fleurs minds14; do
    "${PY[@]}" -m aria_stt.eval \
        --model "${RUN_DIR}/best.safetensors" \
        --data "${DATA_DIR}" \
        --split test \
        --source "${src}" \
        --device cpu \
        --threads 1 \
        --report "${RUN_DIR}/eval_${src}_offline.json" || true

    "${PY[@]}" -m aria_stt.eval \
        --model "${RUN_DIR}/best.safetensors" \
        --data "${DATA_DIR}" \
        --split test \
        --source "${src}" \
        --chunk-size 8 \
        --left-chunks 4 \
        --device cpu \
        --threads 1 \
        --report "${RUN_DIR}/eval_${src}_stream640.json" || true

    if [[ -f "${V1_DIR}/lm_4gram.binary" ]]; then
        "${PY[@]}" -m aria_stt.eval \
            --model "${RUN_DIR}/best.safetensors" \
            --data "${DATA_DIR}" \
            --split test \
            --source "${src}" \
            --chunk-size 8 \
            --left-chunks 4 \
            --lm "${V1_DIR}/lm_4gram.binary" \
            --lm-alpha 0.35 \
            --lm-beta 1.0 \
            --device cpu \
            --threads 1 \
            --report "${RUN_DIR}/eval_${src}_stream640_kenlm.json" || true
    fi
done

echo "==> Done! Reports saved in ${RUN_DIR}"
