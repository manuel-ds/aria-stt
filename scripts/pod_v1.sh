#!/usr/bin/env bash
# End-to-end Runpod script for Aria-STT Phase 3 (v1: ~655h balanced Italian incl. conversational YouTube).
# Usage on a Runpod GPU pod (e.g. 1x RTX 4090 / RTX 3090 with 100 GB /workspace):
#   USE_SYSTEM_PYTHON=true PYTHONUNBUFFERED=1 HF_HOME=/workspace/hf_cache bash scripts/pod_v1.sh
# Environment overrides:
#   DATA_DIR=/workspace/data/v1          RUN_DIR=/workspace/runs/v1_phonemes
#   SOURCE_HOURS="yodas_granary=300,common_voice=180,mls=100,voxpopuli=75"
#   EPOCHS=30                            VOCAB_SIZE=1024
#   BUILD_KENLM=true                     EXTRA_KENLM_TEXTS=400000
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-/workspace/data/v1}"
RUN_DIR="${RUN_DIR:-/workspace/runs/v1_phonemes}"
SOURCE_HOURS="${SOURCE_HOURS:-yodas_granary=300,common_voice=180,mls=100,voxpopuli=75}"
EPOCHS="${EPOCHS:-30}"
VOCAB_SIZE="${VOCAB_SIZE:-1024}"
ARIA_TTS_COMMIT="${ARIA_TTS_COMMIT:-ec5ba4dfa8d2060a811323d2024b03f4783923df}"
USE_SYSTEM_PYTHON="${USE_SYSTEM_PYTHON:-false}"
BUILD_KENLM="${BUILD_KENLM:-false}"
EXTRA_KENLM_TEXTS="${EXTRA_KENLM_TEXTS:-400000}"
DUAL_SPEED="${DUAL_SPEED:-true}"
CR_CTC_WEIGHT="${CR_CTC_WEIGHT:-0.2}"
BATCH_SECONDS="${BATCH_SECONDS:-240}"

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
    uv pip install --no-deps -q "https://github.com/manuel-ds/aria-tts/archive/${ARIA_TTS_COMMIT}.tar.gz"
    PY=(uv run python)
fi

echo "==> 2. Downloading ~655h balanced Italian v1 dataset (CC0 / CC-BY) -> ${DATA_DIR}"
"${PY[@]}" -m aria_stt.dataset download \
    --out "${DATA_DIR}" \
    --sources common_voice,mls,voxpopuli,yodas_granary,fleurs,minds14 \
    --source-hours "${SOURCE_HOURS}" \
    --val-hours 1.5 \
    --test-hours 2.0

if [[ ! -f "${DATA_DIR}/tokenizer.json" || ! -f "${DATA_DIR}/mel_stats.json" ]]; then
    echo "==> 3. Preparing tokenizer (BPE ${VOCAB_SIZE}) and global Mel stats"
    "${PY[@]}" -m aria_stt.dataset prepare \
        --data "${DATA_DIR}" \
        --vocab-size "${VOCAB_SIZE}" \
        --max-stats-clips 6000
else
    echo "==> 3. Reusing existing tokenizer.json & mel_stats.json in ${DATA_DIR}"
fi

echo "==> 3b. Annotating Aria MIT Italian phonemes (resumable)"
"${PY[@]}" -m aria_stt.dataset phonemes --data "${DATA_DIR}"
"${PY[@]}" -m aria_stt.dataset summary --data "${DATA_DIR}"

echo "==> 3c. Verifying 2x-upsampled (40 ms) phoneme CTC feasibility across all train sources"
"${PY[@]}" -c "
import torch
from collections import Counter
from aria_stt.dataset import read_manifest, min_ctc_frames
from aria_stt.model import subsampled_lengths
bad1, bad2, tot = Counter(), Counter(), Counter()
for r in read_manifest('${DATA_DIR}'):
    if r['split'] != 'train' or r.get('discarded'): continue
    enc = int(subsampled_lengths(torch.tensor([round(r['seconds'] * 100) + 1])))
    req = min_ctc_frames(r.get('phonemes', []))
    tot[r['source']] += 1
    bad1[r['source']] += req > enc
    bad2[r['source']] += req > 2 * enc
print('Impossible phoneme CTC @1x (80ms):', {s: f'{bad1[s]/tot[s]:.1%}' for s in tot})
print('Impossible phoneme CTC @2x (40ms):', {s: f'{bad2[s]/tot[s]:.2%}' for s in tot})
"

ARCH_FLAGS=(--phoneme-interctc)
if [[ "${DUAL_SPEED}" == "true" ]]; then
    ARCH_FLAGS+=(--dual-speed)
    ARCH_DESC="Dual-Speed 40ms->80ms + Aria Phoneme InterCTC"
else
    ARCH_FLAGS+=(--phoneme-upsample 2)
    ARCH_DESC="80ms + 2x-upsampled Aria Phoneme InterCTC"
fi

echo "==> 4. Training Aria-STT v1 (${ARCH_DESC} + CR-CTC=${CR_CTC_WEIGHT} + EMA)"
"${PY[@]}" -m aria_stt.train \
    --data "${DATA_DIR}" \
    --out "${RUN_DIR}" \
    --epochs "${EPOCHS}" \
    --batch-seconds "${BATCH_SECONDS}" \
    --max-batch-size 128 \
    --lr 1.0e-3 \
    --warmup-steps 3000 \
    --grad-clip 1.0 \
    --interctc-layers 4,8 \
    "${ARCH_FLAGS[@]}" \
    --cr-ctc-weight "${CR_CTC_WEIGHT}" \
    --ema-decay 0.9998 \
    --save-every-epoch \
    --silence-prob 0.04 \
    --workers 12 \
    --resume

echo "==> 5. Evaluating Aria-STT v1 (greedy) on all 6 held-out test splits (CPU 1 thread for RTFx)"
for src in common_voice mls voxpopuli fleurs minds14 yodas_granary; do
    "${PY[@]}" -m aria_stt.eval \
        --model "${RUN_DIR}/best.safetensors" \
        --data "${DATA_DIR}" \
        --split test \
        --source "${src}" \
        --device cpu \
        --threads 1 \
        --report "${RUN_DIR}/eval_${src}.json" || true
done

if [[ "${BUILD_KENLM}" == "true" ]]; then
    echo "==> 6. Exporting CC0/CC-BY train corpus & building 4-gram KenLM"
    mkdir -p /workspace/tmp
    CORPUS="${DATA_DIR}/kenlm_corpus.txt"
    "${PY[@]}" -m aria_stt.dataset export-corpus \
        --data "${DATA_DIR}" \
        --out "${CORPUS}" \
        --extra-yodas "${EXTRA_KENLM_TEXTS}"
    cp "${DATA_DIR}/unigrams.txt" "${RUN_DIR}/unigrams.txt"
    if command -v lmplz >/dev/null 2>&1 && command -v build_binary >/dev/null 2>&1; then
        lmplz -o 4 --prune 0 0 1 2 --discount_fallback -S 40% -T /workspace/tmp < "${CORPUS}" > "${RUN_DIR}/lm_4gram.arpa"
        build_binary -q 8 -b 8 trie "${RUN_DIR}/lm_4gram.arpa" "${RUN_DIR}/lm_4gram.binary"
        rm -f "${RUN_DIR}/lm_4gram.arpa"
        for src in common_voice mls voxpopuli fleurs minds14 yodas_granary; do
            "${PY[@]}" -m aria_stt.eval \
                --model "${RUN_DIR}/best.safetensors" \
                --lm "${RUN_DIR}/lm_4gram.binary" \
                --beam-width 32 \
                --data "${DATA_DIR}" \
                --split test \
                --source "${src}" \
                --device cpu \
                --threads 1 \
                --report "${RUN_DIR}/eval_${src}_kenlm.json" || true
        done
    else
        echo "   [warn] lmplz/build_binary not installed; skipped KenLM build (corpus saved at ${CORPUS})"
    fi
fi

echo "==> Done! Best weights and reports saved in ${RUN_DIR}"
