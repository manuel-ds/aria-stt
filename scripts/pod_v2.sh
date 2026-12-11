#!/usr/bin/env bash
# End-to-end Runpod script for Aria-stt v2 (~1,250-1,300h clean Italian, trained FROM SCRATCH):
#   - Dual-Speed 40ms/80ms FastConformer (11.5M, BPE 1024, Aria MIT phonemes @ L4, InterCTC @ L8)
#   - Causal ConvModule + Exact Emformer Right-Context Cloning (R=2 = 160ms, C=6 = 480ms -> 640ms O(1) streaming!)
#   - LogMelSpectrogram(pad_mode="constant") matching StreamingLogMel bit-for-bit
#   - NO CR-CTC (2x faster GPU throughput, full ~20-24 epochs inside ~$12 budget!)
#
# Two-stage budget-optimal usage with a 180 GB Runpod Network Volume mounted at /workspace:
#   Stage 1 (cheap CPU pod ~$0.12/h, ~5-6h = ~$0.70):
#     MODE=download bash scripts/pod_v2.sh
#   Stage 2 (GPU pod A40/4090 ~$0.44-$0.59/h, ~13-16h = ~$8-9):
#     MODE=train bash scripts/pod_v2.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${MODE:-train}"
DATA_DIR="${DATA_DIR:-/workspace/data/v2}"
RUN_DIR="${RUN_DIR:-/workspace/runs/v2_emformer}"
NEMO_VENV="${NEMO_VENV:-/workspace/nemo_venv}"
EPOCHS="${EPOCHS:-22}"
BATCH_SECONDS="${BATCH_SECONDS:-420}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-128}"
WORKERS="${WORKERS:-12}"
LR="${LR:-1.5e-3}"
WARMUP_STEPS="${WARMUP_STEPS:-4000}"
YODAS_HOURS="${YODAS_HOURS:-900}"
NEMO_MAX_CER="${NEMO_MAX_CER:-0.15}"
ARIA_TTS_COMMIT="${ARIA_TTS_COMMIT:-ec5ba4dfa8d2060a811323d2024b03f4783923df}"
PY=(python3)

cd "${REPO_DIR}"

if [[ "${MODE}" == "download" || "${MODE}" == "all" ]]; then
    echo "==> [Stage 1 / CPU] Downloading ~1,400h CC0/CC-BY Italian corpus -> ${DATA_DIR}"
    "${PY[@]}" -m aria_stt.dataset download \
        --out "${DATA_DIR}" \
        --sources common_voice,mls,voxpopuli,yodas_granary_ast,fleurs,minds14 \
        --source-hours "common_voice=250,mls=250,voxpopuli=60,yodas_granary_ast=${YODAS_HOURS}" \
        --val-hours 1.5 \
        --test-hours 2.0

    echo "==> [Stage 1b / CPU] Annotating Aria MIT phonemes"
    if ! "${PY[@]}" -c "import aria.phonemes" 2>/dev/null; then
        pip install -q --no-deps "https://github.com/manuel-ds/aria-tts/archive/${ARIA_TTS_COMMIT}.tar.gz"
    fi
    "${PY[@]}" -m aria_stt.dataset phonemes --data "${DATA_DIR}"
    "${PY[@]}" -m aria_stt.dataset summary --data "${DATA_DIR}"
fi

if [[ "${MODE}" == "download" ]]; then
    echo "==> Stage 1 download + phonemes complete! You can now terminate the CPU pod and attach the GPU pod."
    exit 0
fi

echo "==> [Stage 2a / GPU] NeMo 115M offline agreement filter on yodas_granary_ast + voxpopuli (CER <= ${NEMO_MAX_CER})"
if [[ ! -x "${NEMO_VENV}/bin/python" ]]; then
    python3 -m venv "${NEMO_VENV}"
    "${NEMO_VENV}/bin/pip" install -q --upgrade pip
    "${NEMO_VENV}/bin/pip" install -q "nemo_toolkit[asr]" num2words
fi
"${NEMO_VENV}/bin/python" scripts/filter_nemo.py \
    --data "${DATA_DIR}" \
    --sources yodas_granary_ast,voxpopuli \
    --max-cer "${NEMO_MAX_CER}" \
    --batch-size 32

echo "==> [Stage 2b] Preparing BPE 1024 tokenizer, constant-pad Mel stats, and CTC feasibility check"
if [[ ! -f "${DATA_DIR}/tokenizer.json" || ! -f "${DATA_DIR}/mel_stats.json" ]]; then
    "${PY[@]}" -m aria_stt.dataset prepare \
        --data "${DATA_DIR}" \
        --vocab-size 1024 \
        --mode bpe \
        --max-stats-clips 8000
fi
"${PY[@]}" -m aria_stt.dataset summary --data "${DATA_DIR}"

echo "==> [Stage 2c / GPU] Training Aria-stt v2 FROM SCRATCH (${EPOCHS} epochs, Emformer R=2, NO CR-CTC) -> ${RUN_DIR}"
"${PY[@]}" -m aria_stt.train \
    --data "${DATA_DIR}" \
    --out "${RUN_DIR}" \
    --epochs "${EPOCHS}" \
    --batch-seconds "${BATCH_SECONDS}" \
    --max-batch-size "${MAX_BATCH_SIZE}" \
    --lr "${LR}" \
    --min-lr 1e-5 \
    --warmup-steps "${WARMUP_STEPS}" \
    --grad-clip 1.0 \
    --weight-decay 1e-2 \
    --dropout 0.1 \
    --interctc-layers 4,8 \
    --phoneme-interctc \
    --dual-speed \
    --causal-conv \
    --mel-pad-mode constant \
    --dynamic-chunk \
    --chunk-sizes 6,8,12 \
    --right-context-choices 2,2,2,0 \
    --left-chunks-range 2,6 \
    --full-context-prob 0.25 \
    --eval-chunk-size 6 \
    --eval-left-chunks 4 \
    --eval-right-context 2 \
    --ema-decay 0.9998 \
    --save-every-epoch \
    --silence-prob 0.04 \
    --workers "${WORKERS}" \
    --resume

echo "==> [Stage 2d] Evaluating v2 offline & Emformer streaming (C=6, R=2, L=4 = 640 ms) on FLEURS & MInDS-14"
for src in fleurs minds14 common_voice mls voxpopuli; do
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
        --chunk-size 6 \
        --left-chunks 4 \
        --right-context 2 \
        --device cpu \
        --threads 1 \
        --report "${RUN_DIR}/eval_${src}_stream640_r2.json" || true
done

echo "==> Done! Best weights and reports saved in ${RUN_DIR}"
