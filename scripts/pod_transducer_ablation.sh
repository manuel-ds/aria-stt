#!/usr/bin/env bash
# End-to-end Runpod 60h ablation for Aria-STT Hybrid Stateless Transducer (RNN-T) + Dual-Speed + CR-CTC.
# Direct apples-to-apples comparison against `pilot_dual_speed_crctc` (60h, 40 epochs, BPE 512):
#   Baseline (`pilot_dual_speed_crctc`, CTC greedy): FLEURS 30.45% | CV 29.30% | VP 32.75% | MLS 32.94%
#
# Usage on a Runpod GPU pod (e.g. 1x A40 / RTX 4090 / L40S):
#   bash scripts/pod_transducer_ablation.sh
# Environment overrides:
#   DATA_DIR=/workspace/data/pilot  RUN_DIR=/workspace/runs/pilot_transducer
#   EPOCHS=40  CR_CTC_WEIGHT=0.2  CTC_WEIGHT=0.3  CONTEXT_SIZE=2  USE_SYSTEM_PYTHON=true
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-/workspace/data/pilot}"
RUN_DIR="${RUN_DIR:-/workspace/runs/pilot_transducer}"
PILOT_HOURS="${PILOT_HOURS:-60}"
SOURCE_HOURS="${SOURCE_HOURS:-common_voice=25,mls=20,voxpopuli=15}"
EPOCHS="${EPOCHS:-40}"
VOCAB_SIZE="${VOCAB_SIZE:-512}"
CR_CTC_WEIGHT="${CR_CTC_WEIGHT:-0.2}"
CTC_WEIGHT="${CTC_WEIGHT:-0.3}"
CONTEXT_SIZE="${CONTEXT_SIZE:-2}"
PRED_DIM="${PRED_DIM:-192}"
JOINER_DIM="${JOINER_DIM:-256}"
ARIA_TTS_COMMIT="${ARIA_TTS_COMMIT:-ec5ba4dfa8d2060a811323d2024b03f4783923df}"
USE_SYSTEM_PYTHON="${USE_SYSTEM_PYTHON:-true}"

cd "${REPO_DIR}"

if [[ "${USE_SYSTEM_PYTHON}" == "true" ]]; then
    PY=(python3)
    echo "==> 1. Using system Python ($(python3 --version))"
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

echo "==> 1b. Verifying CUDA + fast torchaudio.functional.rnnt_loss kernel"
"${PY[@]}" -c "
import torch, torchaudio
assert torch.cuda.is_available(), 'CUDA not available!'
logits = torch.randn(2, 10, 4, 33, device='cuda', requires_grad=True)
targets = torch.tensor([[1, 2, 3], [4, 5, 0]], device='cuda', dtype=torch.int32)
l_lens = torch.tensor([10, 8], device='cuda', dtype=torch.int32)
t_lens = torch.tensor([3, 2], device='cuda', dtype=torch.int32)
loss = torchaudio.functional.rnnt_loss(logits, targets, l_lens, t_lens, blank=0, fused_log_softmax=True)
loss.backward()
print(f'CUDA RNN-T smoke OK on {torch.cuda.get_device_name(0)}: loss={loss.item():.4f}')
"

echo "==> 2. Downloading balanced Italian 60h pilot dataset -> ${DATA_DIR}"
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

if ! grep -q '"phonemes"' "${DATA_DIR}/manifest.jsonl"; then
    echo "==> 3b. Annotating Aria MIT phonemes"
    "${PY[@]}" -m aria_stt.dataset phonemes --data "${DATA_DIR}"
else
    echo "==> 3b. Reusing existing phoneme annotations in ${DATA_DIR}/manifest.jsonl"
fi

"${PY[@]}" -m aria_stt.dataset summary --data "${DATA_DIR}"

echo "==> 4. Training Aria-STT Hybrid Stateless Transducer (60h, ${EPOCHS} epochs) -> ${RUN_DIR}"
"${PY[@]}" -m aria_stt.train \
    --data "${DATA_DIR}" \
    --out "${RUN_DIR}" \
    --epochs "${EPOCHS}" \
    --batch-seconds 160 \
    --max-batch-size 32 \
    --lr 1.0e-3 \
    --warmup-steps 1000 \
    --grad-clip 1.0 \
    --interctc-layers 4,8 \
    --phoneme-interctc \
    --dual-speed \
    --transducer \
    --transducer-pred-dim "${PRED_DIM}" \
    --transducer-joiner-dim "${JOINER_DIM}" \
    --transducer-context-size "${CONTEXT_SIZE}" \
    --ctc-weight "${CTC_WEIGHT}" \
    --cr-ctc-weight "${CR_CTC_WEIGHT}" \
    --ema-decay 0.9998 \
    --silence-prob 0.04 \
    --workers 8 \
    --resume

echo "==> 5. Evaluating held-out test sets (CPU 1 thread): Transducer greedy, Transducer beam=4, CTC greedy"
for src in common_voice mls voxpopuli fleurs; do
    "${PY[@]}" -m aria_stt.eval \
        --model "${RUN_DIR}/best.safetensors" \
        --data "${DATA_DIR}" \
        --split test \
        --source "${src}" \
        --decode-mode transducer \
        --transducer-beam 1 \
        --device cpu \
        --threads 1 \
        --report "${RUN_DIR}/eval_${src}_rnnt_greedy.json" || true

    "${PY[@]}" -m aria_stt.eval \
        --model "${RUN_DIR}/best.safetensors" \
        --data "${DATA_DIR}" \
        --split test \
        --source "${src}" \
        --decode-mode transducer \
        --transducer-beam 4 \
        --device cpu \
        --threads 1 \
        --report "${RUN_DIR}/eval_${src}_rnnt_beam4.json" || true

    "${PY[@]}" -m aria_stt.eval \
        --model "${RUN_DIR}/best.safetensors" \
        --data "${DATA_DIR}" \
        --split test \
        --source "${src}" \
        --decode-mode ctc \
        --device cpu \
        --threads 1 \
        --report "${RUN_DIR}/eval_${src}_ctc_greedy.json" || true
done

echo "==> Done! Reports saved in ${RUN_DIR}"
