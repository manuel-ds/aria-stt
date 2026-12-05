# Aria-STT

Un piccolo modello open-source di **riconoscimento vocale italiano (STT / ASR)** costruito da zero in PyTorch — il gemello inverso di [Aria](https://github.com/manuel-ds/aria-tts).

- **Obiettivo:** ~10,9M di parametri (~11 MB in `int8` ONNX), licenza **MIT**, esecuzione su CPU e **live dal microfono nel browser** senza server.
- **Architettura:** FastConformer (subsampling 8× depthwise-separable) + RoPE + Self-Conditioned InterCTC, non-autoregressivo.

## Avvio rapido

```bash
uv sync --group data

# 1. Scarica un pilota bilanciato (Common Voice + MLS + VoxPopuli + FLEURS test)
uv run python -m aria_stt.dataset download --out data/pilot --max-hours 60

# 2. Allena il tokenizer BPE, calcola le statistiche Mel globali e verifica CTC
uv run python -m aria_stt.dataset prepare --data data/pilot --vocab-size 512
uv run python -m aria_stt.dataset summary --data data/pilot

# 3. Training (supporta --resume, --phoneme-interctc, --silence-prob)
uv run python -m aria_stt.train --data data/pilot --out runs/pilot_v0 --epochs 40

# 4. Valutazione (WER, CER, RTFx su 1 thread CPU) e trascrizione file audio
uv run python -m aria_stt.eval --model runs/pilot_v0/best.safetensors --data data/pilot --split test --source fleurs
uv run python -m aria_stt.transcribe clip.wav --model runs/pilot_v0/best.safetensors
```

Su Runpod è pronto lo script end-to-end [scripts/pod_pilot.sh](scripts/pod_pilot.sh).

## Test

```bash
uv run pytest
uv run ruff check src tests
```
