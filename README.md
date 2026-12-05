# Aria-STT

Un piccolo modello open-source di **riconoscimento vocale italiano (STT / ASR)** costruito da zero in PyTorch — il gemello inverso di [Aria](https://github.com/manuel-ds/aria-tts).

- **Obiettivo:** ~8–12M di parametri (~10–12 MB in `int8` ONNX), licenza **MIT**, esecuzione su CPU e **live dal microfono nel browser** senza server.
- **Architettura:** FastConformer (subsampling 8×) + Self-Conditioned InterCTC, non-autoregressivo.

## Stato del progetto

In sviluppo (Fase 0 — progettazione).

