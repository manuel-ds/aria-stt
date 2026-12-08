# Aria-STT

Modello open-source ultra-compatto di **riconoscimento vocale italiano (STT / ASR)** costruito da zero in PyTorch — il gemello inverso di [Aria](https://github.com/manuel-ds/aria-tts).

- **Taglia:** **11,5M parametri** (**`12,1 MB`** in `int8` ONNX), licenza **MIT**.
- **Dual-Mode (stessi pesi):**
  - **Streaming O(1) live (`640 ms` latenza):** `480 ms` chunk + `160 ms` lookahead Emformer esatto (zero multi-hop leakage), cache fissa da **`679 KB`**, **`~103× RT`** su 1 core CPU (`~4 ms/step`).
  - **Offline full-context:** massima accuratezza sui file audio a **`~155–167× RT`** su 1 core CPU.
- **100% locale nel browser o da terminale:** Web Demo zero-server (`onnxruntime-web` + Log-Mel JS verificato `< 5e-5` vs PyTorch + **CTC Prefix Beam Search con 2-gramma KenLM in JS puro da `2,8 MB`**) e CLI nativa `aria-stt live`.

---

## Architettura (`Aria-STT v2`)

- **Log-Mel Spectrogram:** 16 kHz, 80 bande Slaney, hop 10 ms, `pad_mode="constant"` (parità bit-for-bit tra offline e `StreamingLogMel`).
- **Encoder Dual-Speed (`40 ms → 80 ms`):** 4 layer FastConformer causali a 40 ms + downsampling 2× + 8 layer a 80 ms, con RoPE, convoluzioni causali (`causal_conv=True`) ed **Emformer Right-Context Cloning** (`C=6, R=2, L=4`).
- **Self-Conditioned InterCTC a 2 stadi:**
  - Layer 4 (`40 ms`) → **53 fonemi italiani** (phonemizer MIT di `aria-tts`)
  - Layer 8 (`80 ms`) → **BPE 1024**
  - Layer 12 (`80 ms`) → **BPE 1024** (testa finale CTC)
- **Dati (`1.143h` pulite, tutti CC0 / CC-BY):** Common Voice IT (`250h`), MLS IT (`247h`), VoxPopuli IT (`45h`, filtrato) e YODAS-Granary `ast` (`601h` di parlato YouTube conversazionale filtrato con agreement `CER <= 0.15` via NeMo 115M CC-BY-4.0). Test set `FLEURS` e `MInDS-14` strettamente held-out.

---

## Benchmark (CPU 1 thread su Apple Silicon, ONNX `int8`)

Misurati su **FLEURS** (865 clip, 703 clean senza cifre) e **MInDS-14** (696 clip telefoniche spontanee 8 kHz):

| Modello | Peso totale | Streaming O(1) | FLEURS clean | FLEURS all | MInDS-14 | Velocità (1T) |
|---|---:|:---:|---:|---:|---:|---:|
| `whisper-tiny` (39M, int8) | ~40 MB | No | 26.3% | 26.7% | 43.0% | 22× RT |
| `whisper-base` (74M, int8) | ~75 MB | No | 15.3% | 15.3% | 28.7% | 13× RT |
| `vosk-small-it-0.22` (Kaldi) | 91 MB | WFST | 9.8% | 10.4% | 20.7% | 13× RT |
| `whisper-small` (244M, int8) | ~245 MB | No | 7.2% | 7.4% | 19.4% | 5.1× RT |
| `Aria-STT v1` offline + KenLM 29 MB | 41.2 MB | No | 9.2% | 10.3% | 17.7% | 160× RT |
| **`Aria-STT v2` offline (greedy)** | **12.2 MB** | — | **13.0%** | **14.7%** | **20.2%** | **167× RT** |
| **`Aria-STT v2` Browser (`+ 2-gram JS`)** | **15.0 MB** | **Off / O(1) 640ms** | **9.3%** / **10.8%** | **10.8%** / **12.5%** | **17.9%** / **21.5%** | **102–160× RT** |
| **`Aria-STT v2` Desktop Light (`+ 51 MB LM`)** | **63.3 MB** | **Off / O(1) 640ms** | **7.3%** / **8.4%** | **8.4%** / **9.5%** | **16.2%** / **19.3%** | **109–168× RT** |
| **`Aria-STT v2` Desktop Max (`+ 322 MB LM`)** | **334 MB** | **Off / O(1) 640ms** | **6.9%** / **7.9%** | **8.0%** / **9.1%** | **16.2%** / **19.0%** | **103–155× RT** |

---

## Utilizzo rapido (CLI & Web Demo)

```bash
uv sync --group web

# 1. Dettatura live direttamente nel terminale (auto-rileva v2 O(1) ONNX + KenLM)
uv run aria-stt live
uv run aria-stt live --save appunti.txt
uv run aria-stt live --no-lm

# 2. Trascrizione veloce di file audio (.wav, .flac, .mp3, ...)
uv run aria-stt transcribe audio.wav

# 3. Web Demo 100% client-side nel browser (http://127.0.0.1:8765)
uv run aria-stt web
```

---

## Training, Export ONNX & Lessico

```bash
uv sync --group data --group web

# 1. Scarica e prepara il corpus
uv run python -m aria_stt.dataset download --out data/v2 --sources common_voice,mls,voxpopuli,yodas_granary_ast,fleurs,minds14
uv run python -m aria_stt.dataset phonemes --data data/v2
uv run python -m aria_stt.dataset prepare --data data/v2 --vocab-size 1024 --mode bpe

# 2. Training end-to-end su Runpod (Stage 1 CPU download + Stage 2 GPU NeMo filter & train v2)
MODE=download bash scripts/pod_v2.sh
MODE=train    bash scripts/pod_v2.sh

# 3. Export ONNX fp32 + int8 (sia offline sia streaming O(1) Emformer 640 ms)
uv run python -m aria_stt.export_onnx --model runs/v2_emformer/best.safetensors
uv run python -m aria_stt.export_onnx --model runs/v2_emformer/best.safetensors --streaming --chunk-size 6 --left-chunks 4 --right-context 2

# 4. Genera il lessico compatto 1-gramma o 2-gramma KenLM per il browser
uv run python scripts/build_lexicon.py --arpa lm_2gram.arpa --out runs/v2_emformer/lexicon_2gram.tsv.gz
```

---

## Test & Qualità

```bash
uv run pytest
uv run ruff check src scripts tests
```
