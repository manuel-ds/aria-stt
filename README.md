# Aria-stt

**A tiny Italian ear, built from scratch, explained step by step.** Aria-stt writes down spoken Italian, from a recording or live while you speak. The network has 11.5 million parameters (12 MB) and, on a single CPU thread of a laptop, transcribes more than 100 times faster than real time. It runs entirely on your device, in a terminal or in a web page: your voice never leaves your computer. It is the twin of [Aria](https://github.com/manuel-ds/aria-tts), which reads Italian aloud.

▶️ [**Try it in your browser**](https://huggingface.co/spaces/manueldona/aria-stt) · 📦 [The model on Hugging Face](https://huggingface.co/manueldona/aria-stt) · 🗣 [Aria, the voice](https://github.com/manuel-ds/aria-tts)

```bash
uv tool install "aria-stt[lm]"
aria-stt
```

This README is meant to be read like a short lesson: first we follow one sentence from the microphone to the screen, then we see how Aria-stt listens live, how it learned, how it compares with other models, and how to rebuild everything yourself.

## The journey of a sentence

Let's follow a real phone call from the MInDS-14 test set, a customer talking to a bank: *"Avrei bisogno di versare del denaro sul mio conto, come posso fare?"* ("I need to deposit money into my account, how do I do it?"). Aria-stt never heard this recording while it was learning.

```
 8.3 seconds of a phone call: 16,000 numbers per second
   │ 1. the spectrogram ........ fixed math   833 frames × 80 frequency bands, one frame every 10 ms
   │ 2. a first draft, in sounds network      a v r a i v i z o j e d i v e r s a r e …  every 40 ms
   │ 3. the word pieces ........ network      ▁avre i ▁biso gno ▁diver sa re ▁del ▁d ena ro …  every 80 ms
   │ 4. choosing the words ..... search       "diversare" or "di versare"? a language model decides
   ▼
 "avrei bisogno di versare del denaro sul mio conto come posso fare"     in under 0.1 seconds
```

### 1. The spectrogram: what the ear sees

A recording is a long list of numbers, 16,000 per second: far too many to give to a network one by one. Every 10 ms we take a 25 ms slice of sound, measure how much energy it has at each frequency, and squeeze the result into **80 bands spaced like those of the human ear** (the Mel scale): many bands in the low frequencies, where vowels live, and a few up high. A logarithm, as in decibels, completes the picture. Our 8.3 seconds become an image 833 frames wide and 80 bands tall.

There is nothing to learn here, only fixed math. It is written twice, in Python and in JavaScript for the browser, and the tests check that the two agree to within 0.00005.

[`src/aria_stt/dsp.py`](src/aria_stt/dsp.py), [`web/mel.js`](web/mel.js)

### 2. A first draft, in sounds

Now the network starts. It is a stack of 12 **Conformer** blocks: in each one, **attention** lets every moment look at the rest of the sentence, and a **convolution** looks closely at the last few frames, where one sound turns into the next. The first 4 blocks work on a frame every 40 ms; then the sequence is halved, and the other 8 blocks work every 80 ms, which is long enough for a piece of a word and costs much less.

After block 4 the network writes a **first draft in phonemes**, the 53 sounds of Italian from Aria's phonemizer. For our call:

```
a v r a i v i z o j e d i v e r s a r e a d e l v e n a r o s u l m j o k o n t o k o m e p o sː o f a r e
```

It is rough (*avrai vizoje … del venaro*), and it is only a draft. The draft is **fed back into the network** (self-conditioning), so the later blocks read the call already knowing, roughly, which sounds it contains. At this point the network has to spell nothing; it only has to hear. On a 60-hour pilot, adding this draft cut the word errors on FLEURS from 38.7% to 34.5%.

### 3. The word pieces

Every 80 ms the last block gives a probability to each of **1,024 word pieces** (whole common words like `▁come`, pieces like `gno`, single letters), plus one extra symbol that means *nothing new here*, the **blank**. This is **CTC**, *connectionist temporal classification*: the network never has to say when each word starts, it only has to keep the right pieces in the right order. Take the most likely symbol at every step, merge repeats, drop the blanks, and you get (`▁` marks the start of a word):

```
▁avre i ▁biso gno ▁diver sa re ▁del ▁d ena ro ▁sul ▁mio ▁con to ▁come ▁posso ▁fare
```

Read aloud, it says *avrei bisogno diversare del denaro sul mio conto come posso fare*. Almost right: *di versare* has been glued into one word that doesn't exist.

All of this takes a single pass through the network, for the whole recording at once. That is why Aria-stt is fast: Whisper, for comparison, writes one piece at a time, running its decoder again for each.

[`src/aria_stt/model.py`](src/aria_stt/model.py) (the network), [`src/aria_stt/engine.py`](src/aria_stt/engine.py) (running it with ONNX Runtime, without PyTorch)

### 4. Choosing the words

The network hears well but knows little about Italian words. A **language model** does: it knows that *di versare* is common Italian and *diversare* is not a word. A **beam search** reads the frames one by one and keeps a few dozen candidate sentences, scoring each with the network's probabilities and the language model's opinion. Our call comes out right.

There are three language models, from small to large:

| Name | Size | What it is | Where it runs |
|---|---|---|---|
| `2gram` | 2.9 MB | 180,000 words and 220,000 word pairs | browser and terminal; the search is written in JavaScript and in Python, with identical results |
| `light` | 55 MB | a KenLM 4-gram on about 200 million words: Italian Wikipedia and the training transcripts | terminal (needs KenLM) |
| `max` | 340 MB | the same 4-gram, pruned less | terminal (needs KenLM) |

`aria-stt` uses `light` when KenLM is installed and `2gram` otherwise; `off` skips the language model.

[`src/aria_stt/ctc.py`](src/aria_stt/ctc.py), [`web/ctc_decoder.js`](web/ctc_decoder.js)

## Live, piece by piece

For a file, the network sees the whole recording at once. Live, it can't wait for you to finish. Aria-stt listens in **chunks of 480 ms**, and each chunk may peek **160 ms** into the future, so a word appears on screen about **0.64 seconds** after you say it. The past is kept in a cache: the last four chunks (1.9 seconds) for the attention, and the last frames for the convolutions.

```
 you speak ─► │ 480 ms │ 480 ms │ 480 ms │ 480 ms │ now │ +160 ms │
              └──────── memory: 4 chunks ─────────┘     peek ahead
```

The cache has a **fixed size, 679 KB**, so each step costs the same, about 4 ms on one CPU thread, after a minute of talking or after an hour. The peek ahead comes from **Emformer**: the 160 ms of future are processed together with the chunk, used, and then thrown away; they come back a moment later as part of the next chunk. Nothing from the future ends up in the cache, so chunk after chunk the live network computes exactly what it computed during training (a test checks it).

The same weights serve both modes. During training each batch picked a random chunk size (480, 640 or 960 ms) and a random memory (2 to 6 chunks), and one batch in four saw the whole sentence: the network learned to work with a short memory and with all the context. Listening live costs a little accuracy: with the `light` language model, 8.4% of the words are wrong on FLEURS instead of 7.3%.

Around the network, the terminal adds a few small things a microphone needs: a filter that removes hum below 70 Hz, a voice detector that adapts to the room's noise, a gentle automatic volume, and 320 ms of audio kept from *before* the voice was detected, so the first syllable is not lost. A line is closed after 0.85 seconds of silence. Long files go the other way: they are cut at pauses into pieces of at most 18 seconds, each transcribed with full context, so memory stays constant and subtitles break at natural points.

[`src/aria_stt/engine.py`](src/aria_stt/engine.py) (`StreamState`, `LiveRecognizer`, `split_on_pauses`), [`src/aria_stt/dsp.py`](src/aria_stt/dsp.py) (filter, voice detector, volume)

## How Aria-stt learned

### The data: 1,143 hours of Italian, all with open licenses

| Source | Hours | What it sounds like | License |
|---|---:|---|---|
| Mozilla Common Voice | 250 | volunteers reading sentences, with all kinds of microphones | CC0 |
| Multilingual LibriSpeech | 247 | audiobooks | CC BY 4.0 |
| VoxPopuli | 45 | speeches in the European Parliament | CC0 |
| YODAS-Granary | 601 | YouTube videos: talks, vlogs, interviews, everyday speech | CC BY 3.0 |

Subtitles found online are often wrong: shifted in time, cut, or written by another speech recognizer. So a **teacher** checked them. NVIDIA's Italian FastConformer (115M parameters, ten times bigger than Aria-stt) listened to every YouTube and Parliament clip, and clips where its transcription and the subtitle disagreed on more than 15% of the letters were dropped. The teacher only cleaned the data: nothing of it is inside Aria-stt.

The test sets, FLEURS (Wikipedia-style sentences read aloud) and MInDS-14 (phone calls to a bank, recorded at 8 kHz), were kept completely out of training.

### Small experiments first

Every design choice was tried first on a 60-hour pilot, where a training run takes about an hour. Two lessons shaped the final network:

- **The first draft in phonemes helps** (38.7% → 34.5% word errors on FLEURS, without a language model).
- **…but at 80 ms it was silently skipped on fast speech.** CTC needs at least one frame per symbol, and Italian packs more than 12 phonemes per second into quick speech. At one frame every 80 ms, 36% of the YouTube clips and 60% of the Parliament clips had more phonemes than frames, and for them the phoneme lesson was simply dropped, with no warning. Working at 40 ms in the first four blocks brought that to 0%, and the pilot to 30.5%.

### The training

Then the full run: 22 passes over the 1,143 hours (238,000 steps), from scratch, on one rented GPU (an RTX PRO 4500 on Runpod), in 9 hours and 15 minutes, for about $9.40 in all. The weights we kept are an average that changes slowly over the steps (EMA), which is steadier than the last step.

![Training curves. Left: the loss falls on the training clips (to 1.73) and on the validation clips (to 0.70). Right: word errors on the validation clips fall from 45.6% to 19.1% on files and from 48.4% to 21.4% live; letter errors end at 8.5%. Training loss sits above validation loss because it is measured on deliberately damaged audio.](assets/training_curves.svg)

*The training loss sits above the validation loss on purpose: it is measured on deliberately damaged audio (masked, noisy, sped up, heard in short chunks), while validation uses clean recordings and the averaged weights.*

Word errors on the validation clips, without a language model (a mix of all four sources, so harder than FLEURS):

| Pass | Hours of training | Files | Live (640 ms) |
|---:|---:|---:|---:|
| 1 | 0.4 | 45.6% | 48.4% |
| 2 | 0.9 | 35.3% | 38.7% |
| 4 | 1.8 | 28.9% | 32.1% |
| 8 | 3.5 | 24.0% | 27.0% |
| 12 | 5.1 | 21.6% | 24.3% |
| 16 | 6.8 | 20.1% | 22.5% |
| 22 | 9.3 | 19.1% | 21.4% |

The first two hours bring the biggest drop; after that every hour helps a little less. Live stays about two points behind files from start to end: the price of not knowing the future.

### Version 1

A first version, trained on 531 hours, could only listen to whole recordings: to show text while you spoke, the browser demo had to run it again and again on the growing sentence. Version 2 adds real streaming, filtered data and twice the hours: on FLEURS with a language model, word errors went from 9.2% to 7.3%.

## How it compares

All the systems listened to the same test clips, on one thread of a laptop CPU (Apple Silicon), and were scored with the same rules ([`src/aria_stt/bench.py`](src/aria_stt/bench.py)). **Word errors** is the share of words that are wrong, missing or extra (WER): lower is better. **Speed** says how many seconds of speech are transcribed per second of work.

| | Download | Live | FLEURS | MInDS-14 (phone) | Speed |
|---|---:|:-:|---:|---:|---:|
| whisper-tiny | ~40 MB | no | 26.3% | 43.0% | 22× |
| whisper-base | ~75 MB | no | 15.3% | 28.7% | 13× |
| Vosk small 0.22 | 91 MB | yes | 9.8% | 20.7% | 13× |
| whisper-small | ~245 MB | no | 7.2% | 19.4% | 5× |
| Aria-stt, no language model | 12 MB | yes | 13.0% | 20.2% | 167× |
| **Aria-stt + `2gram`** (the browser) | **15 MB** | yes | **9.3%** · live 10.8% | **17.9%** · live 21.5% | 102–160× |
| **Aria-stt + `light`** | **68 MB** | yes | **7.3%** · live 8.4% | **16.2%** · live 19.3% | 109–168× |
| **Aria-stt + `max`** | **352 MB** | yes | **6.9%** · live 7.9% | **16.2%** · live 19.0% | 103–155× |

- With `light`, Aria-stt is within 0.1 points of whisper-small on FLEURS and clearly better on phone calls, while running 20 to 30 times faster. It makes fewer mistakes than Vosk on both tests, even live.
- In the browser, at 15 MB, it does better than whisper-base, which is five times bigger.
- **What is compared.** Only words: everything is lowercased and punctuation removed, since Aria-stt writes neither (Whisper does). Sentences with digits are left out (703 of FLEURS's 865, 690 of MInDS-14's 696 remain), because "2004" against "duemilaquattro" is a question of style, not of hearing. Whisper runs with faster-whisper (int8, beam 5).
- **A home advantage.** FLEURS sentences come from Wikimedia sites, and all three language models have read Italian Wikipedia. The style is familiar to them, and some FLEURS sentences may even be in their text. MInDS-14 has no such advantage, and the ranking holds there too.

## Use it

You need [uv](https://docs.astral.sh/uv/) (or pip). Install the `aria-stt` command once:

```bash
uv tool install "aria-stt[lm]"     # or: pip install "aria-stt[lm]"
uvx aria-stt transcribe call.wav   # or try it once, without installing anything
```

`[lm]` adds KenLM for the `light` and `max` language models; it is compiled during the install, so it needs a C++ compiler. Without `[lm]`, Aria-stt uses `2gram`. On Windows KenLM doesn't build, so `[lm]` is skipped and Aria-stt uses `2gram`; for `light` and `max` there, use [WSL](https://learn.microsoft.com/windows/wsl/). On Linux the microphone also needs PortAudio (`apt install libportaudio2`). The first time you dictate or transcribe, the network (12 MB) and the language model you use are downloaded from [Hugging Face](https://huggingface.co/manueldona/aria-stt); after that, everything works offline.

**In a terminal**, `aria-stt` alone opens a small menu (↑↓ and Enter): dictate, transcribe a file or a folder, choose the microphone and the language model. Your choices are remembered. Each part is also a command of its own:

```bash
aria-stt live                          # dictate: space pauses, c copies, q stops (the text ends up in the clipboard)
aria-stt live --save notes.txt         # also append every line to a file
aria-stt live --device iphone          # a microphone by (part of) its name; see: aria-stt devices
aria-stt transcribe call.wav           # a file: wav, flac, mp3, ogg/opus; m4a and video with ffmpeg
aria-stt transcribe lesson.mp3 --srt   # subtitles next to the file (also --txt, --vtt, --json)
aria-stt transcribe recordings/ --txt  # a whole folder
aria-stt models                        # the language models, their size and accuracy
aria-stt live | tee notes.txt          # in a pipe, only the text comes out, one sentence per line
```

While you dictate:

```
  10:41:03  sì salve vorrei depositare del denaro sul mio conto
  10:41:09  salve volevo sapere dove posso depositare il mio denaro
  ●  secondo la fa il sistema next permetterebbe agli aerei di coprire rotte più brevi…
──────────────────────────────────────────────────────────────────────────────────────────────────────
  ▃▅▇▄▆▅  hearing you · 2 lines · 18 words · 0:18 · MacBook Air Microphone  space pause · c copy · q quit
```

Finished lines scroll up with their time; the line you are saying changes as you speak, until a pause closes it.

If the microphone changes while you talk (you unplug it, or your iPhone stops being one), Aria-stt notices, switches, and writes it in the text.

**From Python:**

```python
from aria_stt.dsp import load_audio
from aria_stt.engine import AcousticModel, make_decoder, transcribe_audio
from aria_stt.hub import ModelStore

store = ModelStore()                                   # downloads from Hugging Face the first time
model = AcousticModel(store)
decoder = make_decoder("2gram", model.tokens, store)   # or "off", "light", "max"
for seg in transcribe_audio(load_audio("call.wav"), model, decoder):
    print(f"{seg.start:6.1f}s  {seg.text}")
```

**In the browser**, the [demo](https://huggingface.co/spaces/manueldona/aria-stt) runs the same ONNX model with [onnxruntime-web](https://onnxruntime.ai/), the spectrogram and the 2-gram search rewritten in JavaScript and tested against Python. Nothing is sent to a server. From a copy of this repository, `aria-stt web` serves it locally ([`web/`](web/)).

## What it can't do (yet)

- **No punctuation, no capitals, numbers in words.** Aria-stt writes *avrei bisogno di versare del denaro sul mio conto come posso fare*, not *Avrei bisogno di versare del denaro sul mio conto, come posso fare?*, and *quindici metri*, not *15 metri*. Restoring them is the job of the next project, **Aria-Punct**, which will listen to the voice (pauses, melody) as well as read the words.
- **Acronyms and foreign names.** From FLEURS: *secondo la **faa** il sistema **nextgen** permetterebbe agli aerei…* becomes *secondo la **fa** il sistema **ex g** permetterebbe agli aerei…*. A word the language model has never seen is hard to write down.
- **English inside Italian.** English words in an Italian sentence tend to turn into Italian-sounding ones.
- **Phone calls are harder.** At 8 kHz, about one word in six is still wrong (16.2%).
- **One voice at a time.** There are no speaker labels, and times are given per sentence, not per word.
- **Italian only.**

## Rebuild it yourself

The heavy steps run on rented machines (we used Runpod, with a network volume shared between a cheap CPU pod and a GPU pod); the light ones on a laptop.

```bash
uv sync    # the full environment: training (PyTorch), language models, tests

# 1. on a CPU pod: download ~1,400 hours and annotate them with Aria's phonemes (5–6 hours)
MODE=download bash scripts/pod_v2.sh

# 2. on one GPU pod: the teacher's filter (scripts/filter_nemo.py), the tokenizer and the spectrogram
#    statistics, 22 passes of training (9 h 15 min on an RTX PRO 4500), the evaluation
MODE=train bash scripts/pod_v2.sh

# 3. export to ONNX int8: the model for files, then the one for live
uv run python -m aria_stt.export_onnx --model runs/v2_emformer/best.safetensors
uv run python -m aria_stt.export_onnx --model runs/v2_emformer/best.safetensors \
    --streaming --chunk-size 6 --left-chunks 4 --right-context 2

# 4. the language models: light, max and the browser's 2-gram (needs KenLM's lmplz and build_binary;
#    the script tells you how to build them)
uv run --group data python scripts/build_lm.py --manifest data/v2/manifest.jsonl --out runs/v2_emformer
```

The language models read about 200 million words: the training transcripts three times over, so that spoken Italian weighs more, and 300,000 articles of Italian Wikipedia. `light` and `max` are the same KenLM 4-gram, pruned differently (`--prune 0 3 7 12` and `--prune 0 0 1 2`); `2gram` keeps the 180,000 most common words and 220,000 word pairs ([`scripts/build_lm.py`](scripts/build_lm.py)).

To measure, on the same clips as the table above:

```bash
uv run --group data python -m aria_stt.dataset download --out data/bench --sources fleurs,minds14 \
    --max-hours 0 --val-hours 0 --test-hours 2
uv run --group bench python -m aria_stt.bench --data data/bench --lm runs/v2_emformer/lm_4gram_light.binary \
    --engines aria-onnx:runs/v2_emformer/model_int8.onnx,whisper-small,vosk-small
uv run pytest                          # the tests, including Python ⇄ JavaScript parity
```

## A map of the repository

| Where | What |
|---|---|
| `src/aria_stt/dsp.py`, `engine.py`, `ctc.py` | steps 1–4 without PyTorch: spectrogram, the ONNX network for files and live, the searches |
| `src/aria_stt/cli.py`, `interactive.py`, `terminal.py`, `microphone.py`, `formats.py`, `hub.py`, `settings.py` | the `aria-stt` command: menus, keys, microphones, subtitles, downloads, remembered choices |
| `src/aria_stt/model.py`, `audio.py` | the network and its training-time spectrogram and augmentation (PyTorch) |
| `src/aria_stt/dataset.py`, `text.py`, `train.py`, `eval.py`, `bench.py`, `export_onnx.py` | data, training, evaluation, comparison with other models, export |
| `scripts/` | the pod recipe, the teacher's filter, the language models, the training chart, the demo server |
| `web/` | the browser demo, with eight test recordings to try (`web/examples/`) |
| `assets/` | the training chart |
| `tests/` | the automated tests |

## Data, credits and license

The code and the model are released under the [MIT license](LICENSE). Aria-stt was trained from scratch; what it learned from:

- **Mozilla Common Voice** (CC0), **VoxPopuli** by Meta (CC0), **Multilingual LibriSpeech** by Meta (CC BY 4.0) and **YODAS-Granary** by ESPnet and NVIDIA (CC BY 3.0): the training speech.
- **NVIDIA `stt_it_fastconformer_hybrid_large_pc`** (CC BY 4.0): the teacher that filtered the YouTube and Parliament clips. Not part of the model.
- **Italian Wikipedia** (CC BY-SA), through the `wikimedia/wikipedia` dataset: part of the text of the language models.
- **FLEURS** by Google (CC BY 4.0) and **MInDS-14** by PolyAI (CC BY 4.0): the tests, never used for training. Eight of their recordings ship with the web demo, in [`web/examples/`](web/examples/), under the same license.
- **[Aria](https://github.com/manuel-ds/aria-tts)** (MIT): the Italian phonemizer behind the first draft.
- **KenLM**, **pyctcdecode** and **ONNX Runtime**: the language models, the search and the engine.
