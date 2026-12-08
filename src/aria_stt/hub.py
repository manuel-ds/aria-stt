"""Where the model files come from: a local folder, or Hugging Face (downloaded once, then cached).

Lookup order for every file:
1. `--model-dir DIR` (or the `ARIA_STT_MODEL_DIR` environment variable);
2. `runs/v2_emformer/` when running from a clone of the repository;
3. the Hugging Face cache, downloading from `manueldona/aria-stt` the first time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ID = "manueldona/aria-stt"
SPACE_URL = "https://huggingface.co/spaces/manueldona/aria-stt"

STREAM_MODEL = "model_stream_int8.onnx"
OFFLINE_MODEL = "model_int8.onnx"
CORE_FILES = ("tokenizer.json", "mel_stats.json", "best.json")


@dataclass(frozen=True)
class LMProfile:
    """One language-model choice for `--lm`, with the measured FLEURS word error rate (clean, 703 clips)."""

    name: str
    files: tuple[str, ...]
    size_mb: float
    fleurs_files: float | None
    fleurs_live: float | None
    needs_kenlm: bool
    summary: str


LM_PROFILES: dict[str, LMProfile] = {
    "off": LMProfile("off", (), 0.0, 13.0, None, False, "no language model, fastest"),
    "2gram": LMProfile("2gram", ("lexicon_2gram.tsv.gz",), 2.9, 9.3, 10.8, False, "small, same as the browser demo"),
    "light": LMProfile("light", ("lm_4gram_light.binary", "unigrams.txt"), 55.4, 7.3, 8.4, True, "4-gram, best size/accuracy"),
    "max": LMProfile("max", ("lm_4gram.binary", "unigrams.txt"), 339.7, 6.9, 7.9, True, "4-gram, most accurate"),
}


def _source_checkout_dir() -> Path | None:
    root = Path(__file__).resolve().parents[2]
    cand = root / "runs" / "v2_emformer"
    return cand if (root / "pyproject.toml").exists() and cand.is_dir() else None


class ModelStore:
    """Resolves model files to local paths, downloading from Hugging Face only when needed."""

    def __init__(self, model_dir: str | Path | None = None, repo_id: str = REPO_ID) -> None:
        env_dir = os.environ.get("ARIA_STT_MODEL_DIR")
        self.local_dir = Path(model_dir) if model_dir else (Path(env_dir) if env_dir else None) or _source_checkout_dir()
        self.repo_id = repo_id

    @property
    def source(self) -> str:
        return str(self.local_dir) if self.local_dir is not None else f"Hugging Face · {self.repo_id}"

    def local_path(self, name: str) -> Path | None:
        """The file if it is already on disk (local folder or Hugging Face cache), without downloading."""
        if self.local_dir is not None:
            p = self.local_dir / name
            return p if p.exists() else None
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:  # pragma: no cover - huggingface_hub is a core dependency
            return None
        cached = try_to_load_from_cache(self.repo_id, name)
        return Path(cached) if isinstance(cached, str) else None

    def has(self, name: str) -> bool:
        return self.local_path(name) is not None

    def path(self, name: str) -> Path:
        """Local path of `name`, downloading it into the Hugging Face cache the first time."""
        found = self.local_path(name)
        if found is not None:
            return found
        if self.local_dir is not None:
            raise FileNotFoundError(f"{name} not found in {self.local_dir}")
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.repo_id, name))

    def missing(self, names: tuple[str, ...] | list[str]) -> list[str]:
        return [n for n in names if not self.has(n)]
