"""Dataset loading, vocabulary building, and preprocessing for wav2vec2 CTC fine-tuning."""

import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from datasets import Audio, DatasetDict, load_dataset
from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
)

from config import Config

# ── Arabic text cleaning ──────────────────────────────────────────────────────

_TATWEEL = re.compile(r"ـ")   # cosmetic letter extension, not phonemic
_WHITESPACE = re.compile(r"\s+")


def clean_arabic_text(text: str) -> str:
    """Strip all Unicode combining/diacritic marks (covers full tashkeel + Quran marks) and normalize whitespace."""
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = _TATWEEL.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


# ── Column auto-detection ─────────────────────────────────────────────────────

_AUDIO_COLUMN_CANDIDATES = ["audio", "file", "path", "audio_path"]
_TEXT_COLUMN_CANDIDATES = [
    "text", "text_uthmani", "sentence", "transcription", "transcript", "normalized_text"
]


def detect_columns(dataset, audio_col: Optional[str], text_col: Optional[str]):
    """Return (audio_column, text_column) from dataset features."""
    features = dataset.features
    if audio_col is None:
        for c in _AUDIO_COLUMN_CANDIDATES:
            if c in features:
                audio_col = c
                break
        if audio_col is None:
            raise ValueError(
                f"Cannot detect audio column. Available: {list(features)}. "
                "Set Config.audio_column explicitly."
            )
    if text_col is None:
        for c in _TEXT_COLUMN_CANDIDATES:
            if c in features:
                text_col = c
                break
        if text_col is None:
            raise ValueError(
                f"Cannot detect text column. Available: {list(features)}. "
                "Set Config.text_column explicitly."
            )
    return audio_col, text_col


# ── Vocabulary ────────────────────────────────────────────────────────────────

def build_vocab(dataset_dict: DatasetDict, text_col: str, vocab_dir: str) -> str:
    """
    Extract character-level vocabulary from all transcriptions and write vocab.json.
    Returns the path to vocab.json.
    """
    vocab_set: set = set()
    for split_ds in dataset_dict.values():
        for text in split_ds[text_col]:
            vocab_set.update(list(clean_arabic_text(text)))

    vocab_set.discard(" ")  # handled by word_delimiter_token

    vocab_list = sorted(vocab_set)
    vocab: Dict[str, int] = {v: i for i, v in enumerate(vocab_list)}
    vocab["|"] = len(vocab)       # word delimiter
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)

    os.makedirs(vocab_dir, exist_ok=True)
    vocab_path = os.path.join(vocab_dir, "vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    print(f"Vocabulary size: {len(vocab)}  →  saved to {vocab_path}")
    return vocab_path


def load_processor(vocab_dir: str, model_name: str) -> Wav2Vec2Processor:
    """Build Wav2Vec2Processor from an existing vocab.json + base model feature extractor."""
    vocab_path = os.path.join(vocab_dir, "vocab.json")
    if not Path(vocab_path).exists():
        raise FileNotFoundError(f"vocab.json not found at {vocab_path}. Run build_vocab first.")

    tokenizer = Wav2Vec2CTCTokenizer(
        vocab_path,
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
    )
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=16_000,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )
    return Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)


# ── Dataset loading & preprocessing ──────────────────────────────────────────

def load_and_prepare_dataset(cfg: Config) -> tuple[DatasetDict, str, str]:
    """
    Load the HuggingFace dataset, detect columns, filter by duration,
    and return (dataset_dict, audio_column, text_column).
    """
    print(f"Loading dataset: {cfg.dataset_name}")
    raw = load_dataset(cfg.dataset_name, cfg.dataset_config_name, trust_remote_code=True)

    sample_split = raw[list(raw.keys())[0]]
    audio_col, text_col = detect_columns(sample_split, cfg.audio_column, cfg.text_column)
    print(f"Detected columns -> audio: '{audio_col}', text: '{text_col}'")

    # Keep only the configured train / eval splits
    splits = {}
    if cfg.train_split in raw:
        splits[cfg.train_split] = raw[cfg.train_split]
    if cfg.eval_split in raw:
        splits[cfg.eval_split] = raw[cfg.eval_split]
    else:
        for k in raw:
            if k != cfg.train_split:
                splits[cfg.eval_split] = raw[k]
                print(f"Eval split '{cfg.eval_split}' not found; using '{k}' instead.")
                break

    dataset_dict = DatasetDict(splits)
    dataset_dict = dataset_dict.cast_column(audio_col, Audio(sampling_rate=cfg.target_sampling_rate))

    if cfg.max_train_samples:
        dataset_dict[cfg.train_split] = dataset_dict[cfg.train_split].select(
            range(cfg.max_train_samples)
        )
    if cfg.max_eval_samples and cfg.eval_split in dataset_dict:
        dataset_dict[cfg.eval_split] = dataset_dict[cfg.eval_split].select(
            range(cfg.max_eval_samples)
        )

    return dataset_dict, audio_col, text_col


def preprocess_dataset(
    dataset_dict: DatasetDict,
    processor: Wav2Vec2Processor,
    audio_col: str,
    text_col: str,
    cfg: Config,
) -> DatasetDict:
    """Apply feature extraction and tokenization; return a dataset ready for the Trainer."""

    def _preprocess(batch):
        audio = batch[audio_col]
        arrays = [a["array"] for a in audio]
        sr = audio[0]["sampling_rate"]

        inputs = processor(arrays, sampling_rate=sr, return_tensors="np", padding=False)
        batch["input_values"] = inputs.input_values
        # input_length powers group_by_length bucketing in TrainingArguments
        batch["input_length"] = [len(v) for v in inputs.input_values]

        # Omit return_tensors so variable-length sequences stay as Python lists (no ragged-array error)
        texts = [clean_arabic_text(t) for t in batch[text_col]]
        batch["labels"] = processor.tokenizer(texts, padding=False)["input_ids"]

        return batch

    min_len = int(cfg.min_duration_seconds * cfg.target_sampling_rate)
    max_len = int(cfg.max_duration_seconds * cfg.target_sampling_rate)

    def _filter(batch):
        return min_len <= len(batch[audio_col]["array"]) <= max_len

    print("Filtering by duration ...")
    dataset_dict = dataset_dict.filter(_filter, num_proc=1)

    print("Preprocessing audio + text ...")
    dataset_dict = dataset_dict.map(
        _preprocess,
        batched=True,
        batch_size=32,
        remove_columns=dataset_dict[list(dataset_dict.keys())[0]].column_names,
        num_proc=1,
    )

    return dataset_dict


# ── Data collator ─────────────────────────────────────────────────────────────

@dataclass
class DataCollatorCTCWithPadding:
    """Pad input_values and labels independently (CTC requires this)."""
    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_values": f["input_values"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.pad(
            input_features, padding=self.padding, return_tensors="pt"
        )
        labels_batch = self.processor.tokenizer.pad(
            label_features, padding=self.padding, return_tensors="pt"
        )

        # Replace padding index with -100 so CTC loss ignores it
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        batch["labels"] = labels
        return batch
