"""Evaluate a trained wav2vec2 model checkpoint on a dataset split."""

import argparse

import numpy as np
import torch
from datasets import Audio, load_dataset
from jiwer import wer, cer
from tqdm import tqdm
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from config import Config
from data import clean_arabic_text, detect_columns


def transcribe_batch(
    model: Wav2Vec2ForCTC,
    processor: Wav2Vec2Processor,
    audio_arrays: list,
    sampling_rate: int,
    device: torch.device,
) -> list[str]:
    inputs = processor(
        audio_arrays,
        sampling_rate=sampling_rate,
        return_tensors="pt",
        padding=True,
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    pred_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(pred_ids)


def main():
    parser = argparse.ArgumentParser(description="Evaluate wav2vec2 ASR model")
    parser.add_argument(
        "--model_dir",
        default="./results/wav2vec2-quran",
        help="Path to the trained model directory",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split to evaluate on",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Evaluate on a subset (useful for quick checks)",
    )
    args = parser.parse_args()

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model and processor
    print(f"Loading model from {args.model_dir} …")
    processor = Wav2Vec2Processor.from_pretrained(args.model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(args.model_dir).to(device)
    model.eval()

    # Load dataset split
    print(f"Loading dataset split: {args.split} …")
    dataset = load_dataset(
        cfg.dataset_name,
        cfg.dataset_config_name,
        split=args.split,
        trust_remote_code=True,
    )
    audio_col, text_col = detect_columns(dataset, cfg.audio_column, cfg.text_column)
    dataset = dataset.cast_column(audio_col, Audio(sampling_rate=cfg.target_sampling_rate))

    if args.max_samples:
        dataset = dataset.select(range(args.max_samples))

    print(f"Evaluating on {len(dataset)} samples …")

    all_predictions, all_references = [], []

    for i in tqdm(range(0, len(dataset), args.batch_size)):
        batch = dataset[i : i + args.batch_size]
        audio_arrays = [a["array"] for a in batch[audio_col]]
        sr = batch[audio_col][0]["sampling_rate"]
        references = [clean_arabic_text(t) for t in batch[text_col]]

        predictions = transcribe_batch(model, processor, audio_arrays, sr, device)

        all_predictions.extend(predictions)
        all_references.extend(references)

    word_error_rate = wer(all_references, all_predictions)
    char_error_rate = cer(all_references, all_predictions)

    print(f"\n{'─' * 40}")
    print(f"  WER : {word_error_rate:.4f}  ({word_error_rate * 100:.2f}%)")
    print(f"  CER : {char_error_rate:.4f}  ({char_error_rate * 100:.2f}%)")
    print(f"{'─' * 40}")

    # Print a few example predictions
    print("\nSample predictions:")
    for ref, pred in zip(all_references[:5], all_predictions[:5]):
        print(f"  REF : {ref}")
        print(f"  PRED: {pred}")
        print()


if __name__ == "__main__":
    main()
