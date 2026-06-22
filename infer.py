"""Run inference with a trained wav2vec2 model on a local audio file or microphone."""

import argparse
import sys

import numpy as np
import torch
import soundfile as sf
import librosa
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor


TARGET_SR = 16_000


def load_audio(path: str) -> np.ndarray:
    """Load audio file and resample to 16 kHz mono."""
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)  # stereo → mono
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    return audio.astype(np.float32)


def transcribe(
    audio: np.ndarray,
    model: Wav2Vec2ForCTC,
    processor: Wav2Vec2Processor,
    device: torch.device,
) -> str:
    inputs = processor(audio, sampling_rate=TARGET_SR, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    pred_ids = torch.argmax(logits, dim=-1)
    return processor.decode(pred_ids[0])


def main():
    parser = argparse.ArgumentParser(description="Transcribe an audio file with wav2vec2")
    parser.add_argument(
        "audio_file",
        help="Path to a .wav / .flac / .mp3 audio file",
    )
    parser.add_argument(
        "--model_dir",
        default="./results/wav2vec2-quran",
        help="Path to the trained model directory (default: ./results/wav2vec2-quran)",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model from {args.model_dir} …")
    processor = Wav2Vec2Processor.from_pretrained(args.model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(args.model_dir).to(device)
    model.eval()

    print(f"Loading audio: {args.audio_file} …")
    audio = load_audio(args.audio_file)
    duration = len(audio) / TARGET_SR
    print(f"Duration: {duration:.2f}s")

    # Warn for very long clips — CTC inference on >30s is memory-heavy
    if duration > 30:
        print(
            "Warning: clip is longer than 30 s. "
            "Consider splitting it into shorter segments for better accuracy."
        )

    transcription = transcribe(audio, model, processor, device)
    print(f"\nTranscription:\n{transcription}")


if __name__ == "__main__":
    main()
