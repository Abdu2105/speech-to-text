from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    # ── Dataset ──────────────────────────────────────────────────────────────
    dataset_name: str = "mrmuminov/quran-text_uthmani_openslr-slr132_small"
    dataset_config_name: Optional[str] = None
    train_split: str = "train"
    eval_split: str = "test"
    # Column names are auto-detected from the dataset if left None
    audio_column: Optional[str] = None
    text_column: Optional[str] = None

    # ── Paths ─────────────────────────────────────────────────────────────────
    output_dir: str = "../results/wav2vec2-quran"
    vocab_dir: str = "../vocab"

    # ── Base model ────────────────────────────────────────────────────────────
    # Multilingual XLSR model — includes Arabic in its 53-language pre-training
    model_name_or_path: str = "facebook/wav2vec2-large-xlsr-53"

    # ── Audio ─────────────────────────────────────────────────────────────────
    target_sampling_rate: int = 16_000
    max_duration_seconds: float = 20.0
    min_duration_seconds: float = 0.5

    # ── Training hyperparameters ──────────────────────────────────────────────
    num_train_epochs: int = 30
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    learning_rate: float = 3e-4
    warmup_steps: int = 500
    weight_decay: float = 0.0

    # ── Checkpointing & logging ───────────────────────────────────────────────
    save_steps: int = 400
    eval_steps: int = 400
    logging_steps: int = 100
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "wer"
    greater_is_better: bool = False   # lower WER is better

    # ── Model regularization ──────────────────────────────────────────────────
    attention_dropout: float = 0.1
    hidden_dropout: float = 0.1
    feat_proj_dropout: float = 0.0
    mask_time_prob: float = 0.05
    layerdrop: float = 0.1
    ctc_loss_reduction: str = "mean"
    ctc_zero_infinity: bool = False

    # Freeze CNN feature encoder — saves memory and is standard practice
    freeze_feature_encoder: bool = True

    # ── Data settings ─────────────────────────────────────────────────────────
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None
    group_by_length: bool = True       # speeds up training by bucketing similar lengths

    # ── Misc ──────────────────────────────────────────────────────────────────
    fp16: bool = True
    dataloader_num_workers: int = 0    # set >0 only on Linux
    seed: int = 42
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None
