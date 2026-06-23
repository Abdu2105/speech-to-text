"""Fine-tune wav2vec2 on the Quran Arabic speech dataset using CTC."""

import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
from transformers import (
    Trainer,
    TrainingArguments,
    Wav2Vec2ForCTC,
)
from jiwer import wer as compute_wer

from config import Config
from data import (
    DataCollatorCTCWithPadding,
    build_vocab,
    load_and_prepare_dataset,
    load_processor,
    preprocess_dataset,
)


def compute_metrics(pred, processor):
    pred_logits = pred.predictions
    pred_ids = np.argmax(pred_logits, axis=-1)

    # Replace -100 (padding) with the pad token id before decoding
    pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id

    pred_str = processor.batch_decode(pred_ids)
    label_str = processor.batch_decode(pred.label_ids, group_tokens=False)

    error = compute_wer(label_str, pred_str)
    return {"wer": error}


def main():
    cfg = Config()

    if cfg.fp16 and not torch.cuda.is_available():
        print("No CUDA device found — disabling fp16.")
        cfg.fp16 = False

    # ── 1. Load dataset ───────────────────────────────────────────────────────
    dataset_dict, audio_col, text_col = load_and_prepare_dataset(cfg)

    # ── 2. Build vocabulary ───────────────────────────────────────────────────
    build_vocab(dataset_dict, text_col, cfg.vocab_dir)

    # ── 3. Create processor ───────────────────────────────────────────────────
    processor = load_processor(cfg.vocab_dir, cfg.model_name_or_path)
    processor.save_pretrained(cfg.output_dir)

    # ── 4. Preprocess dataset ─────────────────────────────────────────────────
    processed = preprocess_dataset(dataset_dict, processor, audio_col, text_col, cfg)

    train_dataset = processed[cfg.train_split]
    eval_dataset = processed.get(cfg.eval_split)

    print(f"Train samples: {len(train_dataset)}")
    if eval_dataset:
        print(f"Eval  samples: {len(eval_dataset)}")

    # ── 5. Load model ─────────────────────────────────────────────────────────
    model = Wav2Vec2ForCTC.from_pretrained(
        cfg.model_name_or_path,
        attention_dropout=cfg.attention_dropout,
        hidden_dropout=cfg.hidden_dropout,
        feat_proj_dropout=cfg.feat_proj_dropout,
        mask_time_prob=cfg.mask_time_prob,
        layerdrop=cfg.layerdrop,
        ctc_loss_reduction=cfg.ctc_loss_reduction,
        ctc_zero_infinity=cfg.ctc_zero_infinity,
        pad_token_id=processor.tokenizer.pad_token_id,
        vocab_size=len(processor.tokenizer),
        ignore_mismatched_sizes=True,
    )

    if cfg.freeze_feature_encoder:
        model.freeze_feature_encoder()

    # ── 6. Training arguments ─────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        group_by_length=cfg.group_by_length,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        eval_strategy="steps" if eval_dataset else "no",
        num_train_epochs=cfg.num_train_epochs,
        fp16=cfg.fp16,
        save_steps=cfg.save_steps,
        eval_steps=cfg.eval_steps if eval_dataset else None,
        logging_steps=cfg.logging_steps,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        weight_decay=cfg.weight_decay,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=bool(eval_dataset and cfg.load_best_model_at_end),
        metric_for_best_model=cfg.metric_for_best_model if eval_dataset else None,
        greater_is_better=cfg.greater_is_better,
        length_column_name="input_length",
        dataloader_num_workers=cfg.dataloader_num_workers,
        seed=cfg.seed,
        push_to_hub=cfg.push_to_hub,
        hub_model_id=cfg.hub_model_id,
        report_to="none",
    )

    # ── 7. Trainer ────────────────────────────────────────────────────────────
    data_collator = DataCollatorCTCWithPadding(processor=processor, padding=True)

    import transformers as _tf
    _trainer_kwargs = {}
    if tuple(int(x) for x in _tf.__version__.split(".")[:2]) >= (4, 46):
        _trainer_kwargs["processing_class"] = processor.feature_extractor
    else:
        _trainer_kwargs["tokenizer"] = processor.feature_extractor

    trainer = Trainer(
        model=model,
        data_collator=data_collator,
        args=training_args,
        compute_metrics=lambda pred: compute_metrics(pred, processor),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        **_trainer_kwargs,
    )

    # ── 8. Train ──────────────────────────────────────────────────────────────
    print("Starting training …")
    trainer.train()

    # ── 9. Save final model ───────────────────────────────────────────────────
    trainer.save_model(cfg.output_dir)
    processor.save_pretrained(cfg.output_dir)
    print(f"Model saved to {cfg.output_dir}")

    # ── 10. Final evaluation ──────────────────────────────────────────────────
    if eval_dataset:
        metrics = trainer.evaluate()
        print(f"\nFinal WER: {metrics['eval_wer']:.4f}")
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)


if __name__ == "__main__":
    main()
