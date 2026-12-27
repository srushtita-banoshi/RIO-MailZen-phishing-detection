"""Train and evaluate the single unified DistilBERT binary phishing classifier for MailZen.

Architecture:
- ONE fine-tuned `distilbert-base-uncased` binary classifier (`Legitimate` vs `Phishing`).
- Jointly trained on current-email-only examples and previous/current conversation examples.
- Zero separate intent or contextual-shift classifier models or heads.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from ml.preprocessing import encode_pair_for_distilbert

ROOT = Path(__file__).resolve().parent.parent
LOCAL_BASE_MODEL = ROOT / "models" / "_base_distilbert"
DEFAULT_MODEL_NAME = str(LOCAL_BASE_MODEL) if LOCAL_BASE_MODEL.exists() else "distilbert-base-uncased"
DEFAULT_OUTPUT_DIR = ROOT / "models" / "mailzen_distilbert"
DEFAULT_DATA_DIR = ROOT / "data" / "processed"
DEFAULT_REPORT_PATH = ROOT / "reports" / "unified_distilbert_metrics.json"


class UnifiedEmailDataset(Dataset):
    """Pre-tokenized dataset of single-email and conversation-context examples."""

    def __init__(self, df: pd.DataFrame, tokenizer: Any) -> None:
        self.labels = df["label"].astype(int).tolist()
        self.encodings: list[dict[str, list[int]]] = []
        for curr, prev in zip(df["current_text"], df["previous_text"]):
            prev_arg = prev if isinstance(prev, str) and prev.strip() else None
            self.encodings.append(encode_pair_for_distilbert(tokenizer, str(curr), prev_arg))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.encodings[idx])
        item["labels"] = self.labels[idx]
        return item


def compute_binary_metrics(y_true: np.ndarray, probs_pos: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute full binary classification metrics and confusion matrix."""
    preds = (probs_pos >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    auc = float(roc_auc_score(y_true, probs_pos)) if len(np.unique(y_true)) > 1 else None
    return {
        "count": int(len(y_true)),
        "legitimate_count": int((y_true == 0).sum()),
        "phishing_count": int((y_true == 1).sum()),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1_score": float(f1_score(y_true, preds, zero_division=0)),
        "false_positive_rate": fpr,
        "roc_auc": auc,
        "confusion_matrix": cm.tolist(),
    }


def _trainer_compute_metrics(eval_pred: Any) -> dict[str, float]:
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    m = compute_binary_metrics(np.asarray(labels), probs)
    return {
        "accuracy": m["accuracy"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1_score"],
        "roc_auc": m["roc_auc"] or 0.0,
    }


def train_unified_model(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    output_dir: Path | str = DEFAULT_MODEL_NAME,
    model_save_dir: Path | str = DEFAULT_OUTPUT_DIR,
    report_path: Path | str = DEFAULT_REPORT_PATH,
    epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune the single unified DistilBERT phishing classifier and evaluate all subsets."""
    data_dir = Path(data_dir)
    if not (data_dir / "train.parquet").exists() or not (data_dir / "validation.parquet").exists():
        from ml.dataset_pipeline import build_and_save_datasets

        print("Processed training/validation parquet files not found; regenerating from Hugging Face...")
        build_and_save_datasets(output_dir=data_dir, seed=seed)

    save_dir = Path(model_save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "validation.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    challenge_df = pd.read_parquet(data_dir / "challenge_test.parquet")

    print(f"Loaded processed splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}, challenge={len(challenge_df)}")
    print(f"Using CUDA: {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    local_only = Path(str(output_dir)).exists()
    tokenizer = AutoTokenizer.from_pretrained(str(output_dir), local_files_only=local_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(output_dir),
        num_labels=2,
        id2label={0: "Legitimate", 1: "Phishing"},
        label2id={"Legitimate": 0, "Phishing": 1},
        local_files_only=local_only,
        use_kernels=False,
    )
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)

    print("Tokenizing splits with unified sequence-pair encoder...")
    train_ds = UnifiedEmailDataset(train_df, tokenizer)
    val_ds = UnifiedEmailDataset(val_df, tokenizer)
    test_ds = UnifiedEmailDataset(test_df, tokenizer)
    challenge_ds = UnifiedEmailDataset(challenge_df, tokenizer)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    ckpt_dir = ROOT / "models" / "_checkpoints_distilbert"

    total_steps = max(1, (len(train_ds) // batch_size) * epochs)
    warmup_steps = int(0.06 * total_steps)

    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=200,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=seed,
        dataloader_num_workers=0,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=_trainer_compute_metrics,
    )

    t0 = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - t0
    print(f"Training completed in {train_seconds:.1f}s")

    # Save final unified model in compact FP16 + tokenizer (avoid saving bulky TrainingArguments binary)
    trainer.model.half().save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))

    # Evaluate on train sample (for overfitting check), validation, full test, and challenge
    def _predict_probs(dataset: Dataset) -> np.ndarray:
        out = trainer.predict(dataset)
        return torch.softmax(torch.tensor(out.predictions), dim=-1)[:, 1].numpy()

    train_eval_df = train_df.sample(n=min(5000, len(train_df)), random_state=seed).reset_index(drop=True)
    train_eval_probs = _predict_probs(UnifiedEmailDataset(train_eval_df, tokenizer))
    val_probs = _predict_probs(val_ds)
    test_probs = _predict_probs(test_ds)
    challenge_probs = _predict_probs(challenge_ds)

    train_metrics = compute_binary_metrics(train_eval_df["label"].to_numpy(), train_eval_probs)
    val_metrics = compute_binary_metrics(val_df["label"].to_numpy(), val_probs)
    test_overall = compute_binary_metrics(test_df["label"].to_numpy(), test_probs)
    challenge_metrics = compute_binary_metrics(challenge_df["label"].to_numpy(), challenge_probs)

    # Separate breakdown: current-email-only vs conversation-context examples on test set
    single_mask = (~test_df["has_context"]).to_numpy()
    ctx_mask = test_df["has_context"].to_numpy()
    y_test = test_df["label"].to_numpy()

    test_single_only = compute_binary_metrics(y_test[single_mask], test_probs[single_mask])
    test_context_only = compute_binary_metrics(y_test[ctx_mask], test_probs[ctx_mask])

    # Per-source breakdown on test set
    per_source: dict[str, Any] = {}
    for src, grp in test_df.groupby("source"):
        idx = grp.index.to_numpy()
        per_source[str(src)] = compute_binary_metrics(y_test[idx], test_probs[idx])

    # Overfitting diagnostic
    gen_gap_acc = train_metrics["accuracy"] - test_overall["accuracy"]
    gen_gap_f1 = train_metrics["f1_score"] - test_overall["f1_score"]

    summary = {
        "model_architecture": "Single Unified DistilBERT Binary Classifier (distilbert-base-uncased, num_labels=2)",
        "model_path": str(save_dir),
        "training_seconds": round(train_seconds, 2),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": 0.01,
            "warmup_steps": warmup_steps,
            "fp16": torch.cuda.is_available(),
            "max_seq_length": 512,
        },
        "overfitting_check": {
            "train_sample_accuracy": train_metrics["accuracy"],
            "validation_accuracy": val_metrics["accuracy"],
            "test_accuracy": test_overall["accuracy"],
            "generalization_gap_accuracy": round(gen_gap_acc, 5),
            "generalization_gap_f1": round(gen_gap_f1, 5),
        },
        "validation": val_metrics,
        "test_overall": test_overall,
        "test_current_email_only": test_single_only,
        "test_conversation_context": test_context_only,
        "challenge_test_40": challenge_metrics,
        "test_by_source": per_source,
    }

    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (save_dir / "training_metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Unified DistilBERT Evaluation Summary ===")
    print(f"Train (5k sample) Acc:  {train_metrics['accuracy']:.4f} | F1: {train_metrics['f1_score']:.4f}")
    print(f"Validation Acc:         {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1_score']:.4f}")
    print(f"Test Overall Acc:       {test_overall['accuracy']:.4f} | F1: {test_overall['f1_score']:.4f} | AUC: {test_overall['roc_auc']:.4f}")
    print(f"Test Single-Email Acc:  {test_single_only['accuracy']:.4f} | F1: {test_single_only['f1_score']:.4f}")
    print(f"Test Context-Pair Acc:  {test_context_only['accuracy']:.4f} | F1: {test_context_only['f1_score']:.4f}")
    print(f"Challenge (40) Acc:     {challenge_metrics['accuracy']:.4f} | F1: {challenge_metrics['f1_score']:.4f}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()
    train_unified_model(output_dir=args.base_model, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)
