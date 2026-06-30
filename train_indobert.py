import argparse
import csv
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


DEFAULT_DATASET_PATH = Path(r"D:\fake reviews dataset.csv")
DEFAULT_MODEL_NAME = "indobenchmark/indobert-base-p1"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "models" / "indobert-review-authenticity"


def clean_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset(dataset_path: Path) -> tuple[list[str], list[int]]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dataset_path}")

    texts: list[str] = []
    labels: list[int] = []
    with dataset_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            text = clean_text(row.get("text_", ""))
            label = (row.get("label") or "").strip().upper()
            if len(text) < 3:
                continue
            if label == "OR":
                texts.append(text)
                labels.append(1)
            elif label == "CG":
                texts.append(text)
                labels.append(0)

    if not texts:
        raise ValueError("Dataset kosong setelah dibersihkan.")
    return texts, labels


def stratified_split(
    texts: list[str],
    labels: list[int],
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[str], list[int], list[str], list[int], list[str], list[int]]:
    grouped_indexes: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        grouped_indexes.setdefault(label, []).append(index)

    rng = random.Random(seed)
    train_indexes: list[int] = []
    validation_indexes: list[int] = []
    test_indexes: list[int] = []

    for indexes in grouped_indexes.values():
        rng.shuffle(indexes)
        total = len(indexes)
        train_size = int(total * train_ratio)
        validation_size = int(total * validation_ratio)
        test_size = total - train_size - validation_size
        train_indexes.extend(indexes[:train_size])
        validation_indexes.extend(indexes[train_size : train_size + validation_size])
        test_indexes.extend(indexes[train_size + validation_size : train_size + validation_size + test_size])

    rng.shuffle(train_indexes)
    rng.shuffle(validation_indexes)
    rng.shuffle(test_indexes)

    def pick(indexes: list[int]) -> tuple[list[str], list[int]]:
        return [texts[i] for i in indexes], [labels[i] for i in indexes]

    x_train, y_train = pick(train_indexes)
    x_val, y_val = pick(validation_indexes)
    x_test, y_test = pick(test_indexes)
    return x_train, y_train, x_val, y_val, x_test, y_test


class ReviewDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        encoded["labels"] = self.labels[index]
        return encoded


@dataclass(frozen=True)
class EvalMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = float((predictions == labels).mean())

    tp = int(np.sum((predictions == 1) & (labels == 1)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning IndoBERT untuk review asli/palsu.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"[INDOBERT] Membaca dataset: {args.dataset}")
    texts, labels = load_dataset(args.dataset)
    x_train, y_train, x_val, y_val, x_test, y_test = stratified_split(
        texts=texts,
        labels=labels,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    print(
        "[INDOBERT] Split data:"
        f" train={len(x_train)}, validation={len(x_val)}, test={len(x_test)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    train_dataset = ReviewDataset(x_train, y_train, tokenizer, args.max_length)
    val_dataset = ReviewDataset(x_val, y_val, tokenizer, args.max_length)
    test_dataset = ReviewDataset(x_test, y_test, tokenizer, args.max_length)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("[INDOBERT] Mulai fine-tuning...")
    trainer.train()

    validation_metrics = trainer.evaluate(eval_dataset=val_dataset)
    test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")

    export_dir = args.output_dir / "export"
    trainer.save_model(str(export_dir))
    tokenizer.save_pretrained(str(export_dir))

    metadata = {
        "dataset": str(args.dataset),
        "base_model": args.model_name,
        "total_data": len(texts),
        "split_ratio": {
            "train": args.train_ratio,
            "validation": args.validation_ratio,
            "test": args.test_ratio,
        },
        "split_size": {
            "train": len(x_train),
            "validation": len(x_val),
            "test": len(x_test),
        },
        "max_length": args.max_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "export_dir": str(export_dir),
    }
    (args.output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"[INDOBERT] Model tersimpan di: {export_dir}")
    print(f"[INDOBERT] Metadata tersimpan di: {args.output_dir / 'training_metadata.json'}")


if __name__ == "__main__":
    main()
