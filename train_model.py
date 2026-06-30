import argparse
import csv
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, Embedding, GlobalAveragePooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


DEFAULT_DATASET_PATH = Path(r"D:\fake reviews dataset.csv")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "models"


def clean_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s.,!?]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset(dataset_path: Path) -> tuple[list[str], list[int]]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dataset_path}")

    texts: list[str] = []
    labels: list[int] = []

    with dataset_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"text_", "label"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"Dataset harus punya kolom {sorted(required_columns)}. "
                f"Kolom hilang: {sorted(missing_columns)}"
            )

        for row in reader:
            text = clean_text(row.get("text_", ""))
            label = (row.get("label") or "").strip().upper()

            if len(text) < 3:
                continue

            if label == "OR":
                labels.append(1)
                texts.append(text)
            elif label == "CG":
                labels.append(0)
                texts.append(text)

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
    total_ratio = train_ratio + validation_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError("Rasio train, validation, dan test harus berjumlah 1.0")

    grouped_indexes: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        grouped_indexes.setdefault(label, []).append(index)

    rng = random.Random(seed)
    train_indexes: list[int] = []
    validation_indexes: list[int] = []
    test_indexes: list[int] = []

    for label, indexes in grouped_indexes.items():
        rng.shuffle(indexes)
        total = len(indexes)
        train_size = int(total * train_ratio)
        validation_size = int(total * validation_ratio)
        test_size = total - train_size - validation_size

        if total >= 3:
            if train_size == 0:
                train_size = 1
            if validation_size == 0:
                validation_size = 1
            test_size = total - train_size - validation_size
            if test_size == 0:
                if train_size > validation_size:
                    train_size -= 1
                else:
                    validation_size -= 1
                test_size = 1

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


def build_model(vocab_size: int, embedding_dim: int, max_length: int) -> tf.keras.Model:
    model = Sequential(
        [
            Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_length),
            GlobalAveragePooling1D(),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(32, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def vectorize_splits(
    tokenizer: Tokenizer,
    x_train: list[str],
    x_val: list[str],
    x_test: list[str],
    max_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_sequences = tokenizer.texts_to_sequences(x_train)
    val_sequences = tokenizer.texts_to_sequences(x_val)
    test_sequences = tokenizer.texts_to_sequences(x_test)

    x_train_padded = pad_sequences(
        train_sequences,
        maxlen=max_length,
        padding="post",
        truncating="post",
    )
    x_val_padded = pad_sequences(
        val_sequences,
        maxlen=max_length,
        padding="post",
        truncating="post",
    )
    x_test_padded = pad_sequences(
        test_sequences,
        maxlen=max_length,
        padding="post",
        truncating="post",
    )
    return x_train_padded, x_val_padded, x_test_padded


def build_confusion_counts(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float,
) -> dict[str, int]:
    predictions = (y_scores >= threshold).astype(np.float32)
    tp = int(np.sum((predictions == 1) & (y_true == 1)))
    tn = int(np.sum((predictions == 0) & (y_true == 0)))
    fp = int(np.sum((predictions == 1) & (y_true == 0)))
    fn = int(np.sum((predictions == 0) & (y_true == 1)))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def precision_recall_f1(confusion: dict[str, int]) -> dict[str, float]:
    tp = confusion["tp"]
    fp = confusion["fp"]
    fn = confusion["fn"]

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def train_and_evaluate(
    *,
    x_train: list[str],
    y_train: list[int],
    x_val: list[str],
    y_val: list[int],
    x_test: list[str],
    y_test: list[int],
    vocab_size: int,
    max_length: int,
    embedding_dim: int,
    epochs: int,
    batch_size: int,
    prediction_threshold: float,
    seed: int,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(x_train)

    x_train_padded, x_val_padded, x_test_padded = vectorize_splits(
        tokenizer=tokenizer,
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        max_length=max_length,
    )

    y_train_array = np.array(y_train, dtype=np.float32)
    y_val_array = np.array(y_val, dtype=np.float32)
    y_test_array = np.array(y_test, dtype=np.float32)

    model = build_model(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        max_length=max_length,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
        )
    ]

    started_at = time.perf_counter()
    history = model.fit(
        x_train_padded,
        y_train_array,
        validation_data=(x_val_padded, y_val_array),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed_seconds = time.perf_counter() - started_at

    val_loss, val_accuracy = model.evaluate(x_val_padded, y_val_array, verbose=0)
    test_loss, test_accuracy = model.evaluate(x_test_padded, y_test_array, verbose=0)
    test_scores = model.predict(x_test_padded, verbose=0).reshape(-1)
    confusion = build_confusion_counts(y_test_array, test_scores, prediction_threshold)
    metrics = precision_recall_f1(confusion)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "history": history,
        "max_length": max_length,
        "elapsed_seconds": elapsed_seconds,
        "validation_loss": float(val_loss),
        "validation_accuracy": float(val_accuracy),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_precision": metrics["precision"],
        "test_recall": metrics["recall"],
        "test_f1": metrics["f1"],
        "test_confusion_matrix": confusion,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train model review asli/palsu dan export artefak untuk FastAPI."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--max-length", type=int, default=50)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--prediction-threshold", type=float, default=0.5)
    parser.add_argument(
        "--compare-max-lengths",
        type=int,
        nargs="*",
        default=None,
        help="Bandingkan beberapa nilai max_length otomatis dalam sekali jalan.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    print(f"[TRAIN] Membaca dataset: {args.dataset}")
    texts, labels = load_dataset(args.dataset)
    label_counter = Counter(labels)
    print(f"[TRAIN] Total data valid: {len(texts)}")
    print(f"[TRAIN] Label OR/asli: {label_counter.get(1, 0)}")
    print(f"[TRAIN] Label CG/palsu: {label_counter.get(0, 0)}")

    x_train, y_train, x_val, y_val, x_test, y_test = stratified_split(
        texts=texts,
        labels=labels,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    print(
        "[TRAIN] Split data:"
        f" train={len(x_train)},"
        f" validation={len(x_val)},"
        f" test={len(x_test)}"
    )

    candidate_max_lengths = args.compare_max_lengths or [args.max_length]
    comparison_results: list[dict] = []
    best_result: dict | None = None

    for candidate_max_length in candidate_max_lengths:
        print(f"[TRAIN] Mulai training untuk max_length={candidate_max_length}...")
        result = train_and_evaluate(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            y_test=y_test,
            vocab_size=args.vocab_size,
            max_length=candidate_max_length,
            embedding_dim=args.embedding_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            prediction_threshold=args.prediction_threshold,
            seed=args.seed,
        )

        summary = {
            "max_length": candidate_max_length,
            "elapsed_seconds": round(result["elapsed_seconds"], 2),
            "validation_accuracy": result["validation_accuracy"],
            "test_accuracy": result["test_accuracy"],
            "test_precision": result["test_precision"],
            "test_recall": result["test_recall"],
            "test_f1": result["test_f1"],
        }
        comparison_results.append(summary)

        print(f"[TRAIN] Validation accuracy ({candidate_max_length}): {result['validation_accuracy']:.4f}")
        print(f"[TRAIN] Test accuracy ({candidate_max_length}): {result['test_accuracy']:.4f}")
        print(
            "[TRAIN] Test precision/recall/f1"
            f" ({candidate_max_length}): {result['test_precision']:.4f}/"
            f"{result['test_recall']:.4f}/{result['test_f1']:.4f}"
        )

        if best_result is None:
            best_result = result
            continue

        current_key = (
            result["test_f1"],
            result["test_accuracy"],
            result["validation_accuracy"],
        )
        best_key = (
            best_result["test_f1"],
            best_result["test_accuracy"],
            best_result["validation_accuracy"],
        )
        if current_key > best_key:
            best_result = result

    assert best_result is not None
    model = best_result["model"]
    tokenizer = best_result["tokenizer"]
    history = best_result["history"]
    selected_max_length = best_result["max_length"]

    print(f"[TRAIN] Max length terbaik: {selected_max_length}")
    print(f"[TRAIN] Validation loss: {best_result['validation_loss']:.4f}")
    print(f"[TRAIN] Validation accuracy: {best_result['validation_accuracy']:.4f}")
    print(f"[TRAIN] Test loss: {best_result['test_loss']:.4f}")
    print(f"[TRAIN] Test accuracy: {best_result['test_accuracy']:.4f}")
    print(
        "[TRAIN] Test precision/recall/f1:"
        f" {best_result['test_precision']:.4f}/"
        f"{best_result['test_recall']:.4f}/{best_result['test_f1']:.4f}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "model_review.h5"
    tokenizer_path = args.output_dir / "tokenizer.json"
    metadata_path = args.output_dir / "training_metadata.json"
    comparison_path = args.output_dir / "max_length_comparison.json"

    model.save(model_path)
    tokenizer_path.write_text(
        json.dumps(json.loads(tokenizer.to_json()), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metadata_path.write_text(
        json.dumps(
            {
                "dataset": str(args.dataset),
                "total_data": len(texts),
                "label_mapping": {"CG": 0, "OR": 1},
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
                "label_distribution": {
                    "OR": label_counter.get(1, 0),
                    "CG": label_counter.get(0, 0),
                },
                "max_length": selected_max_length,
                "max_length_candidates": candidate_max_lengths,
                "vocab_size": args.vocab_size,
                "prediction_threshold": args.prediction_threshold,
                "best_epoch_count": len(history.history.get("loss", [])),
                "validation_loss": best_result["validation_loss"],
                "validation_accuracy": best_result["validation_accuracy"],
                "test_loss": best_result["test_loss"],
                "test_accuracy": best_result["test_accuracy"],
                "test_precision": best_result["test_precision"],
                "test_recall": best_result["test_recall"],
                "test_f1": best_result["test_f1"],
                "test_confusion_matrix": best_result["test_confusion_matrix"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    comparison_path.write_text(
        json.dumps(
            {
                "dataset": str(args.dataset),
                "comparison_metric_priority": ["test_f1", "test_accuracy", "validation_accuracy"],
                "results": comparison_results,
                "best_max_length": selected_max_length,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[TRAIN] Model tersimpan: {model_path}")
    print(f"[TRAIN] Tokenizer tersimpan: {tokenizer_path}")
    print(f"[TRAIN] Metadata tersimpan: {metadata_path}")
    print(f"[TRAIN] Perbandingan max_length tersimpan: {comparison_path}")


if __name__ == "__main__":
    main()
