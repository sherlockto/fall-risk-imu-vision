import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )

from networks.cnn_bilstm_attention import FallDetector


@dataclass
class ExperimentConfig:
    experiment_name: str
    train_sources: List[str]
    eval_sources: List[str]
    batch_size: int
    epochs: int
    learning_rate: float
    patience: int
    seed: int
    balanced_sampler: bool
    label_smoothing: float


class ArrayTimeSeriesDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(
                self.X[idx],
                dtype=torch.float32
            ),
            torch.tensor(
                self.y[idx],
                dtype=torch.long
            )
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def source_dir(source: str) -> Path:
    if source == "harup":
        return PROJECT_ROOT / "processed"

    if source == "sisfall":
        return PROJECT_ROOT / "processed_sisfall"

    raise ValueError(f"Unknown source: {source}")


def load_split(source: str, split: str) -> Tuple[np.ndarray, np.ndarray]:
    base = source_dir(source)

    return (
        np.load(
            base / f"X_{split}.npy"
        ),
        np.load(
            base / f"y_{split}.npy"
        )
    )


def load_sources(
        sources: Iterable[str],
        split: str,
        max_samples_per_source: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_parts = []
    y_parts = []
    source_parts = []

    for source_idx, source in enumerate(sources):
        X, y = load_split(
            source,
            split
        )

        if max_samples_per_source > 0 and len(y) > max_samples_per_source:
            rng = np.random.default_rng(42 + source_idx)
            indices = rng.choice(
                len(y),
                size=max_samples_per_source,
                replace=False
            )
            X = X[indices]
            y = y[indices]

        X_parts.append(X)
        y_parts.append(y)
        source_parts.append(
            np.full(
                len(y),
                source_idx,
                dtype=np.int64
            )
        )

    return (
        np.concatenate(
            X_parts,
            axis=0
        ),
        np.concatenate(
            y_parts,
            axis=0
        ),
        np.concatenate(
            source_parts,
            axis=0
        )
    )


def make_sampler(
        y: np.ndarray,
        source_ids: np.ndarray
) -> WeightedRandomSampler:
    labels = np.unique(y)
    sources = np.unique(source_ids)

    class_counts = {
        label: max(
            1,
            int((y == label).sum())
        )
        for label in labels
    }

    source_counts = {
        source: max(
            1,
            int((source_ids == source).sum())
        )
        for source in sources
    }

    sample_weights = np.array(
        [
            1.0 / class_counts[label] * 1.0 / source_counts[source]
            for label, source in zip(y, source_ids)
        ],
        dtype=np.float64
    )

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )


def build_loader(
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        shuffle: bool,
        sampler=None
) -> DataLoader:
    return DataLoader(
        ArrayTimeSeriesDataset(
            X,
            y
        ),
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


def evaluate(
        model: nn.Module,
        loader: DataLoader,
        device: torch.device
) -> Dict:
    model.eval()

    labels = []
    preds = []
    probs = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)

            out = model(x)
            prob = torch.softmax(
                out,
                dim=1
            )[:, 1]
            pred = torch.argmax(
                out,
                dim=1
            )

            labels.extend(y.numpy())
            preds.extend(pred.cpu().numpy())
            probs.extend(prob.cpu().numpy())

    cm = confusion_matrix(
        labels,
        preds,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(
            labels,
            preds,
            zero_division=0
        ),
        "recall": recall_score(
            labels,
            preds,
            zero_division=0
        ),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(
            labels,
            preds,
            zero_division=0
        ),
        "auc": roc_auc_score(labels, probs),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm.astype(int).tolist(),
        "labels": np.array(labels),
        "preds": np.array(preds),
        "probs": np.array(probs),
    }


def train_one_epoch(
        model: nn.Module,
        loader: DataLoader,
        criterion,
        optimizer,
        device: torch.device
) -> float:
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(
            pred,
            y
        )
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0
        )

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def metric_payload(metrics: Dict) -> Dict:
    return {
        key: value
        for key, value in metrics.items()
        if key not in {"labels", "preds", "probs"}
    }


def save_plots(
        history: pd.DataFrame,
        test_metrics: Dict[str, Dict],
        output_dir: Path
) -> None:
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.figure(
        figsize=(8, 5)
    )
    plt.plot(
        history["epoch"],
        history["train_loss"],
        label="Train Loss"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_dir / "loss_curve.png",
        dpi=160
    )
    plt.close()

    plt.figure(
        figsize=(8, 5)
    )

    for key in [
        "val_accuracy",
        "val_recall",
        "val_precision",
        "val_f1",
        "val_auc",
        "val_specificity",
    ]:
        plt.plot(
            history["epoch"],
            history[key],
            label=key.replace("val_", "Val ")
        )

    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_dir / "metric_curve.png",
        dpi=160
    )
    plt.close()

    plt.figure(
        figsize=(6, 6)
    )

    for source, metrics in test_metrics.items():
        fpr, tpr, _ = roc_curve(
            metrics["labels"],
            metrics["probs"]
        )
        plt.plot(
            fpr,
            tpr,
            label=f"{source} AUC={metrics['auc']:.4f}"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray"
    )
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_dir / "roc_curve.png",
        dpi=160
    )
    plt.close()

    for source, metrics in test_metrics.items():
        cm = np.array(
            metrics["confusion_matrix"]
        )

        plt.figure(
            figsize=(5, 4)
        )
        plt.imshow(
            cm,
            cmap="Blues"
        )
        plt.xticks(
            [0, 1],
            ["Non-Fall", "Fall"]
        )
        plt.yticks(
            [0, 1],
            ["Non-Fall", "Fall"]
        )
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title(f"{source} Confusion Matrix")

        for i in range(2):
            for j in range(2):
                plt.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="black"
                )

        plt.tight_layout()
        plt.savefig(
            output_dir / f"confusion_matrix_{source}.png",
            dpi=160
        )
        plt.close()


def run_experiment(args) -> None:
    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    output_dir = PROJECT_ROOT / "results_imu" / args.experiment_name
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    config = ExperimentConfig(
        experiment_name=args.experiment_name,
        train_sources=args.train_sources,
        eval_sources=args.eval_sources,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        patience=args.patience,
        seed=args.seed,
        balanced_sampler=args.balanced_sampler,
        label_smoothing=args.label_smoothing
    )

    X_train, y_train, train_source_ids = load_sources(
        args.train_sources,
        "train",
        args.max_samples_per_source
    )

    X_val, y_val, _ = load_sources(
        args.train_sources,
        "val",
        0
    )

    sampler = (
        make_sampler(
            y_train,
            train_source_ids
        )
        if args.balanced_sampler
        else None
    )

    train_loader = build_loader(
        X_train,
        y_train,
        args.batch_size,
        shuffle=True,
        sampler=sampler
    )

    val_loader = build_loader(
        X_val,
        y_val,
        args.batch_size,
        shuffle=False
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=y_train
    )

    model = FallDetector().to(device)

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            weights,
            dtype=torch.float32
        ).to(device),
        label_smoothing=args.label_smoothing
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    best_score = -1.0
    best_epoch = 0
    counter = 0
    history_rows = []
    best_path = output_dir / "best_model.pth"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_metrics = evaluate(
            model,
            val_loader,
            device
        )

        scheduler.step(
            val_metrics["recall"]
        )

        score = (
            0.50 * val_metrics["recall"]
            + 0.30 * val_metrics["f1"]
            + 0.20 * val_metrics["auc"]
        )

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_recall": val_metrics["recall"],
                "val_precision": val_metrics["precision"],
                "val_specificity": val_metrics["specificity"],
                "val_f1": val_metrics["f1"],
                "val_auc": val_metrics["auc"],
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"Loss={train_loss:.4f} "
            f"ValAcc={val_metrics['accuracy']:.4f} "
            f"ValRecall={val_metrics['recall']:.4f} "
            f"ValF1={val_metrics['f1']:.4f} "
            f"ValAUC={val_metrics['auc']:.4f} "
            f"LR={optimizer.param_groups[0]['lr']:.6f}"
        )

        if score > best_score + 1e-5:
            best_score = score
            best_epoch = epoch
            counter = 0

            torch.save(
                {
                    "config": asdict(config),
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": metric_payload(val_metrics),
                    "class_weights": weights.tolist(),
                },
                best_path
            )

            print("Best model saved")
        else:
            counter += 1

        if counter >= args.patience:
            print("Early stopping")
            break

    checkpoint = torch.load(
        best_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    history = pd.DataFrame(
        history_rows
    )

    history.to_csv(
        output_dir / "training_history.csv",
        index=False
    )

    test_metrics = {}

    for source in args.eval_sources:
        X_test, y_test, _ = load_sources(
            [source],
            "test",
            0
        )
        test_loader = build_loader(
            X_test,
            y_test,
            args.batch_size,
            shuffle=False
        )

        metrics = evaluate(
            model,
            test_loader,
            device
        )
        test_metrics[source] = metrics

        pd.DataFrame(
            classification_report(
                metrics["labels"],
                metrics["preds"],
                target_names=["Non-Fall", "Fall"],
                output_dict=True,
                zero_division=0
            )
        ).transpose().to_csv(
            output_dir / f"classification_report_{source}.csv"
        )

    if len(args.eval_sources) > 1:
        X_test, y_test, _ = load_sources(
            args.eval_sources,
            "test",
            0
        )
        test_loader = build_loader(
            X_test,
            y_test,
            args.batch_size,
            shuffle=False
        )
        test_metrics["combined"] = evaluate(
            model,
            test_loader,
            device
        )

    summary = {
        "config": asdict(config),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "class_weights": weights.tolist(),
        "train_shape": list(X_train.shape),
        "val_shape": list(X_val.shape),
        "train_class_counts": {
            str(label): int((y_train == label).sum())
            for label in [0, 1]
        },
        "val_class_counts": {
            str(label): int((y_val == label).sum())
            for label in [0, 1]
        },
        "test_metrics": {
            source: metric_payload(metrics)
            for source, metrics in test_metrics.items()
        }
    }

    (output_dir / "summary.json").write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    pd.DataFrame(
        [
            {
                "source": source,
                **metric_payload(metrics)
            }
            for source, metrics in test_metrics.items()
        ]
    ).to_csv(
        output_dir / "test_metrics.csv",
        index=False
    )

    save_plots(
        history,
        test_metrics,
        output_dir
    )

    print(f"Saved experiment to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate IMU fall detection experiments."
    )
    parser.add_argument(
        "--experiment-name",
        required=True
    )
    parser.add_argument(
        "--train-sources",
        nargs="+",
        choices=["harup", "sisfall"],
        required=True
    )
    parser.add_argument(
        "--eval-sources",
        nargs="+",
        choices=["harup", "sisfall"],
        default=["harup", "sisfall"]
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--max-samples-per-source", type=int, default=0)

    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(
        parse_args()
    )
