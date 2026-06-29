"""Train and evaluate IMU fall-detection experiments.

This script supports four experiment modes:
single-source training, joint multi-source training, transfer learning, and
domain-adversarial training. All modes share the same reporting path so their
results can be compared by the companion summary/calibration scripts.
"""

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )

from models.cnn_bilstm_attention import FallDetector
from models.domain_adversarial import DomainAdversarialFallDetector


SOURCES = [
    "harup",
    "sisfall",
]


@dataclass
class ExperimentConfig:
    """Serializable snapshot of every setting needed to reproduce a run."""

    experiment_name: str
    method: str
    train_sources: List[str]
    eval_sources: List[str]
    pretrain_source: Optional[str]
    finetune_source: Optional[str]
    batch_size: int
    epochs: int
    transfer_head_epochs: int
    transfer_full_epochs: int
    learning_rate: float
    weight_decay: float
    patience: int
    seed: int
    balanced_sampler: bool
    label_smoothing: float
    domain_loss_weight: float
    max_samples_per_source: int
    finetune_fraction: float
    finetune_max_samples_per_class: int


class ArrayTimeSeriesDataset(Dataset):
    """Expose preprocessed time-series arrays to PyTorch DataLoader."""

    def __init__(
            self,
            X: np.ndarray,
            y: np.ndarray,
            source_ids: Optional[np.ndarray] = None
    ):
        self.X = X
        self.y = y
        self.source_ids = source_ids

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.tensor(
            self.X[idx],
            dtype=torch.float32
        )
        y = torch.tensor(
            self.y[idx],
            dtype=torch.long
        )

        if self.source_ids is None:
            return x, y

        source_id = torch.tensor(
            self.source_ids[idx],
            dtype=torch.long
        )

        return x, y, source_id


def set_seed(seed: int) -> None:
    """Make numpy, Python, and torch randomness deterministic where possible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def source_dir(source: str) -> Path:
    """Map a logical source name to its processed artifact directory."""
    if source == "harup":
        return PROJECT_ROOT / "artifacts" / "processed" / "harup"

    if source == "sisfall":
        return PROJECT_ROOT / "artifacts" / "processed" / "sisfall"

    raise ValueError(f"Unknown source: {source}")


def load_split(source: str, split: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load one preprocessed split for a source."""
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
    """Load and concatenate one split from multiple sources.

    The returned source id array lets DANN train its domain classifier and lets
    the balanced sampler compensate for both class and source imbalance.
    """
    X_parts = []
    y_parts = []
    source_parts = []

    for source_idx, source in enumerate(sources):
        X, y = load_split(
            source,
            split
        )

        if max_samples_per_source > 0 and len(y) > max_samples_per_source:
            # Limit each source independently so quick experiments do not become
            # dominated by whichever dataset has more windows on disk.
            rng = np.random.default_rng(
                42 + source_idx
            )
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


def stratified_subset(
        X: np.ndarray,
        y: np.ndarray,
        fraction: float = 0.0,
        max_samples_per_class: int = 0,
        seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Select a balanced few-shot subset for transfer fine-tuning."""
    if fraction <= 0 and max_samples_per_class <= 0:
        return X, y

    rng = np.random.default_rng(seed)
    selected_indices = []

    for label in np.unique(y):
        label_indices = np.flatnonzero(
            y == label
        )

        if fraction > 0:
            count = max(
                1,
                int(
                    round(
                        len(label_indices) * fraction
                    )
                )
            )
        else:
            count = len(label_indices)

        if max_samples_per_class > 0:
            count = min(
                count,
                max_samples_per_class
            )

        count = min(
            count,
            len(label_indices)
        )
        selected_indices.extend(
            rng.choice(
                label_indices,
                size=count,
                replace=False
            ).tolist()
        )

    selected_indices = np.array(
        selected_indices,
        dtype=np.int64
    )
    rng.shuffle(
        selected_indices
    )

    return X[selected_indices], y[selected_indices]


def make_sampler(
        y: np.ndarray,
        source_ids: np.ndarray
) -> WeightedRandomSampler:
    """Weight samples by inverse class and source frequency."""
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
        sampler=None,
        source_ids: Optional[np.ndarray] = None
) -> DataLoader:
    """Create a DataLoader with optional source ids for DANN training."""
    return DataLoader(
        ArrayTimeSeriesDataset(
            X,
            y,
            source_ids
        ),
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


def class_weights_from_labels(y: np.ndarray) -> np.ndarray:
    """Compute two-class cross-entropy weights from label counts."""
    weights = np.ones(
        2,
        dtype=np.float32
    )

    total = max(
        1,
        len(y)
    )

    for label in [0, 1]:
        count = int((y == label).sum())

        if count > 0:
            weights[label] = total / (2.0 * count)

    return weights


def model_fall_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return only fall-class logits from plain or domain-adversarial models."""
    out = model(x)

    if isinstance(out, tuple):
        return out[0]

    return out


def safe_auc(labels: List[int], probs: List[float]) -> float:
    """Return a neutral AUC when a split contains only one class."""
    if len(set(labels)) < 2:
        return 0.5

    return float(
        roc_auc_score(
            labels,
            probs
        )
    )


def evaluate(
        model: nn.Module,
        loader: DataLoader,
        device: torch.device
) -> Dict:
    """Run evaluation and keep raw predictions for reports and plots."""
    model.eval()

    labels = []
    preds = []
    probs = []

    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            y = batch[1]

            out = model_fall_logits(
                model,
                x
            )
            prob = torch.softmax(
                out,
                dim=1
            )[:, 1]
            pred = torch.argmax(
                out,
                dim=1
            )

            labels.extend(
                y.numpy()
            )
            preds.extend(
                pred.cpu().numpy()
            )
            probs.extend(
                prob.cpu().numpy()
            )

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
        "auc": safe_auc(
            labels,
            probs
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "miss_rate": fn / (fn + tp) if (fn + tp) else 0.0,
        "confusion_matrix": cm.astype(int).tolist(),
        "labels": np.array(labels),
        "preds": np.array(preds),
        "probs": np.array(probs),
    }


def selection_score(metrics: Dict) -> float:
    """Rank checkpoints with recall weighted highest for fall detection."""
    return (
        0.50 * metrics["recall"]
        + 0.30 * metrics["f1"]
        + 0.20 * metrics["auc"]
    )


def average_metrics(metrics_by_source: Dict[str, Dict]) -> Dict[str, float]:
    """Average comparable scalar metrics across validation/test sources."""
    keys = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "auc",
        "miss_rate",
    ]

    return {
        key: float(
            np.mean(
                [
                    metrics[key]
                    for metrics in metrics_by_source.values()
                ]
            )
        )
        for key in keys
    }


def evaluate_sources(
        model: nn.Module,
        sources: List[str],
        split: str,
        batch_size: int,
        device: torch.device
) -> Dict[str, Dict]:
    """Evaluate the same model separately on each requested source."""
    metrics = {}

    for source in sources:
        X, y, _ = load_sources(
            [source],
            split,
            0
        )
        loader = build_loader(
            X,
            y,
            batch_size,
            shuffle=False
        )
        metrics[source] = evaluate(
            model,
            loader,
            device
        )

    return metrics


def train_supervised_epoch(
        model: nn.Module,
        loader: DataLoader,
        criterion,
        optimizer,
        device: torch.device
) -> Dict[str, float]:
    """Run one standard supervised epoch for non-DANN modes."""
    model.train()
    total_loss = 0.0

    for batch in loader:
        x = batch[0].to(device)
        y = batch[1].to(device)

        optimizer.zero_grad()
        pred = model_fall_logits(
            model,
            x
        )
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

    return {
        "train_loss": total_loss / len(loader)
    }


def train_dann_epoch(
        model: DomainAdversarialFallDetector,
        loader: DataLoader,
        fall_criterion,
        domain_criterion,
        optimizer,
        device: torch.device,
        domain_loss_weight: float
) -> Dict[str, float]:
    """Run one domain-adversarial epoch with fall and domain losses."""
    model.train()
    total_loss = 0.0
    total_fall_loss = 0.0
    total_domain_loss = 0.0

    for batch in loader:
        x = batch[0].to(device)
        y = batch[1].to(device)
        source_ids = batch[2].to(device)

        optimizer.zero_grad()
        fall_logits, domain_logits = model(x)
        fall_loss = fall_criterion(
            fall_logits,
            y
        )
        domain_loss = domain_criterion(
            domain_logits,
            source_ids
        )
        # The gradient-reversal layer lives inside the model; this weighting only
        # controls how much the domain objective contributes to the total loss.
        loss = fall_loss + domain_loss_weight * domain_loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0
        )

        optimizer.step()
        total_loss += loss.item()
        total_fall_loss += fall_loss.item()
        total_domain_loss += domain_loss.item()

    return {
        "train_loss": total_loss / len(loader),
        "train_fall_loss": total_fall_loss / len(loader),
        "train_domain_loss": total_domain_loss / len(loader),
    }


def metric_payload(metrics: Dict) -> Dict:
    """Strip numpy arrays before writing metrics to JSON/CSV artifacts."""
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
    """Save training curves, ROC curves, and confusion matrices."""
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not history.empty:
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
            if key in history:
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

    has_roc = False

    # ROC curves require both classes; skip degenerate test splits cleanly.
    for source, metrics in test_metrics.items():
        labels = metrics["labels"]

        if len(np.unique(labels)) < 2:
            continue

        fpr, tpr, _ = roc_curve(
            labels,
            metrics["probs"]
        )
        plt.plot(
            fpr,
            tpr,
            label=f"{source} AUC={metrics['auc']:.4f}"
        )
        has_roc = True

    if has_roc:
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


def set_backbone_trainable(
        model: FallDetector,
        trainable: bool
) -> None:
    """Freeze or unfreeze feature layers while keeping the classifier trainable."""
    for module in [
        model.cnn,
        model.lstm,
        model.attention,
    ]:
        for parameter in module.parameters():
            parameter.requires_grad = trainable

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def fit_phase(
        model: nn.Module,
        args,
        config: ExperimentConfig,
        phase: str,
        train_sources: List[str],
        val_sources: List[str],
        device: torch.device,
        output_dir: Path,
        epochs: int,
        best_path: Path,
        history_rows: List[Dict],
        start_epoch: int = 1,
        initial_best_score: float = -1.0,
        initial_best_epoch: int = 0,
        use_dann: bool = False,
        finetune_subset: bool = False
) -> Dict:
    """Train one phase and restore the best checkpoint found in that phase."""
    X_train, y_train, train_source_ids = load_sources(
        train_sources,
        "train",
        args.max_samples_per_source
    )

    if finetune_subset:
        # Transfer fine-tuning can intentionally use only a small labeled target
        # subset to simulate a low-data adaptation setting.
        X_train, y_train = stratified_subset(
            X_train,
            y_train,
            fraction=args.finetune_fraction,
            max_samples_per_class=args.finetune_max_samples_per_class,
            seed=args.seed
        )
        train_source_ids = np.zeros(
            len(y_train),
            dtype=np.int64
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
        sampler=sampler,
        source_ids=train_source_ids if use_dann else None
    )

    weights = class_weights_from_labels(
        y_train
    )
    fall_criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            weights,
            dtype=torch.float32
        ).to(device),
        label_smoothing=args.label_smoothing
    )
    domain_criterion = nn.CrossEntropyLoss()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("No trainable parameters available for this phase.")

    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    best_score = initial_best_score
    best_epoch = initial_best_epoch
    best_val_metrics = {}
    best_per_source_scores = {}
    counter = 0

    for local_epoch in range(1, epochs + 1):
        epoch = start_epoch + local_epoch - 1

        # DANN consumes source ids and optimizes an extra domain classification
        # loss; the other modes use the same supervised helper.
        if use_dann:
            train_stats = train_dann_epoch(
                model,
                train_loader,
                fall_criterion,
                domain_criterion,
                optimizer,
                device,
                args.domain_loss_weight
            )
        else:
            train_stats = train_supervised_epoch(
                model,
                train_loader,
                fall_criterion,
                optimizer,
                device
            )

        val_metrics_by_source = evaluate_sources(
            model,
            val_sources,
            "val",
            args.batch_size,
            device
        )
        per_source_scores = {
            source: selection_score(metrics)
            for source, metrics in val_metrics_by_source.items()
        }
        # A checkpoint must perform well across validation sources, not just on
        # the easiest source, so the phase score averages per-source scores.
        score = float(
            np.mean(
                list(
                    per_source_scores.values()
                )
            )
        )
        val_average = average_metrics(
            val_metrics_by_source
        )

        scheduler.step(score)

        # History rows keep both the averaged metrics and per-source scores for
        # later plotting/debugging.
        history_row = {
            "epoch": epoch,
            "phase": phase,
            "phase_epoch": local_epoch,
            "val_score": score,
            "lr": optimizer.param_groups[0]["lr"],
            **train_stats,
            **{
                f"val_{key}": value
                for key, value in val_average.items()
            },
        }

        for source, source_score in per_source_scores.items():
            history_row[f"val_{source}_score"] = source_score

        history_rows.append(history_row)

        print(
            f"[{phase}] Epoch [{local_epoch}/{epochs}] "
            f"Loss={train_stats['train_loss']:.4f} "
            f"ValScore={score:.4f} "
            f"ValRecall={val_average['recall']:.4f} "
            f"ValF1={val_average['f1']:.4f} "
            f"ValAUC={val_average['auc']:.4f} "
            f"LR={optimizer.param_groups[0]['lr']:.6f}"
        )

        if score > best_score + 1e-5:
            # Persist enough context with the model to audit class balance and
            # reproduce how the checkpoint was selected.
            best_score = score
            best_epoch = epoch
            best_val_metrics = {
                source: metric_payload(metrics)
                for source, metrics in val_metrics_by_source.items()
            }
            best_per_source_scores = per_source_scores
            counter = 0

            torch.save(
                {
                    "config": asdict(config),
                    "phase": phase,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": best_val_metrics,
                    "per_source_val_scores": best_per_source_scores,
                    "class_weights": weights.tolist(),
                    "train_sources": train_sources,
                    "train_shape": list(X_train.shape),
                    "train_class_counts": {
                        str(label): int((y_train == label).sum())
                        for label in [0, 1]
                    },
                },
                best_path
            )

            print("Best model saved")
        else:
            counter += 1

        if counter >= args.patience:
            print(f"Early stopping in phase {phase}")
            break

    if best_path.exists():
        # Each phase leaves the in-memory model at its best known weights before
        # the caller starts another phase or final evaluation.
        checkpoint = torch.load(
            best_path,
            map_location=device,
            weights_only=False
        )
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
        best_val_metrics = checkpoint.get(
            "val_metrics",
            best_val_metrics
        )
        best_per_source_scores = checkpoint.get(
            "per_source_val_scores",
            best_per_source_scores
        )

    return {
        "phase": phase,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "per_source_val_scores": best_per_source_scores,
        "train_shape": list(X_train.shape),
        "train_class_counts": {
            str(label): int((y_train == label).sum())
            for label in [0, 1]
        },
        "class_weights": weights.tolist(),
    }


def evaluate_and_save(
        model: nn.Module,
        args,
        config: ExperimentConfig,
        output_dir: Path,
        history_rows: List[Dict],
        phase_results: List[Dict],
        best_path: Path,
        device: torch.device
) -> None:
    """Evaluate the best model and write all experiment artifacts."""
    if best_path.exists():
        checkpoint = torch.load(
            best_path,
            map_location=device,
            weights_only=False
        )
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )
    else:
        checkpoint = {}

    history = pd.DataFrame(
        history_rows
    )
    history.to_csv(
        output_dir / "training_history.csv",
        index=False
    )

    test_metrics = {}

    # Keep per-source test metrics separate so cross-dataset generalization is
    # visible instead of being hidden by a single pooled number.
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
        # The combined row is useful for a quick overall comparison, while the
        # source-specific rows remain the primary diagnostic signal.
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

        pd.DataFrame(
            classification_report(
                test_metrics["combined"]["labels"],
                test_metrics["combined"]["preds"],
                target_names=["Non-Fall", "Fall"],
                output_dict=True,
                zero_division=0
            )
        ).transpose().to_csv(
            output_dir / "classification_report_combined.csv"
        )

    checkpoint_scores = checkpoint.get(
        "per_source_val_scores",
        {}
    )
    # Prefer the score stored with the selected checkpoint; if no checkpoint was
    # written, fall back to the best score reported by completed phases.
    final_best_score = (
        float(
            np.mean(
                list(
                    checkpoint_scores.values()
                )
            )
        )
        if checkpoint_scores
        else float(
            max(
                [
                    result["best_score"]
                    for result in phase_results
                ],
                default=-1.0
            )
        )
    )

    summary = {
        "config": asdict(config),
        "method": config.method,
        "pretrain_source": config.pretrain_source,
        "finetune_source": config.finetune_source,
        "domain_loss_weight": config.domain_loss_weight,
        "best_epoch": checkpoint.get("epoch"),
        "best_score": final_best_score,
        "per_source_val_scores": checkpoint_scores,
        "phase_results": phase_results,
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


def build_config(args) -> ExperimentConfig:
    """Copy argparse values into the JSON-serializable config dataclass."""
    return ExperimentConfig(
        experiment_name=args.experiment_name,
        method=args.method,
        train_sources=args.train_sources,
        eval_sources=args.eval_sources,
        pretrain_source=args.pretrain_source,
        finetune_source=args.finetune_source,
        batch_size=args.batch_size,
        epochs=args.epochs,
        transfer_head_epochs=args.transfer_head_epochs,
        transfer_full_epochs=args.transfer_full_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        balanced_sampler=args.balanced_sampler,
        label_smoothing=args.label_smoothing,
        domain_loss_weight=args.domain_loss_weight,
        max_samples_per_source=args.max_samples_per_source,
        finetune_fraction=args.finetune_fraction,
        finetune_max_samples_per_class=args.finetune_max_samples_per_class
    )


def resolve_transfer_sources(args) -> Tuple[str, str]:
    """Infer and validate the source pair used by transfer learning."""
    pretrain_source = args.pretrain_source

    if pretrain_source is None:
        pretrain_source = args.train_sources[0]

    finetune_source = args.finetune_source

    if finetune_source is None:
        finetune_source = (
            "harup"
            if pretrain_source == "sisfall"
            else "sisfall"
        )

    if pretrain_source == finetune_source:
        raise ValueError(
            "Transfer learning requires different pretrain and finetune sources."
        )

    return pretrain_source, finetune_source


def validate_args(args) -> None:
    """Reject method/source combinations that do not define a valid experiment."""
    if args.method == "single" and len(args.train_sources) != 1:
        raise ValueError("--method single requires exactly one train source.")

    if args.method == "dann" and len(args.train_sources) < 2:
        raise ValueError("--method dann requires at least two train sources.")

    if args.method == "transfer":
        resolve_transfer_sources(args)


def run_experiment(args) -> None:
    """Dispatch the requested experiment mode and run final reporting."""
    validate_args(args)
    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    output_dir = (
        PROJECT_ROOT
        / "artifacts"
        / "results"
        / "imu"
        / args.experiment_name
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    history_rows = []
    phase_results = []
    best_path = output_dir / "best_model.pth"

    # DANN needs the domain-aware architecture; all other modes share the base
    # fall detector.
    if args.method == "dann":
        model = DomainAdversarialFallDetector(
            num_domains=len(args.train_sources)
        ).to(device)
        use_dann = True
    else:
        model = FallDetector().to(device)
        use_dann = False

    if args.method == "transfer":
        pretrain_source, finetune_source = resolve_transfer_sources(args)
        args.pretrain_source = pretrain_source
        args.finetune_source = finetune_source
        args.train_sources = [
            pretrain_source,
            finetune_source,
        ]
        config = build_config(args)

        pretrain_path = output_dir / "pretrain_model.pth"
        # Stage 1: learn general fall features on the source dataset.
        pretrain_result = fit_phase(
            model=model,
            args=args,
            config=config,
            phase=f"pretrain_{pretrain_source}",
            train_sources=[pretrain_source],
            val_sources=args.eval_sources,
            device=device,
            output_dir=output_dir,
            epochs=args.epochs,
            best_path=pretrain_path,
            history_rows=history_rows,
            start_epoch=1,
            use_dann=False
        )
        phase_results.append(pretrain_result)

        set_backbone_trainable(
            model,
            False
        )
        # Stage 2: adapt only the classifier head on target-source labels.
        head_result = fit_phase(
            model=model,
            args=args,
            config=config,
            phase=f"finetune_head_{finetune_source}",
            train_sources=[finetune_source],
            val_sources=args.eval_sources,
            device=device,
            output_dir=output_dir,
            epochs=args.transfer_head_epochs,
            best_path=best_path,
            history_rows=history_rows,
            start_epoch=args.epochs + 1,
            use_dann=False,
            finetune_subset=True
        )
        phase_results.append(head_result)

        set_backbone_trainable(
            model,
            True
        )
        # Stage 3: unfreeze the backbone and continue from the best head-only
        # checkpoint, preserving the previous best score for selection.
        full_result = fit_phase(
            model=model,
            args=args,
            config=config,
            phase=f"finetune_full_{finetune_source}",
            train_sources=[finetune_source],
            val_sources=args.eval_sources,
            device=device,
            output_dir=output_dir,
            epochs=args.transfer_full_epochs,
            best_path=best_path,
            history_rows=history_rows,
            start_epoch=args.epochs + args.transfer_head_epochs + 1,
            initial_best_score=head_result["best_score"],
            initial_best_epoch=head_result["best_epoch"],
            use_dann=False,
            finetune_subset=True
        )
        phase_results.append(full_result)
    else:
        config = build_config(args)
        phase_result = fit_phase(
            model=model,
            args=args,
            config=config,
            phase=args.method,
            train_sources=args.train_sources,
            val_sources=args.eval_sources,
            device=device,
            output_dir=output_dir,
            epochs=args.epochs,
            best_path=best_path,
            history_rows=history_rows,
            start_epoch=1,
            use_dann=use_dann
        )
        phase_results.append(phase_result)

    evaluate_and_save(
        model,
        args,
        config,
        output_dir,
        history_rows,
        phase_results,
        best_path,
        device
    )


def parse_args():
    """Define the command-line interface for all IMU experiment modes."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate IMU fall detection experiments."
    )
    parser.add_argument(
        "--experiment-name",
        required=True
    )
    parser.add_argument(
        "--method",
        choices=[
            "single",
            "joint",
            "transfer",
            "dann",
        ],
        default="joint"
    )
    parser.add_argument(
        "--train-sources",
        nargs="+",
        choices=SOURCES,
        default=SOURCES
    )
    parser.add_argument(
        "--eval-sources",
        nargs="+",
        choices=SOURCES,
        default=SOURCES
    )
    parser.add_argument(
        "--pretrain-source",
        choices=SOURCES,
        default=None
    )
    parser.add_argument(
        "--finetune-source",
        choices=SOURCES,
        default=None
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--transfer-head-epochs", type=int, default=5)
    parser.add_argument("--transfer-full-epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--max-samples-per-source", type=int, default=0)
    parser.add_argument("--domain-loss-weight", type=float, default=0.1)
    parser.add_argument("--finetune-fraction", type=float, default=0.0)
    parser.add_argument("--finetune-max-samples-per-class", type=int, default=0)

    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(
        parse_args()
    )
