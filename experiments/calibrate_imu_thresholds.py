"""Calibrate IMU fall-probability thresholds for trained experiments.

The default classifier threshold of 0.5 is not always the best operating
point for fall detection, where missed falls are usually more costly than
false alarms. This script selects a threshold on validation data and compares
it with 0.5 on each requested test source.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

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


class ArrayTimeSeriesDataset(Dataset):
    """Wrap preprocessed numpy arrays so PyTorch can batch them."""

    def __init__(
            self,
            X: np.ndarray,
            y: np.ndarray
    ):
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


def source_dir(source: str) -> Path:
    """Return the processed-array directory for a named IMU source."""
    return PROJECT_ROOT / "artifacts" / "processed" / source


def load_split(source: str, split: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load one saved train/val/test split from disk."""
    base = source_dir(source)

    return (
        np.load(
            base / f"X_{split}.npy"
        ),
        np.load(
            base / f"y_{split}.npy"
        )
    )


def build_loader(
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int
) -> DataLoader:
    """Build a deterministic loader for probability collection."""
    return DataLoader(
        ArrayTimeSeriesDataset(
            X,
            y
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


def model_fall_logits(
        model,
        x: torch.Tensor
) -> torch.Tensor:
    """Return fall-class logits from either a plain or DANN model."""
    out = model(x)

    if isinstance(out, tuple):
        return out[0]

    return out


def collect_probs(
        model,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the model on a split and collect labels plus fall probabilities."""
    model.eval()
    labels = []
    probs = []

    loader = build_loader(
        X,
        y,
        batch_size
    )

    with torch.no_grad():
        for x, target in loader:
            x = x.to(device)
            logits = model_fall_logits(
                model,
                x
            )
            prob = torch.softmax(
                logits,
                dim=1
            )[:, 1]
            labels.extend(
                target.numpy()
            )
            probs.extend(
                prob.cpu().numpy()
            )

    return (
        np.array(
            labels,
            dtype=np.int64
        ),
        np.array(
            probs,
            dtype=np.float32
        )
    )


def metric_at_threshold(
        labels: np.ndarray,
        probs: np.ndarray,
        threshold: float
) -> Dict:
    """Compute binary metrics after converting probabilities with a threshold."""
    preds = (
        probs >= threshold
    ).astype(np.int64)
    cm = confusion_matrix(
        labels,
        preds,
        labels=[0, 1]
    )
    tn, fp, fn, tp = cm.ravel()
    auc = (
        float(
            roc_auc_score(
                labels,
                probs
            )
        )
        if len(np.unique(labels)) > 1
        else 0.5
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(
                labels,
                preds
            )
        ),
        "precision": float(
            precision_score(
                labels,
                preds,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                labels,
                preds,
                zero_division=0
            )
        ),
        "miss_rate": float(
            fn / (fn + tp)
            if (fn + tp)
            else 0.0
        ),
        "specificity": float(
            tn / (tn + fp)
            if (tn + fp)
            else 0.0
        ),
        "f1": float(
            f1_score(
                labels,
                preds,
                zero_division=0
            )
        ),
        "auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def choose_threshold(
        labels: np.ndarray,
        probs: np.ndarray,
        min_recall: float
) -> Dict:
    """Select the best validation threshold while honoring a recall floor."""
    # Mix a regular probability grid with observed probabilities so the search
    # covers both stable coarse points and exact model decision boundaries.
    candidates = np.unique(
        np.concatenate(
            [
                np.linspace(
                    0.01,
                    0.99,
                    99
                ),
                probs,
            ]
        )
    )
    metrics = [
        metric_at_threshold(
            labels,
            probs,
            float(threshold)
        )
        for threshold in candidates
    ]
    feasible = [
        item
        for item in metrics
        if item["recall"] >= min_recall
    ]

    if feasible:
        # Among recall-safe thresholds, prefer balanced F1/specificity and then
        # the higher threshold to avoid unnecessary false alarms.
        return max(
            feasible,
            key=lambda item: (
                item["f1"],
                item["specificity"],
                item["threshold"]
            )
        )

    # If the recall floor is unreachable, fall back to the most recall-oriented
    # operating point and keep secondary metrics as tie breakers.
    return max(
        metrics,
        key=lambda item: (
            item["recall"],
            item["f1"],
            item["specificity"]
        )
    )


def build_model(
        method: str,
        state_dict: Dict,
        device: torch.device
):
    """Recreate the model architecture that matches a saved experiment."""
    if method == "dann":
        model = DomainAdversarialFallDetector()
    else:
        model = FallDetector()

    model.load_state_dict(
        state_dict
    )
    model.to(device)
    model.eval()

    return model


def load_experiment(
        experiment_name: str,
        device: torch.device
):
    """Load an experiment summary, checkpoint, and ready-to-evaluate model."""
    exp_dir = (
        PROJECT_ROOT
        / "artifacts"
        / "results"
        / "imu"
        / experiment_name
    )
    summary = json.loads(
        (exp_dir / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    checkpoint = torch.load(
        exp_dir / "best_model.pth",
        map_location=device,
        weights_only=False
    )
    method = summary.get(
        "method",
        summary.get(
            "config",
            {}
        ).get(
            "method",
            "joint"
        )
    )
    model = build_model(
        method,
        checkpoint["model_state_dict"],
        device
    )

    return exp_dir, summary, model


def write_csv(
        path: Path,
        rows: List[Dict]
) -> None:
    """Write calibration rows to CSV using the first row's field order."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
            "w",
            encoding="utf-8",
            newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def run_calibration(args) -> None:
    """Run threshold selection and evaluate calibrated thresholds."""
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    rows = []
    payload = {}
    calibration_sources = (
        args.calibration_sources
        if args.calibration_sources
        else args.sources
    )

    for experiment in args.experiments:
        exp_dir, summary, model = load_experiment(
            experiment,
            device
        )
        batch_size = int(
            summary.get(
                "config",
                {}
            ).get(
                "batch_size",
                args.batch_size
            )
        )

        val_labels = []
        val_probs = []

        # Validation data is the only data used to choose the threshold.
        for source in calibration_sources:
            X_val, y_val = load_split(
                source,
                "val"
            )
            labels, probs = collect_probs(
                model,
                X_val,
                y_val,
                batch_size,
                device
            )
            val_labels.append(labels)
            val_probs.append(probs)

        val_labels = np.concatenate(val_labels)
        val_probs = np.concatenate(val_probs)
        chosen = choose_threshold(
            val_labels,
            val_probs,
            args.min_recall
        )
        threshold = chosen["threshold"]
        payload[experiment] = {
            "selected_threshold": threshold,
            "min_recall": args.min_recall,
            "calibration_sources": calibration_sources,
            "test_sources": args.sources,
            "validation": chosen,
            "tests": {},
        }

        # Test data is evaluated after selection to keep calibration and final
        # reporting separate.
        for source in args.sources:
            X_test, y_test = load_split(
                source,
                "test"
            )
            labels, probs = collect_probs(
                model,
                X_test,
                y_test,
                batch_size,
                device
            )

            for name, current_threshold in [
                ("default_0.5", 0.5),
                ("calibrated", threshold),
            ]:
                metrics = metric_at_threshold(
                    labels,
                    probs,
                    current_threshold
                )
                row = {
                    "experiment": experiment,
                    "source": source,
                    "threshold_mode": name,
                    **metrics,
                }
                rows.append(row)
                payload[experiment]["tests"][
                    f"{source}_{name}"
                ] = metrics

        if len(args.sources) > 1:
            combined_labels = []
            combined_probs = []

            # The combined row mirrors the per-source rows but pools all test
            # examples for a single overall operating-point comparison.
            for source in args.sources:
                X_test, y_test = load_split(
                    source,
                    "test"
                )
                labels, probs = collect_probs(
                    model,
                    X_test,
                    y_test,
                    batch_size,
                    device
                )
                combined_labels.append(labels)
                combined_probs.append(probs)

            combined_labels = np.concatenate(combined_labels)
            combined_probs = np.concatenate(combined_probs)

            for name, current_threshold in [
                ("default_0.5", 0.5),
                ("calibrated", threshold),
            ]:
                metrics = metric_at_threshold(
                    combined_labels,
                    combined_probs,
                    current_threshold
                )
                row = {
                    "experiment": experiment,
                    "source": "combined",
                    "threshold_mode": name,
                    **metrics,
                }
                rows.append(row)
                payload[experiment]["tests"][
                    f"combined_{name}"
                ] = metrics

        (exp_dir / f"{args.output_prefix}.json").write_text(
            json.dumps(
                payload[experiment],
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    output_dir = (
        PROJECT_ROOT
        / "artifacts"
        / "results"
        / "imu"
        / "summary"
    )
    write_csv(
        output_dir / f"{args.output_prefix}.csv",
        rows
    )
    (output_dir / f"{args.output_prefix}.json").write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(
        f"Saved threshold calibration to {output_dir}"
    )


def parse_args():
    """Define the CLI for selecting experiments and calibration policy."""
    parser = argparse.ArgumentParser(
        description="Calibrate IMU fall probability thresholds on validation data."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        required=True
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=SOURCES,
        default=SOURCES
    )
    parser.add_argument(
        "--calibration-sources",
        nargs="+",
        choices=SOURCES,
        default=None
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.90
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256
    )
    parser.add_argument(
        "--output-prefix",
        default="threshold_calibration"
    )

    return parser.parse_args()


if __name__ == "__main__":
    run_calibration(
        parse_args()
    )
