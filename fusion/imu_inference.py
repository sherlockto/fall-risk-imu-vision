"""Utilities for running the trained IMU fall detector on one time window."""

import json
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import torch

from models.cnn_bilstm_attention import FallDetector


EXPECTED_WINDOW_SHAPE = (128, 6)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve an explicit device or select CUDA when it is available."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved = torch.device(device)

    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")

    return resolved


def load_imu_window(
        npy_path: Path,
        index: int = 0,
        scaler_path: Optional[Path] = None
) -> np.ndarray:
    """Load one `(128, 6)` window from a single-window or batched NPY file."""
    array = np.load(npy_path)

    if array.ndim == 2:
        if index != 0:
            raise IndexError("A single-window NPY file only supports --imu-index 0.")
        window = array
    elif array.ndim == 3:
        if not -len(array) <= index < len(array):
            raise IndexError(
                f"IMU index {index} is outside a batch containing {len(array)} windows."
            )
        window = array[index]
    else:
        raise ValueError(
            "IMU NPY must have shape (128, 6) or (N, 128, 6); "
            f"received {array.shape}."
        )

    if tuple(window.shape) != EXPECTED_WINDOW_SHAPE:
        raise ValueError(
            f"Expected one IMU window with shape {EXPECTED_WINDOW_SHAPE}, "
            f"received {tuple(window.shape)}."
        )

    window = np.asarray(window, dtype=np.float32)

    if not np.isfinite(window).all():
        raise ValueError("The IMU window contains NaN or infinite values.")

    if scaler_path is not None:
        scaler = joblib.load(scaler_path)
        window = scaler.transform(window).astype(np.float32)

    return window


def load_fall_detector(
        checkpoint_path: Path,
        device: torch.device
) -> FallDetector:
    """Restore the CNN-BiLSTM-Attention detector from a training checkpoint."""
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device
        )

    state_dict = (
        checkpoint.get("model_state_dict")
        if isinstance(checkpoint, dict)
        else checkpoint
    )

    if state_dict is None:
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not contain model_state_dict."
        )

    model = FallDetector().to(device)
    model.load_state_dict(state_dict)
    model.eval()

    return model


def predict_fall_probability(
        model: FallDetector,
        window: np.ndarray,
        device: torch.device
) -> float:
    """Return the softmax probability assigned to the fall class."""
    tensor = torch.from_numpy(window).unsqueeze(0).to(
        device=device,
        dtype=torch.float32
    )

    with torch.no_grad():
        logits = model(tensor)
        probability = torch.softmax(logits, dim=1)[0, 1]

    return float(probability.cpu().item())


def load_selected_threshold(calibration_path: Path) -> Tuple[float, dict]:
    """Load and validate the selected fall threshold from calibration JSON."""
    payload = json.loads(
        calibration_path.read_text(encoding="utf-8")
    )

    if "selected_threshold" not in payload:
        raise ValueError(
            f"Calibration file {calibration_path} has no selected_threshold."
        )

    threshold = float(payload["selected_threshold"])

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"selected_threshold must be between 0 and 1, got {threshold}."
        )

    return threshold, payload
