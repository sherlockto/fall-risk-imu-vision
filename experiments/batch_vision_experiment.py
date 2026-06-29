"""Batch runner for IMU fall-detection and vision warning experiments.

The script reads a CSV manifest, obtains or reuses vision-model outputs,
combines scene warnings with IMU fall-event scores, then writes per-sample
alert decisions and aggregate metrics for event detection and warning.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )

from fusion.doubao_vision import call_doubao_vision, validate_vision_result
from fusion.fusion import RiskFusionConfig, fuse_risk
from fusion.imu_inference import (
    load_fall_detector,
    load_imu_window,
    load_selected_threshold,
    predict_fall_probability,
    resolve_device,
)


DEFAULT_EXPERIMENT_DIR = Path(
    "artifacts/results/imu/combined_balanced_tuned"
)


def parse_float(value: str, default: Optional[float] = None) -> Optional[float]:
    """Parse optional numeric CSV fields while preserving missing values."""
    value = str(value or "").strip()

    if not value:
        return default

    return float(value)


def normalize_path(path: str, base_dir: Path) -> Path:
    """Resolve manifest paths against the current experiment directory."""
    item = Path(path)

    if item.is_absolute():
        return item

    return base_dir / item


def load_vision_json(path: str, base_dir: Path) -> Dict[str, Any]:
    """Load a cached vision response referenced by the input manifest."""
    json_path = normalize_path(
        path,
        base_dir
    )

    return validate_vision_result(
        json.loads(
            json_path.read_text(
                encoding="utf-8"
            )
        )
    )


def save_json(path: Path, data: Dict[str, Any]) -> None:
    """Write JSON artifacts with parent directories created on demand."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


def risk_level_to_label(level: str) -> int:
    """Convert fusion risk levels to binary labels used by sklearn metrics."""
    return 1 if str(level).lower() == "high" else 0


def first_present(row: Dict[str, Any], *keys: str) -> Any:
    """Return the first non-empty value from a dictionary."""
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]

    return ""


def parse_binary_label(value: Any, field_name: str) -> Any:
    """Parse an optional 0/1 label and reject ambiguous experiment data."""
    text = str(value or "").strip()

    if not text:
        return ""

    try:
        label = int(text)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be 0 or 1, got {text!r}.") from exc

    if label not in {0, 1}:
        raise ValueError(f"{field_name} must be 0 or 1, got {label}.")

    return label


def alert_type_to_event_label(alert_type: str) -> int:
    """Event label is driven by IMU-based fall detection decisions."""
    return 1 if alert_type == "fall_detected" else 0


def alert_type_to_warning_label(alert_type: str) -> int:
    """Warning label includes both detected falls and visual scene warnings."""
    return 0 if alert_type == "normal" else 1


def read_rows(path: Path) -> list[Dict[str, str]]:
    """Read the batch manifest as dictionaries keyed by CSV column name."""
    with path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
    ) as f:

        return list(
            csv.DictReader(f)
        )


def write_rows(path: Path, rows: list[Dict[str, Any]]) -> None:
    """Persist the per-sample fusion outputs in a stable column order."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "sample_id",
        "image_path",
        "imu_source",
        "imu_npy",
        "imu_index",
        "imu_score",
        "imu_decision",
        "vision_score",
        "vision_level",
        "vision_decision",
        "image_fall_evidence",
        "fusion_score",
        "fusion_level",
        "alert_type",
        "alert_stage",
        "true_event_label",
        "pred_event_label",
        "is_event_correct",
        "true_warning_label",
        "pred_warning_label",
        "is_warning_correct",
        "true_label",
        "pred_label",
        "is_correct",
        "hazards",
        "recommended_action",
        "response_time_ms",
        "error",
    ]

    with path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def binary_metrics(
        rows: list[Dict[str, Any]],
        true_key: str,
        pred_key: str
) -> Optional[Dict[str, Any]]:
    """Compute binary classification metrics for a selected label pair."""
    valid_rows = [
        row
        for row in rows
        if row[true_key] != "" and row[pred_key] != ""
    ]

    if not valid_rows:
        return None

    y_true = [
        int(row[true_key])
        for row in valid_rows
    ]

    y_pred = [
        int(row[pred_key])
        for row in valid_rows
    ]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    response_times = [
        float(row["response_time_ms"])
        for row in valid_rows
        if row["response_time_ms"] != ""
    ]

    return {
        "sample_count": len(valid_rows),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "false_alarm_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "miss_rate": fn / (fn + tp) if (fn + tp) else 0.0,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "avg_response_time_ms": (
            sum(response_times) / len(response_times)
            if response_times
            else 0.0
        ),
    }


def write_metrics(path: Path, rows: list[Dict[str, Any]]) -> None:
    """Compute event-detection and warning metrics when labels are available."""
    warning_metrics = binary_metrics(
        rows,
        "true_warning_label",
        "pred_warning_label"
    )
    event_metrics = binary_metrics(
        rows,
        "true_event_label",
        "pred_event_label"
    )

    if warning_metrics is None and event_metrics is None:
        save_json(
            path,
            {
                "message": "No labeled rows available for metrics."
            }
        )

        return

    metrics = {
        "warning_metrics": warning_metrics,
        "event_detection_metrics": event_metrics,
        "note": (
            "warning_metrics evaluates whether the system should issue any "
            "fall-risk warning; event_detection_metrics evaluates IMU-driven "
            "fall-event detection when true_event_label is provided."
        )
    }

    save_json(
        path,
        metrics
    )


def evaluate_row(
        row: Dict[str, str],
        base_dir: Path,
        vision_cache_dir: Path,
        config: RiskFusionConfig,
        use_api: bool,
        refresh_vision_cache: bool,
        imu_model: Any = None,
        imu_device: Any = None,
        default_scaler_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Evaluate one manifest row and return a serializable result record."""

    sample_id = row.get("sample_id") or Path(
        row.get("image_path", "")
    ).stem

    started = time.perf_counter()
    errors = []
    imu_score = None
    imu_source = "not_provided"
    imu_npy = row.get("imu_npy", "").strip()
    imu_index = int(row.get("imu_index", "") or 0)

    try:
        imu_score = parse_float(row.get("imu_score", ""))

        if imu_score is not None:
            imu_source = "provided_score"
        elif imu_npy:
            if imu_model is None or imu_device is None:
                raise RuntimeError(
                    "This row requires IMU model inference, but no model was loaded."
                )

            scaler_value = row.get("imu_scaler", "").strip()
            scaler_path = (
                normalize_path(scaler_value, base_dir)
                if scaler_value
                else default_scaler_path
            )
            window = load_imu_window(
                normalize_path(imu_npy, base_dir),
                index=imu_index,
                scaler_path=scaler_path
            )
            imu_score = predict_fall_probability(
                imu_model,
                window,
                imu_device
            )
            imu_source = "model_inference"
    except Exception as exc:
        errors.append(f"IMU: {exc}")

    true_label = parse_binary_label(
        row.get("true_label", ""),
        "true_label"
    )
    true_event_label = parse_binary_label(
        row.get("true_event_label", ""),
        "true_event_label"
    )
    true_warning_label = parse_binary_label(
        first_present(row, "true_warning_label", "true_label"),
        "true_warning_label"
    )

    vision_result = None

    try:
        vision_json = row.get(
            "vision_json",
            ""
        ).strip()

        # Prefer cached vision JSON for reproducible offline experiments.
        if vision_json:
            vision_result = load_vision_json(
                vision_json,
                base_dir
            )
        elif use_api:
            image_path = normalize_path(
                row["image_path"],
                base_dir
            )
            cache_path = vision_cache_dir / f"{sample_id}.json"

            # Reuse API responses by default to avoid unnecessary cost and to
            # make reruns deterministic. --refresh-vision-cache opts out.
            if cache_path.exists() and not refresh_vision_cache:
                vision_result = load_vision_json(
                    str(cache_path),
                    base_dir
                )
            else:
                vision_result = call_doubao_vision(
                    str(image_path)
                )
                save_json(cache_path, vision_result)
        else:
            errors.append("Vision: No vision_json provided and API mode is disabled.")

    except Exception as exc:
        errors.append(f"Vision: {exc}")

    # Always run fusion, even when the vision side failed, so the output row
    # still records the IMU-only fallback behavior and any captured error.
    fused = fuse_risk(
        imu_score=imu_score,
        vision_result=vision_result,
        config=config
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    pred_event_label = alert_type_to_event_label(
        fused.alert_type
    )

    pred_warning_label = alert_type_to_warning_label(
        fused.alert_type
    )

    is_event_correct = (
        true_event_label == pred_event_label
        if true_event_label != ""
        else ""
    )

    is_warning_correct = (
        true_warning_label == pred_warning_label
        if true_warning_label != ""
        else ""
    )

    vision_score = (
        first_present(
            vision_result,
            "scene_risk_score",
            "risk_score",
            "warning_score"
        )
        if vision_result
        else ""
    )

    vision_level = (
        first_present(
            vision_result,
            "scene_risk_level",
            "risk_level",
            "warning_level"
        )
        if vision_result
        else ""
    )

    # Backward-compatible aliases: older CSVs used true_label/pred_label for a
    # single alarm task. In the new experiment this maps to warning, not event.
    pred_label = pred_warning_label
    is_correct = is_warning_correct

    return {
        "sample_id": sample_id,
        "image_path": row.get("image_path", ""),
        "imu_source": imu_source,
        "imu_npy": imu_npy,
        "imu_index": imu_index if imu_npy else "",
        "imu_score": "" if imu_score is None else imu_score,
        "imu_decision": fused.imu_decision,
        "vision_score": vision_score,
        "vision_level": vision_level,
        "vision_decision": fused.vision_decision,
        "image_fall_evidence": fused.image_fall_evidence,
        "fusion_score": round(fused.risk_score, 6),
        "fusion_level": fused.risk_level,
        "alert_type": fused.alert_type,
        "alert_stage": fused.alert_stage,
        "true_event_label": true_event_label,
        "pred_event_label": pred_event_label,
        "is_event_correct": is_event_correct,
        "true_warning_label": true_warning_label,
        "pred_warning_label": pred_warning_label,
        "is_warning_correct": is_warning_correct,
        "true_label": true_label,
        "pred_label": pred_label,
        "is_correct": is_correct,
        "hazards": " | ".join(fused.hazards),
        "recommended_action": fused.recommended_action,
        "response_time_ms": round(elapsed_ms, 2),
        "error": " | ".join(errors),
    }


def main() -> None:
    """Parse CLI arguments and run the batch fusion workflow."""
    parser = argparse.ArgumentParser(
        description="Run batch IMU-vision fusion experiments."
    )

    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Input CSV with sample_id, image/vision fields, either imu_score "
            "or imu_npy/imu_index, and optional event/warning labels."
        )
    )

    parser.add_argument(
        "--output",
        default="artifacts/results/fusion/fusion_results.csv",
        help="Output CSV path."
    )

    parser.add_argument(
        "--metrics",
        default="artifacts/results/fusion/fusion_metrics.json",
        help="Output metrics JSON path."
    )

    parser.add_argument(
        "--vision-cache-dir",
        default="artifacts/results/fusion/vision_cache",
        help="Directory for API vision JSON cache."
    )

    parser.add_argument(
        "--use-api",
        action="store_true",
        help="Call Doubao vision API when vision_json is not provided."
    )

    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_EXPERIMENT_DIR / "best_model.pth"),
        help="IMU checkpoint used by rows that provide imu_npy instead of imu_score."
    )

    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device for batch IMU inference."
    )

    parser.add_argument(
        "--scaler",
        help=(
            "Default scaler for raw IMU windows. A row-level imu_scaler value "
            "overrides it; omit both for preprocessed arrays."
        )
    )

    parser.add_argument(
        "--refresh-vision-cache",
        action="store_true",
        help="Call the API again even when a cached response exists."
    )

    parser.add_argument(
        "--threshold-calibration",
        help=(
            "Optional IMU threshold calibration JSON. Its selected_threshold "
            "is used unless --fall-threshold is supplied."
        )
    )

    parser.add_argument(
        "--imu-weight",
        type=float,
        default=0.65
    )

    parser.add_argument(
        "--vision-weight",
        type=float,
        default=0.35
    )

    parser.add_argument(
        "--fall-threshold",
        type=float,
        default=None
    )

    parser.add_argument(
        "--suspected-fall-threshold",
        type=float,
        default=None
    )

    parser.add_argument(
        "--scene-warning-threshold",
        type=float,
        default=0.70
    )

    parser.add_argument(
        "--scene-caution-threshold",
        type=float,
        default=0.40
    )

    args = parser.parse_args()

    base_dir = Path.cwd()
    input_path = normalize_path(
        args.input,
        base_dir
    )

    output_path = normalize_path(
        args.output,
        base_dir
    )

    metrics_path = normalize_path(
        args.metrics,
        base_dir
    )

    vision_cache_dir = normalize_path(
        args.vision_cache_dir,
        base_dir
    )

    calibrated_threshold = None

    if args.threshold_calibration:
        calibrated_threshold, _ = load_selected_threshold(
            normalize_path(args.threshold_calibration, base_dir)
        )

    fall_threshold = (
        args.fall_threshold
        if args.fall_threshold is not None
        else calibrated_threshold if calibrated_threshold is not None
        else 0.70
    )
    suspected_threshold = (
        args.suspected_fall_threshold
        if args.suspected_fall_threshold is not None
        else fall_threshold if calibrated_threshold is not None or args.fall_threshold is not None
        else 0.40
    )

    config = RiskFusionConfig(
        imu_weight=args.imu_weight,
        vision_weight=args.vision_weight,
        fall_threshold=fall_threshold,
        suspected_fall_threshold=suspected_threshold,
        scene_warning_threshold=args.scene_warning_threshold,
        scene_caution_threshold=args.scene_caution_threshold
    )

    input_rows = read_rows(input_path)
    needs_imu_model = any(
        not str(row.get("imu_score", "")).strip()
        and str(row.get("imu_npy", "")).strip()
        for row in input_rows
    )
    imu_model = None
    imu_device = None

    if needs_imu_model:
        imu_device = resolve_device(args.device)
        imu_model = load_fall_detector(
            normalize_path(args.checkpoint, base_dir),
            imu_device
        )

    default_scaler_path = (
        normalize_path(args.scaler, base_dir)
        if args.scaler
        else None
    )

    output_rows = [
        evaluate_row(
            row=row,
            base_dir=base_dir,
            vision_cache_dir=vision_cache_dir,
            config=config,
            use_api=args.use_api,
            refresh_vision_cache=args.refresh_vision_cache,
            imu_model=imu_model,
            imu_device=imu_device,
            default_scaler_path=default_scaler_path
        )
        for row in input_rows
    ]

    write_rows(
        output_path,
        output_rows
    )

    write_metrics(
        metrics_path,
        output_rows
    )

    print(f"Saved results to {output_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
