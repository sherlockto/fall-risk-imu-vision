"""Run one end-to-end IMU fall-detection and visual warning inference.

The IMU input may be a single `(128, 6)` NumPy array or a batched
`(N, 128, 6)` array selected with `--imu-index`. Processed dataset arrays are
already standardized; pass `--scaler` only for a raw sensor window.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


def project_path(value: str) -> Path:
    """Resolve relative command-line paths from the project root."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_cached_vision(path: Path) -> Dict[str, Any]:
    """Load a cached response through the same schema used for API output."""
    return validate_vision_result(
        json.loads(path.read_text(encoding="utf-8"))
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for one multimodal sample."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a trained IMU fall detector and combine it with a visual "
            "scene-warning result."
        )
    )

    imu_group = parser.add_mutually_exclusive_group(required=True)
    imu_group.add_argument(
        "--imu-npy",
        help="NPY file with shape (128,6) or (N,128,6)."
    )
    imu_group.add_argument(
        "--imu-score",
        type=float,
        help="Precomputed IMU fall probability, used instead of model inference."
    )

    parser.add_argument(
        "--imu-index",
        type=int,
        default=0,
        help="Window index when --imu-npy contains a batch."
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_EXPERIMENT_DIR / "best_model.pth"),
        help="Trained FallDetector checkpoint."
    )
    parser.add_argument(
        "--scaler",
        help="Optional joblib StandardScaler for a raw, unscaled IMU window."
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device such as auto, cpu, cuda, or cuda:0."
    )

    vision_group = parser.add_mutually_exclusive_group()
    vision_group.add_argument(
        "--vision-json",
        help="Cached Doubao-compatible vision JSON for offline inference."
    )
    vision_group.add_argument(
        "--image",
        help="Image sent to Doubao; requires ARK_API_KEY and DOUBAO_VISION_MODEL."
    )

    parser.add_argument(
        "--threshold-calibration",
        default=str(DEFAULT_EXPERIMENT_DIR / "threshold_calibration.json"),
        help="Calibration JSON used unless --fall-threshold is supplied."
    )
    parser.add_argument(
        "--fall-threshold",
        type=float,
        help="Override the calibrated IMU fall threshold."
    )
    parser.add_argument(
        "--suspected-fall-threshold",
        type=float,
        help=(
            "Optional lower IMU warning threshold. By default it equals the "
            "fall threshold, so no uncalibrated suspected band is introduced."
        )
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
    parser.add_argument(
        "--output",
        default="artifacts/results/fusion/multimodal_inference.json",
        help="JSON output path."
    )

    return parser


def main() -> None:
    """Run the requested IMU and vision paths, then save one fused decision."""
    args = build_parser().parse_args()
    calibration_path = project_path(args.threshold_calibration)
    calibration: Dict[str, Any] = {}
    calibrated_threshold = None

    if calibration_path.exists():
        calibrated_threshold, calibration = load_selected_threshold(
            calibration_path
        )
    elif args.fall_threshold is None:
        raise FileNotFoundError(
            f"Threshold calibration file not found: {calibration_path}. "
            "Provide --fall-threshold to run without it."
        )

    fall_threshold = (
        args.fall_threshold
        if args.fall_threshold is not None
        else calibrated_threshold
    )
    suspected_threshold = (
        args.suspected_fall_threshold
        if args.suspected_fall_threshold is not None
        else fall_threshold
    )

    imu_details: Dict[str, Any]

    if args.imu_score is not None:
        imu_score = float(args.imu_score)
        imu_details = {"source": "provided_score"}
    else:
        device = resolve_device(args.device)
        imu_path = project_path(args.imu_npy)
        checkpoint_path = project_path(args.checkpoint)
        scaler_path: Optional[Path] = (
            project_path(args.scaler) if args.scaler else None
        )
        window = load_imu_window(
            imu_path,
            index=args.imu_index,
            scaler_path=scaler_path
        )
        model = load_fall_detector(checkpoint_path, device)
        imu_score = predict_fall_probability(model, window, device)
        imu_details = {
            "source": "model_inference",
            "npy_path": str(imu_path),
            "index": args.imu_index,
            "checkpoint": str(checkpoint_path),
            "scaler": str(scaler_path) if scaler_path else None,
            "device": str(device),
            "window_shape": list(window.shape),
        }

    vision_result = None
    vision_source = "not_provided"

    if args.vision_json:
        vision_path = project_path(args.vision_json)
        vision_result = load_cached_vision(vision_path)
        vision_source = str(vision_path)
    elif args.image:
        image_path = project_path(args.image)
        vision_result = call_doubao_vision(str(image_path))
        vision_source = str(image_path)

    config = RiskFusionConfig(
        fall_threshold=fall_threshold,
        suspected_fall_threshold=suspected_threshold,
        scene_warning_threshold=args.scene_warning_threshold,
        scene_caution_threshold=args.scene_caution_threshold
    )
    fused = fuse_risk(
        imu_score=imu_score,
        vision_result=vision_result,
        config=config
    )

    result = {
        "imu": {
            **imu_details,
            "fall_probability": imu_score,
            "fall_threshold": fall_threshold,
            "suspected_fall_threshold": suspected_threshold,
        },
        "calibration": {
            "path": str(calibration_path),
            "min_recall": calibration.get("min_recall"),
            "calibration_sources": calibration.get("calibration_sources", []),
        },
        "vision": {
            "source": vision_source,
            "result": vision_result,
        },
        "fused": fused.to_dict(),
    }

    output_path = project_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Saved inference result to {output_path}")


if __name__ == "__main__":
    main()
