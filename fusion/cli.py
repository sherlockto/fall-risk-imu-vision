import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fusion.doubao_vision import call_doubao_vision, validate_vision_result
from fusion.fusion import RiskFusionConfig, fuse_risk


def load_json(path: str):
    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fuse IMU fall detection with visual fall-warning reasoning."
    )

    parser.add_argument(
        "--image",
        help="Image path for Doubao vision reasoning."
    )

    parser.add_argument(
        "--vision-json",
        help="Cached vision JSON result. If omitted, --image is sent to the vision model."
    )

    parser.add_argument(
        "--imu-score",
        type=float,
        default=None,
        help="IMU fall-event probability from 0 to 1."
    )

    parser.add_argument(
        "--imu-weight",
        type=float,
        default=0.65,
        help="Legacy compatibility option. The new rule-based decision uses thresholds."
    )

    parser.add_argument(
        "--vision-weight",
        type=float,
        default=0.35,
        help="Legacy compatibility option. The new rule-based decision uses thresholds."
    )

    parser.add_argument(
        "--fall-threshold",
        type=float,
        default=0.70,
        help="IMU score threshold for high-confidence fall detection."
    )

    parser.add_argument(
        "--suspected-fall-threshold",
        type=float,
        default=0.40,
        help="IMU score threshold for suspected fall detection."
    )

    parser.add_argument(
        "--scene-warning-threshold",
        type=float,
        default=0.70,
        help="Vision score threshold for high scene-risk warning."
    )

    parser.add_argument(
        "--scene-caution-threshold",
        type=float,
        default=0.40,
        help="Vision score threshold for medium scene-risk warning."
    )

    args = parser.parse_args()

    if args.vision_json:
        vision_result = validate_vision_result(
            load_json(
                args.vision_json
            )
        )
    elif args.image:
        vision_result = call_doubao_vision(
            args.image
        )
    else:
        vision_result = None

    fused = fuse_risk(
        imu_score=args.imu_score,
        vision_result=vision_result,
        config=RiskFusionConfig(
            imu_weight=args.imu_weight,
            vision_weight=args.vision_weight,
            fall_threshold=args.fall_threshold,
            suspected_fall_threshold=args.suspected_fall_threshold,
            scene_warning_threshold=args.scene_warning_threshold,
            scene_caution_threshold=args.scene_caution_threshold
        )
    )

    print(
        json.dumps(
            {
                "vision": vision_result,
                "fused": fused.to_dict()
            },
            ensure_ascii=False,
            indent=2
        )
    )


if __name__ == "__main__":
    main()
