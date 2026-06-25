import argparse
import json
from pathlib import Path

from risk_fusion.doubao_vision import call_doubao_vision
from risk_fusion.fusion import RiskFusionConfig, fuse_risk


def load_json(path: str):
    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fuse IMU fall probability with visual fall-risk reasoning."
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
        help="IMU fall probability from 0 to 1."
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

    args = parser.parse_args()

    if args.vision_json:
        vision_result = load_json(
            args.vision_json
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
            vision_weight=args.vision_weight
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
