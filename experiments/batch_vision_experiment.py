import argparse
import csv
import json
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

from risk_fusion.doubao_vision import call_doubao_vision
from risk_fusion.fusion import RiskFusionConfig, fuse_risk


def parse_float(value: str, default: Optional[float] = None) -> Optional[float]:
    value = str(value or "").strip()

    if not value:
        return default

    return float(value)


def normalize_path(path: str, base_dir: Path) -> Path:
    item = Path(path)

    if item.is_absolute():
        return item

    return base_dir / item


def load_vision_json(path: str, base_dir: Path) -> Dict[str, Any]:
    json_path = normalize_path(
        path,
        base_dir
    )

    return json.loads(
        json_path.read_text(
            encoding="utf-8"
        )
    )


def save_json(path: Path, data: Dict[str, Any]) -> None:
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
    return 1 if str(level).lower() == "high" else 0


def read_rows(path: Path) -> list[Dict[str, str]]:
    with path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
    ) as f:

        return list(
            csv.DictReader(f)
        )


def write_rows(path: Path, rows: list[Dict[str, Any]]) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "sample_id",
        "image_path",
        "imu_score",
        "vision_score",
        "vision_level",
        "fusion_score",
        "fusion_level",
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


def write_metrics(path: Path, rows: list[Dict[str, Any]]) -> None:
    valid_rows = [
        row
        for row in rows
        if row["true_label"] != "" and row["pred_label"] != ""
    ]

    if not valid_rows:
        save_json(
            path,
            {
                "message": "No labeled rows available for metrics."
            }
        )

        return

    y_true = [
        int(row["true_label"])
        for row in valid_rows
    ]

    y_pred = [
        int(row["pred_label"])
        for row in valid_rows
    ]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {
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
        "avg_response_time_ms": sum(
            float(row["response_time_ms"])
            for row in valid_rows
            if row["response_time_ms"] != ""
        ) / len(valid_rows),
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
        use_api: bool
) -> Dict[str, Any]:

    sample_id = row.get("sample_id") or Path(
        row.get("image_path", "")
    ).stem

    imu_score = parse_float(
        row.get("imu_score", "")
    )

    true_label = row.get(
        "true_label",
        ""
    ).strip()

    started = time.perf_counter()
    error = ""
    vision_result = None

    try:
        vision_json = row.get(
            "vision_json",
            ""
        ).strip()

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

            vision_result = call_doubao_vision(
                str(image_path)
            )

            save_json(
                vision_cache_dir / f"{sample_id}.json",
                vision_result
            )
        else:
            error = "No vision_json provided and API mode is disabled."

    except Exception as exc:
        error = str(exc)

    fused = fuse_risk(
        imu_score=imu_score,
        vision_result=vision_result,
        config=config
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    pred_label = risk_level_to_label(
        fused.risk_level
    )

    is_correct = (
        int(true_label) == pred_label
        if true_label != ""
        else ""
    )

    vision_score = (
        vision_result.get("risk_score", "")
        if vision_result
        else ""
    )

    vision_level = (
        vision_result.get("risk_level", "")
        if vision_result
        else ""
    )

    return {
        "sample_id": sample_id,
        "image_path": row.get("image_path", ""),
        "imu_score": "" if imu_score is None else imu_score,
        "vision_score": vision_score,
        "vision_level": vision_level,
        "fusion_score": round(fused.risk_score, 6),
        "fusion_level": fused.risk_level,
        "true_label": true_label,
        "pred_label": pred_label,
        "is_correct": is_correct,
        "hazards": " | ".join(fused.hazards),
        "recommended_action": fused.recommended_action,
        "response_time_ms": round(elapsed_ms, 2),
        "error": error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run batch IMU-vision fusion experiments."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input CSV with sample_id,image_path,imu_score,true_label,vision_json columns."
    )

    parser.add_argument(
        "--output",
        default="results_fusion/fusion_results.csv",
        help="Output CSV path."
    )

    parser.add_argument(
        "--metrics",
        default="results_fusion/fusion_metrics.json",
        help="Output metrics JSON path."
    )

    parser.add_argument(
        "--vision-cache-dir",
        default="results_fusion/vision_cache",
        help="Directory for API vision JSON cache."
    )

    parser.add_argument(
        "--use-api",
        action="store_true",
        help="Call Doubao vision API when vision_json is not provided."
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

    config = RiskFusionConfig(
        imu_weight=args.imu_weight,
        vision_weight=args.vision_weight
    )

    output_rows = [
        evaluate_row(
            row=row,
            base_dir=base_dir,
            vision_cache_dir=vision_cache_dir,
            config=config,
            use_api=args.use_api
        )
        for row in read_rows(input_path)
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
