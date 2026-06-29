"""Summarize completed IMU experiments into tables and comparison plots."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_experiment(exp_dir: Path) -> pd.DataFrame:
    """Read one experiment's test metrics and tag rows with its directory name."""
    metrics_path = exp_dir / "test_metrics.csv"
    df = pd.read_csv(metrics_path)
    df.insert(
        0,
        "experiment",
        exp_dir.name
    )

    return df


def plot_metric_bars(
        df: pd.DataFrame,
        output_dir: Path
) -> None:
    """Create one grouped metric chart for each evaluated data source."""
    metrics = [
        "accuracy",
        "precision",
        "recall",
        "miss_rate",
        "specificity",
        "f1",
        "auc",
    ]

    for source in df["source"].unique():
        subset = df[df["source"] == source].copy()

        # Each source gets a chart comparing all requested experiments side by side.
        plt.figure(
            figsize=(10, 5)
        )

        x = range(len(subset))
        width = 0.12

        for offset, metric in enumerate(metrics):
            positions = [
                item + (offset - len(metrics) / 2) * width
                for item in x
            ]
            plt.bar(
                positions,
                subset[metric],
                width=width,
                label=metric
            )

        plt.xticks(
            list(x),
            subset["experiment"],
            rotation=15,
            ha="right"
        )
        plt.ylim(0, 1.05)
        plt.ylabel("Score")
        plt.title(f"IMU Experiment Comparison on {source}")
        plt.legend(
            ncol=3
        )
        plt.tight_layout()
        plt.savefig(
            output_dir / f"comparison_{source}.png",
            dpi=160
        )
        plt.close()


def main():
    """Collect experiment metrics, save summary artifacts, and print a table."""
    parser = argparse.ArgumentParser(
        description="Summarize IMU experiment metrics."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        required=True
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/results/imu/summary"
    )

    args = parser.parse_args()

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    frames = [
        read_experiment(
            PROJECT_ROOT / "artifacts" / "results" / "imu" / name
        )
        for name in args.experiments
    ]

    # Concatenate before exporting so downstream analysis has one canonical file.
    df = pd.concat(
        frames,
        ignore_index=True
    )

    df.to_csv(
        output_dir / "comparison_metrics.csv",
        index=False
    )

    records = df.to_dict(
        orient="records"
    )

    (output_dir / "comparison_metrics.json").write_text(
        json.dumps(
            records,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    plot_metric_bars(
        df,
        output_dir
    )

    print(
        df[
            [
                "experiment",
                "source",
                "accuracy",
                "precision",
                "recall",
                "miss_rate",
                "specificity",
                "f1",
                "auc",
                "tp",
                "tn",
                "fp",
                "fn",
            ]
        ].to_string(index=False)
    )
    print(f"Saved summary to {output_dir}")


if __name__ == "__main__":
    main()
