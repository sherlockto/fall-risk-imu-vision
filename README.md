# FallProject

FallProject is a compact research project for fall-risk perception. The current
main result is a 6-axis IMU fall detector trained on HAR-UP and SisFall, followed
by a Doubao vision module for multimodal risk fusion.

The paper story is:

```text
single-dataset IMU baselines
-> cross-dataset generalization problem
-> source-balanced and class-balanced joint training
-> deployment threshold calibration
-> IMU fall-event detection + Doubao visual scene warning
```

## Project Layout

```text
datasets/      Raw-data preprocessing and NumPy time-series dataset loading
models/        CNN-BiLSTM-Attention model and DANN comparison components
experiments/   Reproducible IMU, threshold, summary, and fusion experiments
fusion/        Doubao vision call, prompt, and IMU-vision risk fusion logic
docs/          Research story, experiment commands, and deployment strategy
examples/      Small fusion input/output examples
data/          Local raw HAR-UP and SisFall data, ignored by git
artifacts/     Generated arrays, checkpoints, metrics, plots, ignored by git
```

## Setup

```bash
pip install -r requirements.txt
```

Install the PyTorch build that matches the local CUDA version if GPU training is
needed.

## Data

Expected raw data locations:

- HAR-UP: `data/CompleteDataSet.csv`
- SisFall: `data/SisFall/`

Processed arrays are written to:

- `artifacts/processed/harup/`
- `artifacts/processed/sisfall/`

## Main Commands

Preprocess both datasets:

```bash
python datasets/preprocess_harup.py
python datasets/preprocess_sisfall.py
```

Train the selected IMU backbone:

```bash
python experiments/train_imu_experiment.py --experiment-name combined_balanced_tuned --method joint --train-sources harup sisfall --eval-sources harup sisfall --epochs 30 --batch-size 256 --learning-rate 0.001 --weight-decay 0.0001 --patience 8 --label-smoothing 0.02 --balanced-sampler
```

Run offline IMU-vision fusion:

```bash
python experiments/batch_vision_experiment.py --input examples/vision_experiment_template.csv --threshold-calibration artifacts/results/imu/combined_balanced_tuned/threshold_calibration.json
```

Run one real checkpoint inference from an IMU window and a cached vision result:

```bash
python experiments/run_multimodal_inference.py --imu-npy artifacts/processed/harup/X_test.npy --imu-index 16 --vision-json examples/vision_result_normal.json
```

## Key Documents

- `docs/RESEARCH_STORY.md`: concise thesis/report narrative.
- `docs/EXPERIMENTS.md`: reproducible commands and output locations.
- `docs/DEPLOYMENT_ADAPTATION_STRATEGY.md`: new-sensor calibration guidance.

## Selected IMU Model

The final IMU backbone for the fusion system is:

```text
artifacts/results/imu/combined_balanced_tuned/best_model.pth
```

It keeps the model structure stable and improves generalization mainly through
balanced use of HAR-UP and SisFall.
