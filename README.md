# FallProject

CNN-BiLSTM-Attention based fall detection for 6-axis IMU time-series data.

The project supports two preprocessing/training pipelines:

- SisFall: subject-based split with train-only standardization.
- HAR-UP: group-based split by `(Subject, Activity, Trial)` with train-only standardization.

## Project Layout

```text
datasets/
  harup_dataset.py          Generic NumPy time-series Dataset
  preprocess_harup.py       HAR-UP preprocessing
  preprocess_sisfall.py     SisFall preprocessing
networks/
  attention.py              Temporal attention layer
  cnn_bilstm_attention.py   CNN-BiLSTM-Attention classifier
train/
  train_harup_f.py          HAR-UP training script
  train_sisfall.py          SisFall training script
risk_fusion/                Doubao vision and IMU-vision risk fusion
experiments/                Batch experiment scripts
docs/                       Experiment instructions
models/                     Saved checkpoints
processed/                  Processed HAR-UP arrays
processed_sisfall/          Processed SisFall arrays
results/                    HAR-UP metrics and plots
results_sisfall/            SisFall metrics and reports
```

## Setup

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version if GPU training is needed.

## Data

Expected raw data locations:

- SisFall: `data/SisFall/`
- HAR-UP: `data/CompleteDataSet.csv`

Generated arrays are saved under `processed_sisfall/` and `processed/`.

## Run

Preprocess SisFall:

```bash
python datasets/preprocess_sisfall.py
```

Train/evaluate SisFall:

```bash
python train/train_sisfall.py
```

Preprocess HAR-UP:

```bash
python datasets/preprocess_harup.py
```

Train/evaluate HAR-UP:

```bash
python train/train_harup_f.py
```

Batch IMU-vision fusion experiment:

```bash
python experiments/batch_vision_experiment.py --input examples/vision_experiment_template.csv
```

See `docs/EXPERIMENT_GUIDE.md` for the full PyCharm experiment workflow.

Combined HAR-UP + SisFall IMU experiment:

```bash
python experiments/train_imu_experiment.py --experiment-name combined_balanced_tuned --train-sources harup sisfall --eval-sources harup sisfall --balanced-sampler
```

See `docs/IMU_COMBINED_EXPERIMENT.md` for the combined-dataset optimization
results and analysis.

## Model

Input shape is `(batch, 128, 6)`.

The model applies:

1. 1D CNN feature extraction.
2. Two-layer bidirectional LSTM.
3. Temporal attention pooling.
4. Fully connected binary classifier.

## Notes

- Paths are derived from the project root instead of hard-coded machine-specific directories.
- HAR-UP preprocessing now avoids scaler leakage by fitting `StandardScaler` only on training windows.
- HAR-UP splitting is group-based, so windows from the same `(Subject, Activity, Trial)` group stay in the same split.
