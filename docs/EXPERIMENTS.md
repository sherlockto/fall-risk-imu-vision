# Experiment Commands

This file keeps only the commands needed to reproduce the final research story.
Exploratory diagnostics and legacy single-dataset training scripts have been
removed from the project structure.

## 1. Environment

Install dependencies:

```powershell
pip install -r requirements.txt
```

The local project was run with:

```text
D:\Anaconda3\envs\SHpytorch\python.exe
```

Set the working directory to the project root:

```text
D:\PythonProjects\FallProject
```

## 2. Preprocessing

HAR-UP:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe datasets\preprocess_harup.py
```

SisFall:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe datasets\preprocess_sisfall.py
```

Expected processed output:

```text
artifacts/processed/harup/X_train.npy
artifacts/processed/harup/X_val.npy
artifacts/processed/harup/X_test.npy
artifacts/processed/sisfall/X_train.npy
artifacts/processed/sisfall/X_val.npy
artifacts/processed/sisfall/X_test.npy
```

## 3. Formal IMU Comparison

HAR-UP only:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\train_imu_experiment.py --experiment-name harup_only_tuned --method single --train-sources harup --eval-sources harup sisfall --epochs 30 --batch-size 64 --learning-rate 0.001 --weight-decay 0.0001 --patience 8 --label-smoothing 0.02 --balanced-sampler
```

SisFall only:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\train_imu_experiment.py --experiment-name sisfall_only_tuned --method single --train-sources sisfall --eval-sources harup sisfall --epochs 30 --batch-size 256 --learning-rate 0.001 --weight-decay 0.0001 --patience 8 --label-smoothing 0.02 --balanced-sampler
```

Balanced joint training:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\train_imu_experiment.py --experiment-name combined_balanced_tuned --method joint --train-sources harup sisfall --eval-sources harup sisfall --epochs 30 --batch-size 256 --learning-rate 0.001 --weight-decay 0.0001 --patience 8 --label-smoothing 0.02 --balanced-sampler
```

SisFall to HAR-UP transfer:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\train_imu_experiment.py --experiment-name sisfall_pretrain_harup_finetune --method transfer --pretrain-source sisfall --finetune-source harup --eval-sources harup sisfall --epochs 30 --transfer-head-epochs 5 --transfer-full-epochs 20 --batch-size 256 --learning-rate 0.001 --weight-decay 0.0001 --patience 8 --label-smoothing 0.02 --balanced-sampler
```

HAR-UP to SisFall transfer:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\train_imu_experiment.py --experiment-name harup_pretrain_sisfall_finetune --method transfer --pretrain-source harup --finetune-source sisfall --eval-sources harup sisfall --epochs 30 --transfer-head-epochs 5 --transfer-full-epochs 20 --batch-size 256 --learning-rate 0.001 --weight-decay 0.0001 --patience 8 --label-smoothing 0.02 --balanced-sampler
```

DANN combined:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\train_imu_experiment.py --experiment-name dann_combined --method dann --train-sources harup sisfall --eval-sources harup sisfall --epochs 30 --batch-size 256 --learning-rate 0.001 --weight-decay 0.0001 --patience 8 --label-smoothing 0.02 --balanced-sampler --domain-loss-weight 0.1
```

Summarize formal comparison:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\summarize_imu_results.py --experiments harup_only_tuned sisfall_only_tuned combined_balanced_tuned sisfall_pretrain_harup_finetune harup_pretrain_sisfall_finetune dann_combined
```

Summary output:

```text
artifacts/results/imu/summary/comparison_metrics.csv
artifacts/results/imu/summary/comparison_metrics.json
artifacts/results/imu/summary/comparison_harup.png
artifacts/results/imu/summary/comparison_sisfall.png
artifacts/results/imu/summary/comparison_combined.png
```

## 4. Threshold Calibration

Calibrate the selected IMU model on both validation sources:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\calibrate_imu_thresholds.py --experiments combined_balanced_tuned --sources harup sisfall --calibration-sources harup sisfall --min-recall 0.90
```

For target-domain calibration:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\calibrate_imu_thresholds.py --experiments combined_balanced_tuned --sources harup sisfall --calibration-sources harup --min-recall 0.90 --output-prefix threshold_calibration_target_harup

D:\Anaconda3\envs\SHpytorch\python.exe experiments\calibrate_imu_thresholds.py --experiments combined_balanced_tuned --sources harup sisfall --calibration-sources sisfall --min-recall 0.90 --output-prefix threshold_calibration_target_sisfall
```

## 5. End-to-End Multimodal Inference

Run the trained IMU checkpoint on one preprocessed test window and combine the
probability with a cached visual result:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\run_multimodal_inference.py --imu-npy artifacts\processed\harup\X_test.npy --imu-index 16 --vision-json examples\vision_result_normal.json
```

The script automatically loads:

```text
artifacts/results/imu/combined_balanced_tuned/best_model.pth
artifacts/results/imu/combined_balanced_tuned/threshold_calibration.json
```

The NPY input must contain either one `(128, 6)` window or a batch with shape
`(N, 128, 6)`. Arrays under `artifacts/processed/` are already standardized.
For a raw sensor window, pass the correct dataset/device scaler with `--scaler`.
Do not apply a scaler to an already processed array.

Output:

```text
artifacts/results/fusion/multimodal_inference.json
```

## 6. Offline Fusion Experiment

Offline test with a cached Doubao vision result:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe -m fusion.cli --vision-json examples\vision_result_example.json --imu-score 0.83
```

Batch fusion experiment:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\batch_vision_experiment.py --input examples\vision_experiment_template.csv --threshold-calibration artifacts\results\imu\combined_balanced_tuned\threshold_calibration.json
```

Batch inference that obtains `imu_score` from the trained checkpoint instead of
using probabilities written into the CSV:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\batch_vision_experiment.py --input examples\multimodal_inference_template.csv --threshold-calibration artifacts\results\imu\combined_balanced_tuned\threshold_calibration.json
```

Each row may provide either `imu_score`, or `imu_npy` plus `imu_index`. An
optional row-level `imu_scaler` applies scaling to raw input. The command-level
`--scaler` provides a default for all raw rows. Leave both scaler fields empty
when `imu_npy` points to an array under `artifacts/processed/`.

The batch CSV supports separate labels for the two tasks:

```text
true_event_label: whether a fall event has actually happened
true_warning_label: whether the system should issue any warning
```

For example, a normal IMU sequence with visible wet floor or obstacles should
use `true_event_label=0` and `true_warning_label=1`.

Only `fall_detected` is counted as a positive event prediction.
`suspected_fall`, `scene_caution`, and `scene_warning` are warning outcomes but
do not claim that a fall event definitely occurred.

The five rows in `examples/vision_experiment_template.csv` are functional test
cases, not a statistically meaningful visual benchmark. They check normal,
environmental-hazard, ambiguous-posture, IMU-fall, and simultaneous-fall-and-
hazard branches. Paper metrics must be computed from independently labeled
images and aligned IMU windows.

## 7. Real Doubao Vision Experiment

API mode requires a Volcengine Ark API key, a vision-capable model or endpoint
ID, and local test images:

```powershell
$env:ARK_API_KEY="your_api_key"
$env:DOUBAO_VISION_MODEL="your_model_or_endpoint_id"
$env:ARK_BASE_URL="https://ark.cn-beijing.volces.com/api/v3"
```

Then run:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\batch_vision_experiment.py --input path\to\real_vision_manifest.csv --threshold-calibration artifacts\results\imu\combined_balanced_tuned\threshold_calibration.json --use-api
```

For API rows, set `image_path` and leave `vision_json` empty. Responses are
cached under `artifacts/results/fusion/vision_cache/`; reruns reuse the cache to
avoid repeated API charges. Add `--refresh-vision-cache` only when the prompt,
model, or source image has changed.

To call Doubao for one multimodal sample instead of a batch:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\run_multimodal_inference.py --imu-npy path\to\window.npy --image path\to\frame.jpg
```

Fusion outputs:

```text
artifacts/results/fusion/fusion_results.csv
artifacts/results/fusion/fusion_metrics.json
artifacts/results/fusion/vision_cache/
```

`fusion_results.csv` includes `alert_type` and `alert_stage`. The metrics JSON
separates IMU-driven fall-event detection from overall warning performance.

## 8. Automated Checks

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe -m unittest discover -s tests -v
```
