# Experiment Guide

This guide describes the recommended full experiment flow for the project:

1. Reproduce the IMU baseline.
2. Evaluate image-based risk reasoning with Doubao vision.
3. Fuse IMU probability and visual risk score.
4. Report accuracy, recall, miss rate, false alarm rate, and response time.

## 1. PyCharm Settings

Use this interpreter:

```text
D:\Anaconda3\envs\SHpytorch\python.exe
```

Set the working directory of every Run Configuration to:

```text
D:\PythonProjects\FallProject
```

## 2. IMU Baseline

Preprocess HAR-UP:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe datasets\preprocess_harup.py
```

Train and test HAR-UP:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe train\train_harup_f.py
```

Optional SisFall training:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe train\train_sisfall.py
```

## 3. Offline Fusion Test

Use a cached visual reasoning result first:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe -m risk_fusion.cli --vision-json examples\vision_result_example.json --imu-score 0.83
```

## 4. Batch Fusion Experiment

Prepare a CSV using `examples/vision_experiment_template.csv` as the template.

Required columns:

```text
sample_id,image_path,imu_score,true_label,vision_json
```

Column meaning:

- `sample_id`: unique sample name.
- `image_path`: image path relative to project root.
- `imu_score`: IMU fall probability from 0 to 1.
- `true_label`: `1` for high risk/fall, `0` for low or medium risk.
- `vision_json`: optional cached Doubao result JSON path.

Run offline batch evaluation:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\batch_vision_experiment.py --input examples\vision_experiment_template.csv
```

Outputs:

```text
results_fusion/fusion_results.csv
results_fusion/fusion_metrics.json
```

## 5. Doubao API Batch Evaluation

Set environment variables in PyCharm Run Configuration or PowerShell:

```powershell
$env:ARK_API_KEY="your_api_key"
$env:DOUBAO_VISION_MODEL="your_model_or_endpoint_id"
$env:ARK_BASE_URL="https://ark.cn-beijing.volces.com/api/v3"
```

Run with API calls enabled:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\batch_vision_experiment.py --input examples\vision_experiment_template.csv --use-api
```

When `vision_json` is empty, the script calls Doubao vision and caches the result under:

```text
results_fusion/vision_cache/
```

## 6. Ablation Experiments

Run multiple fusion weights:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\batch_vision_experiment.py --input examples\vision_experiment_template.csv --output results_fusion/fusion_imu065_vis035.csv --metrics results_fusion/metrics_imu065_vis035.json --imu-weight 0.65 --vision-weight 0.35

D:\Anaconda3\envs\SHpytorch\python.exe experiments\batch_vision_experiment.py --input examples\vision_experiment_template.csv --output results_fusion/fusion_imu050_vis050.csv --metrics results_fusion/metrics_imu050_vis050.json --imu-weight 0.5 --vision-weight 0.5

D:\Anaconda3\envs\SHpytorch\python.exe experiments\batch_vision_experiment.py --input examples\vision_experiment_template.csv --output results_fusion/fusion_imu035_vis065.csv --metrics results_fusion/metrics_imu035_vis065.json --imu-weight 0.35 --vision-weight 0.65
```

Recommended report metrics:

- Accuracy
- Precision
- Recall
- F1
- Miss rate
- False alarm rate
- Average response time

For elderly fall warning, emphasize recall and miss rate.
