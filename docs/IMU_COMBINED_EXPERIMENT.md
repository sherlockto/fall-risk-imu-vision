# HAR-UP + SisFall IMU Combined Experiment

## 1. Objective

This experiment optimizes the IMU time-series fall detection module by combining
the HAR-UP and SisFall datasets.

The goal is to improve cross-dataset generalization while preserving strong fall
recall, which is the key metric for elderly fall-risk warning.

## 2. Datasets

Both datasets are converted to the same input format:

```text
(window_count, 128, 6)
```

The 6 channels are accelerometer and gyroscope signals.

### HAR-UP

Preprocessed by:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe datasets\preprocess_harup.py
```

Current split:

```text
Train: (2264, 128, 6), labels {0: 2102, 1: 162}
Val:   (451, 128, 6), labels {0: 418, 1: 33}
Test:  (505, 128, 6), labels {0: 472, 1: 33}
```

The split is group-based by `(Subject, Activity, Trial)`, so windows from the
same trial stay in the same split.

### SisFall

Current split:

```text
Train: (69441, 128, 6), labels {0: 39741, 1: 29700}
Val:   (11460, 128, 6), labels {0: 6554, 1: 4906}
Test:  (7719, 128, 6), labels {0: 4420, 1: 3299}
```

The split is subject-based.

## 3. Model

The model is `CNN-BiLSTM-Attention`:

```text
Input (B, 128, 6)
-> 1D CNN
-> 2-layer BiLSTM
-> temporal attention
-> binary classifier
```

Implementation:

```text
networks/cnn_bilstm_attention.py
networks/attention.py
```

## 4. Optimization Strategy

Directly concatenating the two datasets is not ideal because SisFall has far
more windows than HAR-UP. The model would be dominated by SisFall.

The combined experiment therefore uses:

```text
source-balanced + class-balanced sampling
```

Each training sample receives a weight based on:

```text
1 / source_count * 1 / class_count
```

This encourages the model to learn from both datasets and both classes.

Other training settings:

```text
Optimizer: Adam
Learning rate: 0.001
Weight decay: 0.0001
Batch size: 256
Label smoothing: 0.02
Early stopping patience: 8
Validation selection score: 0.50 * Recall + 0.30 * F1 + 0.20 * AUC
```

## 5. Experiment Commands

HAR-UP only baseline:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\train_imu_experiment.py --experiment-name harup_only_tuned --train-sources harup --eval-sources harup sisfall --epochs 30 --batch-size 64 --learning-rate 0.001 --weight-decay 0.0001 --patience 8 --label-smoothing 0.02 --balanced-sampler
```

SisFall only baseline:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\train_imu_experiment.py --experiment-name sisfall_only_tuned --train-sources sisfall --eval-sources harup sisfall --epochs 30 --batch-size 256 --learning-rate 0.001 --weight-decay 0.0001 --patience 8 --label-smoothing 0.02 --balanced-sampler
```

HAR-UP + SisFall combined optimized model:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\train_imu_experiment.py --experiment-name combined_balanced_tuned --train-sources harup sisfall --eval-sources harup sisfall --epochs 30 --batch-size 256 --learning-rate 0.001 --weight-decay 0.0001 --patience 8 --label-smoothing 0.02 --balanced-sampler
```

Summary:

```powershell
D:\Anaconda3\envs\SHpytorch\python.exe experiments\summarize_imu_results.py --experiments harup_only_tuned sisfall_only_tuned combined_balanced_tuned
```

## 6. Results

### Test Metrics

| Experiment | Test Set | Accuracy | Precision | Recall | Specificity | F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| HAR-UP only | HAR-UP | 0.9525 | 0.5789 | 1.0000 | 0.9492 | 0.7333 | 0.9982 |
| HAR-UP only | SisFall | 0.5020 | 0.3510 | 0.1946 | 0.7314 | 0.2504 | 0.3834 |
| HAR-UP only | Combined | 0.5297 | 0.3579 | 0.2026 | 0.7525 | 0.2587 | 0.4130 |
| SisFall only | HAR-UP | 0.5723 | 0.0537 | 0.3333 | 0.5890 | 0.0924 | 0.3365 |
| SisFall only | SisFall | 0.8667 | 0.8473 | 0.8393 | 0.8871 | 0.8433 | 0.9324 |
| SisFall only | Combined | 0.8486 | 0.8005 | 0.8343 | 0.8583 | 0.8170 | 0.9153 |
| Combined balanced | HAR-UP | 0.9921 | 0.9143 | 0.9697 | 0.9936 | 0.9412 | 0.9992 |
| Combined balanced | SisFall | 0.8653 | 0.8555 | 0.8239 | 0.8962 | 0.8394 | 0.9380 |
| Combined balanced | Combined | 0.8731 | 0.8562 | 0.8253 | 0.9056 | 0.8405 | 0.9441 |

### Confusion Matrices

Combined balanced model:

HAR-UP test:

```text
TN=469, FP=3, FN=1, TP=32
```

SisFall test:

```text
TN=3961, FP=459, FN=581, TP=2718
```

Combined test:

```text
TN=4430, FP=462, FN=582, TP=2750
```

## 7. Figures

Main combined experiment figures:

```text
results_imu/combined_balanced_tuned/loss_curve.png
results_imu/combined_balanced_tuned/metric_curve.png
results_imu/combined_balanced_tuned/roc_curve.png
results_imu/combined_balanced_tuned/confusion_matrix_harup.png
results_imu/combined_balanced_tuned/confusion_matrix_sisfall.png
results_imu/combined_balanced_tuned/confusion_matrix_combined.png
```

Cross-experiment comparison figures:

```text
results_imu/summary/comparison_harup.png
results_imu/summary/comparison_sisfall.png
results_imu/summary/comparison_combined.png
```

## 8. Analysis

The single-dataset models show clear domain shift:

- HAR-UP only performs well on HAR-UP but fails on SisFall.
- SisFall only performs well on SisFall but poorly on HAR-UP.

The combined balanced model gives the best overall behavior:

- On HAR-UP, it improves precision from 0.5789 to 0.9143 while keeping recall at
  0.9697.
- On SisFall, it keeps performance close to SisFall-only, with slightly lower
  recall but better precision and specificity.
- On the combined test set, it obtains the best accuracy, precision,
  specificity, F1, and AUC among the three experiments.

For a fall-risk warning system, recall and miss rate are critical. The combined
model has only 1 missed fall on HAR-UP and remains robust on the larger SisFall
test set.

## 9. Conclusion

The optimized IMU model should use the combined balanced training strategy as
the main IMU backbone for the final system.

Recommended final IMU model:

```text
results_imu/combined_balanced_tuned/best_model.pth
```

This model is better suited as the time-series sensing component before fusion
with Doubao visual reasoning.
