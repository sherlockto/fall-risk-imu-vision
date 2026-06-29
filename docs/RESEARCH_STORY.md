# Research Story for Paper Writing

## 1. Research Problem

The project studies fall-risk perception for elderly-care scenarios. A single
IMU model can work well on the dataset it was trained on, but its performance
often drops when the sensor source, wearer group, activity protocol, or sampling
condition changes. This cross-domain gap is the core problem addressed by the
IMU experiments.

The final system is designed as a multimodal warning pipeline:

```text
6-axis IMU fall-event probability + Doubao visual scene warning -> fused alert decision
```

The IMU branch captures temporal body motion and is responsible for fall-event
detection. The visual branch provides single-frame environmental and posture
context, such as lying on the floor, unstable standing, obstacles, stairs, wet
floor, or unsafe reaching. Vision is therefore used for scene warning and
explanation, not as a replacement for IMU event detection.

## 2. Dataset Design

Two public IMU datasets are used:

- HAR-UP
- SisFall

Both are converted into the same supervised binary classification format:

```text
X: (window_count, 128, 6)
y: 0 non-fall, 1 fall
```

The six channels are accelerometer and gyroscope signals. Preprocessing uses
train-only standardization to avoid validation/test leakage. HAR-UP uses a
group-based split so windows from the same `(Subject, Activity, Trial)` remain
in the same split. SisFall uses a subject-based split.

## 3. Model Backbone

The IMU classifier is a CNN-BiLSTM-Attention model:

```text
Input window (128, 6)
-> 1D CNN local motion feature extraction
-> BiLSTM temporal modeling
-> attention pooling
-> binary fall/non-fall classifier
```

This structure is kept fixed in the final stage. The main improvement comes
from better use of data and better deployment calibration rather than repeatedly
changing the network architecture.

## 4. Experiment Logic

The experiment sequence is intentionally simple:

1. Train on HAR-UP only and test on both HAR-UP and SisFall.
2. Train on SisFall only and test on both datasets.
3. Train on HAR-UP and SisFall jointly with source-balanced and class-balanced
   sampling.
4. Compare transfer learning and DANN as stronger supervised alternatives.
5. Select the most reliable IMU backbone.
6. Calibrate the probability threshold for deployment.
7. Combine selected IMU fall-event detection with Doubao visual scene warning.

This sequence supports a clean argument: the problem is not just sample size,
but domain shift. Balanced joint training is a stable and practical way to
reduce that shift before moving to multimodal fusion.

## 5. Main IMU Results

Combined-test results for the formal IMU comparison:

| Experiment | Accuracy | Precision | Recall | Miss Rate | Specificity | F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| HAR-UP only | 0.4052 | 0.4052 | 1.0000 | 0.0000 | 0.0000 | 0.5767 | 0.5912 |
| SisFall only | 0.7973 | 0.7264 | 0.8016 | 0.1984 | 0.7944 | 0.7622 | 0.8746 |
| Balanced joint | 0.8703 | 0.8460 | 0.8310 | 0.1690 | 0.8970 | 0.8385 | 0.9317 |
| SisFall -> HAR-UP transfer | 0.4442 | 0.4131 | 0.8833 | 0.1167 | 0.1451 | 0.5629 | 0.5429 |
| HAR-UP -> SisFall transfer | 0.6432 | 0.5542 | 0.6107 | 0.3893 | 0.6654 | 0.5811 | 0.6743 |
| DANN combined | 0.8508 | 0.8143 | 0.8184 | 0.1816 | 0.8729 | 0.8163 | 0.9317 |

The selected IMU model is:

```text
artifacts/results/imu/combined_balanced_tuned/best_model.pth
```

Balanced joint training gives the best overall balance of accuracy, precision,
recall, miss rate, specificity, F1, and AUC. DANN is useful as a comparison
method, but it does not exceed the balanced joint model on the most important
deployment metrics.

## 6. Deployment Adaptation

For fall warning, the default `0.5` threshold is not always the best operating
point. A target-device validation set should be used to calibrate the threshold
according to the required recall and tolerated false alarm rate.

The practical deployment rule is:

```text
use the balanced joint model
-> calibrate threshold on target-device validation data
-> add temporal post-processing
-> then combine with visual scene warning
```

This keeps the model stable while making the final system adaptable to a new
sensor or wearing condition.

## 7. Multimodal Fusion with Doubao Vision

The next research stage combines the selected IMU model with Doubao visual AI.
The fusion branch uses:

- IMU fall-event probability from the trained time-series model.
- Doubao visual scene/posture `risk_score`, hazards, image-only fall evidence,
  explanation, and suggested action.
- Rule-based staged fusion that distinguishes fall detection from scene warning.

This gives the final paper a complete story:

```text
IMU signal detects fall dynamics
visual signal warns about scene/posture risk
fusion separates fall-event alarms from environmental warnings
```

The fusion module is under `fusion/`, and batch experiments are run by
`experiments/batch_vision_experiment.py`.

`experiments/run_multimodal_inference.py` closes the deployment-oriented path:
it loads one 128-by-6 IMU window, runs the selected checkpoint, applies the
calibrated fall threshold, obtains or reuses a visual scene assessment, and
writes one staged decision. A confirmed event prediction is produced only by
the IMU `fall_detected` branch; visual and suspected branches remain warnings.

## 8. Final Thesis Claim

The project does not merely train a classifier on two datasets. It builds a
fall-risk perception pipeline:

1. Unify two IMU datasets into the same windowed binary task.
2. Expose the cross-dataset generalization problem.
3. Use balanced joint training to obtain the most reliable IMU backbone.
4. Calibrate the operating threshold for deployment.
5. Combine IMU motion-event detection with Doubao visual scene warning.

This is a complete and defensible research narrative for a fall-risk warning
system.
