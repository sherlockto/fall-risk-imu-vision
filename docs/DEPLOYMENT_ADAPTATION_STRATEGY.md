# Deployment Adaptation Strategy

This document keeps the deployment conclusion concise. The optimization stage is
closed; the next stage is to use the selected IMU model together with Doubao
vision AI.

## Selected Base Model

Use the balanced joint IMU model as the deployment backbone:

```text
artifacts/results/imu/combined_balanced_tuned/best_model.pth
```

Why this model:

- It uses both HAR-UP and SisFall.
- It balances dataset source and fall/non-fall class during training.
- It gives the best overall combined-test result among the formal methods.
- It is more stable than direct transfer learning and more practical than the
  DANN variant in the current experiments.

## Main Deployment Risk

The main risk is not network capacity. The main risk is domain shift:

```text
new sensor
new wearing position
new sampling rate
new user group
new living environment
```

Even when train/test samples do not overlap, a model may still lose performance
when the target device distribution differs from HAR-UP and SisFall.

## Practical Adaptation Workflow

For a new sensor or new deployment site:

1. Verify axis order, unit scale, sampling rate, and wearing position.
2. Collect a small target-device validation set.
3. Apply the same windowing and normalization strategy as the training data.
4. Run the selected IMU model to obtain fall probabilities.
5. Calibrate the probability threshold on target-device validation data.
6. Add temporal post-processing, such as consecutive-window voting or alarm
   cooldown, to reduce false alarms.
7. Combine the calibrated IMU fall-event probability with Doubao visual scene
   warning.
8. Keep recording false alarms and missed events for later retraining.

## Threshold Calibration

The default `0.5` probability threshold is only a generic operating point. For a
fall-warning system, threshold selection should be driven by:

- required recall,
- acceptable miss rate,
- acceptable false alarm rate,
- target-device validation behavior.

In the current experiments, lowering the threshold improved recall and reduced
miss rate, but also increased false alarms. This tradeoff should be explicitly
reported rather than hidden.

## Role of Vision Fusion

Doubao vision AI does not replace the IMU model. It complements it:

- IMU captures motion dynamics and detects likely fall events.
- Vision captures single-frame posture and environmental hazards.
- Fusion separates fall-event alarms from scene-risk warnings and produces an
  interpretable recommendation.

The deployment output should therefore include both:

```text
fall-event probability from IMU
scene/posture warning from vision
final alert type and risk level
```

## Final Recommendation

Do not keep changing the IMU network before the fusion stage. Use the selected
balanced joint model, calibrate its threshold for the target device, and focus
the next experiments on IMU-vision fusion quality, interpretability, and alarm
tradeoffs.
