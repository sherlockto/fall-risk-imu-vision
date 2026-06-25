import os
import numpy as np
import matplotlib.pyplot as plt

RESULT_DIR = "results"

losses = np.load(
    os.path.join(
        RESULT_DIR,
        "train_losses.npy"
    )
)

accs = np.load(
    os.path.join(
        RESULT_DIR,
        "val_accs.npy"
    )
)

recalls = np.load(
    os.path.join(
        RESULT_DIR,
        "val_recalls.npy"
    )
)

epochs = range(
    1,
    len(losses)+1
)

plt.figure(figsize=(8,5))

plt.plot(
    epochs,
    losses,
    label="Train Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "loss_curve.png"
    )
)

plt.show()


plt.figure(figsize=(8,5))

plt.plot(
    epochs,
    accs,
    label="Val Accuracy"
)

plt.plot(
    epochs,
    recalls,
    label="Val Recall"
)

plt.xlabel("Epoch")
plt.ylabel("Metric")

plt.legend()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "metric_curve.png"
    )
)

plt.show()