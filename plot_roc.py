import os
import numpy as np

from sklearn.metrics import (
    roc_curve,
    auc
)

import matplotlib.pyplot as plt

RESULT_DIR = "results"

labels = np.load(
    os.path.join(
        RESULT_DIR,
        "test_labels.npy"
    )
)

probs = np.load(
    os.path.join(
        RESULT_DIR,
        "test_probs.npy"
    )
)

fpr,tpr,_ = roc_curve(
    labels,
    probs
)

roc_auc = auc(
    fpr,
    tpr
)

plt.figure(figsize=(6,6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC={roc_auc:.4f}"
)

plt.plot(
    [0,1],
    [0,1],
    "--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "roc_curve.png"
    )
)

plt.show()