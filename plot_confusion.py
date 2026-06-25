import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.metrics import ConfusionMatrixDisplay

RESULT_DIR = "results"

cm = np.load(
    os.path.join(
        RESULT_DIR,
        "confusion_matrix.npy"
    )
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Non-Fall",
        "Fall"
    ]
)

disp.plot()

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "confusion_matrix.png"
    )
)

plt.show()
