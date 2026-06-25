import os
import sys

from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

if PROJECT_ROOT not in sys.path:

    sys.path.insert(
        0,
        PROJECT_ROOT
    )

from datasets.harup_dataset import NpyTimeSeriesDataset

dataset = NpyTimeSeriesDataset(
    "processed/X_train.npy",
    "processed/y_train.npy"
)

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True
)

for x, y in loader:

    print("x:", x.shape)
    print("y:", y.shape)

    break
