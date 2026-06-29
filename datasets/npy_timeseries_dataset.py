import numpy as np
import torch

from torch.utils.data import Dataset


class NpyTimeSeriesDataset(Dataset):
    """Load preprocessed NumPy IMU windows and binary labels."""

    def __init__(
            self,
            x_path,
            y_path
    ):

        self.X = np.load(x_path)
        self.Y = np.load(y_path)

    def __len__(self):

        return len(self.X)

    def __getitem__(self, idx):

        x = torch.tensor(
            self.X[idx],
            dtype=torch.float32
        )

        y = torch.tensor(
            self.Y[idx],
            dtype=torch.long
        )

        return x, y


HARUPDataset = NpyTimeSeriesDataset
