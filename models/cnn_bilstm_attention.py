import torch
import torch.nn as nn

from models.attention import Attention


class FallDetector(nn.Module):
    """CNN-BiLSTM-Attention binary fall detector for 6-axis IMU windows.

    Input shape:
        (batch, 128, 6)

    Feature shape after attention pooling:
        (batch, 128)
    """

    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=6,
                out_channels=32,
                kernel_size=5,
                padding=2,
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )

        self.attention = Attention(
            hidden_dim=64
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                128,
                64,
            ),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(
                64,
                2,
            ),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return attention-pooled IMU features."""

        x = x.permute(
            0,
            2,
            1,
        )
        x = self.cnn(x)
        x = x.permute(
            0,
            2,
            1,
        )
        x, _ = self.lstm(x)

        return self.attention(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)

        return self.classifier(features)
