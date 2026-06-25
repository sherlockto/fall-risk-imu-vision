import torch
import torch.nn as nn

from networks.attention import Attention


class FallDetector(nn.Module):

    def __init__(self):

        super().__init__()

        # CNN
        self.cnn = nn.Sequential(

            nn.Conv1d(
                in_channels=6,
                out_channels=32,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(32),

            nn.ReLU(),

            nn.MaxPool1d(2),

            nn.Conv1d(
                32,
                64,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(64),

            nn.ReLU(),

            nn.MaxPool1d(2)
        )

        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        self.attention = Attention(
            hidden_dim=64
        )

        self.classifier = nn.Sequential(

            nn.Linear(
                128,
                64
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                64,
                2
            )
        )

    def forward(self, x):

        # x
        # (B,128,6)

        x = x.permute(
            0,
            2,
            1
        )

        # (B,6,128)

        x = self.cnn(x)

        # (B,64,32)

        x = x.permute(
            0,
            2,
            1
        )

        # (B,32,64)

        x, _ = self.lstm(x)

        # (B,32,128)

        x = self.attention(x)

        # (B,128)

        out = self.classifier(x)

        return out