import torch
import torch.nn as nn


class Attention(nn.Module):

    def __init__(self, hidden_dim):

        super().__init__()

        self.attn = nn.Linear(
            hidden_dim * 2,
            1
        )

    def forward(self, x):

        # x:
        # (batch, seq_len, hidden*2)

        score = self.attn(x)

        weight = torch.softmax(
            score,
            dim=1
        )

        context = torch.sum(
            weight * x,
            dim=1
        )

        return context