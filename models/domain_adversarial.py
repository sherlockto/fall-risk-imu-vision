import torch
import torch.nn as nn
from torch.autograd import Function

from models.cnn_bilstm_attention import FallDetector


class GradientReversalFunction(Function):
    """Autograd function used by DANN to reverse domain-classifier gradients."""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):

    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x, alpha=None):
        if alpha is None:
            alpha = self.alpha

        return GradientReversalFunction.apply(x, alpha)


class DomainClassifier(nn.Module):
    """Small classifier that predicts dataset source from shared features."""

    def __init__(
            self,
            input_dim=128,
            hidden_dim=64,
            num_domains=2
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim
            ),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(
                hidden_dim,
                num_domains
            )
        )

    def forward(self, features):
        return self.net(features)


class DomainAdversarialFallDetector(nn.Module):
    """Fall detector with an auxiliary adversarial source classifier."""

    def __init__(
            self,
            num_domains=2,
            grl_alpha=1.0
    ):
        super().__init__()
        self.fall_detector = FallDetector()
        self.grl = GradientReversalLayer(
            alpha=grl_alpha
        )
        self.domain_classifier = DomainClassifier(
            num_domains=num_domains
        )

    def extract_features(self, x):
        return self.fall_detector.extract_features(x)

    def forward(self, x, grl_alpha=None):
        features = self.extract_features(x)
        fall_logits = self.fall_detector.classifier(features)
        domain_logits = self.domain_classifier(
            self.grl(
                features,
                grl_alpha
            )
        )

        return fall_logits, domain_logits
