"""Model components for FallProject."""

from models.cnn_bilstm_attention import FallDetector
from models.domain_adversarial import DomainAdversarialFallDetector

__all__ = [
    "DomainAdversarialFallDetector",
    "FallDetector",
]
