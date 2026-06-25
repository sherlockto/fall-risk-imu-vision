import torch

from networks.cnn_bilstm_attention import FallDetector

model = FallDetector()

x = torch.randn(
    64,
    128,
    6
)

y = model(x)

print("Input:")
print(x.shape)

print()

print("Output:")
print(y.shape)