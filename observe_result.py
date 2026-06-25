import numpy as np

result = np.load(
    "results/experiment_result.npy",
    allow_pickle=True
).item()

print(result)