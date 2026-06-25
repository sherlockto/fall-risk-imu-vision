import numpy as np

X_train = np.load(
    "processed_sisfall/X_train.npy"
)

print(X_train.shape)

print("Mean:")
print(X_train.mean())

print("Std:")
print(X_train.std())
