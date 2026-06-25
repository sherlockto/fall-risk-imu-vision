from datasets.harup_dataset import NpyTimeSeriesDataset

dataset = NpyTimeSeriesDataset(
    "processed/X_train.npy",
    "processed/y_train.npy"
)

print("Dataset Size:")
print(len(dataset))

x, y = dataset[0]

print()

print("Sample Shape:")
print(x.shape)

print("Label:")
print(y)
