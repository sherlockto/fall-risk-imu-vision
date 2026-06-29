import os
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

CSV_PATH = os.path.join(
    BASE_DIR,
    "data",
    "CompleteDataSet.csv"
)

SAVE_DIR = os.path.join(
    BASE_DIR,
    "artifacts",
    "processed",
    "harup"
)

WINDOW_SIZE = 128
STEP_SIZE = 64
SEED = 42

os.makedirs(
    SAVE_DIR,
    exist_ok=True
)

print("=" * 60)
print("Loading HAR-UP")
print("=" * 60)

df = pd.read_csv(
    CSV_PATH,
    low_memory=False
)

print("Original Shape:", df.shape)

# The first row contains units instead of samples.
df = df.iloc[1:].reset_index(drop=True)

print("After Remove Unit Row:", df.shape)

df["Tag"] = pd.to_numeric(
    df["Tag"],
    errors="coerce"
)

df = df[df["Tag"] != 20]

print("After Remove Tag20:", df.shape)

belt_cols = [
    "BeltAccelerometer",
    "Unnamed: 16",
    "Unnamed: 17",
    "BeltAngularVelocity",
    "Unnamed: 19",
    "Unnamed: 20"
]

for col in belt_cols:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

for col in ["Subject", "Activity", "Trial"]:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna()

print("After DropNA:", df.shape)

groups = []

for group_key, group_df in df.groupby(
        ["Subject", "Activity", "Trial"]
):

    data = group_df[
        belt_cols
    ].values.astype(np.float32)

    activity = int(
        group_df["Activity"].iloc[0]
    )

    label = 1 if activity <= 5 else 0

    if len(data) < WINDOW_SIZE:
        continue

    X_group = []

    for start in range(
            0,
            len(data) - WINDOW_SIZE + 1,
            STEP_SIZE
    ):

        end = start + WINDOW_SIZE

        X_group.append(
            data[start:end]
        )

    groups.append(
        {
            "key": group_key,
            "label": label,
            "X": np.array(
                X_group,
                dtype=np.float32
            )
        }
    )

labels = np.array(
    [
        group["label"]
        for group in groups
    ],
    dtype=np.int64
)

group_indices = np.arange(
    len(groups)
)

train_idx, temp_idx = train_test_split(
    group_indices,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

temp_labels = labels[temp_idx]

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_labels
)


def collect_windows(indices):

    X_parts = []
    Y_parts = []

    for idx in indices:

        group = groups[idx]
        X_group = group["X"]

        X_parts.append(X_group)

        Y_parts.append(
            np.full(
                len(X_group),
                group["label"],
                dtype=np.int64
            )
        )

    X = np.concatenate(
        X_parts,
        axis=0
    )

    Y = np.concatenate(
        Y_parts,
        axis=0
    )

    return X, Y


X_train, y_train = collect_windows(train_idx)
X_val, y_val = collect_windows(val_idx)
X_test, y_test = collect_windows(test_idx)

scaler = StandardScaler()

scaler.fit(
    X_train.reshape(
        -1,
        len(belt_cols)
    )
)

joblib.dump(
    scaler,
    os.path.join(
        SAVE_DIR,
        "harup_scaler.pkl"
    )
)


def normalize(X):

    shape = X.shape

    X = X.reshape(
        -1,
        len(belt_cols)
    )

    X = scaler.transform(X)

    return X.reshape(shape)


X_train = normalize(X_train)
X_val = normalize(X_val)
X_test = normalize(X_test)

np.save(
    os.path.join(
        SAVE_DIR,
        "X_train.npy"
    ),
    X_train
)

np.save(
    os.path.join(
        SAVE_DIR,
        "y_train.npy"
    ),
    y_train
)

np.save(
    os.path.join(
        SAVE_DIR,
        "X_val.npy"
    ),
    X_val
)

np.save(
    os.path.join(
        SAVE_DIR,
        "y_val.npy"
    ),
    y_val
)

np.save(
    os.path.join(
        SAVE_DIR,
        "X_test.npy"
    ),
    X_test
)

np.save(
    os.path.join(
        SAVE_DIR,
        "y_test.npy"
    ),
    y_test
)

# Legacy aggregate files for older scripts.
np.save(
    os.path.join(
        SAVE_DIR,
        "harup_X.npy"
    ),
    np.concatenate(
        [X_train, X_val, X_test],
        axis=0
    )
)

np.save(
    os.path.join(
        SAVE_DIR,
        "harup_Y.npy"
    ),
    np.concatenate(
        [y_train, y_val, y_test],
        axis=0
    )
)

print("\n" + "=" * 60)
print("Finished")
print("=" * 60)

print("Group Number:", len(groups))

print("\nTrain:")
print(X_train.shape)
print(Counter(y_train))

print("\nVal:")
print(X_val.shape)
print(Counter(y_val))

print("\nTest:")
print(X_test.shape)
print(Counter(y_test))

print("\nSaved To:")
print(SAVE_DIR)
