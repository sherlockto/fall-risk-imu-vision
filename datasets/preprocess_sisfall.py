import os
import joblib
import numpy as np

from collections import Counter
from sklearn.preprocessing import StandardScaler

# =====================================================
# Config
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_ROOT = os.path.join(
    BASE_DIR,
    "data",
    "SisFall"
)

SAVE_DIR = os.path.join(
    BASE_DIR,
    "artifacts",
    "processed",
    "sisfall"
)

WINDOW_SIZE = 128
STEP_SIZE = 64

os.makedirs(
    SAVE_DIR,
    exist_ok=True
)

print("DATA_ROOT =", DATA_ROOT)
print("SAVE_DIR  =", SAVE_DIR)

# =====================================================
# Subject Split
# =====================================================

TRAIN_SUBJECTS = [
    f"SA{i:02d}"
    for i in range(1, 19)
]

VAL_SUBJECTS = [
    "SA19",
    "SA20",
    "SA21"
]

TEST_SUBJECTS = [
    "SA22",
    "SA23"
]

# =====================================================
# Label
# =====================================================

def get_label(filename):

    action = filename.split("_")[0]

    if action.startswith("F"):
        return 1

    return 0

# =====================================================
# Load SisFall txt
# =====================================================

def load_txt(filepath):

    rows = []

    with open(
        filepath,
        "r"
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            line = line.replace(
                ";",
                ""
            )

            values = [
                float(x)
                for x in line.split(",")
            ]

            rows.append(values)

    data = np.array(
        rows,
        dtype=np.float32
    )

    return data

# =====================================================
# Window
# =====================================================

def create_windows(
        data,
        label
):

    X = []
    Y = []

    if len(data) < WINDOW_SIZE:
        return X, Y

    for start in range(
            0,
            len(data)-WINDOW_SIZE+1,
            STEP_SIZE
    ):

        end = start + WINDOW_SIZE

        window = data[
            start:end
        ]

        X.append(window)

        Y.append(label)

    return X, Y

# =====================================================
# Process Subject
# =====================================================

def process_subjects(
        subject_list
):

    X_all = []
    Y_all = []

    for subject in subject_list:

        subject_dir = os.path.join(
            DATA_ROOT,
            subject
        )

        print(
            f"Processing {subject}"
        )

        for file in os.listdir(
                subject_dir
        ):

            if not file.endswith(
                    ".txt"
            ):
                continue

            path = os.path.join(
                subject_dir,
                file
            )

            label = get_label(
                file
            )

            data = load_txt(
                path
            )

            # -----------------
            # First 6 columns
            # -----------------

            data = data[:, :6]

            # -----------------
            # Downsample
            # 200Hz -> 100Hz
            # -----------------

            data = data[::2]

            X, Y = create_windows(
                data,
                label
            )

            X_all.extend(X)
            Y_all.extend(Y)

    X_all = np.array(
        X_all,
        dtype=np.float32
    )

    Y_all = np.array(
        Y_all,
        dtype=np.int64
    )

    return X_all, Y_all

# =====================================================
# Main
# =====================================================

print("=" * 60)
print("Processing SisFall")
print("=" * 60)

# -----------------------------
# Train
# -----------------------------

X_train, y_train = process_subjects(
    TRAIN_SUBJECTS
)

# -----------------------------
# Val
# -----------------------------

X_val, y_val = process_subjects(
    VAL_SUBJECTS
)

# -----------------------------
# Test
# -----------------------------

X_test, y_test = process_subjects(
    TEST_SUBJECTS
)

# =====================================================
# StandardScaler
# Fit only on Train
# =====================================================

print("\nFitting Scaler...")

scaler = StandardScaler()

train_2d = X_train.reshape(
    -1,
    6
)

scaler.fit(
    train_2d
)

joblib.dump(
    scaler,
    os.path.join(
        SAVE_DIR,
        "sisfall_scaler.pkl"
    )
)

# =====================================================
# Transform
# =====================================================

def normalize(X):

    shape = X.shape

    X = X.reshape(
        -1,
        6
    )

    X = scaler.transform(X)

    X = X.reshape(shape)

    return X

X_train = normalize(
    X_train
)

X_val = normalize(
    X_val
)

X_test = normalize(
    X_test
)

# =====================================================
# Save
# =====================================================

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

# =====================================================
# Statistics
# =====================================================

print("\n" + "=" * 60)
print("Finished")
print("=" * 60)

print("\nTrain:")
print(X_train.shape)

print("\nVal:")
print(X_val.shape)

print("\nTest:")
print(X_test.shape)

print("\nTrain Distribution:")
print(
    Counter(y_train)
)

print("\nVal Distribution:")
print(
    Counter(y_val)
)

print("\nTest Distribution:")
print(
    Counter(y_test)
)

print("\nSaved To:")
print(SAVE_DIR)
