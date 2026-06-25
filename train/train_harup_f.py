import os
import sys
import numpy as np
import torch
import torch.nn as nn

import random

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

if PROJECT_ROOT not in sys.path:

    sys.path.insert(
        0,
        PROJECT_ROOT
    )

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    recall_score,
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)


from torch.utils.data import DataLoader

from datasets.harup_dataset import NpyTimeSeriesDataset
from networks.cnn_bilstm_attention import FallDetector


# device
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(device)


# 绝对路径
BASE_DIR = PROJECT_ROOT

BASE = os.path.join(
    BASE_DIR,
    "processed"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

RESULT_DIR = os.path.join(
    BASE_DIR,
    "results"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

#读取数据集
train_dataset = NpyTimeSeriesDataset(
    os.path.join(BASE,"X_train.npy"),
    os.path.join(BASE,"y_train.npy")
)

val_dataset = NpyTimeSeriesDataset(
    os.path.join(BASE,"X_val.npy"),
    os.path.join(BASE,"y_val.npy")
)

test_dataset = NpyTimeSeriesDataset(
    os.path.join(BASE,"X_test.npy"),
    os.path.join(BASE,"y_test.npy")
)


# =====================================
# DataLoader
# =====================================

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

print("Train Batches:", len(train_loader))
print("Val Batches:", len(val_loader))
print("Test Batches:", len(test_loader))
# 失衡验证
y_train = np.load(
    os.path.join(BASE,"y_train.npy")
)
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

print(weights)


# 模型
model = FallDetector().to(device)


# Loss
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(
        weights,
        dtype=torch.float32
    ).to(device)
)

#Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
)

#Train函数
def train_one_epoch():

    model.train()

    total_loss = 0

    for x,y in train_loader:

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        pred = model(x)

        loss = criterion(
            pred,
            y
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


#Validation
def evaluate(loader):

    model.eval()

    preds = []
    labels = []

    with torch.no_grad():

        for x,y in loader:

            x = x.to(device)

            out = model(x)

            pred = torch.argmax(
                out,
                dim=1
            )

            preds.extend(
                pred.cpu().numpy()
            )

            labels.extend(
                y.numpy()
            )

    acc = accuracy_score(
        labels,
        preds
    )

    return acc


def evaluate_detail(loader):

    model.eval()

    preds = []
    labels = []

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)

            out = model(x)

            pred = torch.argmax(
                out,
                dim=1
            )

            preds.extend(
                pred.cpu().numpy()
            )

            labels.extend(
                y.numpy()
            )

    return labels, preds


def evaluate_auc(loader):

    model.eval()

    probs = []
    labels = []

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)

            out = model(x)

            prob = torch.softmax(
                out,
                dim=1
            )[:, 1]

            probs.extend(
                prob.cpu().numpy()
            )

            labels.extend(
                y.numpy()
            )

    auc = roc_auc_score(
        labels,
        probs
    )

    return auc

def evaluate_recall(loader):

    model.eval()

    preds = []
    labels = []

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)

            out = model(x)

            pred = torch.argmax(
                out,
                dim=1
            )

            preds.extend(
                pred.cpu().numpy()
            )

            labels.extend(
                y.numpy()
            )

    recall = recall_score(
        labels,
        preds,
        pos_label=1
    )

    return recall

def evaluate_probability(loader):

    model.eval()

    probs = []
    labels = []

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)

            out = model(x)

            prob = torch.softmax(
                out,
                dim=1
            )[:,1]

            probs.extend(
                prob.cpu().numpy()
            )

            labels.extend(
                y.numpy()
            )

    return labels, probs


#Early Stopping
best_acc = 0
best_recall = 0

patience = 10
counter = 0


train_losses = []
val_accs = []
val_recalls = []

print("Train Samples:", len(train_dataset))
print("Val Samples:", len(val_dataset))
print("Test Samples:", len(test_dataset))


#主训练循环
EPOCHS = 50

for epoch in range(EPOCHS):

    train_loss = train_one_epoch()

    val_acc = evaluate(
        val_loader
    )

    val_recall = evaluate_recall(
        val_loader
    )

    scheduler.step(val_recall)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss={train_loss:.4f} "
        f"ValAcc={val_acc:.4f} "
        f"ValRecall={val_recall:.4f} "
        f"LR={current_lr:.6f}"
    )

    train_losses.append(train_loss)

    val_accs.append(val_acc)

    val_recalls.append(val_recall)

    # if val_acc > best_acc:
    #
    #     best_acc = val_acc

    if (
            val_recall > best_recall
    ) or (
            val_recall == best_recall
            and val_acc > best_acc
    ):

        best_recall = val_recall
        best_acc = val_acc

        counter = 0

        checkpoint = {

            "epoch": epoch,

            "seed": SEED,

            "class_weights": weights,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "best_acc":
                best_acc,

            "best_recall":
                best_recall
        }

        torch.save(
            checkpoint,
            os.path.join(
                MODEL_DIR,
                "harup_pretrain.pth"
            )
        )

        print("Best Model Saved")

    else:

        counter += 1

    if counter >= patience:

        print("Early Stopping")

        break


# =====================================
# Load Best Model
# =====================================

checkpoint = torch.load(
    os.path.join(
        MODEL_DIR,
        "harup_pretrain.pth"
    ),
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

# =====================================
# Test Accuracy
# =====================================

test_acc = evaluate(
    test_loader
)

# =====================================
# Detail Metrics
# =====================================

labels, preds = evaluate_detail(
    test_loader
)

fall_recall = recall_score(
    labels,
    preds,
    pos_label=1
)

cm = confusion_matrix(
    labels,
    preds
)

report = classification_report(
    labels,
    preds,
    target_names=[
        "Non-Fall",
        "Fall"
    ],
    digits=4
)

auc = evaluate_auc(
    test_loader
)

labels_prob, probs = evaluate_probability(
    test_loader
)

# =====================================
# Save Curve
# =====================================

np.save(
    os.path.join(
        RESULT_DIR,
        "train_losses.npy"
    ),
    np.array(train_losses)
)

np.save(
    os.path.join(
        RESULT_DIR,
        "val_accs.npy"
    ),
    np.array(val_accs)
)

np.save(
    os.path.join(
        RESULT_DIR,
        "val_recalls.npy"
    ),
    np.array(val_recalls)
)

# =====================================
# Save ROC Data
# =====================================

np.save(
    os.path.join(
        RESULT_DIR,
        "test_probs.npy"
    ),
    np.array(probs)
)

np.save(
    os.path.join(
        RESULT_DIR,
        "test_labels.npy"
    ),
    np.array(labels_prob)
)

# =====================================
# Save Experiment Result
# =====================================

result_dict = {

    "seed": SEED,

    "best_acc": best_acc,

    "best_recall": best_recall,

    "test_acc": test_acc,

    "test_auc": auc,

    "final_fall_recall": fall_recall,

    "class_weights": weights
}

# 保存npy
np.save(
    os.path.join(
        RESULT_DIR,
        "experiment_result.npy"
    ),
    result_dict
)

# 保存csv
import pandas as pd

df_result = pd.DataFrame([result_dict])

df_result.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_result.csv"
    ),
    index=False
)

#打印
print(report)

print(cm)

print(auc)
