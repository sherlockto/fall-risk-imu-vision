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

from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import roc_curve

import pandas as pd
import json

from torch.utils.data import DataLoader

from datasets.harup_dataset import NpyTimeSeriesDataset
from networks.cnn_bilstm_attention import FallDetector
from multiprocessing import freeze_support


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
    "processed_sisfall"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

RESULT_DIR = os.path.join(
    BASE_DIR,
    "results_sisfall"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "sisfall_cnn_bilstm_attention_best_model.pth"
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
    batch_size=256,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=256,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=256,
    shuffle=False,
    num_workers=0,
    pin_memory=True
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

class_weights = torch.tensor(
    weights,
    dtype=torch.float32
).to(device)


# 模型
model = FallDetector().to(device)


# Loss

criterion = nn.CrossEntropyLoss(
    weight=class_weights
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

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0
        )

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


#Validation
def evaluate_all(loader):

    model.eval()

    preds = []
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

            pred = torch.argmax(
                out,
                dim=1
            )

            probs.extend(
                prob.cpu().numpy()
            )

            preds.extend(
                pred.cpu().numpy()
            )

            labels.extend(
                y.cpu().numpy()
            )

    acc = accuracy_score(
        labels,
        preds
    )

    recall = recall_score(
        labels,
        preds
    )

    precision = precision_score(
        labels,
        preds,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        preds
    )

    auc = roc_auc_score(
        labels,
        probs
    )

    cm = confusion_matrix(
        labels,
        preds
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    return (
        acc,
        recall,
        auc,
        precision,
        f1,
        specificity
    )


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
                y.cpu().numpy()
            )

    return labels, preds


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
                y.cpu().numpy()
            )

    return labels, probs


def get_confusion_items(loader):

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
                y.cpu().numpy()
            )

    cm = confusion_matrix(
        labels,
        preds
    )

    tn, fp, fn, tp = cm.ravel()

    return cm,tn, fp, fn, tp


#Early Stopping
best_recall = 0
best_f1 = 0
best_auc = 0
best_acc = 0
best_precision = 0

best_epoch = 0

patience = 10
counter = 0


train_losses = []

val_accs = []

val_recalls = []

val_aucs = []

val_precisions = []

val_f1s = []

val_specificities = []

print("Train Samples:", len(train_dataset))
print("Val Samples:", len(val_dataset))
print("Test Samples:", len(test_dataset))

if __name__ == "__main__":

    freeze_support()

    #主训练循环
    EPOCHS = 50

    for epoch in range(EPOCHS):

        train_loss = train_one_epoch()

        (val_acc,val_recall,val_auc,val_precision,val_f1,val_specificity) = evaluate_all(
            val_loader
        )

        val_cm, val_tn, val_fp, val_fn, val_tp = get_confusion_items(
            val_loader
        )

        scheduler.step(val_recall)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss={train_loss:.4f} "
            f"ValAcc={val_acc:.4f} "
            f"ValRecall={val_recall:.4f} "
            f"ValSpecificity={val_specificity:.4f} "
            f"ValPrecision={val_precision:.4f} "
            f"ValF1={val_f1:.4f} "
            f"ValAUC={val_auc:.4f} "
            f"LR={current_lr:.6f}"
        )

        train_losses.append(train_loss)

        val_accs.append(val_acc)

        val_recalls.append(val_recall)

        val_aucs.append(val_auc)

        val_precisions.append(val_precision)

        val_f1s.append(val_f1)

        val_specificities.append(val_specificity)

        EPS = 1e-4

        if (
                val_recall > best_recall + EPS
        ) or (
                abs(val_recall - best_recall) < EPS
                and val_f1 > best_f1 + EPS
        ) or (
                abs(val_recall - best_recall) < EPS
                and abs(val_f1 - best_f1) < EPS
                and val_auc > best_auc + EPS
        ):

            best_recall = val_recall
            best_f1 = val_f1
            best_auc = val_auc
            best_acc = val_acc
            best_precision = val_precision
            best_specificity = val_specificity
            best_epoch = epoch + 1

            counter = 0

            checkpoint = {

                "best_epoch": best_epoch,

                "seed": SEED,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "best_acc":
                    best_acc,

                "best_recall":
                    best_recall,

                "best_precision":
                    best_precision,

                "best_specificity":
                    best_specificity,

                "best_f1":
                    best_f1,

                "best_auc":
                    best_auc,

                "best_cm":
                    val_cm.astype(int).tolist(),

                "best_tp":
                    int(val_tp),

                "best_tn":
                    int(val_tn),

                "best_fp":
                    int(val_fp),

                "best_fn":
                    int(val_fn),
            }

            torch.save(
                checkpoint,
                MODEL_PATH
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
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    print()

    print("Best Validation Result")

    print(
        f"Epoch  : {checkpoint['best_epoch']}"
    )

    print(
        f"ACC    : {checkpoint['best_acc']:.4f}"
    )

    print(
        f"Recall : {checkpoint['best_recall']:.4f}"
    )

    print(
        f"Precision   : {checkpoint['best_precision']:.4f}"
    )

    print(
        f"Specificity : {checkpoint['best_specificity']:.4f}"
    )

    print(
        f"F1          : {checkpoint['best_f1']:.4f}"
    )

    print(
        f"AUC         : {checkpoint['best_auc']:.4f}"
    )

    print(
        f"TP         : {checkpoint['best_tp']}"
    )

    print(
        f"TN         : {checkpoint['best_tn']}"
    )

    print(
        f"FP         : {checkpoint['best_fp']}"
    )

    print(
        f"FN         : {checkpoint['best_fn']}"
    )

    print("Validation Confusion Matrix")

    print(
        np.array(
            checkpoint["best_cm"]
        )
    )

    print()

    # =====================================
    # Test
    # =====================================

    (test_acc,test_recall,auc,test_precision,test_f1,test_specificity) = evaluate_all(
        test_loader
    )

    labels, preds = evaluate_detail(
        test_loader
    )

    labels_prob, probs = evaluate_probability(
        test_loader
    )

    # =====================================
    # Detail Metrics
    # =====================================

    cm = confusion_matrix(
        labels,
        preds
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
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

    report_dict = classification_report(
        labels,
        preds,
        target_names=["Non-Fall", "Fall"],
        output_dict=True
    )

    pd.DataFrame(report_dict).transpose().to_csv(
        os.path.join(
            RESULT_DIR,
            "classification_report.csv"
        )
    )

    with open(
        os.path.join(
            RESULT_DIR,
            "classification_report.txt"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        f.write(report)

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

    np.save(
        os.path.join(
            RESULT_DIR,
            "val_aucs.npy"
        ),
        np.array(val_aucs)
    )

    np.save(
        os.path.join(
            RESULT_DIR,
            "val_precisions.npy"
        ),
        np.array(val_precisions)
    )

    np.save(
        os.path.join(
            RESULT_DIR,
            "val_f1s.npy"
        ),
        np.array(val_f1s)
    )

    np.save(
        os.path.join(
            RESULT_DIR,
            "val_specificities.npy"
        ),
        np.array(val_specificities)
    )

    history_df = pd.DataFrame({

        "epoch":
            range(
                1,
                len(train_losses) + 1
            ),

        "train_loss":
            train_losses,

        "val_acc":
            val_accs,

        "val_recall":
            val_recalls,

        "val_specificity":
            val_specificities,

        "val_precision":
            val_precisions,

        "val_f1":
            val_f1s,

        "val_auc":
            val_aucs
    })

    history_df.to_csv(

        os.path.join(
            RESULT_DIR,
            "training_history.csv"
        ),

        index=False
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

    fpr, tpr, thresholds = roc_curve(
        labels_prob,
        probs
    )

    np.save(
        os.path.join(
            RESULT_DIR,
            "roc_fpr.npy"
        ),
        fpr
    )

    np.save(
        os.path.join(
            RESULT_DIR,
            "roc_tpr.npy"
        ),
        tpr
    )

    np.save(
        os.path.join(
            RESULT_DIR,
            "roc_thresholds.npy"
        ),
        thresholds
    )

    # =====================================
    # Save Confusion Matrix
    # =====================================

    np.save(
        os.path.join(
            RESULT_DIR,
            "confusion_matrix.npy"
        ),
        cm
    )

    pd.DataFrame(
        cm,
        index=["Non-Fall", "Fall"],
        columns=["Pred_NonFall", "Pred_Fall"]
    ).to_csv(
        os.path.join(
            RESULT_DIR,
            "confusion_matrix.csv"
        )
    )

    best_val_cm = np.array(
        checkpoint["best_cm"]
    )

    np.save(
        os.path.join(
            RESULT_DIR,
            "best_val_confusion_matrix.npy"
        ),
        best_val_cm
    )

    pd.DataFrame(
        best_val_cm,
        index=["Non-Fall", "Fall"],
        columns=["Pred_NonFall", "Pred_Fall"]
    ).to_csv(
        os.path.join(
            RESULT_DIR,
            "best_val_confusion_matrix.csv"
        )
    )

    # =====================================
    # Save Experiment Result
    # =====================================

    result_dict = {

        "dataset": "SisFall",

        "model": "CNN-BiLSTM-Attention",

        "window_size": 128,

        "step_size": 64,

        "batch_size": 256,

        "seed": SEED,

        "best_epoch":
            checkpoint["best_epoch"],

        "best_acc":
            checkpoint["best_acc"],

        "best_recall":
            checkpoint["best_recall"],

        "best_precision":
            checkpoint["best_precision"],

        "best_f1":
            checkpoint["best_f1"],

        "best_auc":
            checkpoint["best_auc"],

        "test_acc":
            test_acc,

        "test_recall":
            test_recall,

        "test_precision":
            test_precision,

        "test_specificity":
            test_specificity,

        "test_f1":
            test_f1,

        "test_auc":
            auc,

        "TP":
            int(tp),

        "TN":
            int(tn),

        "FP":
            int(fp),

        "FN":
            int(fn),

        "val_acc":
            checkpoint["best_acc"],

        "val_recall":
            checkpoint["best_recall"],

        "val_precision":
            checkpoint["best_precision"],

        "val_specificity":
            checkpoint["best_specificity"],

        "val_f1":
            checkpoint["best_f1"],

        "val_auc":
            checkpoint["best_auc"],

        "val_tp":
            checkpoint["best_tp"],

        "val_tn":
            checkpoint["best_tn"],

        "val_fp":
            checkpoint["best_fp"],

        "val_fn":
            checkpoint["best_fn"],

        "val_cm":
            checkpoint["best_cm"]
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



    config = {

        "dataset":"SisFall",

        "window_size":128,

        "step_size":64,

        "batch_size":256,

        "learning_rate":1e-3,

        "max_epochs":50,

        "early_stopping_patience":10,

        "optimizer":"Adam",

        "loss":"Weighted CrossEntropy",

        "class_weights":
            weights.tolist(),

        "seed":42
    }

    with open(
            os.path.join(
                RESULT_DIR,
                "config.json"
            ),
            "w",
            encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )

    with open(
            os.path.join(
                RESULT_DIR,
                "best_model_metrics.json"
            ),
            "w",
            encoding="utf-8"
    ) as f:

        json.dump(
            {
                "best_epoch": checkpoint["best_epoch"],
                "acc": checkpoint["best_acc"],
                "recall": checkpoint["best_recall"],
                "precision": checkpoint["best_precision"],
                "specificity": checkpoint["best_specificity"],
                "f1": checkpoint["best_f1"],
                "auc": checkpoint["best_auc"],
                "tp": checkpoint["best_tp"],
                "tn": checkpoint["best_tn"],
                "fp": checkpoint["best_fp"],
                "fn": checkpoint["best_fn"],
                "cm": checkpoint["best_cm"]
            },
            f,
            indent=4
        )
