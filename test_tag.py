from collections import Counter
import pandas as pd

df = pd.read_csv(
    "data/CompleteDataSet.csv",
    low_memory=False
)

df = df.dropna(subset=["Tag"])

df["Tag"] = df["Tag"].astype(int)

counter = Counter()

for _, g in df.groupby(
        ["Subject","Activity","Trial"]):

    tags = g["Tag"].tolist()

    seq = [tags[0]]

    for t in tags[1:]:
        if t != seq[-1]:
            seq.append(t)

    for i in range(len(seq)-1):
        counter[(seq[i], seq[i+1])] += 1

for (a,b), cnt in counter.most_common(30):
    print(f"{a} -> {b}: {cnt}")