import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

# ==================================================
# 1. LOAD DATA
# ==================================================
data = pd.read_csv("creditcard.csv")

print("Dataset shape:", data.shape)
print("\nClass distribution:")
print(data["Class"].value_counts())

y = data["Class"].values  # used ONLY for evaluation, never for fitting
fraud_rate = y.mean()
print(f"\nFraud rate: {fraud_rate * 100:.4f}%")

# ==================================================
# 2. PREPROCESSING
# ==================================================
X = data.drop(columns=["Class"]).copy()

# Time is seconds since the first transaction: not a useful fraud signal.
X = X.drop(columns=["Time"])

# Amount is heavily skewed: log transform, then robust scaling.
X["Amount"] = np.log1p(X["Amount"])
X["Amount"] = RobustScaler().fit_transform(X[["Amount"]])

print("\nFeatures used:", X.shape[1])


# ==================================================
# 3. EVALUATION HELPER
# ==================================================
def evaluate(name, scores, y_true, top_k=None):
    """scores: higher = more anomalous."""
    if top_k is None:
        top_k = int(y_true.sum())  # as many alerts as there are frauds

    pr_auc = average_precision_score(y_true, scores)
    roc_auc = roc_auc_score(y_true, scores)

    top_idx = np.argsort(scores)[::-1][:top_k]
    hits = y_true[top_idx].sum()
    precision_at_k = hits / top_k
    recall_at_k = hits / y_true.sum()

    print(f"\n--- {name} ---")
    print(f"PR-AUC:          {pr_auc:.4f}   (random guess = {y_true.mean():.4f})")
    print(f"ROC-AUC:         {roc_auc:.4f}")
    print(f"Precision@{top_k}:  {precision_at_k:.4f}")
    print(f"Recall@{top_k}:     {recall_at_k:.4f}")

    return {
        "Config": name,
        "PR-AUC": pr_auc,
        "ROC-AUC": roc_auc,
        f"Precision@{top_k}": precision_at_k,
        f"Recall@{top_k}": recall_at_k,
    }


# ==================================================
# 4. BASELINE ISOLATION FOREST
# ==================================================
iso = IsolationForest(
    n_estimators=200,
    max_samples=256,          # default subsample size per tree
    contamination=fraud_rate,  # only affects the predict() cutoff, not the scores
    max_features=1.0,
    n_jobs=-1,
    random_state=42,
)

start = time.time()
iso.fit(X)
print(f"\nTraining time: {time.time() - start:.2f} seconds")

# score_samples: lower = more abnormal, so negate it
scores = -iso.score_samples(X)

results = [evaluate("Baseline (200 trees, max_samples=256)", scores, y)]

# ==================================================
# 5. HARD PREDICTIONS AT THE CONTAMINATION CUTOFF
# ==================================================
# predict() returns -1 for anomaly, 1 for normal
preds = (iso.predict(X) == -1).astype(int)

print("\nConfusion matrix (rows = actual, cols = predicted):")
print(confusion_matrix(y, preds))
print(f"Precision: {precision_score(y, preds, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y, preds, zero_division=0):.4f}")
print(f"F1:        {f1_score(y, preds, zero_division=0):.4f}")

# ==================================================
# 6. SIMPLE HYPERPARAMETER COMPARISON
# ==================================================
# Labels are used here only to compare configurations. In a real
# setting you would tune on a held-out labeled validation set.
configs = [
    {"n_estimators": 100, "max_samples": 256},
    {"n_estimators": 300, "max_samples": 256},
    {"n_estimators": 300, "max_samples": 1024},
    {"n_estimators": 300, "max_samples": 4096},
    {"n_estimators": 300, "max_samples": 256, "max_features": 0.5},
]

best_scores, best_pr = scores, results[0]["PR-AUC"]

for cfg in configs:
    model = IsolationForest(
        contamination=fraud_rate, n_jobs=-1, random_state=42, **cfg
    )
    model.fit(X)
    s = -model.score_samples(X)
    label = ", ".join(f"{k}={v}" for k, v in cfg.items())
    res = evaluate(label, s, y)
    results.append(res)
    if res["PR-AUC"] > best_pr:
        best_pr, best_scores = res["PR-AUC"], s

print("\n" + "=" * 60)
print("COMPARISON")
print("=" * 60)
print(pd.DataFrame(results).round(4).to_string(index=False))

# ==================================================
# 7. WHICH FEATURES DRIVE THE ANOMALY SCORE?
# ==================================================
# Isolation Forest has no feature_importances_, so compare how
# the top-scoring points differ from the rest, in standard deviations.
top_n = 500
top_idx = np.argsort(best_scores)[::-1][:top_n]
mask = np.zeros(len(X), dtype=bool)
mask[top_idx] = True

diff = (X[mask].mean() - X[~mask].mean()) / X.std()
diff = diff.reindex(diff.abs().sort_values(ascending=False).index)

print(f"\nTop features separating the {top_n} most anomalous rows from the rest")
print("(difference in means, in standard deviations):")
print(diff.head(10).round(3).to_string())

# ==================================================
# 8. PLOTS
# ==================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# (a) Score distribution
axes[0].hist(best_scores[y == 0], bins=100, alpha=0.6, density=True, label="Legitimate")
axes[0].hist(best_scores[y == 1], bins=50, alpha=0.7, density=True, label="Fraud")
axes[0].set_title("Anomaly score distribution")
axes[0].set_xlabel("Anomaly score (higher = more anomalous)")
axes[0].set_ylabel("Density")
axes[0].legend()

# (b) Precision-recall curve
prec, rec, _ = precision_recall_curve(y, best_scores)
axes[1].plot(rec, prec, label=f"Isolation Forest (AP={best_pr:.3f})")
axes[1].axhline(fraud_rate, color="gray", linestyle="--", label="Random guess")
axes[1].set_title("Precision-Recall curve")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()

# (c) Recall as alert budget grows
order = np.argsort(best_scores)[::-1]
cum_recall = np.cumsum(y[order]) / y.sum()
ks = np.arange(1, len(y) + 1)
axes[2].plot(ks / len(y) * 100, cum_recall * 100)
axes[2].plot([0, 100], [0, 100], color="gray", linestyle="--", label="Random")
axes[2].set_xlim(0, 10)
axes[2].set_ylim(0, 100)
axes[2].set_title("Fraud caught vs. share of transactions flagged")
axes[2].set_xlabel("% of transactions flagged (top scores)")
axes[2].set_ylabel("% of fraud caught")
axes[2].legend()

plt.tight_layout()
plt.savefig("isolation_forest_results.png", dpi=150)
plt.show()