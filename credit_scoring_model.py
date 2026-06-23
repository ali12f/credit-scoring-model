# ============================================================
# TASK 1: CREDIT SCORING MODEL
# CodeAlpha Machine Learning Internship
# ============================================================

# ── STEP 1: Imports ──────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)

import warnings
warnings.filterwarnings("ignore")

# ── STEP 2: Generate Realistic Credit Dataset ────────────────
np.random.seed(42)
n_samples = 5000

X_raw, y = make_classification(
    n_samples=n_samples,
    n_features=10,
    n_informative=7,
    n_redundant=2,
    weights=[0.75, 0.25],
    random_state=42
)

feature_names = [
    "annual_income",
    "age",
    "total_debt",
    "num_credit_lines",
    "payment_history_score",
    "months_employed",
    "num_late_payments",
    "credit_utilization",
    "loan_amount",
    "num_inquiries"
]

df = pd.DataFrame(X_raw, columns=feature_names)
df["default"] = y

# ── STEP 3: Exploratory Data Analysis ────────────────────────
print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"Shape: {df.shape}")
print(f"\nClass Distribution:\n{df['default'].value_counts()}")
print(f"\nDefault Rate: {df['default'].mean():.2%}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print("\nFirst 5 rows:")
print(df.head())

plt.figure(figsize=(6, 4))
df["default"].value_counts().plot(kind="bar", color=["steelblue", "tomato"], edgecolor="black")
plt.title("Class Distribution (0=Good, 1=Default)")
plt.xlabel("Class")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)
plt.show()
print("Saved: class_distribution.png")

plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()
print("Saved: correlation_heatmap.png")

# ── STEP 4: Preprocessing ────────────────────────────────────
X = df.drop("default", axis=1)
y = df["default"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=feature_names)

# ── STEP 5: Feature Engineering ──────────────────────────────
X_scaled["debt_to_income_ratio"] = (
    df["total_debt"].values / (df["annual_income"].values + 1e-9)
)
print("\nFeature Engineering done. New shape:", X_scaled.shape)

# ── STEP 6: Train/Test Split ──────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ── STEP 7: Train 3 Models ────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42)
}

trained_models = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model
    print(f"Trained: {name}")

# ── STEP 8: Evaluate All Models ──────────────────────────────
print("\n" + "=" * 50)
print("MODEL EVALUATION RESULTS")
print("=" * 50)

results = {}
for name, model in trained_models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    results[name] = {"y_pred": y_pred, "y_prob": y_prob, "auc": auc}

    print(f"\n── {name} ──")
    print(f"ROC-AUC Score: {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Good", "Default"]))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Good", "Default"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{name}\nAUC: {res['auc']:.4f}")
plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.show()
print("Saved: confusion_matrices.png")

# ── STEP 9: ROC Curves ───────────────────────────────────────
plt.figure(figsize=(8, 6))
colors = ["steelblue", "darkorange", "green"]
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    plt.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.4f})", color=color, lw=2)

plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Credit Scoring Models")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
plt.show()
print("Saved: roc_curves.png")

# ── STEP 10: Feature Importance ──────────────────────────────
rf_model    = trained_models["Random Forest"]
feat_names  = X_scaled.columns.tolist()
importances = rf_model.feature_importances_
indices     = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 5))
plt.bar(range(len(feat_names)), importances[indices], color="steelblue", edgecolor="black")
plt.xticks(range(len(feat_names)), [feat_names[i] for i in indices], rotation=45, ha="right")
plt.title("Feature Importance — Random Forest")
plt.ylabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print("Saved: feature_importance.png")

print("\n" + "=" * 50)
print("TASK 1 COMPLETE — Credit Scoring Model")
print("=" * 50)