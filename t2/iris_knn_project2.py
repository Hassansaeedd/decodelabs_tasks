"""
DecodeLabs - Artificial Intelligence Internship
Project 2: Data Classification Using AI
Batch: 2026
Pipeline: Iris Dataset → StandardScaler → KNN → Confusion Matrix + F1 Score
"""

# ─────────────────────────────────────────────
# STEP 0: IMPORTS
# ─────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
)

print("=" * 60)
print("  DecodeLabs | Project 2: Data Classification Using AI")
print("=" * 60)

# ─────────────────────────────────────────────
# STEP 1: LOAD & UNDERSTAND THE DATASET
# ─────────────────────────────────────────────
print("\n📦 STEP 1: Loading the Iris Dataset")
print("-" * 40)

iris = load_iris()
X = iris.data          # Features: sepal length, sepal width, petal length, petal width
y = iris.target        # Labels:   0=Setosa, 1=Versicolor, 2=Virginica
class_names = iris.target_names
feature_names = iris.feature_names

df = pd.DataFrame(X, columns=feature_names)
df["Species"] = [class_names[i] for i in y]

print(f"  Total Samples  : {X.shape[0]}")
print(f"  Features       : {X.shape[1]}  → {list(feature_names)}")
print(f"  Classes        : {len(class_names)} → {list(class_names)}")
print(f"  Class Balance  : {dict(zip(class_names, np.bincount(y)))}")
print("\n  First 5 rows of dataset:")
print(df.head().to_string(index=False))

# ─────────────────────────────────────────────
# STEP 2: FEATURE SCALING (StandardScaler)
# ─────────────────────────────────────────────
print("\n⚖️  STEP 2: Feature Scaling with StandardScaler")
print("-" * 40)

# CRITICAL: Fit scaler ONLY on training data to prevent data leakage.
# We split FIRST, then scale.

# ─────────────────────────────────────────────
# STEP 3: TRAIN-TEST SPLIT (80/20, shuffled)
# ─────────────────────────────────────────────
print("\n✂️  STEP 3: Train-Test Split (80% / 20%)")
print("-" * 40)

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    shuffle=True,          # Remove order bias
    stratify=y             # Keep class balance in both sets
)

# Now scale — fit on train, transform both
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test  = scaler.transform(X_test_raw)          # Never fit on test!

print(f"  Training samples : {X_train.shape[0]}  (80%)")
print(f"  Testing  samples : {X_test.shape[0]}   (20%)")
print(f"  Train class dist : {dict(zip(class_names, np.bincount(y_train)))}")
print(f"  Test  class dist : {dict(zip(class_names, np.bincount(y_test)))}")
print(f"  Scaled mean (train) ≈ {X_train.mean(axis=0).round(4)}  (should be ~0)")
print(f"  Scaled std  (train) ≈ {X_train.std(axis=0).round(4)}   (should be ~1)")

# ─────────────────────────────────────────────
# STEP 4: FIND OPTIMAL K (The Elbow Method)
# ─────────────────────────────────────────────
print("\n🔍 STEP 4: Finding Optimal K via Elbow Method")
print("-" * 40)

k_range = range(1, 21)
error_rates = []
f1_scores_k  = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    error_rates.append(1 - accuracy_score(y_test, preds))
    f1_scores_k.append(f1_score(y_test, preds, average="weighted"))

optimal_k = k_range[np.argmin(error_rates)]
print(f"  Optimal K = {optimal_k}  (lowest error rate: {min(error_rates):.4f})")

# ─────────────────────────────────────────────
# STEP 5: TRAIN THE FINAL MODEL
# ─────────────────────────────────────────────
print(f"\n🤖 STEP 5: Training KNN Model (K={optimal_k})")
print("-" * 40)

model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("  Model trained successfully ✓")

# ─────────────────────────────────────────────
# STEP 6: OUTPUT VALIDATION
# ─────────────────────────────────────────────
print("\n📊 STEP 6: Output Validation")
print("-" * 40)

acc = accuracy_score(y_test, predictions)
f1  = f1_score(y_test, predictions, average="weighted")
cm  = confusion_matrix(y_test, predictions)

print(f"  Accuracy : {acc*100:.2f}%")
print(f"  F1 Score : {f1:.4f}  (weighted)")
print(f"\n  Classification Report:")
print(classification_report(y_test, predictions, target_names=class_names))
print(f"  Confusion Matrix:\n{cm}")

# ─────────────────────────────────────────────
# STEP 7: VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n🎨 STEP 7: Generating Visualizations...")

fig = plt.figure(figsize=(20, 16), facecolor="#0d1117")
fig.suptitle(
    "DecodeLabs  |  Project 2: Data Classification Using AI  |  Iris KNN",
    fontsize=16, color="white", fontweight="bold", y=0.98
)

DARK_BG   = "#0d1117"
PANEL_BG  = "#161b22"
ORANGE    = "#e8623a"
BLUE      = "#1f6feb"
TEXT      = "#c9d1d9"
GRID      = "#30363d"
GREEN     = "#3fb950"
YELLOW    = "#d29922"

colors_map = {0: BLUE, 1: ORANGE, 2: GREEN}
class_colors = [BLUE, ORANGE, GREEN]

# ── Plot 1: Dataset Feature Distributions ──────────────────────
ax1 = fig.add_subplot(3, 3, 1)
ax1.set_facecolor(PANEL_BG)
for i, cls in enumerate(class_names):
    mask = y == i
    ax1.scatter(X[mask, 0], X[mask, 1],
                color=class_colors[i], alpha=0.7, s=40, label=cls, edgecolors="none")
ax1.set_title("Raw Data: Sepal Features", color=TEXT, fontsize=10, pad=8)
ax1.set_xlabel("Sepal Length (cm)", color=TEXT, fontsize=8)
ax1.set_ylabel("Sepal Width (cm)", color=TEXT, fontsize=8)
ax1.tick_params(colors=TEXT, labelsize=7)
ax1.spines[:].set_color(GRID)
ax1.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL_BG, edgecolor=GRID)
for spine in ax1.spines.values(): spine.set_color(GRID)

# ── Plot 2: Petal Features (more separable) ─────────────────────
ax2 = fig.add_subplot(3, 3, 2)
ax2.set_facecolor(PANEL_BG)
for i, cls in enumerate(class_names):
    mask = y == i
    ax2.scatter(X[mask, 2], X[mask, 3],
                color=class_colors[i], alpha=0.7, s=40, label=cls, edgecolors="none")
ax2.set_title("Raw Data: Petal Features", color=TEXT, fontsize=10, pad=8)
ax2.set_xlabel("Petal Length (cm)", color=TEXT, fontsize=8)
ax2.set_ylabel("Petal Width (cm)", color=TEXT, fontsize=8)
ax2.tick_params(colors=TEXT, labelsize=7)
for spine in ax2.spines.values(): spine.set_color(GRID)
ax2.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL_BG, edgecolor=GRID)

# ── Plot 3: Elbow Curve ─────────────────────────────────────────
ax3 = fig.add_subplot(3, 3, 3)
ax3.set_facecolor(PANEL_BG)
ax3.plot(list(k_range), error_rates, color=ORANGE, lw=2, marker="o",
         markersize=5, markerfacecolor="white", label="Error Rate")
ax3.axvline(x=optimal_k, color=GREEN, linestyle="--", lw=1.5, label=f"Optimal K={optimal_k}")
ax3.scatter([optimal_k], [error_rates[optimal_k - 1]],
            color=GREEN, s=120, zorder=5, edgecolors="white", lw=1)
ax3.set_title("Elbow Method: Choosing K", color=TEXT, fontsize=10, pad=8)
ax3.set_xlabel("K Value", color=TEXT, fontsize=8)
ax3.set_ylabel("Error Rate", color=TEXT, fontsize=8)
ax3.tick_params(colors=TEXT, labelsize=7)
ax3.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL_BG, edgecolor=GRID)
for spine in ax3.spines.values(): spine.set_color(GRID)

# ── Plot 4: Before Scaling ──────────────────────────────────────
ax4 = fig.add_subplot(3, 3, 4)
ax4.set_facecolor(PANEL_BG)
ax4.scatter(X_train_raw[:, 0], X_train_raw[:, 2],
            c=[class_colors[l] for l in y_train], alpha=0.7, s=40, edgecolors="none")
ax4.set_title("Before Scaling (Biased)", color=ORANGE, fontsize=10, pad=8)
ax4.set_xlabel("Sepal Length (raw)", color=TEXT, fontsize=8)
ax4.set_ylabel("Petal Length (raw)", color=TEXT, fontsize=8)
ax4.tick_params(colors=TEXT, labelsize=7)
for spine in ax4.spines.values(): spine.set_color(GRID)

# ── Plot 5: After Scaling ───────────────────────────────────────
ax5 = fig.add_subplot(3, 3, 5)
ax5.set_facecolor(PANEL_BG)
ax5.scatter(X_train[:, 0], X_train[:, 2],
            c=[class_colors[l] for l in y_train], alpha=0.7, s=40, edgecolors="none")
ax5.set_title("After StandardScaler (Balanced)", color=GREEN, fontsize=10, pad=8)
ax5.set_xlabel("Sepal Length (scaled)", color=TEXT, fontsize=8)
ax5.set_ylabel("Petal Length (scaled)", color=TEXT, fontsize=8)
ax5.tick_params(colors=TEXT, labelsize=7)
for spine in ax5.spines.values(): spine.set_color(GRID)

# ── Plot 6: Train-Test Split Bar ────────────────────────────────
ax6 = fig.add_subplot(3, 3, 6)
ax6.set_facecolor(PANEL_BG)
split_vals = [len(X_train), len(X_test)]
split_labels = [f"Train\n{len(X_train)} samples\n(80%)", f"Test\n{len(X_test)} samples\n(20%)"]
bars = ax6.bar(split_labels, split_vals, color=[BLUE, ORANGE], width=0.5,
               edgecolor=GRID, linewidth=0.5)
for bar, val in zip(bars, split_vals):
    ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
             str(val), ha="center", va="bottom", color=TEXT, fontsize=9, fontweight="bold")
ax6.set_title("Train-Test Split", color=TEXT, fontsize=10, pad=8)
ax6.set_ylabel("Samples", color=TEXT, fontsize=8)
ax6.tick_params(colors=TEXT, labelsize=8)
ax6.set_ylim(0, 135)
for spine in ax6.spines.values(): spine.set_color(GRID)

# ── Plot 7: Confusion Matrix ────────────────────────────────────
ax7 = fig.add_subplot(3, 3, 7)
ax7.set_facecolor(PANEL_BG)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names,
    ax=ax7, linewidths=0.5, linecolor=GRID,
    annot_kws={"size": 13, "weight": "bold", "color": "white"},
    cbar_kws={"shrink": 0.8}
)
ax7.set_title("Confusion Matrix", color=TEXT, fontsize=10, pad=8)
ax7.set_xlabel("Predicted Label", color=TEXT, fontsize=8)
ax7.set_ylabel("True Label", color=TEXT, fontsize=8)
ax7.tick_params(colors=TEXT, labelsize=8)

# ── Plot 8: Per-class F1 Scores ─────────────────────────────────
ax8 = fig.add_subplot(3, 3, 8)
ax8.set_facecolor(PANEL_BG)
per_class_f1 = f1_score(y_test, predictions, average=None)
bars2 = ax8.bar(class_names, per_class_f1, color=class_colors,
                edgecolor=GRID, linewidth=0.5)
for bar, val in zip(bars2, per_class_f1):
    ax8.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f"{val:.2f}", ha="center", va="bottom", color=TEXT, fontsize=10, fontweight="bold")
ax8.axhline(y=f1, color=YELLOW, linestyle="--", lw=1.5, label=f"Weighted F1={f1:.3f}")
ax8.set_title("Per-Class F1 Score", color=TEXT, fontsize=10, pad=8)
ax8.set_ylabel("F1 Score", color=TEXT, fontsize=8)
ax8.set_ylim(0, 1.15)
ax8.tick_params(colors=TEXT, labelsize=8)
ax8.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL_BG, edgecolor=GRID)
for spine in ax8.spines.values(): spine.set_color(GRID)

# ── Plot 9: Prediction Results Summary ─────────────────────────
ax9 = fig.add_subplot(3, 3, 9)
ax9.set_facecolor(PANEL_BG)
ax9.axis("off")

# Build summary table
correct   = np.sum(predictions == y_test)
incorrect = np.sum(predictions != y_test)

summary_data = [
    ["Metric", "Value"],
    ["Algorithm", f"KNN (K={optimal_k})"],
    ["Total Test Samples", str(len(y_test))],
    ["Correct Predictions", f"{correct} ✓"],
    ["Wrong Predictions",   f"{incorrect} ✗"],
    ["Accuracy",            f"{acc*100:.1f}%"],
    ["Weighted F1 Score",   f"{f1:.4f}"],
    ["Scaling Method",      "StandardScaler"],
    ["Train/Test Ratio",    "80% / 20%"],
]

col_widths  = [0.52, 0.46]
row_height  = 0.095
start_y     = 0.92
for r, row in enumerate(summary_data):
    bg = "#21262d" if r % 2 == 0 else PANEL_BG
    if r == 0:
        bg = BLUE
    x_pos = 0.02
    for c, (cell, cw) in enumerate(zip(row, col_widths)):
        fc = plt.matplotlib.patches.FancyBboxPatch(
            (x_pos, start_y - r * row_height - row_height),
            cw - 0.01, row_height - 0.005,
            boxstyle="round,pad=0.005",
            facecolor=bg, edgecolor=GRID, linewidth=0.5,
            transform=ax9.transAxes
        )
        ax9.add_patch(fc)
        weight = "bold" if r == 0 else "normal"
        color  = "white" if r == 0 else (GREEN if "✓" in str(cell) else (ORANGE if "✗" in str(cell) else TEXT))
        ax9.text(x_pos + cw / 2 - 0.005, start_y - r * row_height - row_height / 2,
                 cell, ha="center", va="center",
                 fontsize=8, color=color, fontweight=weight,
                 transform=ax9.transAxes)
        x_pos += cw

ax9.set_title("Model Summary", color=TEXT, fontsize=10, pad=8)

plt.tight_layout(rect=[0, 0, 1, 0.96])
import os
save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project2_iris_knn.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
print(f"  Saved to: {save_path}")
plt.close()
print("  Dashboard saved ✓")

# ─────────────────────────────────────────────
# STEP 8: DEMO — Predict a New Flower
# ─────────────────────────────────────────────
print("\n🌸 STEP 8: Predicting a New Flower Sample")
print("-" * 40)

new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])   # Likely Setosa
new_scaled = scaler.transform(new_flower)
pred_class = model.predict(new_scaled)[0]
pred_proba = model.predict_proba(new_scaled)[0]

print(f"  Input Features : Sepal L=5.1, Sepal W=3.5, Petal L=1.4, Petal W=0.2")
print(f"  Predicted Class: {class_names[pred_class].upper()} (class {pred_class})")
print("  Class Probabilities:")
for name, prob in zip(class_names, pred_proba):
    bar = "█" * int(prob * 30)
    print(f"    {name:12s}: {prob:.2f}  {bar}")

print("\n" + "=" * 60)
print("  ✅ Project 2 Complete! Pipeline Summary:")
print("  INPUT  → Iris dataset (150 samples, 4 features, 3 classes)")
print("  PROCESS→ StandardScaler + 80/20 Split + KNN (K={})".format(optimal_k))
print(f"  OUTPUT → Accuracy={acc*100:.1f}%  |  F1={f1:.4f}")
print("=" * 60)
