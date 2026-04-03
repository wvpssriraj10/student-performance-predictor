import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import os

# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Load CSV files with semicolon separator
student_mat = pd.read_csv("data/student-mat.csv", sep=";")
student_por = pd.read_csv("data/student-por.csv", sep=";")

# Merge datasets (inner join on student identifier columns - 382 students in both)
merge_keys = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet"]
student_merged = pd.merge(student_mat, student_por, on=merge_keys, suffixes=("_math", "_por"))
os.makedirs("output", exist_ok=True)
student_merged.to_csv("output/student-merged.csv", sep=";", index=False)
print(f"Merged dataset: {len(student_merged)} rows, {len(student_merged.columns)} columns")
print("Saved: output/student-merged.csv\n")

# Add subject column for combined analysis
student_mat["subject"] = "math"
student_por["subject"] = "por"

# Combine both datasets (concatenate for full 1044 rows)
df = pd.concat([student_mat, student_por], ignore_index=True)

# Create student_id to avoid same-student leakage in train/test split
df["student_id"] = df[merge_keys].astype(str).agg("-".join, axis=1)

# Create result column from G3
df["result"] = df["G3"].apply(lambda x: "Pass" if x >= 10 else "Fail")
df["result"] = df["result"].map({"Pass": 1, "Fail": 0})
df = df.drop(columns=["G3"])

# Keep only academic and behavioral features + target
feature_cols = ["studytime", "failures", "absences", "G1", "G2", "internet", "famsup", "schoolsup", "higher"]
X = df[feature_cols].copy()
y = df["result"]
groups = df["student_id"]

# Train-test split by student (no same-student in both train and test)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
train_idx, test_idx = next(gss.split(X, y, groups))
X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Label encoding: fit on train only, transform both
categorical_cols = ["internet", "famsup", "schoolsup", "higher"]
for col in categorical_cols:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))

# Scale features: fit on train only, transform both
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Print shapes
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# Train Random Forest classifier
model = RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_estimators=100, max_depth=5, min_samples_split=10, min_samples_leaf=5)
model.fit(X_train, y_train)

# Output Train/Test accuracy
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

precision = precision_score(y_test, y_test_pred, zero_division=0)
recall = recall_score(y_test, y_test_pred, zero_division=0)
f1 = f1_score(y_test, y_test_pred, zero_division=0)

print("\nEvaluation Metrics:")
print(f"  Training Accuracy: {train_accuracy:.4f}")
print(f"  Testing Accuracy:  {test_accuracy:.4f}")
print(f"  Precision:         {precision:.4f}")
print(f"  Recall:            {recall:.4f}")
print(f"  F1 Score:          {f1:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=["Fail", "Pass"]))

# Plot confusion matrix as heatmap
cm = confusion_matrix(y_test, y_test_pred)
fig, ax = plt.subplots()
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Fail", "Pass"])
ax.set_yticklabels(["Fail", "Pass"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Random Forest Confusion Matrix")
plt.colorbar(im, ax=ax)
for i in range(2):
    for j in range(2):
        text_color = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(j, i, cm[i, j], ha="center", va="center", color=text_color, fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("output/rf_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: output/rf_confusion_matrix.png")

# Save predictions
predictions_df = pd.DataFrame({"y_actual": y_test.values, "y_pred": y_test_pred})
predictions_df.to_csv("output/rf_predictions.csv", index=False)
print("Saved: output/rf_predictions.csv")

# Save results
results_text = f"""Student Performance Prediction - Random Forest
========================================================
Configuration:
  - Random state: {RANDOM_STATE}
  - Split: 80% train, 20% test (by student - no leakage)
  - Class weight: balanced

Evaluation Metrics:
  Training Accuracy: {train_accuracy:.4f}
  Testing Accuracy:  {test_accuracy:.4f}
  Precision:         {precision:.4f}
  Recall:            {recall:.4f}
  F1 Score:          {f1:.4f}

Classification Report:
{classification_report(y_test, y_test_pred, target_names=["Fail", "Pass"])}
"""
with open("output/rf_results.txt", "w") as f:
    f.write(results_text)
print("Saved: output/rf_results.txt")

# Feature importance based on Random Forest
coef_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=True)

print("\nFeature importances (Random Forest):")
print(coef_df.sort_values(by="importance", ascending=False).to_string(index=False))

# Bar chart of feature importance
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(coef_df["feature"], coef_df["importance"], color="#3498db")
ax.set_xlabel("Importance")
ax.set_ylabel("Feature")
ax.set_title("Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig("output/rf_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: output/rf_feature_importance.png")
