# edu2job_visualize.py
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)

# ----- 1) Load the dataset -----
df = pd.read_excel("Edu2Job_scaled.xlsx")
print("✅ Dataset loaded. Columns:", list(df.columns))
print(df.head())

# ----- 2) Encode categorical columns (same as before) -----
le = LabelEncoder()
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = le.fit_transform(df[col])

# ----- 3) Features and target -----
X = df.drop("Job Role", axis=1)
y = df["Job Role"]

# ----- 4) Train/test split (same random_state so results are reproducible) -----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ----- 5) Load best model if saved, otherwise train RandomForest -----
# We prefer to load a saved model if you already created one:
try:
    best_model = joblib.load("edu2job_best_model.pkl")
    print("✅ Loaded saved best model: edu2job_best_model.pkl")
except Exception as e:
    print("ℹ️ Could not load saved model (will train a RandomForest now):", e)
    from sklearn.ensemble import RandomForestClassifier
    best_model = RandomForestClassifier(n_estimators=100, random_state=42)
    best_model.fit(X_train, y_train)
    joblib.dump(best_model, "edu2job_best_model.pkl")
    print("✅ Trained & saved RandomForest as edu2job_best_model.pkl")

# ----- 6) Predictions & basic metrics -----
y_pred = best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Best model test accuracy: {acc*100:.2f}%\n")

# Detailed classification report (precision, recall, f1)
print("Classification report:\n")
print(classification_report(y_test, y_pred))

# ----- 7) Confusion matrix -----
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(y))
fig1, ax1 = plt.subplots(figsize=(8, 6))
disp.plot(ax=ax1, cmap="Blues", values_format='d')
ax1.set_title("Confusion Matrix - Best Model")
fig1.tight_layout()
fig1.savefig("best_model_confusion_matrix.png", dpi=300)
print("✅ Confusion matrix saved as 'best_model_confusion_matrix.png'")

# ----- 8) Feature importance (works for tree-based models only) -----
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    features = X.columns
    idx = np.argsort(importances)[::-1]  # sort descending
    sorted_features = features[idx]
    sorted_importances = importances[idx]

    fig2, ax2 = plt.subplots(figsize=(10, max(4, 0.35*len(features))))
    ax2.barh(sorted_features, sorted_importances)
    ax2.invert_yaxis()  # highest on top
    ax2.set_xlabel("Importance")
    ax2.set_title("Feature Importances - Best Model (Random Forest)")
    fig2.tight_layout()
    fig2.savefig("feature_importance.png", dpi=300)
    print("✅ Feature importance saved as 'feature_importance.png'")
else:
    print("ℹ️ Best model has no feature_importances_ attribute (not a tree-based model).")

# ----- 9) Save predictions with true labels for quick review -----
out_df = X_test.copy()
out_df["true_job_role"] = y_test.values
out_df["predicted_job_role"] = y_pred
out_df.to_excel("predictions_with_truth.xlsx", index=False)
print("✅ Saved predictions + true labels to 'predictions_with_truth.xlsx'")

# show plots interactively (optional)
plt.show()
