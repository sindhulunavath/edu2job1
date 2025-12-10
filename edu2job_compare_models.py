# edu2job_compare_models.py
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import joblib

# 1️⃣ Load dataset
df = pd.read_excel("Edu2Job_scaled.xlsx")
print(" Dataset Loaded Successfully!\n")
print(df.head())

# 2️⃣ Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

# 3️⃣ Split data
X = df.drop("Job Role", axis=1)
y = df["Job Role"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4️⃣ Define models to compare
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC()
}

results = {}
best_model_name = None
best_accuracy = 0

# 5️⃣ Train and evaluate each model
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc * 100:.2f}%")
    
    # Save the best model
    if acc > best_accuracy:
        best_accuracy = acc
        best_model_name = name
        joblib.dump(model, f"best_model_{name.replace(' ', '_')}.pkl")

print("\n🏆 Best Model:", best_model_name, f"with {best_accuracy*100:.2f}% accuracy")

# 6️⃣ Plot accuracy comparison
plt.figure(figsize=(8, 5))
plt.barh(list(results.keys()), list(results.values()), color='skyblue')
plt.xlabel("Accuracy")
plt.title("Model Comparison - Edu2Job Project")
plt.xlim(0, 1)
for i, (name, acc) in enumerate(results.items()):
    plt.text(acc - 0.05, i, f"{acc*100:.2f}%", color='black', fontweight='bold')
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()

# 7️⃣ Confusion Matrix for Best Model
best_model = joblib.load(f"best_model_{best_model_name.replace(' ', '_')}.pkl")
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues", values_format='d')
plt.title(f"Confusion Matrix - {best_model_name}")
plt.savefig("best_model_confusion_matrix.png", dpi=300)
plt.show()
