# edu2job_ml.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib
import numpy as np

# -------------------------------
# 1️⃣ Load Dataset
# -------------------------------
df = pd.read_excel("Edu2Job_scaled.xlsx")  # make sure the dataset file is here
print("✅ Dataset loaded successfully!")

# -------------------------------
# 2️⃣ Encode Categorical Columns
# -------------------------------
categorical_cols = ["Degree", "Major", "Specialization", "Certification", "Preferred Industry"]
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

joblib.dump(label_encoders, "edu2job_label_encoders.pkl")
print("🎉 Saved: edu2job_label_encoders.pkl")

# -------------------------------
# 3️⃣ Process Skills
# -------------------------------
def split_skills(cell):
    if pd.isna(cell):
        return []
    return [s.strip() for s in cell.split(",") if s.strip()]

skills_list = df["Skills"].apply(split_skills).tolist()
mlb = MultiLabelBinarizer()
skills_matrix = mlb.fit_transform(skills_list)
skill_cols = [f"skill__{s}" for s in mlb.classes_]
skills_df = pd.DataFrame(skills_matrix, columns=skill_cols)
df = pd.concat([df.drop(columns=["Skills"]), skills_df], axis=1)

joblib.dump(mlb, "edu2job_skill_binarizer.pkl")
print(f"🎉 Saved: edu2job_skill_binarizer.pkl (Skills = {len(mlb.classes_)})")

# -------------------------------
# 4️⃣ Encode Target (Job Role)
# -------------------------------
jobrole_encoder = LabelEncoder()
df["Job Role"] = jobrole_encoder.fit_transform(df["Job Role"])
joblib.dump(jobrole_encoder, "edu2job_jobrole_encoder.pkl")
print("🎉 Saved: edu2job_jobrole_encoder.pkl")

# -------------------------------
# 5️⃣ Scale Numeric Columns
# -------------------------------
numeric_cols = ["CGPA", "Years of Experience"]
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
joblib.dump(scaler, "edu2job_scaler.pkl")
print("🎉 Saved: edu2job_scaler.pkl")

# -------------------------------
# 6️⃣ Prepare Features & Target
# -------------------------------
feature_cols = categorical_cols + numeric_cols + skill_cols
X = df[feature_cols]
y = df["Job Role"]

# -------------------------------
# 7️⃣ Train/Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# -------------------------------
# 8️⃣ Train Logistic Regression
# -------------------------------
model = LogisticRegression(max_iter=1000, multi_class="multinomial")
model.fit(X_train, y_train)
joblib.dump(model, "edu2job_lr_model.pkl")
print("🎉 Saved: edu2job_lr_model.pkl")

# -------------------------------
# 9️⃣ Real-time Prediction Function for Flask
# -------------------------------
def ml_predict(input_dict):
    """
    input_dict = {
        "Degree": "B.Tech",
        "Major": "CSE",
        "Specialization": "AI",
        "CGPA": 8.5,
        "Years of Experience": 1,
        "Certification": "AWS",
        "Preferred Industry": "Software",
        "Skills": "Python, SQL"
    }
    returns top 3 job roles with probabilities
    """
    # Load saved objects
    model = joblib.load("edu2job_lr_model.pkl")
    label_encoders = joblib.load("edu2job_label_encoders.pkl")
    skill_binarizer = joblib.load("edu2job_skill_binarizer.pkl")
    scaler = joblib.load("edu2job_scaler.pkl")
    job_role_encoder = joblib.load("edu2job_jobrole_encoder.pkl")
    feature_columns = feature_cols  # use already defined columns

    # --- Encode categorical ---
    row = {}
    for col in categorical_cols:
        value = input_dict.get(col, "")
        le = label_encoders[col]
        try:
            row[col] = le.transform([value])[0]
        except:
            row[col] = 0  # unknown → 0

    # --- Numeric fields ---
    row["CGPA"] = input_dict.get("CGPA", 0)
    row["Years of Experience"] = input_dict.get("Years of Experience", 0)

    # --- Skills ---
    skills_list = [s.strip() for s in input_dict.get("Skills", "").split(",") if s.strip()]
    skills_arr = skill_binarizer.transform([skills_list])[0]
    for i, col in enumerate(skill_cols):
        row[col] = skills_arr[i]

    # --- Build final feature vector ---
    final_values = [row.get(col, 0) for col in feature_columns]
    X_input = pd.DataFrame([final_values], columns=feature_columns)

    # --- Scale numeric ---
    X_input[["CGPA", "Years of Experience"]] = scaler.transform(X_input[["CGPA", "Years of Experience"]])

    # --- Predict top 3 job roles ---
    probs = model.predict_proba(X_input)[0]
    top_indices = np.argsort(probs)[::-1][:3]

    results = []
    for idx in top_indices:
        role_encoded = model.classes_[idx]
        role_decoded = job_role_encoder.inverse_transform([role_encoded])[0]
        results.append({
            "role": role_decoded,
            "prob": round(probs[idx] * 100, 2)
        })

    return results
