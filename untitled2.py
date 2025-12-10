# ===============================
# 1️⃣ IMPORT LIBRARIES
# ===============================
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

# ===============================
# 2️⃣ LOAD ML ARTIFACTS
# ===============================
# Paths to your saved files
MODEL_PATH = "edu2job_best_model.pkl"
ENCODER_PATH = "edu2job_label_encoders.pkl"
JOBROLE_ENCODER_PATH = "edu2job_jobrole_encoder.pkl"
SKILL_BINARIZER_PATH = "edu2job_skill_binarizer.pkl"
FEATURE_COLS_PATH = "edu2job_feature_columns.pkl"
SCALER_PATH = "edu2job_scaler.pkl"  # optional

# Load model and encoders
model = joblib.load(MODEL_PATH)
label_encoders = joblib.load(ENCODER_PATH)
job_role_encoder = joblib.load(JOBROLE_ENCODER_PATH)
skill_binarizer = joblib.load(SKILL_BINARIZER_PATH)
feature_columns = joblib.load(FEATURE_COLS_PATH)

# Load optional scaler if exists
scaler = None
import os
if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)

# Load training data (optional, for reference)
DATA_PATH = "Edu2Job_scaled.xlsx"
training_df = pd.read_excel(DATA_PATH)

print("✅ Artifacts loaded successfully!")
# ===============================
# 3️⃣ HELPER FUNCTIONS
# ===============================

def split_skills_input(skills_str):
    """Convert comma-separated string to list."""
    if not skills_str:
        return []
    return [s.strip() for s in skills_str.split(",") if s.strip()]

def safe_label_transform(le, val):
    """Transform a value using LabelEncoder, fallback 0 if unknown."""
    try:
        if val in le.classes_:
            return int(le.transform([val])[0])
        for cls in le.classes_:
            if str(cls).strip().lower() == str(val).strip().lower():
                return int(le.transform([cls])[0])
    except Exception:
        pass
    return 0
# ===============================
# 4️⃣ EXAMPLE INPUT
# ===============================
input_data = {
    "Degree": "B.Tech",
    "Major": "Computer Science",
    "Specialization": "Data Science",
    "CGPA": 8.5,
    "Years of Experience": 1,
    "Certification": "AWS",
    "Preferred Industry": "IT",
    "Skills": ["Python", "SQL"]
}

input_data
# ===============================
# 5️⃣ RUN PREDICTION
# ===============================

# Import your ML prediction function
from edu2job_ml import ml_predict

# Get predicted roles
raw_roles = ml_predict(input_data)

# Normalize results to {"role": ..., "prob": ...}
top_roles = []
for item in raw_roles:
    if isinstance(item, tuple) and len(item) == 2:
        role, prob = item
        top_roles.append({"role": role, "prob": float(prob)})
    elif isinstance(item, dict):
        if "confidence" in item:
            top_roles.append({"role": item.get("role", "Unknown"), "prob": float(item["confidence"])})
        else:
            top_roles.append({"role": item.get("role", "Unknown"), "prob": float(item.get("prob", 0))})

top_roles
# ===============================
# 6️⃣ VISUALIZE PREDICTION
# ===============================
if top_roles:
    job_roles = [item["role"] for item in top_roles]
    scores = [item["prob"] for item in top_roles]

    plt.figure(figsize=(8, 5))
    plt.bar(job_roles, scores, color='skyblue')
    plt.xlabel("Job Role")
    plt.ylabel("Confidence (%)")
    plt.title("Predicted Job Roles")
    plt.xticks(rotation=45)
    plt.show()
else:
    print("⚠️ No roles returned by the model.")
# ===============================
# 7️⃣ OPTIONAL: TEST MULTIPLE INPUTS
# ===============================
test_inputs = [
    {"Degree":"B.Tech","Major":"CSE","Specialization":"AI","CGPA":9.0,"Years of Experience":2,
     "Certification":"AWS","Preferred Industry":"IT","Skills":["Python","ML"]},
    
    {"Degree":"B.Sc","Major":"Mathematics","Specialization":"Statistics","CGPA":8.2,"Years of Experience":0,
     "Certification":"DataCamp","Preferred Industry":"Analytics","Skills":["R","SQL"]}
]

for idx, inp in enumerate(test_inputs):
    print(f"\n--- Test Case {idx+1} ---")
    print(ml_predict(inp))
